#!/usr/bin/env bash
# Build the modular Stage1 Sounio compiler (Madaros) from self-hosted/compiler/main.sio.
#
# Usage:
#   bash scripts/ci/build_modular_madaros.sh [--self-hosted] [OUTPUT_PATH]
#
# Default OUTPUT_PATH: artifacts/self-hosted/madaros
# --self-hosted uses the verified Madaros fixed point as stage zero.
# It ignores ambient SOUC_BIN wrappers and never derives a lean_single seed.
#
# The legacy (default) build derives a *source-tracking* seed from the current lean_single.sio
# before compiling main.sio. Rebuild from source even when the committed
# fixed-point seed is current, so local compiler edits are always included.
# Because these compiles are CPU-heavy, the script serializes through
# scripts/dev/souc-build-lock.sh so multiple agents do not stampede the workspace pod.
#
# Environment:
#   SOUC_BIN / SOUNIO_SOUC_BIN — override the bootstrap ELF. If it already points at
#                                a fresh source-tracking seed (e.g. a gen3.elf from
#                                `make build`), it is used directly for main.sio with
#                                no extra lean_single derivation.
#   SOUNIO_STDLIB_PATH         — forwarded to the seed compiler
#   SOUNIO_BUILD_LOCK          — override the global build lock path

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
# Content-addressed cache for both stages (scripts/dev/madaros-cache.sh).
# Its locked build captures stdout+stderr, rejects undeclared-local E200 even
# at rc=0, and accepts hits only with an artifact-bound clean diagnostic receipt.
# shellcheck source=../dev/madaros-cache.sh
source "$ROOT_DIR/scripts/dev/madaros-cache.sh"

self_hosted=0
if [[ ${1:-} == --self-hosted ]]; then
    self_hosted=1
    shift
fi
OUT="${1:-$ROOT_DIR/artifacts/self-hosted/madaros}"
if [[ "$OUT" == -* ]]; then
    echo "error: output path must not start with '-': $OUT" >&2
    exit 2
fi

relax_bootstrap_vmem_limit() {
    local before after
    before="$(ulimit -v 2>/dev/null || true)"
    if [[ -z "$before" || "$before" == "unlimited" ]]; then
        return 0
    fi

    ulimit -v unlimited 2>/dev/null || true
    after="$(ulimit -v 2>/dev/null || true)"
    if [[ "$after" == "unlimited" ]]; then
        echo "→ relaxed VMEM limit for bootstrap build: $before -> unlimited"
    else
        echo "warning: could not relax VMEM limit for bootstrap build (ulimit -v=$before); old bootstrap read_file may SIGSEGV under large module imports" >&2
    fi
}

relax_bootstrap_vmem_limit

# Resolve the bootstrap ELF used to derive the source-tracking seed. It MUST be an
# ELF — never the bin/souc wrapper (a #!-script that now routes to Madaros); the
# `#!` guard skips any wrapper. Prefer the same raw fixed-point seed as
# lean_single_fixed_point_gate.sh. The historical distribution ELF faults
# when compiling lean_single with the shared EL classifier.
# An explicitly-provided SOUC_BIN/SOUNIO_SOUC_BIN wins (e.g. a fresh gen3.elf from
# `make build`).
resolve_bootstrap_elf() {
    local cand
    for cand in "${SOUC_BIN:-}" "${SOUNIO_SOUC_BIN:-}" \
                "$ROOT_DIR/bin/souc-lean-single-x86_64" "$ROOT_DIR/bin/souc-linux-x86_64" \
                "$ROOT_DIR/bin/souc"; do
        if [[ -n "$cand" && -x "$cand" && "$(head -c2 "$cand" 2>/dev/null)" != '#!' ]]; then
            echo "$cand"
            return 0
        fi
    done
    echo "error: build_modular_madaros: no bootstrap ELF found" >&2
    echo "  tried (ELF only): SOUC_BIN, SOUNIO_SOUC_BIN, $ROOT_DIR/bin/souc-lean-single-x86_64, $ROOT_DIR/bin/souc-linux-x86_64, $ROOT_DIR/bin/souc" >&2
    return 1
}

TMP_SEED_DIR=""
snapshot=""
cleanup() {
    if [[ -n "$snapshot" ]]; then rm -rf -- "$snapshot"; fi
    if [[ -n "$TMP_SEED_DIR" && -d "$TMP_SEED_DIR" ]]; then
        rm -rf "$TMP_SEED_DIR"
    fi
}
trap cleanup EXIT

if (( self_hosted )); then
    source scripts/lib/souc_invoke.sh
    # Slurm 61227, receipt 36dd31904fd651f65b0549b792f6ac8d8927460466dfba279aabbeb182b1217f.
    # The distribution ELF has only 2,621,440 relocation slots. Keep this
    # larger bootstrap private to this build, without replacing bin/madaros.
    stage0=madaros-stage0-linux-x86_64
    TMP_SEED_DIR="$(mktemp -d "${TMPDIR:-/tmp}/madaros-stage0.XXXXXXXX")"
    BOOTSTRAP_ELF="$TMP_SEED_DIR/$stage0"
    if [[ "$OUT" -ef "bin/$stage0.gz" || "$OUT" -ef "bin/$stage0.sha256" ]]; then
        echo "error: output would overwrite pinned bootstrap inputs" >&2
        exit 2
    fi
    gzip -dc "bin/$stage0.gz" >"$BOOTSTRAP_ELF" || exit 78
    (cd "$TMP_SEED_DIR" && sha256sum -c "$ROOT_DIR/bin/$stage0.sha256") || exit 78
    chmod 700 "$BOOTSTRAP_ELF"
    [[ $(souc_banner "$BOOTSTRAP_ELF") == madaros ]] || {
        echo "error: stage zero must be Madaros" >&2
        exit 78
    }
    export SOUNIO_NV2_HANDLE_LOG2="${SOUNIO_NV2_HANDLE_LOG2:-28}"
    ulimit -s 1048576
else
    BOOTSTRAP_ELF="$(resolve_bootstrap_elf)"
fi
if [[ "$OUT" -ef "$BOOTSTRAP_ELF" ]]; then
    echo "error: output would overwrite bootstrap compiler" >&2
    exit 2
fi
LEAN_SRC="$ROOT_DIR/self-hosted/compiler/lean_single.sio"
SRC="$ROOT_DIR/self-hosted/compiler/main.sio"

if [[ ! -f "$SRC" ]]; then
    echo "error: modular compiler source not found: $SRC" >&2
    exit 1
fi

mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"

# Derive a source-tracking seed. If SOUC_BIN/SOUNIO_SOUC_BIN was explicitly set we
# trust it as an already-fresh seed (e.g. a gen3.elf) and use it directly. Otherwise
# the bootstrap ELF is a committed binary that may lag the source, so we first
# compile the CURRENT lean_single.sio with it to obtain a fresh seed that carries the
# current source's features (arena/vmem #719 etc.), then compile main.sio with that.

# The freshness decision must be made on the seed ACTUALLY resolved, not on
# whether the variable happened to be set. resolve_bootstrap_elf REJECTS `#!`
# wrappers, so SOUC_BIN=bin/souc -- the wrapper, and the default export in some
# agent shells -- used to fall through to a committed ELF that lags the source
# AND skip the derivation meant to compensate for exactly that lag. Result:
# "import too large for SRC buffer: codegen_plan.sio", then SIGSEGV, ~40 s in.
# Measured 2026-07-30 while rebuilding to re-confirm the FO GUM stack.
PROVIDED_SEED=0
for v in SOUC_BIN SOUNIO_SOUC_BIN; do
    if (( self_hosted )); then break; fi
    val="${!v:-}"
    [[ -n "$val" ]] || continue
    if [[ "$val" == "$BOOTSTRAP_ELF" ]]; then
        PROVIDED_SEED=1
    else
        echo "warning: $v=$val is not usable as a bootstrap ELF (a '#!' wrapper," \
             "or missing/non-executable); ignoring it and deriving a seed instead" >&2
    fi
done

if (( self_hosted )); then
    SEED="$BOOTSTRAP_ELF"
    echo "→ self-hosted bootstrap using verified Madaros: $SEED"
elif [[ $PROVIDED_SEED -eq 1 ]]; then
    SEED="$BOOTSTRAP_ELF"
    echo "→ using provided seed directly (SOUC_BIN/SOUNIO_SOUC_BIN): $SEED"
else
    if [[ ! -f "$LEAN_SRC" ]]; then
        echo "error: lean_single source not found for seed derivation: $LEAN_SRC" >&2
        exit 1
    fi
    TMP_SEED_DIR="$(mktemp -d "${TMPDIR:-/tmp}/madaros-seed.XXXXXX")"
    SEED="$TMP_SEED_DIR/gen_seed.elf"
    echo "→ deriving source-tracking seed from lean_single.sio"
    echo "  bootstrap ELF: $BOOTSTRAP_ELF"
    echo "  lean src:      $LEAN_SRC"
    echo "  gen seed:      $SEED"
    # One generation is sufficient — it carries the current source's features.
    SEED_KEY="$(madaros_seed_key "$BOOTSTRAP_ELF" "$LEAN_SRC")"
    madaros_cache_build_locked seed "$SEED_KEY" "$SEED" "$BOOTSTRAP_ELF" "$LEAN_SRC" "$SEED"
    if [[ ! -s "$SEED" ]]; then
        echo "error: seed derivation produced no output: $SEED" >&2
        exit 1
    fi
    chmod +x "$SEED"
fi

echo "Building Madaros (modular compiler):"
echo "  seed:  $SEED"
echo "  src:   $SRC"
echo "  out:   $OUT"

# Serialize heavy build via the global workspace lock — unless this exact
# (seed, tree) pair was already built on this pod, in which case the artifact is
# copied out in seconds and the lock is never touched.
# One tree snapshot for both the key and the store-time check.
TREE_KEY="$(madaros_tree_key)"
snapshot=$(mktemp -d)
cp -R self-hosted stdlib "$snapshot/"
bash scripts/ci/smdc_v3_build.sh "$SEED" "$OUT" "$snapshot"
SRC="$snapshot/self-hosted/compiler/main.sio"
BUILD_KEY="$(madaros_build_key "$SEED" "$TREE_KEY")"
BUILD_KEY=$(printf '%s\n' "$BUILD_KEY" "$(_mc_sha "$snapshot/self-hosted/ir/module_cache.sio")" | sha256sum | cut -d' ' -f1)
echo "  key:   $BUILD_KEY"
build_cmd=("$SEED" "$SRC" "$OUT")
if (( self_hosted )); then
    export SOUNIO_STDLIB_PATH="$snapshot/stdlib"
    build_cmd=("$SEED" build "$SRC" "$OUT")
elif [[ ${SEED##*/} == madaros* || ${SOUNIO_SEED_CLI:-} == madaros ]]; then
    build_cmd=("$SEED" compile "$SRC" -o "$OUT")
fi
MADAROS_CACHE_TREE_AT_KEY="$TREE_KEY" \
    madaros_cache_build_locked madaros "$BUILD_KEY" "$OUT" "${build_cmd[@]}"
madaros_cache_prune

if [[ ! -s "$OUT" ]]; then
    echo "error: modular compiler build produced no output: $OUT" >&2
    exit 1
fi

chmod +x "$OUT"
sha256sum "$OUT" >> "$OUT.manifest"
echo "Madaros ready: $OUT ($(stat -c%s "$OUT" 2>/dev/null || stat -f%z "$OUT") bytes)"
