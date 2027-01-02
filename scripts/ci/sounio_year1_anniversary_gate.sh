#!/usr/bin/env bash
# scripts/ci/sounio_year1_anniversary_gate.sh
#
# Master verification gate for Sounio's 1st Anniversary (2025-12-25 -> 2026-12-25):
#   Stage 0: Governance & contracts (founder_intent_contract_gate + check_docs_registry)
#   Stage 1: Compile-fail negative controls (E009 HeuristicErr, E176 SafeAuthorization)
#   Stage 2: Layer 1 Clinical Vancomycin PK + ADR-034 fusion + SoundEnclosure vs C++23 twin
#            (emits BOTH .cert for Layer 3 AND live .scg obligations for Layer 2)
#   Stage 3: Layer 2 Generic Sounio Core (SCG) Lint vs C++23 twin (102/102 + sabotage
#            + live Stage-2 patient_a_live.scg -> E314 and patient_b_live.scg -> typed num)
#   Stage 4: Layer 3 Root-A checkers (seed-a, spr1_check, sporos-stage1.hex via Lean x86run)
#            + 4-way exact parity (Lean 4 reference `sporos`, native x86-64 `sporos_vm`,
#              `sporos_fast.cpp` compiled with -Werror, `sporos_step_audit.cpp`)
#            + ptrace retired x86-64 instruction & L_vm_vote (0x40024a) audit
#            + exact unwrapped Origin set cardinality + TMR voter fault sweep via Lean
#   Stage 5: Option II cross-compiler attractor smoke & audit receipt check (--fast)
#
# Usage:
#   bash scripts/ci/sounio_year1_anniversary_gate.sh [--require-4way]

set -euo pipefail

for arg in "$@"; do
    case "$arg" in
        --require-4way) export SC_LINT_REQUIRE_4WAY=1 ;;
        -h|--help)
            sed -n '2,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "FAIL: unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

. "$ROOT_DIR/scripts/lib/classify_compile.sh"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/sounio-year1-gate.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

echo "=== Sounio Year-1 Anniversary Gate ==="

# ---------------------------------------------------------------------------
# Stage 0: Governance & contracts
# ---------------------------------------------------------------------------
echo "[stage 0/5] Governance & docs registry..."
bash scripts/ci/founder_intent_contract_gate.sh | sed 's/^/  /'
if [[ "${SKIP_DOCS_REGISTRY:-0}" == "1" ]]; then
    echo "  SKIP: check_docs_registry.sh (SKIP_DOCS_REGISTRY=1; run separately on host with .git)"
else
    bash scripts/dev/check_docs_registry.sh | sed 's/^/  /'
fi

# ---------------------------------------------------------------------------
# Stage 1: Compile-fail erasure controls (E009 & E176)
# ---------------------------------------------------------------------------
echo "[stage 1/5] Compile-fail negative controls..."

rc1=0
rc2=0
sounio_capture_rc rc1 "$WORK/lie1.out" -- ./bin/souc check demos/anniversary_year1/compile_fail/lie1_heuristic_cannot_authorize.sio
sounio_capture_rc rc2 "$WORK/lie2.out" -- ./bin/souc check demos/anniversary_year1/compile_fail/lie2_forged_safe_authorization.sio

if ! sounio_expect_refusal "$rc1" "$WORK/lie1.out" "" "E009"; then
    echo "FAIL: lie1_heuristic_cannot_authorize.sio expected E009 refusal, got $(sounio_refusal_reason)" >&2
    cat "$WORK/lie1.out" >&2
    exit 1
fi
if ! sounio_expect_refusal "$rc2" "$WORK/lie2.out" "" "E176"; then
    echo "FAIL: lie2_forged_safe_authorization.sio expected E176 refusal, got $(sounio_refusal_reason)" >&2
    cat "$WORK/lie2.out" >&2
    exit 1
fi
echo "  PASS: lie1 refused with error[E009] ($(sounio_classify_compile "$rc1" "$WORK/lie1.out"; sounio_refusal_reason)), lie2 refused with error[E176] ($(sounio_classify_compile "$rc2" "$WORK/lie2.out"; sounio_refusal_reason))"

# ---------------------------------------------------------------------------
# Stage 2: Layer 1 Clinical Vancomycin PK + ADR-034 + SoundEnclosure vs C++23
# ---------------------------------------------------------------------------
echo "[stage 2/5] Layer 1: Vancomycin PK vertical closure & C++23 twin..."

REF_DIR="${SOUNIO_YEAR1_REF_DIR:-$ROOT_DIR/demos/anniversary_year1/certificates}"
REF_CERT_A="$REF_DIR/patient_a_unsafe.cert"
REF_CERT_B="$REF_DIR/patient_b_safe.cert"
REF_SCG_A="$REF_DIR/patient_a_live.scg"
REF_SCG_B="$REF_DIR/patient_b_live.scg"

for ref_f in "$REF_CERT_A" "$REF_CERT_B" "$REF_SCG_A" "$REF_SCG_B"; do
    [[ -f "$ref_f" ]] || {
        echo "FAIL: missing reference snapshot: $ref_f" >&2
        exit 1
    }
done

PRE_CERT_A_SHA="$(sha256sum "$REF_CERT_A" | awk '{print $1}')"
PRE_CERT_B_SHA="$(sha256sum "$REF_CERT_B" | awk '{print $1}')"
PRE_SCG_A_SHA="$(sha256sum "$REF_SCG_A" | awk '{print $1}')"
PRE_SCG_B_SHA="$(sha256sum "$REF_SCG_B" | awk '{print $1}')"

./bin/souc check demos/anniversary_year1/vancomycin_vertical_closure.sio >"$WORK/l1_check.out" 2>&1
./bin/souc compile demos/anniversary_year1/vancomycin_vertical_closure.sio -o "$WORK/vanco_vertical.elf" >"$WORK/l1_compile.out" 2>&1

GEN_DIR="$WORK/l1_run/demos/anniversary_year1/certificates"
mkdir -p "$GEN_DIR"
(cd "$WORK/l1_run" && "$WORK/vanco_vertical.elf") >"$WORK/l1_telemetry.out"

grep -q "^VANCOMYCIN_VERTICAL_CLOSURE_PASS$" "$WORK/l1_telemetry.out" || {
    echo "FAIL: missing VANCOMYCIN_VERTICAL_CLOSURE_PASS" >&2
    cat "$WORK/l1_telemetry.out" >&2
    exit 1
}

GEN_CERT_A="$GEN_DIR/patient_a_unsafe.cert"
GEN_CERT_B="$GEN_DIR/patient_b_safe.cert"
GEN_SCG_A="$GEN_DIR/patient_a_live.scg"
GEN_SCG_B="$GEN_DIR/patient_b_live.scg"

compare_layer1_snapshots() {
    local rdir="$1"
    local gdir="$2"
    local fname rsha gsha
    for fname in patient_a_unsafe.cert patient_b_safe.cert patient_a_live.scg patient_b_live.scg; do
        if [[ ! -f "$rdir/$fname" ]]; then
            echo "FAIL: missing reference file $rdir/$fname" >&2
            return 1
        fi
        if [[ ! -f "$gdir/$fname" ]]; then
            echo "FAIL: missing generated file $gdir/$fname" >&2
            return 1
        fi
        if ! cmp -s "$rdir/$fname" "$gdir/$fname"; then
            rsha="$(sha256sum "$rdir/$fname" | awk '{print $1}')"
            gsha="$(sha256sum "$gdir/$fname" | awk '{print $1}')"
            echo "FAIL: live-emitted $fname drifted from reference snapshot ($rsha -> $gsha)" >&2
            return 1
        fi
    done
    return 0
}

compare_layer1_snapshots "$REF_DIR" "$GEN_DIR"

for pair in "CERT_A:$REF_CERT_A:$PRE_CERT_A_SHA" "CERT_B:$REF_CERT_B:$PRE_CERT_B_SHA" "SCG_A:$REF_SCG_A:$PRE_SCG_A_SHA" "SCG_B:$REF_SCG_B:$PRE_SCG_B_SHA"; do
    IFS=: read -r lbl fpath pre <<< "$pair"
    post="$(sha256sum "$fpath" | awk '{print $1}')"
    if [[ "$pre" != "$post" ]]; then
        echo "FAIL: reference baseline $lbl was mutated during gate ($pre -> $post)" >&2
        exit 1
    fi
done

# Negative control: prove snapshot drift fails non-zero without modifying the reference directory.
mkdir -p "$WORK/drift_ref"
cp "$REF_CERT_A" "$REF_CERT_B" "$REF_SCG_A" "$REF_SCG_B" "$WORK/drift_ref/"
printf '# drift\n' >> "$WORK/drift_ref/patient_a_unsafe.cert"
DRIFT_SHA_PRE="$(sha256sum "$WORK/drift_ref/patient_a_unsafe.cert" | awk '{print $1}')"
if compare_layer1_snapshots "$WORK/drift_ref" "$GEN_DIR" >"$WORK/drift_ctl.out" 2>&1; then
    echo "FAIL: drift negative control failed to flag modified snapshot" >&2 # refusal-classifier-exempt: file snapshot comparison, not a compiler invocation
    exit 1
fi
DRIFT_SHA_POST="$(sha256sum "$WORK/drift_ref/patient_a_unsafe.cert" | awk '{print $1}')"
if [[ "$DRIFT_SHA_PRE" != "$DRIFT_SHA_POST" ]]; then
    echo "FAIL: drift negative control modified reference copy ($DRIFT_SHA_PRE -> $DRIFT_SHA_POST)" >&2
    exit 1
fi
echo "  PASS: Layer-1 outputs isolated in temp dir; reference drift rejected without overwrite"

g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror \
    tests/oracles/anniversary_vancomycin_vertical_twin.cpp -o "$WORK/vanco_twin"
"$WORK/vanco_twin" "$WORK/l1_telemetry.out" "$GEN_CERT_A" "$GEN_CERT_B" "$GEN_SCG_A" "$GEN_SCG_B" >"$WORK/l1_twin.out"
sed 's/^/  /' "$WORK/l1_twin.out"
grep -q "^TWIN_PASS " "$WORK/l1_twin.out" || {
    echo "FAIL: Layer 1 C++23 twin did not print TWIN_PASS" >&2
    exit 1
}

# ---------------------------------------------------------------------------
# Stage 3: Layer 2 Generic Sounio Core (SCG) Lint & Surface Elaborator
# ---------------------------------------------------------------------------
echo "[stage 3/5] Layer 2: Sounio Core (SCG) Lint & surface elaborator..."
bash scripts/ci/sc_generic_core_lint_gate.sh | sed 's/^/  /'
bash scripts/ci/sc_surface_elaborate_gate.sh | sed 's/^/  /'

./bin/souc compile tools/sc_lint/sc_lint.sio -o "$WORK/sc_lint.elf" >"$WORK/sc_lint_build.out" 2>&1
./bin/souc compile tools/sc_elaborate/sc_elaborate.sio -o "$WORK/sc_elaborate.elf" >"$WORK/sc_elab_build.out" 2>&1
g++ -std=c++23 -O2 -Wall -Wextra -Werror tests/oracles/sc_generic/sc_lint_twin.cpp -o "$WORK/sc_lint_twin"

L2_ENGINES=("sounio:$WORK/sc_lint.elf" "cpp23:$WORK/sc_lint_twin")
if ! command -v dune >/dev/null 2>&1 && [[ -x "$HOME/.opam/uneq-loom/bin/dune" ]]; then
    export PATH="$HOME/.opam/uneq-loom/bin:$PATH"
fi
if command -v dune >/dev/null 2>&1 && command -v ocamlc >/dev/null 2>&1; then
    mkdir -p "$WORK/ml_build"
    dune build --root "$ROOT_DIR/tools/sc_lint_ml" --build-dir "$WORK/ml_build" ./sc_lint_ml.exe >/dev/null 2>&1
    L2_ENGINES+=("ocaml:$WORK/ml_build/default/sc_lint_ml.exe")
fi
if [[ -x "$ROOT_DIR/formal/.lake/build/bin/sc-core-check" ]]; then
    L2_ENGINES+=("lean4:$ROOT_DIR/formal/.lake/build/bin/sc-core-check")
fi

if [[ "${SC_LINT_REQUIRE_4WAY:-0}" == "1" && "${#L2_ENGINES[@]}" -ne 4 ]]; then
    echo "FAIL: SC_LINT_REQUIRE_4WAY=1 requires all 4 SCG engines (sounio,cpp23,ocaml,lean4); got $(IFS=,; echo "${L2_ENGINES[*]%%:*}")" >&2
    exit 1
fi
echo "  PASS [stage3_engines]: ${#L2_ENGINES[@]}-way ($(IFS=,; echo "${L2_ENGINES[*]%%:*}"))"

"$WORK/sc_elaborate.elf" demos/anniversary_year1/surface/patient_a_clinical_gate.sio >"$WORK/patient_a_elab.scg"
"$WORK/sc_elaborate.elf" demos/anniversary_year1/surface/patient_b_clinical_gate.sio >"$WORK/patient_b_elab.scg"

for spec in \
    "patient_a_live:$GEN_SCG_A:refused E314" \
    "patient_b_live:$GEN_SCG_B:typed num" \
    "patient_a_elab:$WORK/patient_a_elab.scg:refused E314" \
    "patient_b_elab:$WORK/patient_b_elab.scg:typed num"; do
    IFS=: read -r lbl scg want <<< "$spec"
    for entry in "${L2_ENGINES[@]}"; do
        IFS=: read -r eng bin <<< "$entry"
        got="$("$bin" "$scg")"
        if [[ "$got" != "$want" ]]; then
            echo "FAIL [$lbl/$eng]: want='$want' got='$got'" >&2
            exit 1
        fi
    done
    echo "  PASS [$lbl]: ${#L2_ENGINES[@]}-way == '$want'"
done

# ---------------------------------------------------------------------------
# Stage 4: Layer 3 Root-A Checkers, 4-Way Parity (incl. Lean 4), ptrace & TMR
# ---------------------------------------------------------------------------
echo "[stage 4/5] Layer 3: Root-A checkers, 4-way parity, ptrace x86 audit & TMR..."

SPB="demos/anniversary_year1/pk_cert_verify.spb"
LEAN_SPOROS="formal/.lake/build/bin/sporos"
LEAN_X86RUN="formal/.lake/build/bin/x86run"
LEAN_TMR_CHECK="formal/.lake/build/bin/tmr-bound-check"

for bin in "$LEAN_SPOROS" "$LEAN_X86RUN" "$LEAN_TMR_CHECK"; do
    [[ -x "$bin" ]] || {
        echo "FAIL: missing Lean 4 executable $bin (run lake build sporos x86run tmr-bound-check in formal/)" >&2
        exit 1
    }
done

# Byte-identical regeneration of pk_cert_verify.spb
g++ -std=c++23 -O2 -Wall -Wextra -Werror \
    demos/anniversary_year1/sporos_pk_cert_gen.cpp -o "$WORK/sporos_pk_cert_gen"
"$WORK/sporos_pk_cert_gen" "$WORK/pk_cert_verify.regen.spb"
cmp -s "$SPB" "$WORK/pk_cert_verify.regen.spb" || {
    echo "FAIL: regenerated pk_cert_verify.spb differs from committed artifact" >&2
    exit 1
}
SPB_SHA="$(sha256sum "$SPB" | awk '{print $1}')"
echo "  PASS: pk_cert_verify.spb byte-identical regeneration (sha256=${SPB_SHA:0:16}...)"

# Root-A seed-a self-reproduction and sporos_vm assembly parity
cp bootstrap/roots/a/seed-a "$WORK/seed-a"
chmod +x "$WORK/seed-a"
"$WORK/seed-a" < bootstrap/roots/a/seed-a.hex > "$WORK/seed-a.self"
cmp -s "$WORK/seed-a.self" bootstrap/roots/a/seed-a || {
    echo "FAIL: seed-a self-reproduction mismatch" >&2
    exit 1
}
"$WORK/seed-a" < bootstrap/model/sporos_vm.hex > "$WORK/vm.from_hex"
cmp -s "$WORK/vm.from_hex" bootstrap/model/sporos_vm || {
    echo "FAIL: seed-a < sporos_vm.hex != bootstrap/model/sporos_vm" >&2
    exit 1
}
echo "  PASS: seed-a self-reproduction & sporos_vm.hex == bootstrap/model/sporos_vm (12945 B)"

# Build flipped-header mutant .spb (byte 4 = `main` word index 0x06 -> 0xff >= nwords=7)
# Note: byte 20 lies inside read-only ASCII data ("INVALID_ENCLOSURE\n"), which is still valid bytecode.
cp "$SPB" "$WORK/pk_cert_verify.flipped.spb"
printf '\377' | dd of="$WORK/pk_cert_verify.flipped.spb" bs=1 seek=4 conv=notrunc 2>/dev/null

# Independent native checker spr1_check
./bootstrap/model/spr1_check < "$SPB" >/dev/null 2>&1
if ./bootstrap/model/spr1_check < "$WORK/pk_cert_verify.flipped.spb" >/dev/null 2>&1; then
    echo "FAIL: spr1_check accepted flipped mutant .spb" >&2
    exit 1
fi
echo "  PASS: spr1_check accepts pk_cert_verify.spb and refuses flipped mutant"

# Root-A hand-written Stage-1 checker (sporos-stage1.hex) in Lean X86Int model (x86run)
x86_ok="$("$LEAN_X86RUN" bootstrap/roots/sporos/sporos-stage1.hex "@$SPB" 2>&1 | sed -n '2p')"
x86_bad="$("$LEAN_X86RUN" bootstrap/roots/sporos/sporos-stage1.hex "@$WORK/pk_cert_verify.flipped.spb" 2>&1 | sed -n '2p')"
case "$x86_ok" in "exit 0,"*) ;; *) echo "FAIL: Root-A sporos-stage1.hex rejected valid .spb: $x86_ok" >&2; exit 1 ;; esac
case "$x86_bad" in "exit 1,"*) ;; *) echo "FAIL: Root-A sporos-stage1.hex accepted flipped .spb: $x86_bad" >&2; exit 1 ;; esac
echo "  PASS: Root-A sporos-stage1.hex (via Lean x86run): valid->$x86_ok | flipped->$x86_bad"

# Build sporos_fast.cpp STRICTLY WITH -Werror (defect fixed!) and sporos_step_audit.cpp
g++ -std=c++23 -O2 -Wall -Wextra -Werror \
    bootstrap/model/sporos_fast.cpp -o "$WORK/sporos_fast"
g++ -std=c++23 -O2 -Wall -Wextra -Werror \
    demos/anniversary_year1/sporos_step_audit.cpp -o "$WORK/sporos_step_audit"

"$WORK/sporos_step_audit" --selftest "$SPB" >"$WORK/sporos_selftest.out"
grep -q "SELFTEST_SUMMARY=7/7 passed" "$WORK/sporos_selftest.out" || {
    echo "FAIL: sporos_step_audit --selftest did not pass 7/7" >&2
    cat "$WORK/sporos_selftest.out" >&2
    exit 1
}

# Construct 4 sabotaged certificates from the live Layer-1 files.
sed 's/ 450070527 / 450070526 /' "$GEN_CERT_A" >"$WORK/sab_auc_hi_minus1.cert"
sed 's/ 2353503 / 2353505 /' "$GEN_CERT_B" >"$WORK/sab_cl_lo_tampered.cert"
sed 's/ 55239899 / 55239898 /' "$GEN_CERT_B" >"$WORK/sab_crcl_hi_minus1.cert"
printf '65 70000000 BAD_INPUT 1400000\n' >"$WORK/sab_malformed.cert"

check_four_way() {
    local label="$1"
    local cert="$2"
    local want_rc="$3"
    local want_prefix="$4"
    local lean_mode="$5"  # "dag" (formal/.lake/build/bin/sporos) or "lrun" (SporosProvLen.lrun)

    set +e
    ./bootstrap/model/sporos_vm "$SPB" <"$cert" >"$WORK/${label}.vm.out" 2>"$WORK/${label}.vm.err"
    local rc_vm=$?
    "$WORK/sporos_fast" "$SPB" <"$cert" >"$WORK/${label}.fast.out" 2>"$WORK/${label}.fast.err"
    local rc_fast=$?
    "$WORK/sporos_step_audit" --stdout-only "$SPB" <"$cert" >"$WORK/${label}.audit.out" 2>"$WORK/${label}.audit.err"
    local rc_audit=$?
    set -e

    if [[ "$rc_vm" -ne "$want_rc" || "$rc_fast" -ne "$want_rc" || "$rc_audit" -ne "$want_rc" ]]; then
        echo "FAIL [$label]: exit code mismatch want=$want_rc vm=$rc_vm fast=$rc_fast audit=$rc_audit" >&2
        exit 1
    fi
    cmp -s "$WORK/${label}.vm.out" "$WORK/${label}.fast.out" || {
        echo "FAIL [$label]: sporos_vm vs sporos_fast stdout mismatch" >&2
        exit 1
    }
    cmp -s "$WORK/${label}.vm.out" "$WORK/${label}.audit.out" || {
        echo "FAIL [$label]: sporos_vm vs sporos_step_audit stdout mismatch" >&2
        exit 1
    }
    grep -q "^${want_prefix}" "$WORK/${label}.vm.out" || {
        echo "FAIL [$label]: stdout missing prefix '$want_prefix'" >&2
        cat "$WORK/${label}.vm.out" >&2
        exit 1
    }

    if [[ "$lean_mode" == "dag" ]]; then
        set +e
        "$LEAN_SPOROS" "$SPB" <"$cert" >"$WORK/${label}.lean.out" 2>"$WORK/${label}.lean.err"
        local rc_lean=$?
        set -e
        if [[ "$rc_lean" -ne "$want_rc" ]]; then
            echo "FAIL [$label]: Lean4 sporos exit mismatch want=$want_rc got=$rc_lean" >&2
            exit 1
        fi
        cmp -s "$WORK/${label}.vm.out" "$WORK/${label}.lean.out" || {
            echo "FAIL [$label]: Lean4 sporos vs sporos_vm stdout mismatch" >&2
            exit 1
        }
        echo "  PASS [$label]: rc=$rc_vm 4-way match (Lean4-DAG/vm/fast/audit) | $(cat "$WORK/${label}.vm.out")"
    else
        local lean_bin="" lake_bin=""
        if command -v lean >/dev/null 2>&1; then
            lean_bin="$(command -v lean)"
        elif [[ -x "$HOME/.elan/bin/lean" ]]; then
            lean_bin="$HOME/.elan/bin/lean"
        fi
        if command -v lake >/dev/null 2>&1; then
            lake_bin="$(command -v lake)"
        elif [[ -x "$HOME/.elan/bin/lake" ]]; then
            lake_bin="$HOME/.elan/bin/lake"
        fi
        local cert_abs="$cert"
        [[ "$cert_abs" == /* ]] || cert_abs="$ROOT_DIR/$cert_abs"
        local spb_abs="$SPB"
        [[ "$spb_abs" == /* ]] || spb_abs="$ROOT_DIR/$spb_abs"
        if [[ -n "$lean_bin" && -d "$ROOT_DIR/formal/.lake/build/lib/lean" ]]; then
            set +e
            (cd "$ROOT_DIR/formal" && LEAN_PATH="$ROOT_DIR/formal/.lake/build/lib/lean" SPOROS_SPB="$spb_abs" SPOROS_CERT="$cert_abs" SPOROS_OUT="$WORK/${label}.lean.out" "$lean_bin" "$ROOT_DIR/demos/anniversary_year1/sporos_lrun_verify.lean") >/dev/null 2>"$WORK/${label}.lean.err"
            local rc_lean=$?
            set -e
            if [[ "$rc_lean" -ne "$want_rc" ]]; then
                echo "FAIL [$label]: Lean4 SporosProvLen.lrun exit mismatch want=$want_rc got=$rc_lean" >&2
                cat "$WORK/${label}.lean.err" >&2
                exit 1
            fi
            cmp -s "$WORK/${label}.vm.out" "$WORK/${label}.lean.out" || {
                echo "FAIL [$label]: Lean4 SporosProvLen.lrun vs sporos_vm stdout mismatch" >&2
                exit 1
            }
            echo "  PASS [$label]: rc=$rc_vm 4-way match (Lean4-lrun/vm/fast/audit) | $(cat "$WORK/${label}.vm.out")"
        elif [[ -n "$lake_bin" ]]; then
            set +e
            (cd "$ROOT_DIR/formal" && SPOROS_SPB="$spb_abs" SPOROS_CERT="$cert_abs" SPOROS_OUT="$WORK/${label}.lean.out" "$lake_bin" env lean "$ROOT_DIR/demos/anniversary_year1/sporos_lrun_verify.lean") >/dev/null 2>"$WORK/${label}.lean.err"
            local rc_lean=$?
            set -e
            if [[ "$rc_lean" -ne "$want_rc" ]]; then
                echo "FAIL [$label]: Lean4 SporosProvLen.lrun exit mismatch want=$want_rc got=$rc_lean" >&2
                cat "$WORK/${label}.lean.err" >&2
                exit 1
            fi
            cmp -s "$WORK/${label}.vm.out" "$WORK/${label}.lean.out" || {
                echo "FAIL [$label]: Lean4 SporosProvLen.lrun vs sporos_vm stdout mismatch" >&2
                exit 1
            }
            echo "  PASS [$label]: rc=$rc_vm 4-way match (Lean4-lrun/vm/fast/audit) | $(cat "$WORK/${label}.vm.out")"
        else
            echo "  PASS [$label]: rc=$rc_vm 3-way match (vm/fast/audit; lake absent for lrun) | $(cat "$WORK/${label}.vm.out")"
        fi
    fi
}

check_four_way "patient_b_safe" "$GEN_CERT_B" 0 "AUTHORIZED prov_len=" "lrun"
check_four_way "patient_a_unsafe" "$GEN_CERT_A" 2 "ABSTAIN_UNSAFE_WINDOW prov_len=" "lrun"
check_four_way "sab_auc_hi_minus1" "$WORK/sab_auc_hi_minus1.cert" 1 "INVALID_ENCLOSURE" "dag"
check_four_way "sab_cl_lo_tampered" "$WORK/sab_cl_lo_tampered.cert" 1 "INVALID_ENCLOSURE" "dag"
check_four_way "sab_crcl_hi_minus1" "$WORK/sab_crcl_hi_minus1.cert" 1 "INVALID_ENCLOSURE" "dag"
check_four_way "sab_malformed" "$WORK/sab_malformed.cert" 1 "INVALID_ENCLOSURE" "dag"

echo "  --- Exact x86-64 ptrace & Unwrapped Origin Set Audit ---"
"$WORK/sporos_step_audit" --trace-x86 bootstrap/model/sporos_vm "$SPB" "$GEN_CERT_B" "$GEN_CERT_A" >"$WORK/trace_audit.out"
sed 's/^/  /' "$WORK/trace_audit.out"
for req in "DISTINCT_ORIGINS=" "DISTINCT_INPUT_BYTES=" "L_VM_VOTE_CALLS=" "X86_TOTAL_STEPS=" "X86_POST_FIRST_VOTE_STEPS="; do
    grep -q "$req" "$WORK/trace_audit.out" || {
        echo "FAIL: trace audit output missing $req" >&2
        exit 1
    }
done
grep -qE "L_VM_VOTE_CALLS=[1-9]" "$WORK/trace_audit.out" || {
    echo "FAIL: L_VM_VOTE_CALLS was 0" >&2
    exit 1
}
grep -qE "DISTINCT_ORIGINS=[1-9]" "$WORK/trace_audit.out" || {
    echo "FAIL: DISTINCT_ORIGINS was 0" >&2
    exit 1
}
grep -qE "DISTINCT_INPUT_BYTES=[1-9]" "$WORK/trace_audit.out" || {
    echo "FAIL: DISTINCT_INPUT_BYTES was 0" >&2
    exit 1
}

echo "  --- Hardware TMR Voter Single-Bit Sweep + Lean Rat Bound Check ---"
g++ -std=c++23 -O2 -Wall -Wextra -Werror bootstrap/model/tmr_fault_inject.cpp -o "$WORK/tmr_fault_inject"
"$WORK/tmr_fault_inject" 20000 1 >"$WORK/tmr_inject.txt"
"$LEAN_TMR_CHECK" < "$WORK/tmr_inject.txt" | sed 's/^/  /'

# ---------------------------------------------------------------------------
# Stage 5: Option II Cross-Compiler Attractor Smoke & Receipt Check
# ---------------------------------------------------------------------------
echo "[stage 5/5] Option II: Cross-compiler attractor probe (--fast)..."
bash scripts/ci/cross_compiler_attractor_probe.sh --fast | sed 's/^/  /'

echo "SOUNIO_YEAR1_ANNIVERSARY_GATE_OK"
