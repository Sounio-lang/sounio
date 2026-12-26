#!/usr/bin/env bash
# Differential engine-parity gate: run the corpus under BOTH engines and compare
# what the programs actually print.
#
# Why this exists
# ---------------
# Every instrument in this repository so far asks one engine one question:
#
#   - full-test-suite            runs lean_single, and its `expect-stdout`
#                                extraction is quoted so the capture comes back
#                                empty and the assertion matches vacuously
#                                (scripts/dev/run_sio_test_suite.sh:306).
#   - madaros_corpus_regression  runs Madaros, and compares exit status only.
#
# Neither can see a program that compiles, exits 0, and computes the wrong
# answer. Measured on 2026-07-26, that blind spot was hiding at least two
# defects of one shape:
#
#   #1504  gpu_thread_id_x() named a function nothing bound, so its destination
#          register was never written and read as 0 — every kernel ran as lane 0.
#   #1502  hessian_of() is bound by check.sio:3342 as an unknown import and
#          implemented nowhere on the Madaros path, so it returns 0.0 for every
#          entry. Its test asserted three properties, two of which expected zero
#          and therefore could not fail.
#
# Both were invisible to a single-engine instrument and obvious the moment the
# two engines were asked the same question. This gate asks it for every program.
#
# What it does NOT do
# -------------------
# It does not decide which engine is right. Divergence is the signal; which side
# is correct is a judgement call for the reviewer. A program that fails to
# compile, times out, or crashes under an engine is recorded as such rather than
# silently dropped, because "did not run" and "agreed" must never look alike —
# that conflation is the same bug this gate exists to catch.
#
# Usage
#   scripts/ci/engine_parity_gate.sh --absolute         # require AGREE on every path
#   scripts/ci/engine_parity_gate.sh                    # gate against baseline
#   scripts/ci/engine_parity_gate.sh --update-baseline  # retire verified agreements
#   scripts/ci/engine_parity_gate.sh --only PATTERN     # triage a subset
#
# `--only` is triage only. It must never replace the full baseline.
#   SOUNIO_PARITY_JOBS=8 scripts/ci/engine_parity_gate.sh
#
# Environment
#   SOUNIO_PARITY_MADAROS  Madaros ELF        (default artifacts/self-hosted/madaros)
#   SOUNIO_PARITY_LEAN     lean_single ELF    (default bin/souc-lean-single-x86_64)
#   SOUNIO_PARITY_JOBS     parallelism        (default: cores-2, capped at 8)
#   SOUNIO_PARITY_TIMEOUT  per-run seconds    (default 120; see #1591)

set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR" || exit 1

MADAROS="${SOUNIO_PARITY_MADAROS:-$ROOT_DIR/artifacts/self-hosted/madaros}"
LEAN="${SOUNIO_PARITY_LEAN:-$ROOT_DIR/bin/souc-lean-single-x86_64}"
BASELINE="$ROOT_DIR/tests/engine_parity_baseline.txt"
# 30s put the imported lorenz/solver_portfolio family right on the boundary, so
# their verdict flipped between LEAN-ONLY and NEITHER run to run with nothing in
# either compiler changing. Measured on a quiet machine with the old limit:
#   lorenz_i256_ball_fixed_bridge_imported   rc=124 at 30189ms
#   solver_portfolio_v16_coverage_imported   rc=0   at 29198ms  <- 800ms of margin
#   lorenz_i256_step_certificate_imported    rc=124 at 30192ms
# The slowest of them finishes in 68499ms when allowed to. They are slow, not
# hung, so the bound now clears the measured worst case with headroom (#1591).
TIMEOUT="${SOUNIO_PARITY_TIMEOUT:-120}"

cores=$(nproc 2>/dev/null || echo 4)
default_jobs=$(( cores - 2 ))
[ "$default_jobs" -lt 1 ] && default_jobs=1
[ "$default_jobs" -gt 8 ] && default_jobs=8
JOBS="${SOUNIO_PARITY_JOBS:-$default_jobs}"

ABSOLUTE=0
UPDATE_BASELINE=0
ONLY=""
while [ $# -gt 0 ]; do
    case "$1" in
        --absolute) ABSOLUTE=1; shift ;;
        --update-baseline) UPDATE_BASELINE=1; shift ;;
        --only)
            if [[ -z "${2:-}" || "${2:-}" == --* || -n "$ONLY" ]]; then
                echo "engine-parity: expected one nonempty --only pattern" >&2
                exit 2
            fi
            ONLY="$2"; shift 2 ;;
        *) echo "engine-parity: unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ "$ABSOLUTE" = 1 && ( -n "$ONLY" || "$UPDATE_BASELINE" = 1 ) ]]; then
    echo "[engine-parity] FAIL: --absolute requires the entire corpus and a read-only baseline" >&2
    exit 2
fi

if [[ -n "$ONLY" && "$UPDATE_BASELINE" = 1 ]]; then
    echo "[engine-parity] FAIL: a subset cannot replace the full baseline" >&2
    exit 2
fi

if [[ "$MADAROS" -ef "$LEAN" ]]; then
    echo "[engine-parity] FAIL: two independent compilers required" >&2
    exit 1
fi

for bin in "$MADAROS" "$LEAN"; do
    if [ ! -x "$bin" ]; then
        echo "[engine-parity] FAIL: compiler not executable: $bin" >&2
        echo "[engine-parity] build Madaros with scripts/ci/build_modular_madaros.sh" >&2
        exit 1
    fi
done

# A prebuilt binary that lags the working tree makes every verdict meaningless.
# Refuse rather than produce a confident wrong answer.
if [ -n "$(find self-hosted -name '*.sio' -newer "$MADAROS" -print -quit 2>/dev/null)" ]; then
    echo "[engine-parity] FAIL: $MADAROS is older than a self-hosted source file." >&2
    echo "[engine-parity] Rebuild first — a stale compiler cannot certify parity." >&2
    exit 1
fi

export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/sounio-parity.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

# --- per-file worker -------------------------------------------------------
# Emits one line: "<status>\t<relpath>" where status is one of
#   AGREE          identical, stable stdout and exit status
#   DIVERGE        both ran, stdout or exit status differs
#   MADAROS-ONLY   only Madaros produced a running binary
#   LEAN-ONLY      only lean_single did
#   NEITHER        neither did
#   NONDETERMINISTIC  the program does not agree with ITSELF across two runs of
#                  the same engine, so no byte comparison between engines can
#                  mean anything (typically `println` of a struct, which prints
#                  an address)
#   TIMEOUT        at least one engine was killed by the clock -- "too slow to
#                  measure" is NOT "neither engine builds this", and conflating
#                  them made a slow program read as a rejected one (#1591)
cat > "$WORK/parity_one.sh" <<'WORKER'
#!/usr/bin/env bash
set -uo pipefail
src="$1"; madaros="$2"; lean="$3"; work="$4"; to="$5"
# A flattened path can alias another program running concurrently.
work=$(mktemp -d "$work/case.XXXXXXXX") || exit 1
trap 'rm -rf "$work"' EXIT
tag=obs

run_engine() {
    # Separate declarations: under `set -u`, referencing ${kind} in the same
    # `local` statement that assigns it expands before the assignment lands.
    local kind="$1"
    local elf="$work/${tag}_${kind}.elf"
    local out="$work/${tag}_${kind}.out"
    rm -f "$elf"
    local crc
    if [ "$kind" = "mad" ]; then
        ( ulimit -v 8000000 2>/dev/null || true; timeout "$to" "$madaros" "$src" -o "$elf" ) >/dev/null 2>&1
        crc=$?
    else
        ( ulimit -v 8000000 2>/dev/null || true; timeout "$to" "$lean" "$src" "$elf" ) >/dev/null 2>&1
        crc=$?
    fi
    if [ "$crc" -ne 0 ]; then
        echo "[engine-parity] compile $kind rc=$crc $src" >&2
    fi
    if [ "$crc" -ne 0 ] || [ ! -s "$elf" ]; then
        # EXACTLY 124 is timeout(1) reporting that IT killed the compiler.
        # Anything above that is 128+signal -- a crash, not a clock. Using
        # -ge here misfiled every SIGSEGV (139) as a timeout, which is the
        # same conflation this change exists to remove.
        [ "$crc" -eq 124 ] && return 2
        return 1
    fi
    chmod +x "$elf" 2>/dev/null
    timeout "$to" "$elf" >"$out" 2>/dev/null
    local rc=$?
    if [ "$rc" -ge 124 ]; then
        echo "[engine-parity] execute $kind rc=$rc $src" >&2
    fi
    printf '%s\n' "$rc" >"$out.rc" || exit 1
    rm -f "$elf"
    # A crash or timeout is not an output to compare, so neither can be mistaken
    # for agreement -- but they are reported differently. Exactly 124 is the
    # clock; 128+signal (139 = SIGSEGV, 137 = SIGKILL) is the program dying,
    # and those stay "did not run" exactly as before. A nonzero exit below 124
    # still counts as "ran": programs that print FAIL and exit 1 are real
    # observations and were always compared.
    [ "$rc" -eq 124 ] && return 2
    [ "$rc" -gt 124 ] && return 1
    return 0
}

ok_m=0; ok_l=0; slow_m=0; slow_l=0
run_engine mad;  m_rc=$?
[ "$m_rc" -eq 0 ] && ok_m=1
[ "$m_rc" -eq 2 ] && slow_m=1
run_engine lean; l_rc=$?
[ "$l_rc" -eq 0 ] && ok_l=1
[ "$l_rc" -eq 2 ] && slow_l=1

if [ "$slow_m" = 1 ] || [ "$slow_l" = 1 ]; then
    printf 'TIMEOUT\t%s\n' "$src"
elif [ "$ok_m" = 1 ] && [ "$ok_l" = 1 ]; then
    # An empty stdout is common. Check the process status independently.
    # Repeat both successful observations, including apparent agreements.
    stable=1
    for kind in mad lean; do
        obs="$work/${tag}_${kind}.out"
        mv "$obs" "$obs.first" || exit 1
        mv "$obs.rc" "$obs.rc.first" || exit 1
        run_engine "$kind"
        retry=$?
        if [ "$retry" = 2 ]; then
            printf 'TIMEOUT\t%s\n' "$src"
            exit 0
        fi
        if [ "$retry" != 0 ] || ! cmp -s "$obs" "$obs.first" || ! cmp -s "$obs.rc" "$obs.rc.first"; then
            stable=0
        fi
    done
    if [ "$stable" != 1 ]; then
        printf 'NONDETERMINISTIC\t%s\n' "$src"
    elif cmp -s "$work/${tag}_mad.out" "$work/${tag}_lean.out" &&
         cmp -s "$work/${tag}_mad.out.rc" "$work/${tag}_lean.out.rc"; then
        # Equal loader failures do not exercise the indirect call.
        if [ "$src" = tests/run-pass/kl14d_dlopen.sio ]; then
            if [ "$(cat "$work/${tag}_mad.out.rc")" != 0 ] ||
               ! printf '%s\n' 'kl14d_dlopen: PASS' | cmp -s - "$work/${tag}_mad.out"; then
                echo "[engine-parity] failed dlopen witness: $src" >&2
                exit 1
            fi
        fi
        printf 'AGREE\t%s\n' "$src"
    else
        printf 'DIVERGE\t%s\n' "$src"
    fi
elif [ "$ok_m" = 1 ]; then
    printf 'MADAROS-ONLY\t%s\n' "$src"
elif [ "$ok_l" = 1 ]; then
    printf 'LEAN-ONLY\t%s\n' "$src"
else
    printf 'NEITHER\t%s\n' "$src"
fi
WORKER
chmod +x "$WORK/parity_one.sh"

# --- corpus ----------------------------------------------------------------
# Skip sources that cannot be programs. The glob used to take every .sio under
# tests/run-pass and compile+RUN it, including library leaves and fixtures with
# no `fn main`. Their ELF has no entry point, so it dies with SIGSEGV and the
# gate recorded that as a parity observation -- "the ELF of a main-less library
# segfaulted" says nothing about whether two engines agree, and it inflated
# NEITHER/MADAROS-ONLY counts that get cited as capability measurements (#1593).
#
# TWO exclusions only:
#   //@ ignore    the file says skip me
#   no `fn main`  there is no program to run
#
# `//@ check-only` is deliberately NOT an exclusion, though the issue proposed
# it. Measured: of the 32 check-only files, 15 also declare //@ run-pass, and
# clinical_dyadic_non_reduction_witness.sio -- check-only with no run-pass --
# has a main, executes, and AGREES byte-for-byte across both engines. Its own
# header explains why: "Madaros typechecks this two-module program and can
# execute it through the full-IR route after the compact modular emitter
# declines it." The marker says which harness checks the file, not whether it
# runs, so excluding on it would have deleted 16 real observations while looking
# like housekeeping.
#
# Header-only match (first 8 lines): `//@` is a file directive, and matching
# further in would catch prose in comments.
parity_is_runnable_program() {
    local f="$1"
    if head -n 8 "$f" | grep -qE '^//@[[:space:]]*ignore\b'; then
        return 1
    fi
    grep -qE '^[[:space:]]*(pub[[:space:]]+)?fn[[:space:]]+main[[:space:]]*\(' "$f"
}

collect_sources() {
    local f
    while IFS= read -r f; do
        [ -n "$f" ] || continue
        if parity_is_runnable_program "$f"; then
            printf '%s\n' "$f"
        fi
    done
}

if [ -n "$ONLY" ]; then
    sources=$(find tests/run-pass -name '*.sio' | grep -F -- "$ONLY" | sort | collect_sources)
else
    sources=$(find tests/run-pass -name '*.sio' | sort | collect_sources)
fi

# Compile the same shared objects used by the native dynlink gates.
# Missing dependencies must stop the run before either engine is scored.
if grep -Eq '/(dynlink_|kl14[bcd]_|sysv_alignment_thunk_witness)' <<<"$sources"; then
    mkdir "$WORK/lib" || exit 1
    for probe in kl14b_probe kl14c_probe kl14d_a kl14d_b kl14d_align kl14d_dl; do
        case "$probe" in
            kl14d_*) fixture="kl14d/lib_${probe#kl14d_}.c" ;;
            *) fixture="${probe%_probe}/$probe.c" ;;
        esac
        gcc -shared -fPIC -O0 -o "$WORK/lib/lib$probe.so" "tests/fixtures/$fixture" || exit 1
    done
    export LD_LIBRARY_PATH="$WORK/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

total=$(printf '%s\n' "$sources" | grep -c . || true)
if [ "$total" -eq 0 ]; then
    echo "[engine-parity] FAIL: no sources selected" >&2
    exit 1
fi
echo "[engine-parity] corpus=$total jobs=$JOBS timeout=${TIMEOUT}s"
# Progress is checkable without polling the process table. A full run compiles and
# executes every program under BOTH engines and takes ~13 min on a 6-job pod, which
# is long enough that callers reach for a wait loop.
#
# Do NOT wait with `until ! pgrep -f engine_parity_gate`: that pattern matches the
# waiting shell's own command line, so two such loops see each other and block
# forever. Measured 2026-07-28 — three of them deadlocked for 5h13 on a gate that
# had already exited. Poll this file instead, or run the gate in the foreground
# and read its exit status.
echo "[engine-parity] progress: wc -l $WORK/results.tsv   (of $total)"
echo "[engine-parity] madaros=$MADAROS"
echo "[engine-parity] lean   =$LEAN"

# Avoid co-scheduling memory-intensive integrations on the hosted runner.
# Both queues use the same worker, limits and verdicts. Check their union
# against the original selection below, independently of the partition.
printf '%s\n' "$sources" | sort > "$WORK/expected.txt" || exit 1
python3 scripts/ci/engine_parity_compare.py partition "$WORK/expected.txt" \
    "$WORK/serial" "$WORK/parallel" || exit 1
for queue in serial parallel; do
    [ -s "$WORK/$queue" ] || continue
    workers=$JOBS
    if [ "$queue" = serial ]; then workers=1; fi
    echo "[engine-parity] $queue jobs=$workers paths=$(wc -l < "$WORK/$queue")"
    xargs -P "$workers" -I{} "$WORK/parity_one.sh" {} "$MADAROS" "$LEAN" "$WORK" "$TIMEOUT" \
        < "$WORK/$queue" >> "$WORK/results.tsv" || {
        echo "[engine-parity] FAIL: parity worker failed" >&2
        exit 1
    }
done

sort -o "$WORK/results.tsv" "$WORK/results.tsv"

# Completeness floor: parity_one prints exactly one verdict row per program,
# so any shortfall is a worker that died before answering (OOM kill, broken
# worker script, dead xargs) -- not a cleaner corpus. Under a wholesale
# failure every count below reads 0, observed.txt reads empty, and comm
# reports "no new divergences"; zero evidence must not read as a clean run
# (the same contract the v2 suite's result-completeness asserts enforce).

n_rows=$(grep -c . "$WORK/results.tsv" || true)
if [ "$n_rows" -ne "$total" ]; then
    echo "[engine-parity] FAIL: incomplete results -- $n_rows of $total programs answered" >&2
    cut -f2 "$WORK/results.tsv" | sort > "$WORK/answered.txt"
    comm -13 "$WORK/answered.txt" "$WORK/expected.txt" | sed 's/^/  no-verdict: /' >&2
    exit 1
fi

agree=$(grep -c '^AGREE'           "$WORK/results.tsv" || true)
diverge=$(grep -c '^DIVERGE'       "$WORK/results.tsv" || true)
mad_only=$(grep -c '^MADAROS-ONLY' "$WORK/results.tsv" || true)
lean_only=$(grep -c '^LEAN-ONLY'   "$WORK/results.tsv" || true)
neither=$(grep -c '^NEITHER'       "$WORK/results.tsv" || true)
timedout=$(grep -c '^TIMEOUT'      "$WORK/results.tsv" || true)
nondet_n=$(grep -c '^NONDETERMINISTIC' "$WORK/results.tsv" || true)

echo "[engine-parity] agree=$agree diverge=$diverge madaros-only=$mad_only lean-only=$lean_only neither=$neither timeout=$timedout nondet=$nondet_n"

if [ ! -f "$BASELINE" ]; then
    echo "[engine-parity] FAIL: restore missing reference $BASELINE from version control" >&2
    exit 1
fi

scope=full
if [[ -n "$ONLY" ]]; then scope=subset; fi
if [[ "$UPDATE_BASELINE" = 1 ]]; then scope=retire; fi
if [[ "$ABSOLUTE" = 1 ]]; then scope=absolute; fi
# The historical controls retain their own raw verdicts. Check both sides
# against independent expectations before permitting any retirement.
if [[ -z "$ONLY" ]]; then
    python3 -B scripts/ci/engine_parity_pairs.py "$LEAN" "$MADAROS" "$TIMEOUT" \
        "$WORK/results.tsv" || exit 1
fi
python3 scripts/ci/engine_parity_compare.py "$scope" "$WORK/expected.txt" \
    "$WORK/results.tsv" "$BASELINE"
