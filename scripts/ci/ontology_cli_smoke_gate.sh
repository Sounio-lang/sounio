#!/usr/bin/env bash
# scripts/ci/ontology_cli_smoke_gate.sh
#
# Smoke gate for the embedded ontology CLI in lean_single.sio.
# Compiles a temporary binary with ontology dispatch and runs a suite of
# subcommand tests covering resolve, search, list, count, stats, validate,
# ancestors, is-subclass, fuzzy, batch, and format/limit flags.
#
# Exit 0 = all 18 tests passed, OR the subject is absent and that absence is
#          inventoried in scripts/ci/fixtures/vacuous_gate_debt.txt.
# Exit 1 = at least one test failed, or the subject is absent and NOT inventoried.
#
# 2026-08-26: this gate has been reporting green while running zero of its
# eighteen tests. It patches main() to dispatch to `ontology_run_cli()`, and
# that function does not exist anywhere in self-hosted/ -- the compile dies with
# `unknown identifier ontology_run_cli`, and the handler printed SKIP and
# returned 0. The environment was never the problem; the subject is missing.
#
# A skip whose reason is "no GPU" is a fact about the machine. A skip whose
# reason is "the thing under test does not exist" is a fact about the compiler,
# and reporting it as a pass is how a hole stays invisible. The two are now
# distinguished, and the second kind must be written down to be tolerated.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

SOUC_BIN="${SOUC_BIN:-$ROOT_DIR/bin/souc-lean-single-x86_64}"
SRC="$ROOT_DIR/self-hosted/compiler/lean_single.sio"
TMP_DIR="$(mktemp -d /tmp/sounio-ontology-smoke.XXXXXX)"
PATCHED_SRC="$TMP_DIR/ontology_cli.sio"
TEST_BIN="$TMP_DIR/ontology_cli"

PASS=0
FAIL=0

cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

# ── Helpers ──────────────────────────────────────────────────────────────────
ok() {
    PASS=$((PASS + 1))
    printf '[ontology-smoke] PASS: %s\n' "$1"
}

fail() {
    FAIL=$((FAIL + 1))
    printf '[ontology-smoke] FAIL: %s\n' "$1" >&2
}

run_ont() {
    "$TEST_BIN" ontology "$@"
}

# ── Patch main() to dispatch to ontology_run_cli() ───────────────────────────
patch_source() {
    python3 <<PYEOF
with open('$SRC', 'r') as f:
    lines = f.readlines()

main_start = None
for i, line in enumerate(lines):
    if line.startswith('fn main() -> i64 with ') and line.rstrip().endswith('{'):
        main_start = i
        break

if main_start is None:
    raise SystemExit('cannot locate the lean_single entry point')
insert_after = None
for i in range(main_start, min(main_start + 20, len(lines))):
    if lines[i].strip() == '}' and i > main_start + 2:
        insert_after = i
        break

if insert_after is None:
    raise SystemExit('cannot locate the main argument guard')
dispatch = [
    '    let first = get_arg(0)\n',
    '    if first == "ontology" {\n',
    '        return ontology_run_cli()\n',
    '    }\n',
]

lines = lines[:insert_after+1] + dispatch + lines[insert_after+1:]

with open('$PATCHED_SRC', 'w') as f:
    f.writelines(lines)
PYEOF
}

# ── Absent subject ───────────────────────────────────────────────────────────
# Eighteen tests exist below. When the entry point they all go through is not in
# the tree, none of them runs. Say that in the artifact rather than in a word
# that reads like a pass, and refuse unless the absence is written down.
TOTAL_TESTS=18
DEBT_FILE="$ROOT_DIR/scripts/ci/fixtures/vacuous_gate_debt.txt"

report_absent_subject() {
    local absent="$1"
    local art_dir="$ROOT_DIR/artifacts/gates"
    mkdir -p "$art_dir"
    local art="$art_dir/ontology_cli_smoke.json"
    local payload
    payload="$(printf '{"status": "not_run", "metrics": {"total": %d, "passed": 0, "failed": 0, "not_run": %d}, "absent_subject": "%s"}' \
        "$TOTAL_TESTS" "$TOTAL_TESTS" "$absent")"
    # Write only when the bytes differ: a gate must not dirty the tree it, or the
    # next gate, then inspects.
    if [[ ! -f "$art" ]] || [[ "$(cat "$art")" != "$payload" ]]; then
        printf '%s' "$payload" >"$art"
    fi

    echo "[ontology-smoke] THIS GATE VERIFIED NOTHING."
    echo "[ontology-smoke]   subject absent: \`$absent\` is in no file under self-hosted/"
    echo "[ontology-smoke]   $TOTAL_TESTS tests defined, 0 run, 0 passed."
    echo "[ontology-smoke]   The environment is fine. The thing under test is missing."

    if [[ -r "$DEBT_FILE" ]] && grep -qP "^\\Qscripts/ci/ontology_cli_smoke_gate.sh\\E\\t\\Q$absent\\E$" "$DEBT_FILE"; then
        echo "[ontology-smoke]   Inventoried in scripts/ci/fixtures/vacuous_gate_debt.txt."
        echo "[ontology-smoke]   Tolerated as debt. Delete that line when the subject lands."
        if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
            echo "**Ontology CLI: NOT RUN** — 0/$TOTAL_TESTS executed; missing $absent (inventoried debt)." >>"$GITHUB_STEP_SUMMARY"
        fi
        exit 0
    fi
    echo "[ontology-smoke] FAIL: this absence is not inventoried." >&2
    echo "                 Either implement \`$absent\`, or add the line" >&2
    echo "                   scripts/ci/ontology_cli_smoke_gate.sh<TAB>$absent" >&2
    echo "                 to scripts/ci/fixtures/vacuous_gate_debt.txt, which makes the" >&2
    echo "                 hole visible in a diff instead of green in a check." >&2
    exit 1
}

# ── Compile test binary ──────────────────────────────────────────────────────
compile_test_binary() {
    if [[ ! -x "$SOUC_BIN" ]]; then
        echo "[ontology-smoke] ERROR: souc binary not found: $SOUC_BIN" >&2
        exit 1
    fi
    patch_source
    # Capture, don't pipe: through the pipe it is grep's match that decides,
    # so a failing `--help` whose stdout happens to contain the flag would
    # still select the new interface, and an early-exiting `grep -q` can
    # EPIPE the writer under pipefail. The rc decides; the match only refines.
    help_rc=0
    help_out="$("$SOUC_BIN" --help 2>/dev/null)" || help_rc=$?
    if [[ "$help_rc" -eq 0 ]] && grep -q "compile <file.sio>" <<<"$help_out"; then
        compile_cmd=( "$SOUC_BIN" compile "$PATCHED_SRC" -o "$TEST_BIN" )
    else
        compile_cmd=( env SOUNIO_SOUC_ENGINE=lean_single "$SOUC_BIN" "$PATCHED_SRC" "$TEST_BIN" )
    fi
    local rc=0
    "${compile_cmd[@]}" >"$TMP_DIR/build.log" 2>&1 || rc=$?
    if (( rc != 0 )); then
        # WHY it could not build decides whether this is a skip or a failure.
        # An absent subject is not an environment limitation.
        local absent=""
        if [[ "$rc" == 1 && "$(grep -c '^error' "$TMP_DIR/build.log")" == 1 ]] &&
            grep -qE '^error\[E200\]: (unknown|undefined) identifier `ontology_run_cli` at ' "$TMP_DIR/build.log"; then
            absent="ontology_run_cli"
        fi
        if [[ -z "$absent" ]]; then
            echo "[ontology-smoke] FAIL: the patched ontology CLI source did not build," >&2
            echo "                 and not because its entry point is missing. The build" >&2
            echo "                 log is below; this is a real failure, not a skip." >&2
            tail -n 20 "$TMP_DIR/build.log" >&2 || true
            exit 1
        fi
        report_absent_subject "$absent"
    fi
    chmod +x "$TEST_BIN"
}

# ── Tests ────────────────────────────────────────────────────────────────────
test_resolve_curie() {
    local out
    out="$(run_ont resolve ALG:0000001)"
    if grep -q 'curie: ALG:0000001' <<<"$out"; then
        ok "resolve CURIE"
    else
        fail "resolve CURIE"
    fi
}

test_resolve_label() {
    local out
    out="$(run_ont resolve "Ring")"
    if grep -q 'curie: ALG:0000005' <<<"$out"; then
        ok "resolve by label"
    else
        fail "resolve by label"
    fi
}

test_resolve_synonym() {
    local out
    out="$(run_ont resolve "Algebraic group")"
    if grep -q 'curie: ALG:0000002' <<<"$out"; then
        ok "resolve by synonym"
    else
        fail "resolve by synonym"
    fi
}

test_search_limit() {
    local out n
    out="$(run_ont --limit 2 search space)"
    n="$(echo "$out" | grep -c '^ALG:' || true)"
    if [[ "$n" -eq 2 ]]; then
        ok "search with --limit"
    else
        fail "search with --limit (expected 2, got $n)"
    fi
}

test_list_limit() {
    local out n
    out="$(run_ont --limit 3 list ALG:)"
    n="$(echo "$out" | grep -c '^ALG:' || true)"
    if [[ "$n" -eq 3 ]]; then
        ok "list with --limit"
    else
        fail "list with --limit (expected 3, got $n)"
    fi
}

test_list_all() {
    local out n
    out="$(run_ont list ALG:)"
    n="$(echo "$out" | grep -c '^ALG:' || true)"
    if [[ "$n" -eq 112 ]]; then
        ok "list all terms (no limit)"
    else
        fail "list all terms (expected 112, got $n)"
    fi
}

test_fuzzy_limit() {
    local out n
    out="$(run_ont --limit 2 fuzzy group)"
    n="$(echo "$out" | grep -c '^ALG:' || true)"
    if [[ "$n" -eq 2 ]]; then
        ok "fuzzy with --limit"
    else
        fail "fuzzy with --limit (expected 2, got $n)"
    fi
}

test_count_prefix() {
    local out
    out="$(run_ont count GO:)"
    if grep -q '112' <<<"$out"; then
        ok "count prefix"
    else
        fail "count prefix"
    fi
}

test_count_total() {
    local out
    out="$(run_ont count)"
    if grep -q '1008' <<<"$out"; then
        ok "count total"
    else
        fail "count total"
    fi
}

test_is_subclass() {
    local out
    out="$(run_ont is-subclass ALG:0000003 ALG:0000001)"
    if grep -q 'yes' <<<"$out"; then
        ok "is-subclass true"
    else
        fail "is-subclass true"
    fi
}

test_ancestors() {
    local out
    out="$(run_ont ancestors ALG:0000003)"
    if grep -q 'ALG:0000002' <<<"$out" && grep -q 'ALG:0000001' <<<"$out"; then
        ok "ancestors"
    else
        fail "ancestors"
    fi
}

test_validate() {
    local out rc=0
    out="$(run_ont validate)" || rc=$?
    if [[ "$rc" -eq 0 ]] && grep -q 'VALID' <<<"$out"; then
        ok "validate"
    else
        fail "validate"
    fi
}

test_stats() {
    local out
    out="$(run_ont stats)"
    if grep -q 'ALG:' <<<"$out" && grep -q 'Max depth:' <<<"$out" && grep -q 'Root terms:' <<<"$out"; then
        ok "stats"
    else
        fail "stats"
    fi
}

test_format_json() {
    local out
    out="$(run_ont --format json resolve ALG:0000001)"
    if grep -q '"curie": "ALG:0000001"' <<<"$out"; then
        ok "--format json"
    else
        fail "--format json"
    fi
}

test_format_tsv() {
    local out
    out="$(run_ont --format tsv resolve ALG:0000001)"
    if grep -q $'ALG:0000001\tAlgebra' <<<"$out"; then
        ok "--format tsv"
    else
        fail "--format tsv"
    fi
}

test_combined_flags() {
    local out n
    out="$(run_ont --format json --limit 2 list ALG:)"
    n="$(echo "$out" | grep -c '"curie"' || true)"
    if [[ "$n" -eq 2 ]]; then
        ok "combined --format json --limit"
    else
        fail "combined --format json --limit (expected 2, got $n)"
    fi
}

test_batch() {
    local batch_file="$TMP_DIR/batch.txt"
    cat > "$batch_file" <<'EOF'
resolve ALG:0000001
count ALG:
ancestors ALG:0000003
search group
list ALG:
fuzzy group
stats
validate
EOF
    local out
    out="$(run_ont batch "$batch_file")"
    if grep -q 'ALG:0000001' <<<"$out" && grep -q '112' <<<"$out" && grep -q 'ALG:0000002' <<<"$out" && grep -q 'ALG:' <<<"$out" && grep -q 'VALID' <<<"$out"; then
        ok "batch mode"
    else
        fail "batch mode"
    fi
}

test_unresolved() {
    local out
    out="$(run_ont resolve NONEXISTENT:999)"
    if grep -q 'unresolved' <<<"$out"; then
        ok "unresolved CURIE"
    else
        fail "unresolved CURIE"
    fi
}

# ── Main ─────────────────────────────────────────────────────────────────────
echo "[ontology-smoke] souc=$SOUC_BIN"
echo "[ontology-smoke] src=$SRC"
echo "[ontology-smoke] tmp=$TMP_DIR"

cases=(
test_resolve_curie
test_resolve_label
test_resolve_synonym
test_search_limit
test_list_limit
test_list_all
test_fuzzy_limit
test_count_prefix
test_count_total
test_is_subclass
test_ancestors
test_validate
test_stats
test_format_json
test_format_tsv
test_combined_flags
test_batch
test_unresolved
)

# Validate the very list we dispatch, even when compilation exits as known debt.
mapfile -t definitions < <(compgen -A function test_)
declare -f "${definitions[@]}" | python3 scripts/ci/ontology_cli_inventory.py "$TOTAL_TESTS" "${cases[@]}"
compile_test_binary

echo "[ontology-smoke] running tests..."
for case_name in "${cases[@]}"; do
    "$case_name"
done

printf '[ontology-smoke] results: %d passed, %d failed\n' "$PASS" "$FAIL"

if [[ "$FAIL" -gt 0 || "$PASS" -ne "$TOTAL_TESTS" ]]; then
    exit 1
fi
exit 0
