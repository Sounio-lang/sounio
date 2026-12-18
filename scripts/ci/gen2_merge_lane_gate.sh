#!/usr/bin/env bash
# Refuse gen2-input changes on ordinary PR branches. The train integrator is
# the only actor allowed to move the compiler state through the single lane.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GEN2_RECEIPT_GATE_SOURCE_ONLY=1
. "$ROOT_DIR/scripts/ci/gen2_receipt_gate.sh"
gate_name "gen2_merge_lane_gate"

usage() {
  echo "usage: $0 BASE_SHA HEAD_SHA HEAD_REF" >&2
  exit 2
}

gate_check() {
  local repo="$1" base="$2" head="$3" head_ref="$4"
  local input_list changed path entry
  local -a inputs=() changed_paths=() matched=()

  input_list="$(gen2_input_lines "$repo" "$head")" \
    || gate_fail "cannot read $INPUTS_REL at $head"
  while IFS= read -r entry; do
    [[ "$entry" == param\ * ]] && continue
    inputs+=("$entry")
  done <<<"$input_list"
  ((${#inputs[@]} > 0)) || gate_fail "$INPUTS_REL at $head contains no path inputs"

  # The triple-dot diff needs a merge base. CI fetches the base with
  # --depth=1, which marks it as a shallow boundary; on git versions that
  # record the boundary even when the object is already present, any PR whose
  # head does not contain the current base (main advanced past the branch
  # point, or a force-push rebase) fails here with "no merge base"
  # (2026-12-18: #3934, #3957, #3958, #3963). Deepen both refs in bounded
  # steps until the diff computes; fail closed when the repository is no
  # longer shallow and the histories are still unrelated. Runner git
  # semantics vary, so the gate checks the outcome instead of assuming a
  # fetch recipe.
  if ! changed="$(git -C "$repo" diff --name-only "$base...$head" 2>/dev/null)"; then
    local deepen=64 iter=0
    while ((iter < 10)); do
      [[ "$(git -C "$repo" rev-parse --is-shallow-repository 2>/dev/null)" == "true" ]] || break
      git -C "$repo" fetch --no-tags --filter=blob:none "--deepen=$deepen" origin "$base" "+$head" || break
      changed="$(git -C "$repo" diff --name-only "$base...$head" 2>/dev/null)" && break
      deepen=$((deepen * 4))
      iter=$((iter + 1))
    done
  fi
  changed="$(git -C "$repo" diff --name-only "$base...$head")" \
    || gate_fail "cannot compute git diff --name-only $base...$head (no merge base after bounded deepening; histories may be unrelated)"
  while IFS= read -r path; do
    [[ -n "$path" ]] && changed_paths+=("$path")
  done <<<"$changed"

  for path in "${changed_paths[@]}"; do
    for entry in "${inputs[@]}"; do
      if [[ "$path" == "$entry" || "$path" == "$entry"/* ]]; then
        matched+=("$path")
        break
      fi
    done
  done

  if ((${#matched[@]} == 0)); then
    printf 'GEN2_MERGE_LANE_OK: no gen2-input paths changed\n'
    return 0
  fi
  if [[ "$head_ref" =~ ^train/ ]]; then
    printf 'GEN2_MERGE_LANE_OK: %d gen2-input path(s) changed on train ref %s\n' "${#matched[@]}" "$head_ref"
    return 0
  fi

  local first_five="" full_list=""
  for path in "${matched[@]}"; do
    if [[ -n "$full_list" ]]; then full_list+=" "; fi
    full_list+="$path"
  done
  for path in "${matched[@]:0:5}"; do
    if [[ -n "$first_five" ]]; then first_five+=" "; fi
    first_five+="$path"
  done
  printf 'GEN2_MERGE_LANE_REFUSED: %d gen2-input path(s) changed outside a train branch: %s; open the change for the next train or rename the branch train/<date>-<name> if you ARE the train integrator — then the full list: %s\n' \
    "${#matched[@]}" "$first_five" "$full_list"
  return 1
}

selftest() {
  local t base head out rc passed=0
  t="$(mktemp -d)"
  trap "rm -rf '$t'" EXIT
  git -C "$t" init -q
  git -C "$t" config user.name test
  git -C "$t" config user.email test@example.invalid
  mkdir -p "$t/self-hosted" "$t/stdlib" "$t/scripts/ci" "$t/docs"
  printf '%s\n' 'self-hosted' 'stdlib' "$INPUTS_REL" 'param expect=fixpoint' >"$t/$INPUTS_REL"
  printf '%s\n' 'base' >"$t/self-hosted/base.sio"
  printf '%s\n' 'base' >"$t/stdlib/base.sio"
  printf '%s\n' 'base' >"$t/docs/a.md"
  git -C "$t" add -A
  git -C "$t" commit -q -m base
  base="$(git -C "$t" rev-parse HEAD)"

  run_case() {
    local label="$1" expected="$2" ref="$3" file="$4" content="$5"
    git -C "$t" checkout -q -B "case-$label" "$base"
    mkdir -p "$(dirname "$t/$file")"
    printf '%s\n' "$content" >"$t/$file"
    git -C "$t" add -A
    git -C "$t" commit -q -m "$label"
    head="$(git -C "$t" rev-parse HEAD)"
    out="$(gate_check "$t" "$base" "$head" "$ref")"
    rc=$?
    if [[ "$rc" -ne "$expected" ]]; then
      gate_fail "selftest case $label: expected rc=$expected, got rc=$rc, output=$out"
    fi
    if [[ "$label" == "input-feature" || "$label" == "mixed-feature" || "$label" == "list-feature" || "$label" == "prefix-feature" ]] \
      && ! grep -q '^GEN2_MERGE_LANE_REFUSED:' <<<"$out"; then
      gate_fail "selftest case $label: refusal diagnostic missing: $out"
    fi
    passed=$((passed + 1))
  }

  run_case docs-feature 0 feature/docs docs/a.md changed
  run_case input-feature 1 feature/input self-hosted/changed.sio changed
  run_case input-train 0 train/x stdlib/changed.sio changed
  git -C "$t" checkout -q -B case-mixed-feature "$base"
  printf '%s\n' changed >"$t/docs/a.md"
  printf '%s\n' changed >"$t/self-hosted/mixed.sio"
  git -C "$t" add -A
  git -C "$t" commit -q -m mixed-feature
  head="$(git -C "$t" rev-parse HEAD)"
  out="$(gate_check "$t" "$base" "$head" feature/mixed)"; rc=$?
  [[ "$rc" -eq 1 ]] || gate_fail "selftest case mixed-feature: expected rc=1, got rc=$rc, output=$out"
  passed=$((passed + 1))
  run_case list-feature 1 feature/list "$INPUTS_REL" 'self-hosted
stdlib
scripts/ci/gen2_receipt_inputs.txt
param expect=changed'
  run_case prefix-feature 1 feature/prefix self-hosted/foo/bar.sio changed

  # Shallow admission recovery: a depth-1 clone marks the branch tip as a
  # shallow boundary and lacks the base object, so the triple-dot diff cannot
  # compute until the gate deepens the fetch from origin.
  git -C "$t" config uploadpack.allowAnySHA1InWant true
  git -C "$t" checkout -q -B case-shallow "$base"
  printf '%s\n' changed >"$t/docs/a.md"
  git -C "$t" add -A
  git -C "$t" commit -q -m shallow-case
  head="$(git -C "$t" rev-parse HEAD)"
  git clone -q --depth=1 --no-tags --branch case-shallow "file://$t" "$t-clone" 2>/dev/null
  out="$(gate_check "$t-clone" "$base" "$head" feature/shallow)"
  rc=$?
  rm -rf "$t-clone"
  [[ "$rc" -eq 0 ]] || gate_fail "selftest case shallow-recovery: expected rc=0, got rc=$rc, output=$out"
  grep -q '^GEN2_MERGE_LANE_OK:' <<<"$out" \
    || gate_fail "selftest case shallow-recovery: expected OK line, output=$out"
  passed=$((passed + 1))

  # Unrelated histories fail closed even after the recovery attempt.
  git -C "$t" checkout -q --orphan case-orphan
  git -C "$t" rm -q -rf --ignore-unmatch docs self-hosted stdlib
  printf '%s\n' orphan >"$t/orphan.md"
  git -C "$t" add -A
  git -C "$t" commit -q -m orphan
  orphan_head="$(git -C "$t" rev-parse HEAD)"
  out="$(gate_check "$t" "$base" "$orphan_head" feature/orphan 2>&1)"
  rc=$?
  [[ "$rc" -ne 0 ]] || gate_fail "selftest case orphan-fail-closed: expected nonzero rc, output=$out"
  grep -q 'no merge base after bounded deepening' <<<"$out" \
    || gate_fail "selftest case orphan-fail-closed: expected fail-closed diagnostic, output=$out"
  passed=$((passed + 1))

  [[ "$passed" -eq 8 ]] || gate_fail "selftest counted $passed cases, expected 8"
  printf 'GEN2_MERGE_LANE_SELFTEST_PASS cases=%d/8\n' "$passed"
}

if [[ "${1:-}" == "--self-test" ]]; then
  selftest
  exit $?
fi
[[ $# -eq 3 ]] || usage
gate_check "$ROOT_DIR" "$1" "$2" "$3"
