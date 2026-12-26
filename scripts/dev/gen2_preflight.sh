#!/usr/bin/env bash
# Diagnose the committed PR snapshot, never the caller's working files.
set -euo pipefail

unknown() {
  echo "GEN2_PREFLIGHT_INDETERMINATE: $*" >&2
  exit 2
}
trap 'unknown "setup failed at line $LINENO; check Git version and local objects"' ERR
[[ $# -le 1 ]] || unknown "usage: $0 [BASE_REV] (default: origin/main)"
ref=$(git symbolic-ref -q HEAD) || unknown "detached HEAD; run on the PR source branch"
[[ $ref == refs/heads/* ]] || unknown "not a local branch"
ref=${ref#refs/heads/}
head=$(git rev-parse --verify HEAD^{commit})
base=$(git rev-parse --verify --end-of-options "${1-origin/main}^{commit}") ||
  unknown "fetch the target branch first"
echo "Gen2 local forecast (committed files only): base=$base head=$head branch=$ref"

# Borrow local objects, but keep even merge-tree writes and gate fetches
# away from the author's repository. No remote, templates or user hooks.
objects=$(git rev-parse --path-format=absolute --git-path objects)
shallow=$(git rev-parse --path-format=absolute --git-path shallow)
tmp=$(mktemp -d)
tmp=$(cd "$tmp" && pwd -P)
trap 'rm -rf -- "$tmp"' EXIT
local_vars=$(git rev-parse --local-env-vars)
while read -r name; do unset "$name"; done <<<"$local_vars"
unset GEN2_RECEIPT_GATE_ROOT GEN2_RECEIPT_GATE_SOURCE_ONLY _SOUNIO_GATE_ASSERT_SOURCED
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
cd "$tmp"
git init -q --template=
printf '%s\n' "$objects" >.git/objects/info/alternates
if [[ -f $shallow ]]; then cp "$shallow" .git/shallow; fi
ancestor=$(git merge-base --all "$base" "$head") ||
  unknown "no merge base; deepen history or check the target"
[[ $ancestor != *$'\n'* ]] || unknown "multiple merge bases"

# Only the gates, their helpers and the integrated receipts need disk files.
# All compiler inputs are read by object ID.
gates=(scripts/ci/gen2_receipt_gate.sh scripts/lib/gate_assert.sh scripts/lib/gate_artifact.sh)
git update-ref --no-deref HEAD "$head"
git restore --source=HEAD --worktree -- "${gates[@]}" scripts/ci/gen2_merge_lane_gate.sh
echo "Lane (PR head):"
lane=0
bash scripts/ci/gen2_merge_lane_gate.sh "$base" "$head" "$ref" >lane.log 2>&1 || lane=$?
cat lane.log

tree=$(git merge-tree --write-tree "$base" "$head") ||
  unknown "cannot compose base and head (conflict, incomplete history or unsupported Git)"
echo "Receipt (integration tree $tree):"
# commit-tree needs an identity even though the commit is private and ephemeral.
merge=$(git -c user.name=preflight -c user.email=preflight@example.invalid commit-tree "$tree" -m preflight)
git update-ref --no-deref HEAD "$merge"
git restore --source=HEAD --worktree -- "${gates[@]}"
# A partial clone need not have unrelated evidence blobs. Use the gate's
# own key function to materialize only the file it could consult.
GEN2_RECEIPT_GATE_SOURCE_ONLY=1 source scripts/ci/gen2_receipt_gate.sh
# The coverage check reads script bodies with git show. A locally missing
# blob must not look like a script that names no helpers.
inputs=$(gen2_input_lines "$tmp" HEAD)
while IFS= read -r input; do
  [[ $input == *.sh && $input != param\ * ]] || continue
  oid=$(git ls-tree --format='%(objectname)' HEAD -- "$input")
  [[ -n $oid ]] || continue  # Deleted inputs are keyed as absent.
  git cat-file -e "$oid" || unknown "cannot inspect $input for input coverage"
done <<<"$inputs"
key=$(inputs_key "$tmp" HEAD)
base_key=$(inputs_key "$tmp" "$base")
if [[ $key != "$base_key" ]]; then
  path=$RECEIPT_DIR_REL/$key.receipt
  entry=$(git ls-tree HEAD -- "$path")
  if [[ -n $entry ]]; then
    [[ $entry =~ ^100(644|755)\ blob\  ]] || unknown "non-regular receipt path"
    git restore --source=HEAD --worktree -- "$path"
  fi
fi
receipt=0
bash scripts/ci/gen2_receipt_gate.sh --strict-if-key-differs "$base" >receipt.log 2>&1 || receipt=$?
cat receipt.log

if ((lane == 0)); then
  grep -q '^GEN2_MERGE_LANE_OK:' lane.log || unknown "no lane verdict"
elif ! grep -q '^GEN2_MERGE_LANE_REFUSED:' lane.log; then
  unknown "lane check failed"
fi
if ((receipt == 0)); then
  grep -Eq '^GEN2_RECEIPT_GATE_OK: gen2 (inputs key unchanged|fixed-point receipt present and consistent)' receipt.log ||
    unknown "no strict receipt verdict"
elif ! grep -Eq '^GEN2_(INPUTS_UNCOVERED|RECEIPT_(MISSING|BAD|NOT_FIXPOINT|WRONG_COMMIT)) ' receipt.log; then
  unknown "cannot verify receipt; check local history and gate diagnostics"
fi
if ((lane || receipt)); then
  echo "GEN2_PREFLIGHT_REFUSED: coordinate with the train integrator"
  exit 1
fi
echo "GEN2_PREFLIGHT_OK: local forecast only; CI Decision still required"
