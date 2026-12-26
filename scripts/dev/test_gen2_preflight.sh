#!/usr/bin/env bash
# Exercise the real gates against a small, divergent Git history.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
local_vars=$(git rev-parse --local-env-vars)
while read -r name; do unset "$name"; done <<<"$local_vars"
tmp=$(mktemp -d)
tmp=$(cd "$tmp" && pwd -P)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
export GIT_AUTHOR_NAME=test GIT_AUTHOR_EMAIL=test@example.invalid
export GIT_COMMITTER_NAME=test GIT_COMMITTER_EMAIL=test@example.invalid
git init -q --template= -b target
mkdir -p scripts/{ci,lib} src
cp "$root"/scripts/ci/gen2_{merge_lane,receipt}_gate.sh scripts/ci/
cp "$root"/scripts/lib/gate_{assert,artifact}.sh scripts/lib/
echo src >scripts/ci/gen2_receipt_inputs.txt
echo old >src/base
commit() {
  git add .
  git commit -qm "$1"
}
expect() {
  local rc=0 want=$1 rev=$2 pattern
  shift 2
  output=$(bash "$root/scripts/dev/gen2_preflight.sh" "$rev" 2>&1) || rc=$?
  echo "$output"
  [[ $rc == "$want" ]]
  for pattern; do grep -Fq "$pattern" <<<"$output"; done
  if ((rc != 0)) && grep -q 'GEN2_PREFLIGHT_OK' <<<"$output"; then exit 1; fi
}

commit start
git branch topic
echo new >src/base
mkdir -p docs/evidence/gen2-fixpoint
echo unrelated >docs/evidence/gen2-fixpoint/old.log
commit advance
git switch -q topic
echo doc >notes
commit docs
# HEAD alone differs from target, but integrating docs keeps the new base key.
oid=$(git rev-parse target:docs/evidence/gen2-fixpoint/old.log)
blob=.git/objects/${oid:0:2}/${oid:2}
mv "$blob" .git/unfetched
expect 0 target GEN2_MERGE_LANE_OK 'inputs key unchanged' GEN2_PREFLIGHT_OK
mv .git/unfetched "$blob"
echo change >src/topic
commit protected
expect 1 target GEN2_MERGE_LANE_REFUSED GEN2_RECEIPT_MISSING
merged_key=$(sed -n 's/^gen2 inputs key at HEAD: //p' <<<"$output")
expect 1 target~ GEN2_MERGE_LANE_REFUSED GEN2_RECEIPT_MISSING
tip_key=$(sed -n 's/^gen2 inputs key at HEAD: //p' <<<"$output")
[[ -n $merged_key && -n $tip_key && $merged_key != "$tip_key" ]]

# An independently landed identical change needs no receipt, but the
# triple-dot lane diff still sees the protected path on this ordinary ref.
git switch -qc parallel target
echo change >src/topic
commit parallel
git switch -q topic
expect 1 parallel GEN2_MERGE_LANE_REFUSED 'inputs key unchanged'

git switch -qc train/test
echo staged >>notes
git add notes
echo dirty >>src/topic
mkdir -p docs/evidence/gen2-fixpoint
# A local, untracked path at the expected location must not influence the gate.
ln -s "$tmp/notes" "docs/evidence/gen2-fixpoint/$merged_key.receipt"
before=$(git status --porcelain -uall)
index=$(git write-tree)
expect 1 target GEN2_MERGE_LANE_OK "GEN2_RECEIPT_MISSING inputs_key=$merged_key"
[[ $(git status --porcelain -uall) == "$before" ]]
[[ $(git write-tree) == "$index" && $(tail -1 src/topic) == dirty ]]
expect 2 nonexistent GEN2_PREFLIGHT_INDETERMINATE
git switch -q --detach
expect 2 target 'detached HEAD'
git switch -q train/test
echo incompatible >src/base
git commit -qm conflict -- src/base
expect 2 target GEN2_MERGE_LANE_OK 'cannot compose'
echo scripts/ci/build.sh >>scripts/ci/gen2_receipt_inputs.txt
echo 'bash scripts/ci/unlisted.sh' >scripts/ci/build.sh
git add scripts/ci
git commit -qm coverage -- scripts/ci
expect 1 HEAD~ GEN2_INPUTS_UNCOVERED GEN2_PREFLIGHT_REFUSED
oid=$(git rev-parse HEAD:scripts/ci/build.sh)
mv ".git/objects/${oid:0:2}/${oid:2}" .git/unfetched
expect 2 HEAD GEN2_PREFLIGHT_INDETERMINATE
mv .git/unfetched ".git/objects/${oid:0:2}/${oid:2}"
git rm -q scripts/ci/build.sh
git commit -qm deleted -- scripts/ci
expect 1 HEAD~ GEN2_RECEIPT_MISSING GEN2_PREFLIGHT_REFUSED
echo "Gen2 preflight controls passed"
