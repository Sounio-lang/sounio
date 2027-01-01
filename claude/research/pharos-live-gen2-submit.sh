#!/usr/bin/env bash
# Submit the Pharos Live gen2 fixed-point job for a LOCAL commit. Nothing is
# pushed: the commit is put on the shared filesystem as a shallow bare clone
# (one commit, its real object id), the commit is filled into the sbatch, and a
# private copy of the script (mktemp, mode 600) is submitted so that nobody can
# swap it before sbatch reads it.
#
# Usage: bash claude/research/pharos-live-gen2-submit.sh <40-hex commit>
# Run it from a worktree whose repository contains the commit.
set -euo pipefail
c=${1:?commit}
[[ "$c" =~ ^[0-9a-f]{40}$ ]] || { echo "commit must be a full 40-hex sha" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
git cat-file -e "$c^{commit}" || { echo "commit $c is not in this repository" >&2; exit 2; }
repo=$(cd "$(git rev-parse --git-common-dir)" && pwd)
# The controller sees the shared tree here; workers see it as
# /orangefs/training/claude/pharos-live-gen2.
dir=/var/lib/cephfs-slurm/training/claude/pharos-live-gen2
mkdir -p "$dir"
chmod 775 "$dir"
[[ -d "$dir" && ! -L "$dir" ]] || { echo "$dir is not a real directory" >&2; exit 2; }
dst_repo="$dir/src-$c.git"
[[ ! -e "$dst_repo" ]] || { echo "$dst_repo already exists; remove it or submit its job again by hand" >&2; exit 2; }
# A temporary branch lets `git clone --depth 1` take exactly this commit.
tmp_branch="pharos-live-gen2-pin-${c:0:12}"
git update-ref "refs/heads/$tmp_branch" "$c"
trap 'git update-ref -d "refs/heads/$tmp_branch" || true' EXIT
git clone -q --bare --depth 1 --single-branch --branch "$tmp_branch" "file://$repo" "$dst_repo"
git --git-dir="$dst_repo" update-ref refs/heads/pin "$c"
git --git-dir="$dst_repo" update-ref -d "refs/heads/$tmp_branch"
test "$(git --git-dir="$dst_repo" rev-parse refs/heads/pin)" = "$c"
chmod -R a+rX "$dst_repo"
echo "source: $dst_repo ($(du -sh "$dst_repo" | cut -f1), tree $(git rev-parse "$c^{tree}"))"
umask 077
dst=$(mktemp "$dir/sbatch-$c.XXXXXX")
sed "s/@COMMIT@/$c/g" "$here/jobs/pharos-live-gen2.sbatch" > "$dst"
sbatch --parsable "$dst"
