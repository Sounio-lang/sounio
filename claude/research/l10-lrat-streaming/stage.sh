#!/usr/bin/env bash
# Run on t560 from the instrument checkout. Stage only static executables.
set -euo pipefail
dest=${1:?output directory}
agy=${2:?Antigravity worktree}
here=$(dirname "$0")
mkdir -p "$dest/bin"
build() { g++ -O2 -std=c++23 -static -Werror "$2" -o "$dest/bin/$1"; }
build mutate "$here/lrat_mutate.cpp"
bash "$here/tests/mutations.sh" "$dest/bin/mutate"
build ct "$here/lrat_twin.cpp"
build generator "$here/instance_generator.cpp"
build at "$agy/tools/lrat/lrat_twin.cpp"
build usage "$agy/tools/lrat/rusage_exec.cpp"
cp /var/lib/cephfs-slurm/training/claude/l10-lrat-agy/bin/cadical "$dest/bin/"
cd "$dest"
echo 'e4b27182b8cc777f55c96586bc4bbc8e300a3cee5391a4a1199a79aab60f6d2d  bin/cadical' | sha256sum -c -
g++ --version > build.txt
file bin/* | tee -a build.txt
test "$(grep -c 'statically linked' build.txt)" = 6
sha256sum bin/* > binaries.sha256
sha256sum binaries.sha256
