#!/usr/bin/env bash
# Run from a clean worktree at the integration merge or correction. Keep C.1 immutable.
set -eo pipefail
rev=$(git rev-parse HEAD)
case "$rev" in
    ba40e352539c370178715dc1ebf72d21fef5e4ff|e8a7bda1855484c9140e6a40a2a5bf722d5ba70a) ;;
    *) exit 1 ;;
esac
test -z "$(git status --porcelain)"
here=$(cd "$(dirname "$0")/../hr-c1" && pwd)
lab=$(realpath "$1")
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
cp "$here"/{f32.py,frame.cpp} "$tmp/"
python3 "$here/lean.py" > "$tmp/lean.tsv"
cmp "$tmp/lean.tsv" "$here/lean.tsv"
for check in archive boundary; do
    sed "s/932d54eded455168c9eace41c572b67d9b1c0583/$rev/g" "$here/$check.sh" > "$tmp/$check.sh"
    bash "$tmp/$check.sh" "$lab"
done
export SOUNIO_STDLIB_PATH="$PWD/stdlib" SOUNIO_MADAROS_NOCACHE=1 MADAROS_VMEM_LIMIT_KB=unlimited
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_TEST_SOUC_BIN="$MADAROS_RAW_BIN"
ulimit -Ss 1048576
source scripts/lib/resolve_souc.sh
"$SOUC_BIN" compile examples/fpga/hr102_accumulator.sio -t fpga-u250 -o "$tmp/acc.cpp"
cmp "$tmp/acc.cpp" "$lab/hr10.7/build/hr9.cpp"
