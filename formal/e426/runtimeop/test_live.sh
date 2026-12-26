#!/usr/bin/env bash
# Regression for caller-relative imports and byte replay of a saved certificate.
set -euo pipefail
: "${SOUC_BIN:?set SOUC_BIN to current Madaros}"
SOUC_BIN=$(realpath "$SOUC_BIN")
export SOUC_BIN
here=$(cd "$(dirname "$0")" && pwd)
t=$(mktemp -d)
t=$(realpath "$t")
trap 'rm -r -- "$t"' EXIT
cd "$t"
mkdir target link
{
  echo 'use helper::other'
  echo 'use fallback::value'
  sed 's/main() -> i64 { 0 }/main() -> i64 { other() + value() }/' \
    "$here/../multioption/panel/c54.sio"
} >target/main.sio
ln -s ../target/main.sio link/main.sio
echo 'pub fn other() -> i64 { 0 }' >link/helper.sio
echo 'pub fn different() -> i64 { 0 }' >target/helper.sio
echo 'pub fn value() -> i64 { 0 }' >fallback.sio
bash "$here/replay.sh" live link/main.sio saved.lean
bash "$here/replay.sh" verify link/main.sio saved.lean
if bash "$here/replay.sh" live target/main.sio; then
  echo 'expected unresolved import beside target' >&2
  exit 1
fi
# Preserve the source digest but change the claimed verdict.
sed 's/false/true/g' saved.lean >changed.lean
if bash "$here/replay.sh" verify link/main.sio changed.lean; then
  echo 'accepted modified certificate' >&2
  exit 1
fi
echo OP2_PATH_REPLAY_OK
