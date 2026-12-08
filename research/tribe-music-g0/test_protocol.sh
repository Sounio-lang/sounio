#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")" && pwd)
cd "$root"

test -x ./g0_cpp
test -x ./g0_sounio
G0_CELL=0 G0_REPS=1 ./g0_cpp > /tmp/g0-cpp-test.tsv
G0_CELL=0 G0_REPS=1 ./g0_sounio > /tmp/g0-sio-test.tsv
grep -q '^G0META' /tmp/g0-cpp-test.tsv
grep -q '^G0ROW' /tmp/g0-cpp-test.tsv
grep -q '^G0SUMMARY' /tmp/g0-cpp-test.tsv
grep -q '^G0META' /tmp/g0-sio-test.tsv
grep -q '^G0ROW' /tmp/g0-sio-test.tsv
grep -q '^G0SUMMARY' /tmp/g0-sio-test.tsv
./g0_cpp --compare /tmp/g0-sio-test.tsv /tmp/g0-cpp-test.tsv
