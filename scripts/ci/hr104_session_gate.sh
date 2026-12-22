#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
raw=${MADAROS_RAW_BIN:-${SOUNIO_MADAROS_BIN:-}}
: "${raw:?set MADAROS_RAW_BIN to a current-source Madaros}"
export SOUNIO_MADAROS_BIN="$raw" SOUNIO_STDLIB_PATH="$PWD/stdlib"
source scripts/lib/resolve_souc.sh
set -u
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
SOUNIO_MADAROS_AVAILABLE=1 SOUNIO_TEST_SOUC_BIN="$raw" SOUNIO_TEST_RESULTS_DIR="$tmp/suite" \
    bash scripts/run_sio_test_suite.sh --filter-exact hr104_session.sio --jobs 1 --verbose | tee "$tmp/log"
grep -Eq '^[ ]*PASS +hr104_session\.sio$' "$tmp/log"
python3 -B scripts/ci/hr103_persistent_hls.py "$raw" "$tmp"
"$SOUC_BIN" compile examples/fpga/hr102_accumulator.sio -t fpga-u250 -o "$tmp/wrapper.cpp"
cmp "$tmp/wrapper.cpp" "$tmp/hr9.cpp"
cxx=${CXX:-g++}
"$cxx" -std=c++17 -O2 -pthread -fsanitize=undefined -fno-sanitize-recover=all -Itools/fpga \
    tests/hardware/hr104_session.cpp "$tmp/hr9.cpp" "$tmp/audit_stream.cpp" -o "$tmp/client"
"$tmp/client" "$tmp/hr9.cpp"
python3 -B scripts/ci/hr101_replay.py "$tmp/client" "$@"
if [[ -n ${XRT_INCLUDE:-} ]]; then
    "$cxx" -std=c++17 -Itools/fpga -I"$XRT_INCLUDE" -c tests/hardware/hr104_xrt_compile.cpp -o "$tmp/xrt.o"
    echo HR104_XRT_COMPILE_PASS
fi
