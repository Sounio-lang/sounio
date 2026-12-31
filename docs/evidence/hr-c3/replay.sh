#!/usr/bin/env bash
# Run in a clean checkout of the measured source, with job files outside Git.
set -eo pipefail
pin=75c4083228db5ffa4a37b34c822bac7ff669074b
test "$(git rev-parse HEAD)" = "$pin"
test -z "$(git status --porcelain)"
job=$(realpath "$1")
lab=$(realpath "$2")
out=$(realpath -m "$3")
mkdir "$out"
cmp "$job/fp/madaros.gen2" "$job/fp/madaros.gen3"
test "$(head -1 "$job/identity")" = "$pin"
test "$(tail -1 "$job/identity")" = "$(git rev-parse HEAD^{tree})"
sha256sum -c "$job/seeds"
for file in gen1 fp/madaros.gen2 fp/madaros.gen3; do
    sha256sum "$job/$file"
done > "$out/binaries"
awk '{print $1}' "$job/gen1.sha256" "$job/fixed-point.sha256" | cmp - <(awk '{print $1}' "$out/binaries")
export MADAROS_VMEM_LIMIT_KB=unlimited XRT_INCLUDE="$lab/hr10.7/include"
bash scripts/ci/hr105_bootstrap_gate.sh "$job/gen1" "$job/fp/madaros.gen2" "$job/fp/madaros.gen3" \
    "$out/bootstrap" --corpus "$lab/hr7/cases.jsonl.gz" > "$out/bootstrap.log" 2>&1
grep -Fx HR105_BOOTSTRAP_PASS "$out/bootstrap.log"
cmp "$out/bootstrap/gen2/accumulator/compile/top.cpp" "$lab/hr10.7/build/hr9.cpp"
export MADAROS_RAW_BIN="$job/fp/madaros.gen2"
d=docs/evidence/hr-c2
LOGS="$out/gates" bash "$d/replay.sh" > "$out/gates.txt"
cmp "$d/gates.txt" "$out/gates.txt"
LOGS="$out/arrays" bash "$d/fixtures.sh" > "$out/arrays.jsonl"
# Keep both frozen harnesses unchanged. Only the accepted revision is different.
sed "s/e8a7bda1855484c9140e6a40a2a5bf722d5ba70a/$pin/;s|^here=.*|here=$PWD/docs/evidence/hr-c1|" \
    "$d/archive.sh" > "$out/archive.sh"
bash "$out/archive.sh" "$lab" > "$out/archive.log" 2>&1
grep -Fx HR_C1_REPRODUCED_EDGE_CAPACITY_MISMATCH "$out/archive.log"
cat > "$out/swaps.list" <<'LIST'
tests/run-pass/adr037_declared_swap.sio
tests/run-pass/slice_fat_pointers.sio
tests/stdlib/quantum/test_linear.sio
tests/run-pass/adr037_reversible_counterfactual_clinical.sio
LIST
export SOUNIO_STDLIB_PATH="$PWD/stdlib" SOUNIO_MADAROS_NOCACHE=1 SOUNIO_MADAROS_AVAILABLE=1
export SOUNIO_TEST_SOUC_BIN="$MADAROS_RAW_BIN" SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN"
SOUNIO_TEST_RESULTS_DIR="$out/swaps" bash scripts/run_sio_test_suite.sh \
    --test-list "$out/swaps.list" --jobs 1 --verbose > "$out/swaps.log" 2>&1
python3 - "$out" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
for rows, expected in [
    ([json.loads(p.read_text()) for p in (out/"swaps").glob("result_*.json")],
     dict.fromkeys((out/"swaps.list").read_text().splitlines(), "pass")),
    ([json.loads(line) for line in (out/"arrays.jsonl").read_text().splitlines()],
     {"tests/run-pass/madaros_array_record_capture.sio": "pass",
      "tests/run-pass/madaros_aggregate_copy_residual.sio": "xfail",
      "tests/run-pass/madaros_let_field_source_no_alias.sio": "xfail"})
]:
    if len(rows) != len(expected) or {r["relfile"]:r["status"] for r in rows} != expected:
        raise ValueError(rows)
PY
sha256sum -c "$out/binaries"
echo HR_C3_REPLAY_PASS
