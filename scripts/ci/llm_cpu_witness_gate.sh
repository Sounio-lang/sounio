#!/usr/bin/env bash
# llm_cpu_witness_gate.sh -- the native LLM backend's CPU witnesses, on every PR.
#
# Before this gate no CI job compiled stdlib/llm/ or ran anything in tests/llm/:
# madaros_changed_tests_gate.sh selects tests/run-pass, tests/compile-fail and
# tests/stdlib/*/test_*.sio only, and the full suite runs lean_single, which
# skips `//@ requires: madaros`. Every property of the backend (Granite BF16
# bit identity on L4, A5000, RTX 8000 and Metal at pin 6fb4dc18f) lived only in
# Slurm receipts, so a change to stdlib/llm/ or to Madaros could break the CPU
# reference path, the raw-memory contract or the argmax tie-break with nothing
# turning red.
#
# The witnesses below need no GPU, no model weights and no network. Each one
# must exist, carry `//@ requires: madaros`, and print its own PASS marker; the
# list is fixed here rather than discovered, so deleting or renaming a witness
# fails the gate instead of shrinking it.
#
#   llm_raw_memory_contract        little-endian u8/u16/u32/i64 loads and stores
#   llm_raw_byte_pointer_neighbor  a byte store leaves its neighbours intact
#   llm_mmap_contract              page arena size, zero fill, file-backed shard
#   llm_page_arena_zero_private    two arenas are zeroed and private (the
#                                  Darwin /dev/zero refusal fixed at pin2)
#   llm_granite_argmax_tail_cpu    top-2 over a 49,155-wide vocabulary: tail
#                                  winners, in-lane and cross-lane ties
#   llm_v2_q4_soa_parity           Q4 SoA CPU reference; GPU legs only when a
#                                  session opens (never on CI runners)
#   llm_v2_provenance              per-token VERIFIED_EXACT / UNCERTIFIED labels
#                                  in serve.sio SSE chunks and completions
#   llm_phase7_blindada            global soundness, PBPK regimes, associator
#
# GPU legs stay on the cluster (tests/llm/llm_v2_61440_audit.sio and friends);
# this gate protects the CPU side of the same code on every PR.
#
# Why a fixed list and not "every tests/llm/*.sio": the directory also holds
# audits that need model weights, a tokenizer path on argv or a device
# (llm_v2_61440_audit, llm_v2_op_ulp_audit, llm_granite_tokenizer_smoke). A new
# CPU-only witness enters CI by being added here; the selftest proves that
# removing one fails the gate.
#
# Usage: llm_cpu_witness_gate.sh [--select-only | --selftest] [MADAROS_BIN]
#   MADAROS_BIN may also come from SOUNIO_LLM_CPU_WITNESS_BIN.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MADAROS_BIN="${SOUNIO_LLM_CPU_WITNESS_BIN:-}"
SELECT_ONLY=0
SELFTEST=0

WITNESSES=(
  "tests/llm/llm_raw_memory_contract.sio LLM_RAW_MEMORY_CONTRACT_PASS"
  "tests/llm/llm_raw_byte_pointer_neighbor.sio LLM_RAW_BYTE_POINTER_NEIGHBOR_PASS"
  "tests/llm/llm_mmap_contract.sio LLM_MMAP_CONTRACT_PASS"
  "tests/llm/llm_page_arena_zero_private.sio LLM_PAGE_ARENA_ZERO_PRIVATE_PASS"
  "tests/llm/llm_granite_argmax_tail_cpu.sio GRANITE_ARGMAX_TAIL_CPU_PASS"
  "tests/llm/llm_v2_q4_soa_parity.sio LLM_V2_Q4_SOA_PARITY_PASS"
  "tests/llm/llm_v2_provenance.sio LLM_V2_PROVENANCE_PASS"
  "tests/llm/llm_phase7_blindada.sio LLM_PHASE7_BLINDADA_PASS"
)

fail() {
  echo "LLM_CPU_WITNESS_FAIL reason=$1" >&2
  exit 1
}

while (($#)); do
  case "$1" in
    --select-only) SELECT_ONLY=1; shift ;;
    --selftest) SELFTEST=1; shift ;;
    *) MADAROS_BIN="$1"; shift ;;
  esac
done

# check_inventory <root> -> rc 0 iff every witness exists, requires madaros and
# names its marker in its own source. Prints one diagnostic per defect.
check_inventory() {
  local root="$1" entry path marker bad=0
  for entry in "${WITNESSES[@]}"; do
    path="${entry%% *}"
    marker="${entry##* }"
    if [[ ! -f "$root/$path" ]]; then
      echo "LLM_CPU_WITNESS_MISSING $path"; bad=1; continue
    fi
    grep -Fq '//@ requires: madaros' "$root/$path" \
      || { echo "LLM_CPU_WITNESS_NOT_MADAROS $path"; bad=1; }
    grep -Fq "\"$marker\"" "$root/$path" \
      || { echo "LLM_CPU_WITNESS_MARKER_ABSENT $path marker=$marker"; bad=1; }
    # A GPU requirement would make the harness skip it on a runner without one.
    if grep -Eq '^//@ requires:.*\bgpu\b' "$root/$path"; then
      echo "LLM_CPU_WITNESS_REQUIRES_GPU $path"; bad=1
    fi
  done
  return "$bad"
}

# check_counts <suite log> -> rc 0 iff the harness reports every witness passed
# and none skipped. Prints one diagnostic on failure.
check_counts() {
  local log="$1" pass skip
  pass="$(sed -n 's/^  Pass: \([0-9][0-9]*\)$/\1/p' "$log" | tail -1)"
  skip="$(sed -n 's/^  Skip: \([0-9][0-9]*\)$/\1/p' "$log" | tail -1)"
  if [[ "$pass" != "${#WITNESSES[@]}" || "$skip" != "0" ]]; then
    echo "LLM_CPU_WITNESS_COUNTS pass=${pass:-absent} skip=${skip:-absent} expected_pass=${#WITNESSES[@]}"
    return 1
  fi
  return 0
}

run_selftest() {
  local tmp repo out
  tmp="$(mktemp -d "${TMPDIR:-/tmp}/sounio-llm-cpu-witness-selftest.XXXXXX")"
  trap 'rm -rf "$tmp"' RETURN
  repo="$tmp/repo"
  mkdir -p "$repo/tests/llm"
  local entry path marker
  for entry in "${WITNESSES[@]}"; do
    path="${entry%% *}"; marker="${entry##* }"
    printf '//@ run-pass\n//@ requires: madaros\nfn main() -> i64 with IO { println("%s"); 0 }\n' "$marker" >"$repo/$path"
  done
  out="$(check_inventory "$repo")" || { echo "$out" >&2; echo "selftest: clean inventory rejected" >&2; exit 1; }

  # Control 1: a deleted witness fails.
  mv "$repo/tests/llm/llm_mmap_contract.sio" "$tmp/held"
  if out="$(check_inventory "$repo")"; then echo "selftest: missing witness accepted" >&2; exit 1; fi
  grep -Fq 'LLM_CPU_WITNESS_MISSING tests/llm/llm_mmap_contract.sio' <<<"$out" || { echo "$out" >&2; exit 1; }
  mv "$tmp/held" "$repo/tests/llm/llm_mmap_contract.sio"

  # Control 2: a witness without requires: madaros fails.
  sed -i '/requires: madaros/d' "$repo/tests/llm/llm_v2_provenance.sio"
  if out="$(check_inventory "$repo")"; then echo "selftest: non-madaros witness accepted" >&2; exit 1; fi
  grep -Fq 'LLM_CPU_WITNESS_NOT_MADAROS tests/llm/llm_v2_provenance.sio' <<<"$out" || { echo "$out" >&2; exit 1; }
  printf '//@ run-pass\n//@ requires: madaros\nfn main() -> i64 with IO { println("LLM_V2_PROVENANCE_PASS"); 0 }\n' >"$repo/tests/llm/llm_v2_provenance.sio"

  # Control 3: a witness that no longer prints its marker fails.
  sed -i 's/GRANITE_ARGMAX_TAIL_CPU_PASS/SOMETHING_ELSE/' "$repo/tests/llm/llm_granite_argmax_tail_cpu.sio"
  if out="$(check_inventory "$repo")"; then echo "selftest: markerless witness accepted" >&2; exit 1; fi
  grep -Fq 'LLM_CPU_WITNESS_MARKER_ABSENT tests/llm/llm_granite_argmax_tail_cpu.sio' <<<"$out" || { echo "$out" >&2; exit 1; }
  sed -i 's/SOMETHING_ELSE/GRANITE_ARGMAX_TAIL_CPU_PASS/' "$repo/tests/llm/llm_granite_argmax_tail_cpu.sio"

  # Control 4: a witness that grew a GPU requirement fails.
  sed -i '2a //@ requires: gpu' "$repo/tests/llm/llm_raw_memory_contract.sio"
  if out="$(check_inventory "$repo")"; then echo "selftest: gpu witness accepted" >&2; exit 1; fi
  grep -Fq 'LLM_CPU_WITNESS_REQUIRES_GPU tests/llm/llm_raw_memory_contract.sio' <<<"$out" || { echo "$out" >&2; exit 1; }

  # Control 5: a harness run that skipped witnesses (rc 0) fails the counts.
  printf '=== Results ===\n  Pass: %s\n  Fail: 0\n  Skip: 0\n' "${#WITNESSES[@]}" >"$tmp/ok.log"
  out="$(check_counts "$tmp/ok.log")" || { echo "$out" >&2; echo "selftest: full pass rejected" >&2; exit 1; }
  printf '=== Results ===\n  Pass: 0\n  Fail: 0\n  Skip: %s\n' "${#WITNESSES[@]}" >"$tmp/skip.log"
  if out="$(check_counts "$tmp/skip.log")"; then echo "selftest: all-skipped run accepted" >&2; exit 1; fi
  grep -Fq "LLM_CPU_WITNESS_COUNTS pass=0 skip=${#WITNESSES[@]}" <<<"$out" || { echo "$out" >&2; exit 1; }
  printf 'no summary at all\n' >"$tmp/none.log"
  if check_counts "$tmp/none.log" >/dev/null; then echo "selftest: summary-less run accepted" >&2; exit 1; fi

  echo "LLM_CPU_WITNESS_SELFTEST_PASS controls=5"
}

if ((SELFTEST)); then
  run_selftest
  exit 0
fi

inv="$(check_inventory "$ROOT_DIR")" || { echo "$inv" >&2; fail "inventory"; }

if ((SELECT_ONLY)); then
  for entry in "${WITNESSES[@]}"; do echo "${entry%% *}"; done
  exit 0
fi

[[ -n "$MADAROS_BIN" ]] || fail "missing_madaros_bin"
[[ "$MADAROS_BIN" == /* ]] || fail "madaros_bin_must_be_absolute"
[[ -f "$MADAROS_BIN" && -r "$MADAROS_BIN" && -x "$MADAROS_BIN" ]] || fail "madaros_bin_not_executable"
[[ "$(head -c 2 "$MADAROS_BIN" 2>/dev/null)" != '#!' ]] || fail "madaros_bin_is_wrapper"

# `souc run` executes the program on the compiler's own frame; the same
# 512 MiB soft stack the changed-tests gate uses (see its measurement note).
stack_kb="${SOUNIO_LLM_CPU_WITNESS_STACK_KB:-524288}"
soft="$(ulimit -S -s)"
if [[ "$soft" != "unlimited" ]] && ((soft < stack_kb)); then
  ulimit -S -s "$stack_kb" 2>/dev/null || fail "stack_raise_failed"
fi

work_dir="$(mktemp -d "${TMPDIR:-/tmp}/sounio-llm-cpu-witness.XXXXXX")"
trap 'rm -rf "$work_dir"' EXIT
test_list="$work_dir/tests.txt"
for entry in "${WITNESSES[@]}"; do echo "${entry%% *}"; done >"$test_list"

compiler_sha256="$(sha256sum "$MADAROS_BIN" | cut -d' ' -f1)"
echo "LLM_CPU_WITNESS_START count=${#WITNESSES[@]} compiler=$MADAROS_BIN compiler_sha256=$compiler_sha256"

# No GPU leg on this gate even where a device exists (a cluster rehearsal):
# the GPU legs have their own Slurm receipts.
set +e
CUDA_VISIBLE_DEVICES="" \
SOUNIO_REQUIRE_CUDA="" SOUNIO_REQUIRE_METAL="" \
SOUNIO_MADAROS_AVAILABLE=1 \
SOUNIO_SOUC_RAW_MODE=modular \
SOUNIO_TEST_SOUC_BIN="$MADAROS_BIN" \
SOUNIO_XPAS_FATAL=1 \
  bash "$ROOT_DIR/scripts/run_sio_test_suite.sh" \
    --test-list "$test_list" \
    --jobs "${SOUNIO_TEST_JOBS:-4}" | tee "$work_dir/suite.log"
rc="${PIPESTATUS[0]}"
set -e
((rc == 0)) || fail "suite_rc_$rc"
# rc 0 is not enough: a harness that skipped every witness (a requirement
# no longer honoured, a renamed environment variable) also exits 0.
check_counts "$work_dir/suite.log" || fail "counts"

echo "LLM_CPU_WITNESS_PASS count=${#WITNESSES[@]} compiler_sha256=$compiler_sha256"
