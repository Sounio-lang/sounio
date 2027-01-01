#!/usr/bin/env bash
# scripts/ci/cross_compiler_attractor_probe.sh
#
# ADR-030 Layer 2 cross-compiler attractor probe (Route A <-> Route B, plus Route C).
#
# Modes:
#   --fast              Self-contained smoke gate (<30s, safe for master gates):
#                         1. Verifies bin/souc and bootstrap seed ELF exist (ELF guard).
#                         2. Runs ./bin/souc check self-hosted/compiler/lean_single.sio.
#                         3. Compiles and runs examples/hello.sio with both ./bin/souc compile
#                            (Madaros) and the primary lean_single bootstrap ELF, asserting
#                            both print "Hello, Sounio" and exit 0.
#                         4. Validates docs/audit/CROSS_COMPILER_ATTRACTOR_2026-12-21.md
#                            contains the receipt table and OBSERVED/ESTABLISHED/NOT ESTABLISHED
#                            sections.
#   --full              Runs the sequential Route A <-> Route B (and Route C if committed
#                       bin/madaros-linux-x86_64 is present) cross-compiler chain into WORK
#                       under /usr/bin/time -v, timeout, and a 15 GiB MemAvailable watchdog,
#                       and emits structured receipts (receipt.tsv and receipt.json).
#                       NEVER touches bin/ or artifacts/self-hosted/madaros.
#   --work <dir>        Override WORK directory for --full (default: /tmp/sounio-cross-attractor).
#   --selftest          Verify --full allocates a unique child directory and never deletes
#                       unrelated files in a pre-existing --work directory.
#   --skip-committed    In --full mode, skip Route C (committed bin/madaros-linux-x86_64).
#   KEEP_WORK=1         Retain the run subdirectory after --full exits (default: cleaned up on exit).
#   -h, --help          Show usage.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

MODE="fast"
WORK="${SOUNIO_CROSS_ATTRACTOR_WORK:-/tmp/sounio-cross-attractor}"
INCLUDE_COMMITTED=1
MIN_AVAIL_MIB="${SOUNIO_CROSS_ATTRACTOR_MIN_AVAIL_MIB:-15360}"
MADAROS_TIMEOUT_S="${SOUNIO_CROSS_ATTRACTOR_MADAROS_TIMEOUT_S:-1800}"
SEED_TIMEOUT_S="${SOUNIO_CROSS_ATTRACTOR_SEED_TIMEOUT_S:-600}"

# Script-level state so EXIT traps still see paths after run_full returns normally.
_FULL_WORK_BASE=""
_FULL_CREATED_BASE=0
_FULL_RUN_WORK=""

_cleanup_full_work() {
  if [[ -n "$_FULL_RUN_WORK" ]]; then
    rm -rf -- "$_FULL_RUN_WORK"
    _FULL_RUN_WORK=""
  fi
  if [[ "$_FULL_CREATED_BASE" -eq 1 && -n "$_FULL_WORK_BASE" ]]; then
    rmdir "$_FULL_WORK_BASE" 2>/dev/null || true
    _FULL_CREATED_BASE=0
  fi
}

_verify_smdc_diff() {
  local a_path="$1" d_path="$2" am_path="$3" dm_path="$4"
  python3 - "$a_path" "$d_path" "$am_path" "$dm_path" <<'PY'
import os, re, struct, subprocess, sys

a_path, d_path, am_path, dm_path = sys.argv[1:]
size = os.path.getsize(a_path)
if size != os.path.getsize(d_path):
    sys.stderr.write(f"FAIL: madaros_direct size {os.path.getsize(d_path)} != madaros_A {size}\n")
    sys.exit(1)

def parse_smdc(mp):
    vals = {}
    with open(mp, "r", encoding="utf-8") as f:
        for line in f:
            m = re.match(r"pub let (SMDC_(?:PRODUCER|CHECKER|LOWER|TC_DOMAIN|IR_DOMAIN)): i64 = (\d+)", line)
            if m:
                vals[m.group(1)] = int(m.group(2))
    return vals

sA, sD = parse_smdc(am_path), parse_smdc(dm_path)
mapA = {v: ("CHECKER" if "CHECKER" in k or "TC_" in k else "LOWER" if "LOWER" in k or "IR_" in k else "PRODUCER") for k, v in sA.items()}
mapD = {v: ("CHECKER" if "CHECKER" in k or "TC_" in k else "LOWER" if "LOWER" in k or "IR_" in k else "PRODUCER") for k, v in sD.items()}

p = subprocess.run(["cmp", "-l", d_path, a_path], text=True, capture_output=True)
if p.returncode == 0:
    print("[cross-attractor] madaros_direct == madaros_A (0 diff bytes)")
    sys.exit(0)
if p.returncode != 1:
    sys.stderr.write(f"FAIL: cmp exited {p.returncode}: {p.stderr}\n")
    sys.exit(1)

pairs = [(int(l.split()[0]) - 1, int(l.split()[1], 8), int(l.split()[2], 8)) for l in p.stdout.strip().splitlines()]
with open(a_path, "rb") as fA, open(d_path, "rb") as fD:
    i = 0
    prev_end = 0
    groups = 0
    while i < len(pairs):
        b0 = pairs[i][0]
        matched = None
        lo = max(prev_end, b0 - 7)
        hi = min(size - 8, b0)
        for cand in range(lo, hi + 1):
            fA.seek(cand); vA = struct.unpack("<Q", fA.read(8))[0]
            fD.seek(cand); vD = struct.unpack("<Q", fD.read(8))[0]
            if vA == vD:
                continue
            tA, tD = mapA.get(vA), mapD.get(vD)
            if tA is not None and tA == tD:
                matched = (cand, vA, vD, tA)
                break
        if matched is None:
            fA.seek(b0); rawA = fA.read(min(8, size - b0))
            fD.seek(b0); rawD = fD.read(min(8, size - b0))
            sys.stderr.write(f"FAIL: non-SMDC diff at byte {b0}: A={rawA.hex()} direct={rawD.hex()}\n")
            sys.exit(1)
        cand_end = matched[0] + 8
        while i < len(pairs) and pairs[i][0] < cand_end:
            i += 1
        prev_end = cand_end
        groups += 1
print(f"[cross-attractor] madaros_direct vs madaros_A: {len(pairs)} diff bytes across {groups} words — ALL SMDC v3 producer stamps; {size - len(pairs)} bytes bit-identical")
PY
}

AUDIT_DOC="$ROOT_DIR/docs/audit/CROSS_COMPILER_ATTRACTOR_2026-12-21.md"
LEAN_SRC="$ROOT_DIR/self-hosted/compiler/lean_single.sio"
MAIN_SRC="$ROOT_DIR/self-hosted/compiler/main.sio"
HELLO_SRC="$ROOT_DIR/examples/hello.sio"
SOUC_WRAPPER="$ROOT_DIR/bin/souc"
LS_BOOT=""
if [[ -x "$ROOT_DIR/bin/souc-lean-single-x86_64" && "$(head -c2 "$ROOT_DIR/bin/souc-lean-single-x86_64" 2>/dev/null)" != "#!" ]]; then
  LS_BOOT="$ROOT_DIR/bin/souc-lean-single-x86_64"
elif [[ -x "$ROOT_DIR/bin/souc-linux-x86_64" && "$(head -c2 "$ROOT_DIR/bin/souc-linux-x86_64" 2>/dev/null)" != "#!" ]]; then
  LS_BOOT="$ROOT_DIR/bin/souc-linux-x86_64"
fi
COMMITTED_MADAROS="$ROOT_DIR/bin/madaros-linux-x86_64"

usage() {
  sed -n '2,29p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fast) MODE="fast"; shift ;;
    --full) MODE="full"; shift ;;
    --selftest) MODE="selftest"; shift ;;
    --work)
      if [[ $# -lt 2 ]]; then
        echo "error: --work requires a directory argument" >&2
        exit 2
      fi
      WORK="$2"
      shift 2
      ;;
    --skip-committed) INCLUDE_COMMITTED=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

_is_elf() {
  [[ -n "${1:-}" && -x "$1" && "$(head -c2 "$1" 2>/dev/null)" != "#!" ]]
}

_sha256() {
  sha256sum "$1" | awk '{print $1}'
}

_bytes() {
  stat -c '%s' "$1"
}

_mem_avail_mib() {
  awk '/MemAvailable:/ {print int($2/1024)}' /proc/meminfo
}

_check_audit_doc() {
  [[ -s "$AUDIT_DOC" ]] || {
    echo "FAIL: missing audit document: $AUDIT_DOC" >&2
    return 1
  }
  local marker
  for marker in \
    "## Measurements (ADR-030 Receipt Table)" \
    "## Verdict" \
    "## OBSERVED" \
    "## ESTABLISHED" \
    "## NOT ESTABLISHED" \
    "672847d644dcbeafc109af67f8f6680b6ef9c10ef0eaf52479f70d8b72ecf830" \
    "7eedf99be340f6e4dfd6d2ed3569886e1fcc92e81afdacb33c227fe003d14557" \
    "## Post-Rebase Verification on origin/main (2026-12-29)" \
    "38b98f931ffdd037f55894f5208e4090981f441677ebf2c2c9006089d9d1f5d8" \
    "e9f3a9c81a2d3bb3e5a5a4a626773782ba17eb66aaf2f8fe0966bee900abdd7e"; do
    grep -qF -- "$marker" "$AUDIT_DOC" || {
      echo "FAIL: audit document missing required marker: $marker" >&2
      return 1
    }
  done
  echo "[cross-attractor] audit doc OK: ${AUDIT_DOC#$ROOT_DIR/}"
}

run_selftest() {
  local st_tmp
  st_tmp="$(mktemp -d "${TMPDIR:-/tmp}/sounio-cross-attractor-selftest.XXXXXX")"
  local existing="$st_tmp/existing_dir"
  local fresh="$st_tmp/fresh_dir"
  mkdir -p "$existing"
  printf 'preserve-me\n' > "$existing/notes.txt"

  local rc=0
  set +e
  SOUNIO_CROSS_ATTRACTOR_MIN_AVAIL_MIB=999999999 \
    bash "${BASH_SOURCE[0]}" --full --work "$existing" >"$st_tmp/t1.log" 2>&1
  rc=$?
  set -e
  if [[ "$rc" -ne 99 ]]; then
    cat "$st_tmp/t1.log" >&2
    rm -rf -- "$st_tmp"
    echo "FAIL: selftest case 1 expected rc=99, got $rc" >&2
    exit 1
  fi
  if [[ ! -f "$existing/notes.txt" || "$(cat "$existing/notes.txt")" != "preserve-me" ]]; then
    rm -rf -- "$st_tmp"
    echo "FAIL: selftest case 1 deleted or modified existing file in --work" >&2
    exit 1
  fi
  local leftovers
  leftovers="$(find "$existing" -mindepth 1 -maxdepth 1 -name 'run.*' | wc -l)"
  if [[ "$leftovers" -ne 0 ]]; then
    rm -rf -- "$st_tmp"
    echo "FAIL: selftest case 1 left $leftovers run.* dir(s) behind" >&2
    exit 1
  fi

  set +e
  KEEP_WORK=1 SOUNIO_CROSS_ATTRACTOR_MIN_AVAIL_MIB=999999999 \
    bash "${BASH_SOURCE[0]}" --full --work "$existing" >"$st_tmp/t2.log" 2>&1
  rc=$?
  set -e
  if [[ "$rc" -ne 99 ]]; then
    cat "$st_tmp/t2.log" >&2
    rm -rf -- "$st_tmp"
    echo "FAIL: selftest case 2 expected rc=99, got $rc" >&2
    exit 1
  fi
  if [[ ! -f "$existing/notes.txt" || "$(cat "$existing/notes.txt")" != "preserve-me" ]]; then
    rm -rf -- "$st_tmp"
    echo "FAIL: selftest case 2 deleted or modified existing file in --work" >&2
    exit 1
  fi
  local kept
  kept="$(find "$existing" -mindepth 1 -maxdepth 1 -type d -name 'run.*' | wc -l)"
  if [[ "$kept" -ne 1 ]]; then
    rm -rf -- "$st_tmp"
    echo "FAIL: selftest case 2 expected 1 retained run.* dir, got $kept" >&2
    exit 1
  fi

  set +e
  SOUNIO_CROSS_ATTRACTOR_MIN_AVAIL_MIB=999999999 \
    bash "${BASH_SOURCE[0]}" --full --work "$fresh" >"$st_tmp/t3.log" 2>&1
  rc=$?
  set -e
  if [[ "$rc" -ne 99 ]]; then
    cat "$st_tmp/t3.log" >&2
    rm -rf -- "$st_tmp"
    echo "FAIL: selftest case 3 expected rc=99, got $rc" >&2
    exit 1
  fi
  if [[ -e "$fresh" ]]; then
    rm -rf -- "$st_tmp"
    echo "FAIL: selftest case 3 did not remove newly created empty --work dir" >&2
    exit 1
  fi

  # Case 4: normal return 0 from run_full (no KEEP_WORK) MUST clean up run.* and fresh base dir.
  local existing_ok="$st_tmp/existing_dir_ok"
  mkdir -p "$existing_ok"
  printf 'preserve-me-ok\n' > "$existing_ok/notes.txt"
  local fresh2="$st_tmp/fresh_dir_ok"
  set +e
  SOUNIO_CROSS_ATTRACTOR_SELFTEST_RETURN0=1 \
    bash "${BASH_SOURCE[0]}" --full --work "$existing_ok" >"$st_tmp/t4a.log" 2>&1
  rc=$?
  set -e
  if [[ "$rc" -ne 0 ]]; then
    cat "$st_tmp/t4a.log" >&2
    rm -rf -- "$st_tmp"
    echo "FAIL: selftest case 4a expected rc=0, got $rc" >&2
    exit 1
  fi
  if [[ ! -f "$existing_ok/notes.txt" || "$(cat "$existing_ok/notes.txt")" != "preserve-me-ok" || "$(find "$existing_ok" -mindepth 1 -maxdepth 1 -name 'run.*' | wc -l)" -ne 0 ]]; then
    rm -rf -- "$st_tmp"
    echo "FAIL: selftest case 4a leaked run.* dir or damaged existing file after rc=0" >&2
    exit 1
  fi
  set +e
  SOUNIO_CROSS_ATTRACTOR_SELFTEST_RETURN0=1 \
    bash "${BASH_SOURCE[0]}" --full --work "$fresh2" >"$st_tmp/t4b.log" 2>&1
  rc=$?
  set -e
  if [[ "$rc" -ne 0 || -e "$fresh2" ]]; then
    cat "$st_tmp/t4b.log" >&2
    rm -rf -- "$st_tmp"
    echo "FAIL: selftest case 4b expected rc=0 and removed fresh2 (rc=$rc)" >&2
    exit 1
  fi

  # Case 5: SMDC 8-byte stamp span with equal low byte (256=0x0100 vs 512=0x0200).
  python3 - "$st_tmp" <<'PY' || { rm -rf -- "$st_tmp"; echo "FAIL: selftest case 5 fixture generation failed" >&2; exit 1; }
import os, struct, sys
d = sys.argv[1]
ba = bytearray(64)
bd = bytearray(64)
ba[16:24] = struct.pack("<Q", 256)
bd[16:24] = struct.pack("<Q", 512)
open(os.path.join(d, "binA"), "wb").write(ba)
open(os.path.join(d, "binD"), "wb").write(bd)
open(os.path.join(d, "manA"), "w").write("pub let SMDC_PRODUCER: i64 = 256\n")
open(os.path.join(d, "manD"), "w").write("pub let SMDC_PRODUCER: i64 = 512\n")
# Negative control: flip non-stamp byte 30
bb = bytearray(bd)
bb[30] ^= 0x01
open(os.path.join(d, "binBad"), "wb").write(bb)
PY
  _verify_smdc_diff "$st_tmp/binA" "$st_tmp/binD" "$st_tmp/manA" "$st_tmp/manD" >"$st_tmp/t5.log" 2>&1 \
    || { cat "$st_tmp/t5.log" >&2; rm -rf -- "$st_tmp"; echo "FAIL: selftest case 5 rejected valid low-byte-equal SMDC stamp" >&2; exit 1; }
  if _verify_smdc_diff "$st_tmp/binA" "$st_tmp/binBad" "$st_tmp/manA" "$st_tmp/manD" >"$st_tmp/t6.log" 2>&1; then
    rm -rf -- "$st_tmp"
    echo "FAIL: selftest case 6 accepted non-SMDC diff byte" >&2
    exit 1
  fi

  rm -rf -- "$st_tmp"
  echo "[cross-attractor] work-dir cleanup & SMDC span selftest: PASS"
}

run_fast() {
  export SOUNIO_STDLIB_PATH="$ROOT_DIR/stdlib"
  export MADAROS_VMEM_LIMIT_KB=unlimited
  local tmp
  tmp="$(mktemp -d "${TMPDIR:-/tmp}/sounio-cross-attractor-fast.XXXXXX")"
  trap 'rm -rf -- "'"$tmp"'"' EXIT

  [[ -f "$LEAN_SRC" ]] || { echo "FAIL: missing $LEAN_SRC" >&2; exit 1; }
  [[ -f "$HELLO_SRC" ]] || { echo "FAIL: missing $HELLO_SRC" >&2; exit 1; }
  [[ -x "$SOUC_WRAPPER" ]] || { echo "FAIL: missing or non-executable $SOUC_WRAPPER" >&2; exit 1; }
  _is_elf "$LS_BOOT" || { echo "FAIL: missing or non-ELF bootstrap compiler: $LS_BOOT" >&2; exit 1; }

  echo "[cross-attractor] fast: checking $LEAN_SRC with ./bin/souc check"
  local check_log="$tmp/check_ls.log"
  if ! timeout 120 "$SOUC_WRAPPER" check "$LEAN_SRC" >"$check_log" 2>&1; then
    tail -n 30 "$check_log" >&2
    echo "FAIL: ./bin/souc check self-hosted/compiler/lean_single.sio failed" >&2
    exit 1
  fi
  grep -qF "check: OK" "$check_log" || {
    tail -n 30 "$check_log" >&2
    echo "FAIL: ./bin/souc check did not report 'check: OK'" >&2
    exit 1
  }
  echo "[cross-attractor] fast: lean_single.sio check: OK"

  echo "[cross-attractor] fast: smoke cross-compile examples/hello.sio via Madaros (./bin/souc compile)"
  local hello_madaros="$tmp/hello_madaros.elf"
  local hello_madaros_log="$tmp/hello_madaros.log"
  if ! timeout 120 "$SOUC_WRAPPER" compile "$HELLO_SRC" -o "$hello_madaros" >"$hello_madaros_log" 2>&1; then
    tail -n 30 "$hello_madaros_log" >&2
    echo "FAIL: ./bin/souc compile examples/hello.sio failed" >&2
    exit 1
  fi
  [[ -s "$hello_madaros" ]] || { echo "FAIL: Madaros produced empty hello binary" >&2; exit 1; }
  chmod +x "$hello_madaros"
  local out_madaros
  out_madaros="$(timeout 30 "$hello_madaros")"
  [[ "$out_madaros" == "Hello, Sounio" ]] || {
    echo "FAIL: Madaros hello output mismatch: got '$out_madaros', expected 'Hello, Sounio'" >&2
    exit 1
  }

  echo "[cross-attractor] fast: smoke compile examples/hello.sio via lean_single (${LS_BOOT#$ROOT_DIR/})"
  local hello_ls="$tmp/hello_ls.elf"
  local hello_ls_log="$tmp/hello_ls.log"
  if ! timeout 120 "$LS_BOOT" "$HELLO_SRC" "$hello_ls" >"$hello_ls_log" 2>&1; then
    tail -n 30 "$hello_ls_log" >&2
    echo "FAIL: ./bin/souc-linux-x86_64 examples/hello.sio failed" >&2
    exit 1
  fi
  [[ -s "$hello_ls" ]] || { echo "FAIL: lean_single produced empty hello binary" >&2; exit 1; }
  chmod +x "$hello_ls"
  local out_ls
  out_ls="$(timeout 30 "$hello_ls")"
  [[ "$out_ls" == "Hello, Sounio" ]] || {
    echo "FAIL: lean_single hello output mismatch: got '$out_ls', expected 'Hello, Sounio'" >&2
    exit 1
  }

  echo "[cross-attractor] fast: both engines run hello.sio -> 'Hello, Sounio' (madaros=$(_bytes "$hello_madaros")B, lean_single=$(_bytes "$hello_ls")B)"

  run_selftest
  _check_audit_doc
  echo "CROSS_COMPILER_ATTRACTOR_FAST_OK"
}

_run_guarded() {
  # _run_guarded <label> <producer_bin> <out_artifact> <timeout_s> <use_lock> <cmd...>
  local label="$1" producer="$2" out_art="$3" timeout_s="$4" use_lock="$5"
  shift 5

  local avail_mib
  avail_mib="$(_mem_avail_mib)"
  echo "[cross-attractor] step=$label pre_MemAvailable_MiB=$avail_mib"
  if (( avail_mib <= MIN_AVAIL_MIB )); then
    echo "ABORT: MemAvailable (${avail_mib} MiB) <= floor (${MIN_AVAIL_MIB} MiB) before $label" >&2
    exit 99
  fi

  local time_file="$WORK/${label}.time"
  local log_file="$WORK/${label}.log"
  local stats_file="$WORK/${label}.stats"
  local producer_sha="missing"
  [[ -f "$producer" ]] && producer_sha="$(_sha256 "$producer")"

  local rc=0
  python3 - "$time_file" "$log_file" "$stats_file" "$timeout_s" "$MIN_AVAIL_MIB" "$use_lock" "$ROOT_DIR/scripts/dev/souc-build-lock.sh" "$@" <<'PY' || rc=$?
import json, os, signal, subprocess, sys, time

time_file, log_file, stats_file, timeout_s, min_avail_mib, use_lock, lock_script, *inner_cmd = sys.argv[1:]
timeout_s = int(timeout_s)
min_avail_mib = int(min_avail_mib)

cmd = []
if use_lock == "1":
    cmd.append(lock_script)
cmd.extend(["timeout", str(timeout_s), "/usr/bin/time", "-v", "-o", time_file])
cmd.extend(inner_cmd)

def mem_avail_mib():
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return 999999

min_avail = mem_avail_mib()
aborted = False
t0 = time.time()
with open(log_file, "wb") as logf:
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    while proc.poll() is None:
        avail = mem_avail_mib()
        if avail < min_avail:
            min_avail = avail
        if avail < min_avail_mib:
            aborted = True
            os.killpg(proc.pid, signal.SIGTERM)
            time.sleep(2)
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            break
        time.sleep(2)
    rc = proc.wait()

wall_s = round(time.time() - t0, 3)
elapsed = "?"
peak_rss_kb = -1
if os.path.exists(time_file):
    with open(time_file, "r", encoding="utf-8", errors="replace") as tf:
        for line in tf:
            s = line.strip()
            if s.startswith("Elapsed (wall clock) time"):
                elapsed = s.split(": ", 1)[-1].strip()
            elif s.startswith("Maximum resident set size (kbytes):"):
                peak_rss_kb = int(s.split(":", 1)[-1].strip())

with open(stats_file, "w", encoding="utf-8") as sf:
    json.dump({
        "rc": rc,
        "aborted_low_ram": aborted,
        "min_mem_avail_mib": min_avail,
        "wall_s": wall_s,
        "elapsed": elapsed,
        "peak_rss_kb": peak_rss_kb,
    }, sf)

sys.exit(rc if not aborted else 99)
PY

  local art_sha="none" art_bytes=0
  if [[ -n "$out_art" && -s "$out_art" ]]; then
    chmod +x "$out_art" 2>/dev/null || true
    art_sha="$(_sha256 "$out_art")"
    art_bytes="$(_bytes "$out_art")"
  fi

  local parsed
  parsed="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["elapsed"], d["peak_rss_kb"], d["min_mem_avail_mib"], int(d["aborted_low_ram"]))' "$stats_file")"
  local elapsed peak_rss_kb min_seen aborted_flag
  read -r elapsed peak_rss_kb min_seen aborted_flag <<< "$parsed"

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$label" "$producer_sha" "$art_sha" "$art_bytes" "$elapsed" "$peak_rss_kb" "$rc" "$min_seen" "$aborted_flag" \
    >> "$WORK/receipt.tsv"

  echo "[cross-attractor] step=$label rc=$rc bytes=$art_bytes sha256=${art_sha:0:16}... elapsed=$elapsed peak_rss_kb=$peak_rss_kb min_avail_mib=$min_seen"
  if [[ "$rc" -ne 0 ]]; then
    echo "FAIL: step $label exited with rc=$rc (see $log_file)" >&2
    tail -n 30 "$log_file" >&2 || true
    return "$rc"
  fi
  if [[ -n "$out_art" && ! -s "$out_art" ]]; then
    echo "FAIL: step $label produced no output at $out_art" >&2
    tail -n 30 "$log_file" >&2 || true
    return 1
  fi
  return 0
}

_emit_receipt_json() {
  local tree_key="$1" commit_sha="$2" verdict="$3"
  python3 - "$WORK/receipt.tsv" "$WORK/receipt.json" "$tree_key" "$commit_sha" "$verdict" "$LEAN_SRC" "$MAIN_SRC" "$HELLO_SRC" <<'PY'
import csv, datetime, hashlib, json, os, platform, sys

tsv_path, json_path, tree_key, commit_sha, verdict, lean_src, main_src, hello_src = sys.argv[1:]

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

rows = []
with open(tsv_path, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for r in reader:
        r["bytes"] = int(r["bytes"])
        r["peak_rss_kb"] = int(r["peak_rss_kb"])
        r["exit_code"] = int(r["exit_code"])
        r["min_mem_avail_mib"] = int(r["min_mem_avail_mib"])
        r["aborted_low_ram"] = bool(int(r["aborted_low_ram"]))
        rows.append(r)

doc = {
    "schema": "sounio.CrossCompilerAttractorReceipt",
    "schema_version": 1,
    "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "host": platform.node(),
    "kernel": platform.release(),
    "git_commit": commit_sha,
    "tree_key": tree_key,
    "sources": {
        "lean_single": {"path": os.path.basename(lean_src), "sha256": sha256(lean_src), "bytes": os.path.getsize(lean_src)},
        "main": {"path": os.path.basename(main_src), "sha256": sha256(main_src), "bytes": os.path.getsize(main_src)},
        "hello": {"path": os.path.basename(hello_src), "sha256": sha256(hello_src), "bytes": os.path.getsize(hello_src)},
    },
    "verdict": verdict,
    "steps": rows,
}
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(doc, f, indent=2)
    f.write("\n")
PY
}

run_full() {
  _is_elf "$LS_BOOT" || { echo "FAIL: missing or non-ELF bootstrap compiler: $LS_BOOT" >&2; exit 1; }
  [[ -f "$LEAN_SRC" && -f "$MAIN_SRC" && -f "$HELLO_SRC" ]] || {
    echo "FAIL: missing required source files" >&2
    exit 1
  }

  _FULL_WORK_BASE="$WORK"
  _FULL_CREATED_BASE=0
  if [[ ! -e "$_FULL_WORK_BASE" ]]; then
    _FULL_CREATED_BASE=1
  elif [[ ! -d "$_FULL_WORK_BASE" ]]; then
    echo "FAIL: --work path exists and is not a directory: $_FULL_WORK_BASE" >&2
    exit 1
  fi
  mkdir -p "$_FULL_WORK_BASE"
  _FULL_RUN_WORK="$(mktemp -d "$_FULL_WORK_BASE/run.XXXXXX")"
  WORK="$_FULL_RUN_WORK"
  if [[ "${KEEP_WORK:-0}" == "1" ]]; then
    echo "[cross-attractor] KEEP_WORK=1: retaining run directory $WORK"
  else
    trap _cleanup_full_work EXIT
  fi
  if [[ "${SOUNIO_CROSS_ATTRACTOR_SELFTEST_RETURN0:-0}" == "1" ]]; then
    printf 'ok\n' > "$WORK/probe.txt"
    return 0
  fi

  # Never silently point at a foreign stdlib or write into the shared cache.
  export SOUNIO_STDLIB_PATH="$ROOT_DIR/stdlib"
  export SOUNIO_NV2_HANDLE_LOG2="${SOUNIO_NV2_HANDLE_LOG2:-28}"
  export SOUNIO_HOST_OS="$(uname -s)"
  export MADAROS_STACK_KB=0
  ulimit -s unlimited 2>/dev/null || ulimit -s 1572864 2>/dev/null || true
  ulimit -v unlimited 2>/dev/null || true

  local commit_sha="unavailable"
  commit_sha="$(git -C "$ROOT_DIR" rev-parse HEAD 2>/dev/null || echo unavailable)"
  local tree_key="unavailable"
  if [[ -f "$ROOT_DIR/scripts/dev/madaros-cache.sh" ]]; then
    # shellcheck source=../dev/madaros-cache.sh
    source "$ROOT_DIR/scripts/dev/madaros-cache.sh"
    tree_key="$(madaros_tree_key 2>/dev/null || echo unavailable)"
  fi

  printf 'label\tproducer_sha256\tartifact_sha256\tbytes\telapsed\tpeak_rss_kb\texit_code\tmin_mem_avail_mib\taborted_low_ram\n' > "$WORK/receipt.tsv"

  echo "[cross-attractor] full: work=$WORK commit=$commit_sha tree_key=$tree_key"

  # Route A: lean_single fixed point -> fresh current-source Madaros (madaros_A.elf)
  _run_guarded seed_A1 "$LS_BOOT" "$WORK/seed_A1.elf" "$SEED_TIMEOUT_S" 0 \
    "$LS_BOOT" "$LEAN_SRC" "$WORK/seed_A1.elf"
  _run_guarded seed_A2 "$WORK/seed_A1.elf" "$WORK/seed_A2.elf" "$SEED_TIMEOUT_S" 0 \
    "$WORK/seed_A1.elf" "$LEAN_SRC" "$WORK/seed_A2.elf"
  _run_guarded seed_A3 "$WORK/seed_A2.elf" "$WORK/seed_A3.elf" "$SEED_TIMEOUT_S" 0 \
    "$WORK/seed_A2.elf" "$LEAN_SRC" "$WORK/seed_A3.elf"

  cmp -s "$WORK/seed_A2.elf" "$WORK/seed_A3.elf" || {
    _emit_receipt_json "$tree_key" "$commit_sha" "DIVERGED_ROUTE_A_SEED"
    echo "FAIL: Route A lean_single did not reach fixed point (seed_A2 != seed_A3)" >&2
    exit 1
  }

  _run_guarded madaros_A "$WORK/seed_A2.elf" "$WORK/madaros_A.elf" "$MADAROS_TIMEOUT_S" 0 \
    env SOUC_BIN="$WORK/seed_A2.elf" SOUNIO_MADAROS_NOCACHE=1 SOUNIO_MADAROS_CACHE_READONLY=1 \
    bash "$ROOT_DIR/scripts/ci/build_modular_madaros.sh" "$WORK/madaros_A.elf"

  # Route B: madaros_A -> lean_single.sio -> ls_from_madaros -> seed_B1 -> seed_B2 -> madaros_B
  _run_guarded ls_from_madaros "$WORK/madaros_A.elf" "$WORK/ls_from_madaros.elf" "$MADAROS_TIMEOUT_S" 1 \
    env SOUNIO_NV2_SYMBOL_MAP="$WORK/ls_from_madaros.map" \
    "$WORK/madaros_A.elf" build "$LEAN_SRC" -o "$WORK/ls_from_madaros.elf"

  _run_guarded hello_probe "$WORK/ls_from_madaros.elf" "$WORK/hello_probe.elf" 120 0 \
    "$WORK/ls_from_madaros.elf" "$HELLO_SRC" "$WORK/hello_probe.elf"
  local hello_out
  hello_out="$(timeout 30 "$WORK/hello_probe.elf")"
  [[ "$hello_out" == "Hello, Sounio" ]] || {
    _emit_receipt_json "$tree_key" "$commit_sha" "FAILED_HELLO_PROBE"
    echo "FAIL: hello_probe printed '$hello_out', expected 'Hello, Sounio'" >&2
    exit 1
  }

  _run_guarded seed_B1 "$WORK/ls_from_madaros.elf" "$WORK/seed_B1.elf" "$SEED_TIMEOUT_S" 0 \
    "$WORK/ls_from_madaros.elf" "$LEAN_SRC" "$WORK/seed_B1.elf"
  _run_guarded seed_B2 "$WORK/seed_B1.elf" "$WORK/seed_B2.elf" "$SEED_TIMEOUT_S" 0 \
    "$WORK/seed_B1.elf" "$LEAN_SRC" "$WORK/seed_B2.elf"

  cmp -s "$WORK/seed_B1.elf" "$WORK/seed_A2.elf" || {
    _emit_receipt_json "$tree_key" "$commit_sha" "DIVERGED_SEED_B1_VS_A2"
    echo "FAIL: seed_B1 != seed_A2" >&2
    exit 1
  }
  cmp -s "$WORK/seed_B2.elf" "$WORK/seed_A2.elf" || {
    _emit_receipt_json "$tree_key" "$commit_sha" "DIVERGED_SEED_B2_VS_A2"
    echo "FAIL: seed_B2 != seed_A2" >&2
    exit 1
  }

  _run_guarded madaros_B "$WORK/seed_B1.elf" "$WORK/madaros_B.elf" "$MADAROS_TIMEOUT_S" 0 \
    env SOUC_BIN="$WORK/seed_B1.elf" SOUNIO_MADAROS_NOCACHE=1 SOUNIO_MADAROS_CACHE_READONLY=1 \
    bash "$ROOT_DIR/scripts/ci/build_modular_madaros.sh" "$WORK/madaros_B.elf"

  cmp -s "$WORK/madaros_A.elf" "$WORK/madaros_B.elf" || {
    _emit_receipt_json "$tree_key" "$commit_sha" "DIVERGED_MADAROS_B_VS_A"
    echo "FAIL: madaros_B != madaros_A" >&2
    exit 1
  }

  # Direct mutual cross-compile: ls_from_madaros -> main.sio -> madaros_direct
  # sdmc_v3_build.sh stamps 8 x 8-byte SMDC producer constants derived from the
  # producing seed binary's hash; every non-stamp byte (146,968,174 of 146,968,238)
  # must match madaros_A.elf byte for byte.
  _run_guarded madaros_direct "$WORK/ls_from_madaros.elf" "$WORK/madaros_direct.elf" "$MADAROS_TIMEOUT_S" 0 \
    env SOUC_BIN="$WORK/ls_from_madaros.elf" SOUNIO_MADAROS_NOCACHE=1 SOUNIO_MADAROS_CACHE_READONLY=1 \
    bash "$ROOT_DIR/scripts/ci/build_modular_madaros.sh" "$WORK/madaros_direct.elf"

  _verify_smdc_diff "$WORK/madaros_A.elf" "$WORK/madaros_direct.elf" "$WORK/madaros_A.elf.manifest" "$WORK/madaros_direct.elf.manifest" || {
    _emit_receipt_json "$tree_key" "$commit_sha" "DIVERGED_MADAROS_DIRECT_VS_A"
    echo "FAIL: madaros_direct differs from madaros_A outside SMDC v3 producer stamps" >&2
    exit 1
  }

  # Optional Route C: distinct prebuilt Madaros -> lean_single.sio -> seed_C1 == seed_A2
  if [[ "$INCLUDE_COMMITTED" -eq 1 ]] && _is_elf "$COMMITTED_MADAROS"; then
    _run_guarded ls_from_committed "$COMMITTED_MADAROS" "$WORK/ls_from_committed.elf" "$MADAROS_TIMEOUT_S" 1 \
      "$COMMITTED_MADAROS" build "$LEAN_SRC" -o "$WORK/ls_from_committed.elf"
    _run_guarded seed_C1 "$WORK/ls_from_committed.elf" "$WORK/seed_C1.elf" "$SEED_TIMEOUT_S" 0 \
      "$WORK/ls_from_committed.elf" "$LEAN_SRC" "$WORK/seed_C1.elf"
    cmp -s "$WORK/seed_C1.elf" "$WORK/seed_A2.elf" || {
      _emit_receipt_json "$tree_key" "$commit_sha" "DIVERGED_SEED_C1_VS_A2"
      echo "FAIL: seed_C1 != seed_A2" >&2
      exit 1
    }
  fi

  _emit_receipt_json "$tree_key" "$commit_sha" "CONVERGED"
  echo "[cross-attractor] full: receipt written to $WORK/receipt.tsv and $WORK/receipt.json"
  echo "CROSS_COMPILER_ATTRACTOR_FULL_OK"
}

case "$MODE" in
  fast) run_fast ;;
  full) run_full ;;
  selftest) run_selftest ;;
esac
