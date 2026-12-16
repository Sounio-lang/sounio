#!/usr/bin/env bash
# adr050_pure_kernel_tcb_gate.sh -- ADR-050 pure-kernel Lean 4 TCB ratchet & fail-closed gate.
#
# Verifies:
#   1. Multi-line `#print axioms` allowlist parser selftest (5 negative controls + 2 positive).
#   2. `node scripts/ci/axiom_inventory_source.mjs --selftest`.
#   3. `bash scripts/dev/gen_axiom_inventory.sh --check`.
#   4. 0 `sorry`, 0 `axiom` declarations across all tracked `formal/**/*.lean`.
#   5. 0 `native_decide` across 100% of primary `formal/` (`formal/*.lean` + `formal/{Bootstrap,Sporos,Scheduler}/*.lean`).
#   6. Monotone ratchet ceiling (`<= 463`, down from baseline `759`) on `formal/lean4/`.
#   7. Optional `--verify-lean-module`: builds `SCPureKernelTCB` and audits all 13 headline theorems.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RATCHET_CEILING=463
VERIFY_LEAN=0

while (($#)); do
  case "$1" in
    --verify-lean-module) VERIFY_LEAN=1 ;;
    *) echo "usage: $0 [--verify-lean-module]" >&2; exit 2 ;;
  esac
  shift
done

cd "$REPO_ROOT"

python3 - <<'PY'
import re
import sys

ALLOWED = {"propext", "Classical.choice", "Quot.sound"}

def check_axiom_report(text: str):
    lines = text.splitlines()
    parsed = 0
    bad = []
    i = 0
    while i < len(lines):
        m_none = re.match(r"^'([^']+)' does not depend on any axioms", lines[i])
        if m_none:
            parsed += 1
            i += 1
            continue
        m_dep = re.match(r"^'([^']+)' depends on axioms: \[(.*)$", lines[i])
        if m_dep:
            thm = m_dep.group(1)
            buf = m_dep.group(2)
            while "]" not in buf and i + 1 < len(lines):
                i += 1
                buf += " " + lines[i]
            if "]" not in buf:
                return parsed, [(thm, ["UNTERMINATED"])]
            axs = [a.strip() for a in buf.split("]", 1)[0].split(",") if a.strip()]
            disallowed = [a for a in axs if a not in ALLOWED]
            if disallowed:
                bad.append((thm, disallowed))
            parsed += 1
        i += 1
    return parsed, bad

# 5 negative controls (must reject) + 2 positive controls (must accept)
neg_cases = [
    ("sorryAx", "'T.bad1' depends on axioms: [propext, sorryAx]"),
    ("single-line native_decide", "'T.bad2' depends on axioms: [propext, Sounio.Foo._native.native_decide.ax_1_1]"),
    ("multi-line wrapped native_decide", "'T.bad3' depends on axioms: [propext,\n Sounio.OctonionAlgebra.oct_norm_multiplicative._native.native_decide.ax_1_8]"),
    ("ofReduceBool/trustCompiler", "'T.bad4' depends on axioms: [Lean.ofReduceBool, Lean.trustCompiler]"),
    ("custom domain axiom", "'T.bad5' depends on axioms: [Sounio.Domain.customAx]"),
]
for label, payload in neg_cases:
    parsed, bad = check_axiom_report(payload)
    assert parsed == 1 and len(bad) == 1, f"negative control missed: {label}"

pos_cases = [
    "'T.ok1' does not depend on any axioms",
    "'T.ok2' depends on axioms: [propext, Classical.choice, Quot.sound]",
]
for payload in pos_cases:
    parsed, bad = check_axiom_report(payload)
    assert parsed == 1 and len(bad) == 0, f"positive control failed: {payload}"

print("PASS: adr050 parser selftest controls=7 (neg=5, pos=2)")
PY

node scripts/ci/axiom_inventory_source.mjs --selftest
bash scripts/dev/gen_axiom_inventory.sh --check

node - "$REPO_ROOT" "$RATCHET_CEILING" <<'NODE'
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';

const root = process.argv[2];
const ceiling = Number(process.argv[3]);

function strip(source) {
  const src = Array.from(source.replace(/\r\n?/g, '\n'));
  const out = [];
  let i = 0, depth = 0, inString = false;
  while (i < src.length) {
    const c = src[i], next = src[i + 1] ?? '';
    if (depth > 0) {
      if (c === '/' && next === '-') { depth++; out.push('  '); i += 2; }
      else if (c === '-' && next === '/') { depth--; out.push('  '); i += 2; }
      else { out.push(c === '\n' ? '\n' : ' '); i++; }
    } else if (inString) {
      if (c === '\\' && i + 1 < src.length) {
        out.push(next === '\n' ? '\n' : ' ', ' '); i += 2;
      } else if (c === '"') { inString = false; out.push('"'); i++; }
      else { out.push(c === '\n' ? '\n' : ' '); i++; }
    } else if (c === '/' && next === '-') { depth = 1; out.push('  '); i += 2; }
    else if (c === '-' && next === '-') {
      while (i < src.length && src[i] !== '\n') { out.push(' '); i++; }
    } else if (c === '"') { inString = true; out.push('"'); i++; }
    else { out.push(c); i++; }
  }
  return out.join('');
}

const ws = '[\\u0009-\\u000d\\u001c-\\u0020\\u0085\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000]';
const axiomRe = new RegExp('^' + ws + '*(?:(?:private|protected|noncomputable|unsafe)' + ws + '+)*axiom' + ws + '+([^' + ws.slice(1, -1) + ':({\\[]+)', 'u');
const wordRe = name => new RegExp('(?<![\\p{L}\\p{N}_])' + name + '(?![\\p{L}\\p{N}_])', 'gu');

const tracked = execFileSync('git', ['-C', root, 'ls-files', '-z', '--', 'formal/*.lean', 'formal/**/*.lean'])
  .toString('utf8')
  .split('\0')
  .filter(f => f && !f.startsWith('formal/lake/packages/') && !f.includes('/.lake/'));

let sorryCount = 0;
let axiomCount = 0;
let primaryNd = 0;
let lean4Nd = 0;
const primaryOffenders = [];

for (const rel of tracked) {
  const code = strip(fs.readFileSync(path.join(root, rel), 'utf8'));
  sorryCount += [...code.matchAll(wordRe('sorry'))].length;
  for (const line of code.split('\n')) {
    if (axiomRe.test(line)) axiomCount++;
  }
  const nd = [...code.matchAll(wordRe('native_decide'))].length;
  if (rel.startsWith('formal/lean4/')) {
    lean4Nd += nd;
  } else {
    primaryNd += nd;
    if (nd > 0) primaryOffenders.push([rel, nd]);
  }
}

assert.equal(sorryCount, 0, `expected 0 sorry, got ${sorryCount}`);
assert.equal(axiomCount, 0, `expected 0 axiom declarations, got ${axiomCount}`);
assert.equal(primaryNd, 0, `expected 0 native_decide in primary formal/, found: ${JSON.stringify(primaryOffenders)}`);
assert(lean4Nd <= ceiling, `formal/lean4/ native_decide ${lean4Nd} exceeds ratchet ceiling ${ceiling}`);
console.log(`PASS: tracked=${tracked.length} sorry=0 axioms=0 primary_formal_nd=0 lean4_nd=${lean4Nd}<=${ceiling}`);
NODE

if ((VERIFY_LEAN)); then
  if [[ -d "${HOME}/.elan/bin" ]]; then export PATH="${HOME}/.elan/bin:${PATH}"; fi
  command -v lake >/dev/null 2>&1 || { echo "FAIL: lake not found for --verify-lean-module" >&2; exit 1; }
  echo "== formal: lake build SCPureKernelTCB"
  (cd "$REPO_ROOT/formal" && lake build SCPureKernelTCB)
  TMP_PRINT="$(mktemp)"
  TMP_OUT="$(mktemp)"
  trap 'rm -f "$TMP_PRINT" "$TMP_OUT"' EXIT
  cat >"$TMP_PRINT" <<'EOF'
import SCPureKernelTCB
#print axioms Sounio.SCPureKernelTCB.ofRank_tcbRank
#print axioms Sounio.SCPureKernelTCB.tcbJoin_comm
#print axioms Sounio.SCPureKernelTCB.tcbJoin_assoc
#print axioms Sounio.SCPureKernelTCB.tcbJoin_idem
#print axioms Sounio.SCPureKernelTCB.tcbJoin_pureKernel_left
#print axioms Sounio.SCPureKernelTCB.tcb_transitive_taint
#print axioms Sounio.SCPureKernelTCB.pureKernelFootprintGate_sound_complete
#print axioms Sounio.SCPureKernelTCB.pureKernelFootprintGate_rejects_nonstandard
#print axioms Sounio.SCPureKernelTCB.monomial_double_sum_collapse
#print axioms Sounio.SCPureKernelTCB.monomial_associator_closed_form
#print axioms Sounio.SCPureKernelTCB.ieee64_qnan_bypasses_negated_gt
#print axioms Sounio.SCPureKernelTCB.ieee64_fail_closed_gate_rejects_nonfinite
#print axioms Sounio.SCPureKernelTCB.ieee64_fail_closed_gate_iff
EOF
  (cd "$REPO_ROOT/formal" && lake env lean "$TMP_PRINT") >"$TMP_OUT"
  python3 - "$TMP_OUT" <<'PY'
import re, sys
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}
lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
parsed, bad, i = 0, [], 0
while i < len(lines):
    if re.match(r"^'([^']+)' does not depend on any axioms", lines[i]):
        parsed += 1; i += 1; continue
    m = re.match(r"^'([^']+)' depends on axioms: \[(.*)$", lines[i])
    if m:
        thm, buf = m.group(1), m.group(2)
        while "]" not in buf and i + 1 < len(lines):
            i += 1; buf += " " + lines[i]
        axs = [a.strip() for a in buf.split("]", 1)[0].split(",") if a.strip()]
        dis = [a for a in axs if a not in ALLOWED]
        if dis: bad.append((thm, dis))
        parsed += 1
    i += 1
assert parsed == 13 and len(bad) == 0, f"SCPureKernelTCB audit failed: parsed={parsed} bad={bad}"
print(f"PASS: SCPureKernelTCB audited theorems={parsed} bad=0")
PY
fi
