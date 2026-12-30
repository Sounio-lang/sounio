#!/usr/bin/env node
// Orchestration checks only: no proof statement or numerical implementation.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import assert from 'node:assert/strict';
const root=process.argv[2];
assert(root,'usage: lean_cache_contract.mjs REPO [--selftest]');
const w=fs.readFileSync(path.join(root,'.github/workflows/ci.yml'),'utf8');
// Each Lean-building job: its cache block, its exact-source key, and a pinned hash of
// everything else in the job (steps, conditions, commands).
const JOBS=[
 {id:'lean-proofs',next:'\n  bootstrap-proofs:',prefix:'lean-build-v1-',trees:'            formal/.lake\n            formal/lean4/.lake\n',
  inputs:['formal/**','!formal/**/.lake/**','scripts/ci/*lean*.sh','scripts/ci/epistemic_measure_correspondence_gate.sh','.github/workflows/ci.yml'],
  hash:'9c0464c6da025edc7bbcace6871006371eb8516e69580cfeb9af95d41f37ac77'},
 {id:'bootstrap-proofs',next:'\n  website:',prefix:'bootstrap-build-v1-',trees:'            formal/.lake\n',
  inputs:['formal/**','!formal/**/.lake/**','bootstrap/**','scripts/ci/*lean*.sh','.github/workflows/ci.yml'],
  hash:'4dcb61660361723ba9eb63cb8096b9e377a39314e11b831143e247102de678da'},
];
function checkJob(w,j) {
 const start=w.indexOf('  '+j.id+':\n'),end=w.indexOf(j.next,start);
 assert(start>=0&&end>start,j.id+' job missing');
 const job=w.slice(start,end);
 const a=job.indexOf('      # Toolchains and build products'),b=job.indexOf('      - name: Install elan',a);
 assert(a>=0&&b>a,j.id+': cache boundary missing');
 const cache=job.slice(a,b);
 assert(!cache.includes('restore-keys:'),'cross-source fallback forbidden');
 assert(!cache.includes('if:'),'cache restore must not condition proof execution');
 assert(cache.includes('key: lean-elan-v2-')&&cache.includes("hashFiles('formal/lean-toolchain', 'formal/lean4/lean-toolchain')"),'both toolchain identities required');
 assert(cache.includes('path: ~/.elan\n'),'toolchain cache must be separate');
 assert(cache.includes('          path: |\n'+j.trees+'          key: '),j.id+': build trees changed');
 const key=cache.split('\n').find(l=>l.includes('key: '+j.prefix));
 for(const input of j.inputs) assert(key?.includes("'"+input+"'"),j.id+': missing key input: '+input);
 assert(key.includes('runner.os')&&key.includes('runner.arch'),'platform identity required');
 const baseline=job.slice(0,a)+job.slice(b);
 assert.equal(crypto.createHash('sha256').update(baseline).digest('hex'),j.hash,j.id+': mandatory proof gates, builds, conditions, or audit commands changed');
}
function check(w) {
 for(const j of JOBS) checkJob(w,j);
 const fast=
w.slice(w.indexOf('  fast-checks:\n'),w.indexOf('\n  contracts-core:'));
 assert(fast.includes('run: node scripts/ci/lean_cache_contract.mjs "$GITHUB_WORKSPACE" --selftest'),'contract must run in Fast Checks');
}
check(w);
if(process.argv.includes('--selftest')) {
 const mutations=[
  s=>s.replaceAll("'formal/lean-toolchain', 'formal/lean4/lean-toolchain'","'formal/lean4/lean-toolchain'"),
  s=>s.replace("'formal/**', ",''),
  s=>s.replace('            formal/.lake\n',''),
  s=>s.replace('key: lean-build-v1-','restore-keys: lean-build-v1-\n          key: lean-build-v1-'),
  s=>s.replace('key: bootstrap-build-v1-','restore-keys: bootstrap-build-v1-\n          key: bootstrap-build-v1-'),
  s=>s.replace(", 'bootstrap/**'",''),
  s=>s.replace("    if: needs.impact.outputs.bootstrap == 'true' || needs.impact.outputs.full == 'true'\n","    if: needs.impact.outputs.full == 'true'\n"),
  s=>s.replace('run: bash scripts/ci/lean_axiom_report.sh --bootstrap','run: echo skipped'),
  s=>s.replace('for ax in ← collectAxioms name do','for ax in (#[] : Array Name) do'),
  s=>s.replace('[`propext, `Classical.choice, `Quot.sound].contains ax','[`propext, `Classical.choice, `Quot.sound, `Lean.trustCompiler].contains ax'),
  s=>s.replace('run: bash scripts/ci/lean_axiom_report.sh\n','run: echo skipped\n'),
  s=>s.replace('      - name: Build all default-target proof modules\n','      - name: Build all default-target proof modules\n        if: false\n'),
  s=>s.replace('run: bash scripts/ci/antigarbling_fusion_lean_gate.sh','run: echo skipped'),
  s=>s.replace('run: bash scripts/ci/binary32_det_silicon_gate.sh','run: echo skipped'),
  s=>s.replace('run: bash scripts/ci/check_conditional_evidence.sh','run: echo skipped'),
  s=>s.replace('run: bash scripts/ci/robust_many_gate.sh','run: echo skipped'),
  s=>s.replace('          lake build\n','          true\n'),
  s=>s.replace('          lake build Bootstrap x86run\n','          true\n'),
  s=>s.replace('          lake build Bootstrap x86run\n','          lake build Bootstrap\n'),
  s=>s.replace('run: bash bootstrap/model/sporos_diff.sh 500','run: echo skipped'),
  s=>s.replace('run: sh bootstrap/model/sporos_provlen_gate.sh 500','run: echo skipped'),
  s=>s.replace('          sh bootstrap/model/sporos_vm_gate.sh 1000\n','          true\n'),
  s=>s.replace('run: bash bootstrap/model/x86int_diff_gate.sh 200000 1','run: echo skipped'),
  s=>s.replace('run: bash bootstrap/model/x86env_diff_gate.sh 2000 1','run: echo skipped'),
  s=>s.replace('run: bash bootstrap/model/x86dec_fuzz_gate.sh 5000 100000 1','run: echo skipped'),
  s=>s.replace('run: bash bootstrap/model/tmr_fault_gate.sh 20000 1','run: echo skipped'),
  s=>s.replace('run: bash bootstrap/model/spr1_check_gate.sh 2000 0','run: echo skipped'),
  s=>s.replace('          sh bootstrap/model/l1_0_diff.sh 1 400 1500\n','          true\n'),
  s=>s.replace('          sh bootstrap/model/l1_0_diff.sh --selftest\n','          true\n'),
  s=>s.replace('run: bash bootstrap/model/x86uni_diff_gate.sh','run: echo skipped'),
  s=>s.replace('run: bash bootstrap/model/x86vm_diff_gate.sh','run: echo skipped'),
  s=>s.replace('run: bash bootstrap/model/aarch64_phys_gate.sh --selftest','run: echo skipped'),
  s=>s.replace('          python3 -u bootstrap/model/l1_diff.py\n','          true\n'),
  s=>s.replace('          bash bootstrap/model/l2_diff.sh --no-lean-single\n','          bash bootstrap/model/l2_diff.sh\n'),
  s=>s.replace('bash bootstrap/model/l2_ddc.sh verify','true # omit DDC'),
  s=>s.replace('run: bash bootstrap/model/root_c_seed_gate.sh','run: echo skipped'),
  s=>s.replace('run: bash bootstrap/model/tmr_burst_straddle_gate.sh 3400 20000 1','run: echo skipped'),
  s=>s.replace('          SC_LINT_REQUIRE_4WAY=1 SKIP_DOCS_REGISTRY=1 bash scripts/ci/sounio_year1_anniversary_gate.sh\n','          true\n'),
  s=>s.replace('SC_LINT_REQUIRE_4WAY=1 ',''),
 ];
 for(const mutate of mutations) { const bad=mutate(w);assert.notEqual(bad,w,'mutation missed target');assert.throws(()=>check(bad),'unsafe mutation accepted'); }
 console.log('PASS: negative controls reject stale keys, omitted builds/audits and conditional proof skips');
}
console.log('PASS: exact-source Lean cache and unchanged mandatory proof gates');
