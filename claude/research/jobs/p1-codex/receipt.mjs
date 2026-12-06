import fs from 'node:fs';
import path from 'node:path';
const base = '/var/lib/cephfs-slurm/training/claude/p1-codex';
const E = path.join(base, 'evidence');
const read = (f) => fs.existsSync(f) ? fs.readFileSync(f, 'utf8').trimEnd() : '';
const lines = f => read(f).split('\n').filter(Boolean);
const ev = f => path.join(E, f);
const id = f => read(ev(f));
const acc = lines(ev('accounting.tsv')).map(l => l.split('|'));
const jobs = acc.filter(x => /^\d+$/.test(x[0]));
const job = n => jobs.find(x => x[0] === String(n));
const scopes = new Map();
function scope(e, label, build, mode) {
  scopes.set(String(e), {e:String(e), label, build, mode, jobs:[]});
}
scope(34385,'Sporos labels module and imports',34379,'pilot');
scope(34387,'Two soundness targets',34379,'target');
scopes.get('34385').jobs.push('34389','34406');
scopes.get('34387').jobs.push('34391','34408',...['guard-control-job','nanoda-literal-job'].map(id).filter(Boolean));
for (const l of lines(ev('pipeline.txt'))) {
  const [pkg,b,mode,task,j] = l.split(' ');
  if (task === 'export') scope(j,pkg,b,mode);
  else [...scopes.values()].findLast(x => x.label===pkg && x.build===b && x.mode===mode)?.jobs.push(j);
}
for (const l of lines(ev('repeat-checks.txt'))) {
  const [e,j] = l.split(' ');
  scopes.get(e)?.jobs.push(j);
}
const observerJobs = [[ '34387','34410'], ['34387',id('ops-control-job')], ...lines(ev('observers.txt')).map(x=>x.split(' ').slice(0,2))];
const seed = [...scopes.values()].find(x => x.mode==='seed');
if (seed && id('paired-seed-job')) seed.jobs.push(id('paired-seed-job'));
if (seed && id('guard-seed-job')) seed.jobs.push(id('guard-seed-job'));
if (seed && id('guard-aux-job')) seed.jobs.push(id('guard-aux-job'));
if (seed && id('guard-fuel-job')) seed.jobs.push(id('guard-fuel-job'));
const out = [];
const p = s => out.push(s,'');
const table = (headers,rows) => {
  out.push('| '+headers.join(' | ')+' |', '|'+headers.map(()=> '---').join('|')+'|');
  if (!rows.length) rows = [headers.map((_,i)=>i===0?'Awaiting measurement':'—')];
  for (const r of rows) out.push('| '+r.map(x=>String(x??'—').replaceAll('|','\\|')).join(' | ')+' |');
  out.push('');
};
const code = s => '`'+s+'`';
const unique = a => [...new Set(a)];
const rows = [], kindRows = [], axRows = [], anomal = [], metrics = [], builds = [];
const ranks = {k1:new Map(),k2:new Map(),k3:new Map()};
const opsRows = [];
const coveredOps=new Map();
const families = [];
const checks = (j) => lines(ev('check-'+j+'/times.tsv')).map(l => {
  const [arm,rc,wall,rss] = l.split('\t');
  const step = acc.find(x => x[0].startsWith(j+'.') && x[1] === 'p1-'+arm);
  return {arm,rc:Number(rc),wall:Number(wall),rss:Number(rss),sacct:step?.[6]||'—',j,node:job(j)?.[7]||id('check-'+j+'/hostname')};
});
const kind = ['def','thm','inductive','ctor','rec','quot','opaque','axiom'];
const shardedPackages=new Set([...scopes.values()].filter(s=>s.mode.startsWith('shard-')).map(s=>s.label));
const primary=s=>s.mode.startsWith('shard-')||(s.mode==='all'&&!shardedPackages.has(s.label));
for (const [pkg,j,expect] of [['formal','34375',5],['lean4','34376',171],['omega_mathlib','34381',6]]) {
  const rs=lines(ev(pkg+'-'+j+'/build.tsv')).map(l=>l.split('\t'));
  builds.push([pkg,j,job(j)?.[7],rs.filter(x=>x[1]==='0').length+'/'+expect,rs.filter(x=>x[1]!=='0').map(x=>x.join(' rc ')).join(', ')||'—',job(j)?.[4]]);
}
for (const s of scopes.values()) {
  const dir=ev('export-'+s.e), digest=read(path.join(dir,'SHA256SUMS')).split(' ')[0];
  const ms=s.jobs.flatMap(checks);
  s.ms=ms;
  s.sha=digest;
  s.bytes=Number(read(path.join(dir,'bytes')).split(' ')[0])||0;
  const mods=lines(path.join(dir,'modules.txt')).length;
  rows.push([s.label+' / '+s.mode,s.e,mods||'—',s.bytes||'—',digest?code(digest):job(s.e)?.[4]||'—']);
  for(const m of ms.filter(x=>/^k[123]($|-)/.test(x.arm))) {
    metrics.push([s.e,m.arm,m.j,m.node,m.rc,m.wall.toFixed(2),m.rss,m.sacct]);
  }
  const pid=ms.find(m=>m.arm==='profile' && m.rc===0)?.j;
  if (!pid) continue;
  const data=lines(ev('check-'+pid+'/rows.tsv')).slice(1).map(l=>l.split('\t'));
  const own=data.filter(x=>x[0]!=='(dependency)');
  if (primary(s)) {
    for (const x of own.filter(x=>x[5]==='true'||+x[6]>0)) families.push([s.label,s.e,x[0],x[2],x[5],x[6]]);
  }
  const ownNames=new Set(own.map(x=>x[2]));
  const pp=lines(ev('check-'+pid+'/profile.log')).find(x=>x.startsWith('parsed '));
  s.total=data.length; s.owned=own.length;
  for (const [label,a] of [['project',own],['dependency',data.filter(x=>x[0]==='(dependency)')]]) {
    kindRows.push([s.e,label,a.length,...kind.map(k=>a.filter(x=>x[1]===k).length),a.filter(x=>x[5]==='true').length,a.filter(x=>+x[6]>0).length,a.filter(x=>x[3]==='true').length,a.filter(x=>x[4]==='true').length,a.filter(x=>x[7]==='true'||x[8]==='true').length]);
  }
  if (primary(s) || s.mode==='pilot') {
    const invMissing=lines(ev('check-'+pid+'/profile.log')).filter(x=>x.startsWith('inventory-only\t'));
    if(invMissing.length) anomal.push('Export '+s.e+' has '+invMissing.length+' missing inventory names. First '+code(invMissing[0])+'.');
  }
  for (const l of lines(ev('check-'+pid+'/axioms.tsv'))) {
    const [n,ax]=l.split('\t');
    axRows.push([s.e,code(n),code(ax),unique(ms.filter(m=>/^k[123]$/.test(m.arm)&&m.rc===0).map(m=>m.arm)).join(', ')||'—']);
  }
  const k2=ms.find(m=>m.arm==='k2'&&m.rc!==0);
  if (k2) {
    const msg=lines(ev('check-'+k2.j+'/k2.log')).filter(x=>!x.startsWith('[')&&!x.startsWith('srun:')&&x.trim())[0]||'no checker message';
    const offender=data.find(x=>x[7]==='true'||x[8]==='true');
    anomal.push('Export '+s.e+', job '+k2.j+', k2 rc '+k2.rc+'. '+(msg.includes('not supported')&&offender?'First unsupported declaration '+code(offender[2])+' in export order. ':'')+code(msg.slice(0,260))+'.');
  }
  // Prefer the full package over overlapping control runs, then the logical supplement.
  const priority=primary(s)?4:s.mode.startsWith('safe')?3:s.mode==='pilot'?2:1;
  const owners=new Map(own.map(x=>[x[2],x[0]]));
  for (const [eid,j] of observerJobs.filter(x=>x[0]===s.e && x[1])) {
    for (const m of checks(j)) {
      if (m.arm==='ops' && m.rc===0) {
        const flags=lines(ev('check-'+j+'/ops.log')).filter(l=>l.startsWith('P1OPS\t')).map(l=>l.split('\t')).map(x=>[+x[1],x[2].slice(1,-1)]);
        const projectFlags=flags.filter(x=>ownNames.has(x[1]) || x[1].split(', ').some(n=>ownNames.has(n)));
        opsRows.push([eid,j,flags.length,projectFlags.length,projectFlags.filter(x=>x[0]&1).length,projectFlags.filter(x=>x[0]&2).length,projectFlags.filter(x=>x[0]===3).length]);
        if(primary(s)) coveredOps.set(eid,projectFlags);
      }
      if (!m.arm.startsWith('timed-')) continue;
      const k=m.arm.slice(6);
      let log=read(ev('check-'+j+'/'+m.arm+'.log'));
      if(k==='k2') {
        // Rust writes its verdict directly; buffered C timing output can straddle it.
        // Remove only the two exact, observed stock verdicts for this record count.
        for(const verdict of ['no errors','no typechecker errors, 1 pretty printer errors: [\n    "Unable to print axioms",\n]'])
          log=log.replace('Checked '+data.length+' declarations with '+verdict+'\n','');
      }
      const ts=log.split('\n').filter(l=>l.startsWith('P1TIME\t')).map(l=>l.split('\t'));
      if(k==='k2' && ((m.rc===0&&ts.length!==data.length) || ts.length>data.length || ts.some((x,i)=>x.length!==3||!/^\d+$/.test(x[1])||+x[2]!==i+1))) {anomal.push('Timing ordinal mismatch in job '+j+'. Omitted k2 ranking.'); continue;}
      for (const [_,ns,name] of ts) {
        const n=k==='k2'?data[Number(name)-1][2]:name.slice(1,-1);
        if (!ownNames.has(n)&&!n.split(', ').some(a=>ownNames.has(a))) continue;
        const module=owners.get(n)||owners.get(n.split(', ')[0]);
        const key=module+'\0'+n;
        const known=ranks[k].get(key);
        if (!known || priority>known.priority) ranks[k].set(key,{n,module,ns:+ns,j,eid,priority});
      }
    }
  }
}
const done=process.argv.includes('--final');
p('# P1 independent-kernel receipt, Codex lane');
p((done?'Final evidence snapshot':'Interim evidence snapshot')+' at '+new Date().toISOString()+'. The experiment measures the Sounio corpus at '+code('5ba5dbccbf863466f07e24238a93e1840b8ec7c8')+'. The CephFS evidence directory is '+code(E)+'.');
p('**Complete-corpus status: BLOCKED.** Of 171 registered targets in formal/lean4, 156 built. The other two packages built all five root-package libraries and all six Omega root modules. The measured coverage counts every declaration owned by a module present in those successful build outputs.');
p('## Scope and provenance');
p('The fetched main advanced from 8f11e8f485cb078c869f09fbeb20728660ef5bf8 during setup. Both revisions have identical formal/ trees and bootstrap/model/sporos_vm blobs. The preregistration records both pins. The archive embedded in build jobs has SHA-256 96e4dde3bd7ee0db3cc89cd4c349ba79403c645148d91cf59c39f614586735a0. The source tree declares 5 + 171 + 1 Lake libraries. The Omega denominator below is its six declared root modules. Its repository toolchain is v4.29.0-rc2 with an unpinned Mathlib. The compatibility run used v4.33.0 and Mathlib db584cd6d46c92f209a44c0f1c829460d327499d with its dependency manifest and official cache.');
table(['Package','Build job','Node','Built / expected','Failed targets','Slurm state'],builds);
if(read(ev('lean4-failure-roots.tsv'))) {
  const failures=lines(ev('lean4-failure-roots.tsv')).map(x=>x.split('\t'));
  p('The pinned tree lacks the registered source file for '+failures.filter(x=>x[1]==='missing').length+' failed roots. Present-source failures include SounioMultiquadFaithful.lean:148:56, where the rewrite in SounioSqrt.RealCauchyField.evalNum_faithful_on_support fails to match mulR ?x oneR. The same error occurs while building DeGreyChi5Vitrine and SounioDeGreyChi5Param. Per-target logs and tree membership are in evidence/lean4-34376 and evidence/lean4-failure-roots.tsv. The README’s reproducer for SounioDeGreyChi529Exact is also absent from this commit.');
}
p('All jobs used cpu-hpc/normal, both requested node exclusions, a private HOME, worker-local /tmp and at most 90 GiB. Each submission had a test-only admission request. Accounting for every job and result marker is in evidence/accounting.tsv. Result-marker steps have negligible RSS. Kernel MaxRSS below comes from the work step. GNU time reports the command high-water mark in KiB. A missing sampled MaxRSS is printed as a dash.');
const combined=id('consolidated-job');
if(combined) {
  const snapshot=lines(ev('coordinator-queue-before.tsv')).slice(1).map(l=>l.split('|'));
  p('At the coordinator’s queue audit, '+snapshot.filter(x=>x[2]==='PENDING').length+' lane jobs were pending. No job was cancelled in response to that audit. The running IDs were '+snapshot.filter(x=>x[2]==='RUNNING').map(x=>x[0]).sort().join(', ')+'. Consolidated job '+combined+' uses eight CPUs and 4 GiB for parallel verification after those seven results. Its Slurm state is '+(job(combined)?.[4]||'unavailable')+'. The verified arm records are in evidence/consolidated-'+combined+'/summary.tsv.');
}
p('## Measurement instruments');
const digests = Object.fromEntries([...lines(ev('tool-digests.sha256')),...lines(ev('coverage-tools.sha256'))].map(l=>{const [hash,file]=l.split(/\s+/); return [path.basename(file),hash];}));
table(['Instrument','Repository','Commit','Executable SHA-256'],[
 ['lean4export v4.33.0','https://github.com/leanprover/lean4export','15f6055e299ad5b89345e533cc2192f4cc00f659',digests.lean4export],
 ['k1, official C++ kernel v4.33.0','https://github.com/leanprover/lean4','d8b18978322de05a8f3dba51ef03cf5461676c17',digests.kernel],
 ['k2, nanoda v0.4.33','https://github.com/ammkrn/nanoda_lib','7aa17cf6d5aca6a298db935f5a317076db2d1e25',digests.nanoda_bin],
 ['k3, lean4lean arena-v4.33.0','https://github.com/digama0/lean4lean','f38a4509971938efcad3474120b64c9b54dcde88',digests['lean4lean-ndjson']],
 ['Project-root export driver','This lane, using pinned Export.dumpConstant','see CorpusExport.lean',digests.corpusExport],
 ['Module-owned export driver','This lane, using pinned Export.dumpConstant','see OwnedRoots.lean',digests.ownedExport],
 ['Import group construction','This lane','see Layout.lean',digests.layout],
 ['Raw module audit','This lane','see AuditModules.lean',digests['audit-modules']],
 ['Checked-environment axiom query','This lane, using both replay results','see CheckedAxioms.lean',digests.checkedAxioms],
 ['Profile reader','This lane, using pinned Export.parseStream','see Profile.lean',digests.profile],
]);
p('k1 uses the lean-kernel-arena NDJSON front end at 4f92109362d047acc868109cd1f2b4df491e7971 with the stable toolchain and stable export reader. It calls Lean.Environment.replay in an empty environment. k3 uses --import to replay the same bytes. k2 uses one worker, both literal extensions, and admits every explicitly declared axiom to measure kernel acceptance. A separate dependency traversal measures theorem assumptions. On the first successful k2 pilot its optional pretty printer lacked an output destination after the type checks completed. Supplemental instrument hashes are in evidence/supplemental.sha256.');
p('## Exports');
p('The full export enumerates constants owned by imported project modules, including internal names and unsafe and partial declarations, then exports their transitive dependencies. The sidecar inventory uses tagged numeric/string name components. Logical supplements omit unsafe and partial roots. Target exports traverse only the named proof roots. Sizes are uncompressed NDJSON bytes. Supplementary streams overlap the full exports.');
table(['Scope','Export job','Modules loaded as roots','Bytes','SHA-256 or state'],rows);
const readback=id('readback-job');
if(readback && job(readback)?.[4]==='COMPLETED') p('Independent Slurm readback '+readback+' rehashed '+lines(ev('readback-'+readback+'.tsv')).length+' staged streams and checked their file sizes. The complete SHA-256 manifest, including all single-root and control exports, is in evidence/readback-'+readback+'.tsv.');
const reference=id('owned-reference-job');
if(reference) {
  const a=read(ev('export-'+reference+'/SHA256SUMS')), b=read(ev('export-34393/SHA256SUMS'));
  p('The module-owned exporter looks up the original ConstantInfo in the owning .olean before serializing. This preserves different proof bodies with the same global name. Its independent Omega calibration, job '+reference+', '+(a&&a===b?'produced the same SHA-256 as the ordinary exporter in job 34393.':'has no verified byte-equivalence result.')+' The assignment and collision list for each package are in the layout job directories.');
}
table(['Package snapshot','Pass','Layout job','State','Owner modules in each group'],lines(ev('layouts.txt')).map(l=>{const [pkg,phase,j]=l.split(' ');return [pkg,phase,j,job(j)?.[4],lines(ev('layout-'+j+'/layout.tsv')).filter(x=>x.startsWith('GROUP\t')).map(x=>x.split('\t')[2]).join(', ')||'—'];}));
const audits=lines(ev('audits.txt')).map(l=>{
  const [e,j]=l.split(' ');
  const raw=lines(ev('audit-'+j+'.tsv'));
  const summary=raw.find(x=>x.startsWith('TOTAL\t'))?.split('\t').slice(1).join(', ');
  return [e,j,job(j)?.[4]||'—',summary||'—'];
});
p('An independent coverage pass reads each module’s most-private .olean section and compares every recorded constant name and owner against the export inventory. The export profile in turn checks the inventory against the decoded NDJSON.');
table(['Export','Audit job','State','Raw module-to-inventory result'],audits);
if(lines(ev('shared-streams.txt')).length) {
  p('The following logical supplements have the same SHA-256 and module manifest as their primary export. Their queued duplicate checks were withdrawn. The stock checker and timing results belong to the primary stream.');
  table(['Primary export','Equivalent supplement','Withdrawn job','SHA-256'],lines(ev('shared-streams.txt')).map(l=>l.split(' ')));
}
const full=[...scopes.values()].filter(primary);
p('Primary export bytes staged: '+full.reduce((n,s)=>n+s.bytes,0).toLocaleString('en-US')+' across '+full.filter(s=>s.bytes).length+' of '+full.length+' planned primary streams. This sums stored bytes, including repeated imported dependencies. When two modules define the same global name, independent import-compatible groups preserve their different declarations. In that case the shard exports supply the package measurement.');
const totals=kindRows.filter(r=>r[1]==='project' && full.some(x=>x.e===r[0]));
if(totals.length) table(['Available primary project inventory','Total',...kind,'Mutual','Nested','Nat','String','Unsafe/partial'],[['Sum over measured primary owner sets',...totals[0].slice(2).map((_,i)=>totals.reduce((n,r)=>n+r[i+2],0))]]);
p('## Replay and memory');
table(['Export','Kernel','Job','Node','rc','Wall s','GNU KiB','Slurm MaxRSS'],metrics);
table(['Primary package','Kernel','Streams accepted / staged','Sum of successful wall s','Max successful GNU KiB'],unique(full.map(s=>s.label)).flatMap(pkg=>{
  const ss=full.filter(s=>s.label===pkg);
  return ['k1','k2','k3'].map(k=>{
    const m=ss.map(s=>s.ms.find(x=>x.arm===k&&x.rc===0)).filter(Boolean);
    return [pkg,k,m.length+'/'+ss.length,m.length?m.reduce((v,x)=>v+x.wall,0).toFixed(2):'—',m.length?Math.max(...m.map(x=>x.rss)):'—'];
  });
}));
p('The sums count wall time for completed, successful invocations, including each repeated dependency check. The k1 and k3 drivers skip unsafe and partial declarations even when the stream returns zero.');
p('Build accounting for the five formal/ targets is below. Stage-1 and seed build times include only dependencies still needed when their Lake step started.');
table(['Job step','Library','State','Elapsed s','Slurm MaxRSS'],acc.filter(x=>x[0].startsWith('34375.')&&x[1].startsWith('build-')).map(x=>[x[0],x[1].slice(6),x[4],x[5],x[6]||'—']));
p('Supplemental jobs and their instrumented arms follow. Full Slurm accounting, including result steps, is preserved in evidence/accounting.tsv.');
table(['Export','Observer job','State','Completed or failed arms (rc)'],observerJobs.filter(x=>x[1]).map(([e,j])=>[e,j,job(j)?.[4]||'—',checks(j).map(m=>m.arm+' ('+m.rc+')').join(', ')||'—']));
p('## Declaration profile');
p('Counts come from serialized records. An inductive block is expanded into types, constructors and recursors. Mutual counts inductive types with multiple type names in their block. Nested counts types with positive numNested. Nat and String columns count declarations containing a literal directly in a type, value or recursor rule RHS. Unsafe/partial is the union. Import closures can overlap between exports.');
table(['Export','Scope','Total',...kind,'Mutual','Nested','Nat','String','Unsafe/partial'],kindRows);
fs.writeFileSync(ev('project-inductives.tsv'),[['package','export_job','module','name','mutual','numNested'],...families].map(a=>a.join('\t')).join('\n')+'\n');
p('Named project inductives with either feature are in evidence/project-inductives.tsv. Each row identifies its module and the number of nested types reported by the exporter.');
p('## Literal operations observed in replay');
p('The supplemental k3 observer marks a successful reduceNat fast path or Nat-literal-to-constructor expansion, and separately marks String-literal-to-constructor expansion. The counts below refer to addDecl calls that exercise the operation on this replay. Generated constructor/recursor comparisons and mutual blocks do not correspond one-to-one to independently submitted declarations. Counterfactual necessity requires a paired experiment.');
table(['Export','Job','All observed calls','Project calls','Nat exercised','String exercised','Both'],opsRows);
const pOps=[...coveredOps.values()].flat();
if(pOps.length) p('Across '+coveredOps.size+' completed primary streams, '+pOps.filter(x=>x[0]&1).length+' project calls exercised Nat operations and '+pOps.filter(x=>x[0]&2).length+' exercised String expansion, from '+pOps.length+' observed project calls. The sets overlap on '+pOps.filter(x=>x[0]===3).length+' calls.');
p('## Named axiom closures');
p('The walker follows the type and proof/value, inductive constructor types, and Lean’s quotient convention from the decoded export. The acceptance column lists completed replays on that stream. All three kernels see the same graph. This is one structural closure measurement per theorem, independent of native checker reporting.');
table(['Export','Declaration','Axiom names from export','Successful kernels'],axRows);
const nativeAxioms=[];
for(const line of lines(ev('replay-axioms.txt'))) {
  const [e,j]=line.split(' ');
  for(const m of checks(j).filter(x=>x.arm.startsWith('ax-')&&x.rc===0))
    for(const l of lines(ev('check-'+j+'/'+m.arm+'.log')).filter(x=>x.startsWith('P1AX\t'))) {
      const [_,k,n,axs]=l.split('\t');
      nativeAxioms.push([n,k,e,j,m.wall,axs,read(ev('export-'+e+'/SHA256SUMS')).split(' ')[0]]);
    }
}
for(const line of lines(ev('single-axioms.txt'))) {
  const [n,_,e,j]=line.split(' ');
  const m=checks(j).find(x=>x.arm==='ax-k2'&&x.rc===0);
  const raw=read(ev('check-'+j+'/nanoda-axioms.txt'));
  const names=[...raw.matchAll(/^axiom ([\w.]+?)(?=\.\{|\s|:|$)/gm)].map(x=>x[1]).sort();
  nativeAxioms.push([n,'k2',e,j,m?.wall||'—',m?'['+names.join(', ')+']':job(j)?.[4]||'—',read(ev('export-'+e+'/SHA256SUMS')).split(' ')[0]||'—']);
}
p('The supplemental k1 and k3 drivers call Lean.collectAxioms on the environment returned by replay. For k2, each supplemental export has one theorem root. Nanoda checks that stream and prints every declared axiom using its own parser and pretty printer. The structural walker above tests reachability from the theorem.');
table(['Declaration','Kernel','Export','Check job','Wall s','Axioms reported or state','Stream SHA-256'],nativeAxioms);
p('## Prediction results');
p('**P1.1, falsified.** On export 34385 nanoda stops at the partial definition Sporos.Chain._unsafe_rec, while k1 and k3 skip partial and unsafe entries. A zero return from either replay driver documents its supported subset. The two target proofs in export 34387 have a 2,890-declaration closure on which all three return zero.');
const accepted = new Set(axRows.filter(x=>['k1','k2','k3'].every(k=>x[3].includes(k))).filter(x=>['Quot.sound','Classical.choice','propext'].every(n=>x[2].includes(n)) && x[2].split(',').length===3).map(x=>x[1]));
const expectedAxioms=['Classical.choice','Quot.sound','propext'].sort().join(',');
const nativeVerified=new Set(nativeAxioms.filter(x=>String(x[5]).replace(/[#[\]\s]/g,'').split(',').sort().join(',')===expectedAxioms).map(x=>x[0]+' '+x[1]));
const fullyVerified=[...new Set(nativeAxioms.map(x=>x[0]))].filter(n=>['k1','k2','k3'].every(k=>nativeVerified.has(n+' '+k))).length;
p('**P1.2.** '+accepted.size+'/5 named targets have exactly the predicted set in the serialized graph and successful three-kernel replay on a containing stream. The supplemental post-replay queries and single-root nanoda measurements agree for '+fullyVerified+'/5 targets. '+(accepted.size===5&&fullyVerified===5?'Held.':'The complete independent cross-check is unestablished.'));
const ratio=[];
for(const s of scopes.values()) {
  const get=k=>s.ms?.find(m=>m.arm===k&&m.rc===0);
  const a=get('k1'),b=get('k2'),c=get('k3');
  if(a&&b&&c&&a.node===b.node&&a.node===c.node)ratio.push([s.e,(b.wall/a.wall).toFixed(3),(c.wall/a.wall).toFixed(3),b.wall/a.wall>=0.5 && b.wall/a.wall<=2 && c.wall/a.wall>=1.2 && c.wall/a.wall<=2?'inside':'outside']);
}
p('**P1.3, mixed across measured scopes.** Whole-corpus ratios require successful runs on identical scope. Ratios below use matching export, worker count and node, include parsing, and exclude elaboration. The two-label closure and Omega fall outside the predicted intervals. The combined Stage-1 target closure falls inside both.');
table(['Export','k2/k1','k3/k1','Joint interval'],ratio);
const attempted=[...scopes.values()].flatMap(s=>s.ms||[]).filter(x=>/^k[123]$/.test(x.arm)&&x.rss>0);
const measured=attempted.filter(x=>x.rc===0);
const peak=attempted.reduce((a,b)=>b.rss>(a?.rss||0)?b:a,null);
p('**P1.4.** '+(peak&&peak.rss<=100663296?'Held for the observed stock checks. ':'')+'There are '+attempted.length+' stock replay records with a GNU-time high-water mark, including '+measured.length+' successful replays. The observed maximum is '+(peak?peak.rss.toLocaleString('en-US')+' KiB ('+peak.arm+', job '+peak.j+')':'unavailable')+'. The ceiling is 100,663,296 KiB. A rejection measures the peak up to that rejection. Whole-corpus peak memory remains unestablished where replay could not finish.');
const on=seed?.ms?.find(m=>m.arm==='k3-on'),off=seed?.ms?.find(m=>m.arm==='k3-off');
const guardOn=seed?.ms?.find(m=>m.arm==='k3-guard-on'),guardOff=seed?.ms?.find(m=>m.arm==='k3-guard-off');
const follow=checks(id('guard-fuel-job'));
const wallHit=follow.some(m=>m.arm==='k3-guard-on'&&m.rc===0)&&follow.some(m=>m.arm==='k3-guard-off'&&m.rc===124);
p('**P1.5.** '+(wallHit?'The specified wall-limit event was observed on the SeedA auxiliary in a follow-up with increased fuel and a 12 GiB allocation. The fuel change was chosen after the default-fuel arm stopped. ':'')+(on&&off?'Global toggle on the stream for X86Min.SeedA.iter_false_none: enabled rc '+on.rc+' in '+on.wall+' s, disabled rc '+off.rc+' in '+off.wall+' s. '+(on.rc===0&&off.rc===124?'The disabled stream reached the 1,800 s cutoff. See the last P1START record for attribution.':'The global disabled run failed first at a prerequisite.'):'Paired seed timeout not established.')+' The k3 variant disables reduceNat, retaining literal parsing and constructor fallback. Both variants identify the active declaration and use the same cutoff. The stock nanoda nat_extension=false switch rejects literal input during parsing.');
p('The declaration-specific control keeps acceleration on for prerequisites. A 1,800 s alarm starts only when the kernel enters X86Min.SeedA.iter_false_none. '+(guardOn&&guardOff?'Job '+guardOn.j+' returned '+guardOn.rc+' with acceleration and '+guardOff.rc+' with acceleration disabled. '+(guardOn.rc===0&&guardOff.rc===124?'The selected proof exceeded its deadline.':'This declaration-specific comparison did not observe the predicted timeout.'):'The paired verdict is pending or unestablished.')+' A kernel rejection, recursion limit, signal, or prerequisite timeout alone is insufficient to confirm P1.5.');
const aux=id('guard-aux-job');
if(aux) {
  const m=checks(aux), a=m.find(x=>x.arm==='k3-guard-on'),b=m.find(x=>x.arm==='k3-guard-off');
  const t=lines(ev('check-'+aux+'/k3-guard-on.log')).find(x=>x.startsWith('P1END'))?.split('ms=')[1];
  const why=lines(ev('check-'+aux+'/k3-guard-off.log')).find(x=>x.startsWith('uncaught exception:'));
  if(a&&b)p('The parent delegates the computation to '+code('X86Min.SeedA.iter_false_none._proof_1_1')+'. Job '+aux+' selected that auxiliary. Enabled replay spent '+t+' ms inside it. Disabled replay exited '+b.rc+' after '+b.wall+' s for the entire stream. The checker reported '+code(why||'no diagnostic')+'. This establishes a requirement under k3’s default deterministic fuel.');
}
const hf=id('guard-fuel-job');
if(hf) {
  const m=checks(hf),on=m.find(x=>x.arm==='k3-guard-on'),off=m.find(x=>x.arm==='k3-guard-off');
  p('Exploratory paired job '+hf+' raised whnf, whnfEager, lazyDelta and etaExpand fuel to 10¹⁰ in both arms, preserving the recursion-depth limit and the 1,800 s declaration alarm. Enabled '+(on?'rc '+on.rc+', '+on.wall+' s':'unobserved')+'. Disabled '+(off?'rc '+off.rc+', '+off.wall+' s':'unobserved')+'. '+(off?.rc===124&&on?.rc===0?'Under this fuel configuration the disabled auxiliary reached the wall cutoff.':'This follow-up has not established a wall timeout.'));
}
p('## Most expensive project declarations');
p('Times are supplemental wall measurements around a single kernel declaration call, in ms. k1 and k3 submit a mutual block together. Nanoda uses one worker in IndexMap insertion order. A one-to-one ordinal join against the export is required. For the same owner and name, primary export measurements take precedence over logical supplements and scoped pilots. The rankings cover completed calls, including any prefix observed before a failed arm stopped. Per-declaration memory is not measured. Whole-process MaxRSS is above.');
const sorted=Object.fromEntries(Object.entries(ranks).map(([k,v])=>[k,[...v.values()].sort((a,b)=>b.ns-a.ns).slice(0,20)]));
table(['Rank','k1 declaration / ms / job','k2 declaration / ms / job','k3 declaration / ms / job'],Array.from({length:Math.min(20,Math.max(...Object.values(sorted).map(x=>x.length)))},(_,i)=>[i+1,...['k1','k2','k3'].map(k=>{const x=sorted[k][i];return x?code(x.n)+' / '+(x.ns/1e6).toFixed(3)+' / '+x.j:'—';})]));
p('## Anomalies and limits');
for(const e of ['34397','34412']) {
  const why=lines(ev('export-'+e+'/export.stderr')).find(l=>l.startsWith('uncaught exception:'));
  if(why)p('Merged root export '+e+' stopped before producing a stream. '+code(why)+'.');
}
const missingMerged=lines(ev('audit-34459.tsv')).find(l=>l.startsWith('TOTAL\t'));
if(missingMerged)p('Merged lean4 export 34401 retained the shared theorem names once each. Audit 34459 reports '+code(missingMerged.replaceAll('\t',' '))+'. The independently audited primary groups retain both owners.');
for (const a of anomal) p(a);
p('Observer job 34431 initially failed to open the optional nanoda pretty-printer destination, and its ops binary was still being built. Those exit codes describe setup. Subsequent observer results are listed separately in evidence/observers.txt.');
p('Checked-environment pilot 34559 used a frontend lookup that could not see replayed constants. Job 34569 queried the kernel environment directly and returned the axiom sets for both label theorems.');
p('## NOT ESTABLISHED');
p('- A declaration inventory or kernel result for the 15 failed registered targets. A three-way timing ratio for the entire pinned corpus is therefore unavailable.\n- Complete three-kernel type checking of unsafe and partial entries. The primary replays demonstrate the difference in tool support.\n- Peak RSS per declaration. Memory samples cover entire processes or Slurm steps.\n- Intrinsic necessity of literal operations for every declaration. The profile measures syntax, checker paths and the specified paired intervention.\n- The truth of the admitted project axioms or native compiler certificates. The closure measurements identify assumptions.');
p('The baseline refers to the supplied stage-1 elaboration measurement of approximately 39 minutes and 45 GiB. A full package or a two-theorem closure has a different denominator.');
p('All artifacts are local to this worktree or p1-codex on CephFS.');
const text=out.join('\n').trimEnd()+'\n';
const file='2026-12-05-p1-lean-profile-receipt-codex.md';
for (const dir of ['claude/research',base]) {fs.writeFileSync(path.join(dir,file+'.new'),text);fs.renameSync(path.join(dir,file+'.new'),path.join(dir,file));}
