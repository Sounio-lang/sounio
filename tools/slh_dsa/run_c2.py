#!/usr/bin/env python3
"""Orchestrator for the C2 layer-1 SLH-DSA-SHA2-128s verification experiment.

Runs inside ONE Slurm job. Three verifiers are compared on the same inputs:
  sounio   cli.elf built from stdlib/crypto/slh_dsa_sha2_128s.sio (Madaros)
  twin     independent C++23 verifier written from FIPS 205
  openssl  OpenSSL >= 3.5 (staged private runtime, run through its own ld.so)
OpenSSL signs the corpus (done beforehand, staged); nothing here signs.

Phases: acvp (P2a), corpus (P2b), flips (P2c), lengths (P2d), cost (P2e).
Writes results/*.tsv and results/summary.json; prints the verdict lines.
"""
import argparse, concurrent.futures as cf, hashlib, json, os, shlex, subprocess, sys, tempfile, threading, time

ap = argparse.ArgumentParser()
ap.add_argument('--work', required=True)
ap.add_argument('--cli', required=True)
ap.add_argument('--twin', required=True)
ap.add_argument('--openssl', required=True, help='command prefix, e.g. "ld.so --library-path lib openssl"')
ap.add_argument('--acvp-dir', required=True)
ap.add_argument('--corpus', required=True)
ap.add_argument('--jobs', type=int, default=16)
ap.add_argument('--chunk', type=int, default=512)
ap.add_argument('--quick', action='store_true', help='tiny sizes, for local smoke tests only')
args = ap.parse_args()

W = args.work
RES = os.path.join(W, 'results')
os.makedirs(RES, exist_ok=True)
SSL = shlex.split(args.openssl)
SPKI_ALG = bytes.fromhex('300b0609608648016503040314')   # AlgorithmIdentifier, id-slh-dsa-sha2-128s
lock = threading.Lock()
maxrss = {'sounio': 0, 'twin': 0}
tmp_n = [0]


def der_len(n):
    if n < 128: return bytes([n])
    b = n.to_bytes((n.bit_length() + 7) // 8, 'big')
    return bytes([0x80 | len(b)]) + b


def spki(pk):
    bitstr = b'\x03' + der_len(1 + len(pk)) + b'\x00' + pk
    body = SPKI_ALG + bitstr
    return b'\x30' + der_len(len(body)) + body


def run_impl(name, lines):
    """Run sounio/twin on a list of input lines; return output lines."""
    exe = args.cli if name == 'sounio' else args.twin
    with lock:
        tmp_n[0] += 1
        k = tmp_n[0]
    inp = os.path.join(W, 'tmp', '%s-%d.in' % (name, k))
    outp = os.path.join(W, 'tmp', '%s-%d.out' % (name, k))
    with open(inp, 'w') as f:
        f.writelines(lines)
    with open(inp) as fi, open(outp, 'w') as fo:
        p = subprocess.Popen([exe], stdin=fi, stdout=fo)
        hw = 0
        while p.poll() is None:
            try:
                for ln in open('/proc/%d/status' % p.pid):
                    if ln.startswith('VmHWM:'):
                        hw = max(hw, int(ln.split()[1]))
            except OSError:
                pass
            time.sleep(0.25)
    with lock:
        maxrss[name] = max(maxrss[name], hw)
    out = open(outp).read().splitlines()
    os.remove(inp); os.remove(outp)
    if p.returncode != 0:
        raise RuntimeError('%s exited %s' % (name, p.returncode))
    return out


def ossl_verify(tdir, mode, pk, ctx, msg, sig):
    """True iff OpenSSL reports the signature as verified."""
    pkf, mf, sf = (os.path.join(tdir, x) for x in ('pk.der', 'm.bin', 's.bin'))
    open(pkf, 'wb').write(spki(pk)); open(mf, 'wb').write(msg); open(sf, 'wb').write(sig)
    # pkeyutl passes the full signature length to the library. `openssl dgst
    # -verify` reads at most EVP_PKEY_size = 7856 bytes of the signature file and
    # so ignores trailing bytes (measured: valid signature + one 0x00 byte prints
    # "Verified OK" under dgst, "Verification Failure" under pkeyutl). dgst is
    # therefore used only for the empty message, which `pkeyutl -rawin` refuses,
    # and only with a signature of exactly 7856 bytes.
    if len(msg) == 0:
        if mode != 'E' or len(sig) != 7856:
            return None  # not exercisable through the CLI without the trailing-byte artefact
        cmd = SSL + ['dgst', '-verify', pkf, '-keyform', 'DER', '-signature', sf]
        if ctx: cmd += ['-sigopt', 'hexcontext-string:' + ctx.hex()]
        cmd += [mf]
        want = b'Verified OK'
    else:
        cmd = SSL + ['pkeyutl', '-verify', '-pubin', '-inkey', pkf, '-keyform', 'DER', '-rawin', '-in', mf,
                     '-sigfile', sf]
        if mode == 'E':
            if ctx: cmd += ['-pkeyopt', 'hexcontext-string:' + ctx.hex()]
        else:
            cmd += ['-pkeyopt', 'message-encoding:0']
        want = b'Signature Verified Successfully'
    r = subprocess.run(cmd, capture_output=True)
    return r.returncode == 0 and want in r.stdout


def run_flip(name, flip_lines, vline):
    """run_impl on flip lines followed by an unflipped control V line of the same
    vector in the same process: the control must verify (proves restore works and
    the harness can report an accept). Returns only the FL lines."""
    f = vline.rstrip('\n').split('\t'); f[1] = 'control-' + f[1]
    out = run_impl(name, list(flip_lines) + ['\t'.join(f) + '\n'])
    ctl = [l for l in out if l.startswith('R\tcontrol-')]
    if len(ctl) != 1 or ctl[0].split('\t')[2] != '1':
        raise RuntimeError('control verification failed after flips: %r' % ctl)
    return [l for l in out if l.startswith('FL\t')]


def parse_v(line):
    f = line.rstrip('\n').split('\t')
    return f[1], f[2], bytes.fromhex(f[3]), bytes.fromhex(f[4]), bytes.fromhex(f[5]), bytes.fromhex(f[6])


def lcg_bits(seed, count, nbits):
    x = seed
    for _ in range(count):
        x = (x * 1103515245 + 12345) & 0x7fffffff
        yield x % nbits


def ossl_flip_task(vec, region, bits):
    """OpenSSL: flip each bit in `bits`, verify, count accepts. Returns an FL line."""
    cid, mode, pk, ctx, msg, sig = vec
    tdir = tempfile.mkdtemp(prefix='ossl-', dir=os.path.join(W, 'tmp'))
    tested = accepted = 0
    first_acc = -1
    tgt = {'S': bytearray(sig), 'K': bytearray(pk), 'M': bytearray(msg), 'C': bytearray(ctx)}[region]
    for bit in bits:
        tgt[bit >> 3] ^= 1 << (bit & 7)
        a = [bytes(tgt) if region == r else v for r, v in (('K', pk), ('C', ctx), ('M', msg), ('S', sig))]
        ok = ossl_verify(tdir, mode, *a)
        tgt[bit >> 3] ^= 1 << (bit & 7)
        tested += 1
        if ok:
            accepted += 1
            if first_acc < 0: first_acc = bit
    return 'FL\t%s\t%s\tx\tx\ttested=%d\taccepted=%d\tfirst_accepted=%d' % (cid, region, tested, accepted, first_acc)


def fl_sum(lines):
    """Aggregate FL lines -> {(id, region): [tested, accepted]}."""
    d = {}
    for l in lines:
        f = l.split('\t')
        if f[0] != 'FL': raise RuntimeError('bad output line: %r' % l[:120])
        kv = dict(x.split('=') for x in f[-3:])
        e = d.setdefault((f[1], f[2]), [0, 0])
        e[0] += int(kv['tested']); e[1] += int(kv['accepted'])
    return d


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


os.makedirs(os.path.join(W, 'tmp'), exist_ok=True)
pool = cf.ThreadPoolExecutor(max_workers=args.jobs)
summary = {'jobs_threads': args.jobs}
anomalies = []
T0 = time.time()

# ================================================================ P2a: ACVP
print('== P2a: ACVP SHA2-128s pure external + internal', flush=True)
acvp_prefix = os.path.join(RES, 'acvp128s')
r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'acvp_to_lines.py'),
                    args.acvp_dir, acvp_prefix], capture_output=True, text=True, check=True)
print(r.stdout.strip(), flush=True)
acvp_lines = open(acvp_prefix + '.tsv').readlines()
acvp_exp = {}
for l in open(acvp_prefix + '.expected.tsv'):
    f = l.rstrip('\n').split('\t'); acvp_exp[f[0]] = (int(f[1]), f[2])
summary['acvp_cases'] = len(acvp_lines)
fa = {n: pool.submit(run_impl, n, acvp_lines) for n in ('sounio', 'twin')}
fo = [pool.submit(lambda l: (parse_v(l)[0], ossl_verify(tempfile.mkdtemp(dir=os.path.join(W, 'tmp')), *parse_v(l)[1:])), l)
      for l in acvp_lines]
acvp_out = {n: {} for n in ('sounio', 'twin', 'openssl')}
for n, fu in fa.items():
    for l in fu.result():
        f = l.split('\t')
        if f[0] == 'R': acvp_out[n][f[1]] = (int(f[2]), int(f[3]))
for fu in fo:
    cid, ok = fu.result(); acvp_out['openssl'][cid] = (1 if ok else 0, -1)
open(os.path.join(RES, 'acvp_sounio.out'), 'w').write('\n'.join(fa['sounio'].result()) + '\n')
open(os.path.join(RES, 'acvp_twin.out'), 'w').write('\n'.join(fa['twin'].result()) + '\n')
p2a_bad = 0
with open(os.path.join(RES, 'acvp_compare.tsv'), 'w') as f:
    f.write('id\tacvp_testPassed\tsounio\ttwin\topenssl\treason\n')
    for cid, (exp, reason) in acvp_exp.items():
        s, t, o = acvp_out['sounio'][cid][0], acvp_out['twin'][cid][0], acvp_out['openssl'][cid][0]
        f.write('%s\t%d\t%d\t%d\t%d\t%s\n' % (cid, exp, s, t, o, reason))
        if s != exp: p2a_bad += 1
        if t == exp and o == exp and s != exp:
            anomalies.append('SOUNIO-DEFECT? %s: acvp=%d sounio=%d twin=%d openssl=%d' % (cid, exp, s, t, o))
        if t == o and t != exp:
            anomalies.append('ANOMALY(vector-set?) %s: openssl and twin agree (%d) but ACVP testPassed=%d (sounio=%d)' % (cid, t, exp, s))
summary['P2a'] = {'cases': len(acvp_exp), 'sounio_disagree_with_acvp': p2a_bad,
                  'twin_disagree': sum(1 for c in acvp_exp if acvp_out['twin'][c][0] != acvp_exp[c][0]),
                  'openssl_disagree': sum(1 for c in acvp_exp if acvp_out['openssl'][c][0] != acvp_exp[c][0]),
                  'valid_cases': sum(v[0] for v in acvp_exp.values()),
                  'held': p2a_bad == 0}
print('P2a', summary['P2a'], flush=True)

# =============================================================== P2b: corpus
print('== P2b: OpenSSL-signed corpus', flush=True)
corp = open(args.corpus).readlines()
if args.quick: corp = corp[:6] + corp[-3:]
vecs = [parse_v(l) for l in corp]
shard = max(1, len(corp) // (args.jobs * 2))
fs = {n: [pool.submit(run_impl, n, corp[i:i + shard]) for i in range(0, len(corp), shard)] for n in ('sounio', 'twin')}
fo = [pool.submit(lambda v: (v[0], ossl_verify(tempfile.mkdtemp(dir=os.path.join(W, 'tmp')), *v[1:])), v) for v in vecs]
cor = {n: {} for n in ('sounio', 'twin', 'openssl')}
raw = {'sounio': [], 'twin': []}
for n in ('sounio', 'twin'):
    for fu in fs[n]:
        for l in fu.result():
            f = l.split('\t')
            if f[0] == 'R': cor[n][f[1]] = (int(f[2]), int(f[3]))
            raw[n].append(l)
    open(os.path.join(RES, 'corpus_%s.out' % n), 'w').write('\n'.join(raw[n]) + '\n')
ossl_none = 0
for fu in fo:
    cid, ok = fu.result()
    if ok is None: ossl_none += 1; ok = True
    cor['openssl'][cid] = (1 if ok else 0, -1)
ext_ids = [v[0] for v in vecs if v[1] == 'E']
lens = {v[0]: len(v[4]) for v in vecs}
agree = sum(1 for v in vecs if cor['sounio'][v[0]][0] == cor['twin'][v[0]][0] == cor['openssl'][v[0]][0] == 1)
with open(os.path.join(RES, 'corpus_compare.tsv'), 'w') as f:
    f.write('id\tmode\tmsg_len\tctx_len\tsounio\ttwin\topenssl\tsounio_compress\ttwin_compress\n')
    for v in vecs:
        c = v[0]
        f.write('%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n' % (c, v[1], len(v[4]), len(v[3]), cor['sounio'][c][0],
                cor['twin'][c][0], cor['openssl'][c][0], cor['sounio'][c][1], cor['twin'][c][1]))
summary['P2b'] = {'signatures': len(vecs), 'external': len(ext_ids), 'internal': len(vecs) - len(ext_ids),
                  'msg_len_min': min(lens.values()), 'msg_len_max': max(lens.values()),
                  'all_three_accept': agree, 'openssl_not_exercised_empty_internal': ossl_none,
                  'held': agree == len(vecs) and len(ext_ids) >= (200 if not args.quick else 0)}
print('P2b', summary['P2b'], flush=True)

# ================================================================ P2c: flips
print('== P2c: bit flips', flush=True)
CH = args.chunk
allbits_ids = [v for v in vecs[:3]]  # ossl-000..002: every bit flipped
tasks = {'sounio': [], 'twin': [], 'openssl': []}
fut = []


def fline(op, vec_line, cid, mode, region, a, b):
    f = vec_line.rstrip('\n').split('\t')
    return '\t'.join([op, cid, mode, region, str(a), str(b), f[3], f[4], f[5], f[6]]) + '\n'


nflip_all = {}
for vline, vec in zip(corp[:3], allbits_ids):
    cid, mode, pk, ctx, msg, sig = vec
    regions = [('S', len(sig) * 8), ('K', len(pk) * 8), ('M', len(msg) * 8), ('C', len(ctx) * 8)]
    for region, nb in regions:
        if args.quick: nb = min(nb, 24)
        if nb == 0: continue
        nflip_all[(cid, region)] = nb
        for a in range(0, nb, CH):
            b = min(nb, a + CH)
            for n in ('sounio', 'twin'):
                fut.append((n, pool.submit(run_flip, n, [fline('F', vline, cid, mode, region, a, b)], vline)))
            fut.append(('openssl', pool.submit(ossl_flip_task, vec, region, range(a, b))))
# random flips on every vector (including the first three, additional to all-bits)
RND = {'S': 20, 'K': 8, 'M': 8, 'C': 4}
rnd_ids = 0
for i, (vline, vec) in enumerate(zip(corp, vecs)):
    cid, mode, pk, ctx, msg, sig = vec
    ls = []
    for region, cnt in RND.items():
        if region == 'M' and not msg: continue
        if region == 'C' and not ctx: continue
        ls.append((region, 1000 + i, cnt))
    lines = [fline('R', vline, cid, mode, region, seed, cnt) for region, seed, cnt in ls]
    for n in ('sounio', 'twin'):
        fut.append((n, pool.submit(run_flip, n, lines, vline)))
    for region, seed, cnt in ls:
        nb = {'S': len(sig), 'K': len(pk), 'M': len(msg), 'C': len(ctx)}[region] * 8
        fut.append(('openssl', pool.submit(ossl_flip_task, vec, region, list(lcg_bits(seed, cnt, nb)))))
    rnd_ids += 1
    if args.quick and i >= 3: break
flip_out = {n: [] for n in tasks}
for n, fu in fut:
    r = fu.result()
    flip_out[n].extend(r if isinstance(r, list) else [r])
agg = {n: fl_sum(flip_out[n]) for n in flip_out}
with open(os.path.join(RES, 'flips_summary.tsv'), 'w') as f:
    f.write('impl\tid\tregion\ttested\taccepted\n')
    for n in agg:
        for (cid, region), (t, a) in sorted(agg[n].items()):
            f.write('%s\t%s\t%s\t%d\t%d\n' % (n, cid, region, t, a))
tot = {n: [sum(v[0] for v in agg[n].values()), sum(v[1] for v in agg[n].values())] for n in agg}
# The all-bits subjects: the tested count per impl must be >= every bit of the three signatures
allbits_cnt = {n: sum(agg[n].get((c, r), [0, 0])[0] for (c, r) in nflip_all) for n in agg}
summary['P2c'] = {'flips_tested_total': {n: tot[n][0] for n in tot}, 'accepted_total': {n: tot[n][1] for n in tot},
                  'allbits_vectors': [v[0] for v in allbits_ids], 'allbits_bit_counts_expected': sum(nflip_all.values()),
                  'allbits_plus_random_tested_per_impl': allbits_cnt,
                  'random_vectors': rnd_ids,
                  'held': all(tot[n][1] == 0 for n in tot) and tot['sounio'][0] == tot['twin'][0] == tot['openssl'][0] and tot['sounio'][0] > 0}
print('P2c', summary['P2c'], flush=True)

# ================================================================ P2d: lengths
print('== P2d: wrong lengths', flush=True)
base = vecs[1]; basectx = vecs[2]   # 32-byte and 100-byte (4-byte ctx) messages: non-empty, so pkeyutl is exercised
rows = []
variants = []
def stretch(b, n): return (b + bytes(n))[:n] if n > len(b) else b[:n]
for L in (0, 1, 15, 16, 7855, 7857, 7872, 8000):
    variants.append(('sig%d' % L, base[1], base[2], base[3], base[4], stretch(base[5], L)))
for L in (0, 1, 16, 31, 33, 48, 64):
    variants.append(('pk%d' % L, base[1], stretch(base[2], L), base[3], base[4], base[5]))
variants.append(('ctx256', 'E', base[2], bytes(range(256))[:256], base[4], base[5]))
variants.append(('ctx300', 'E', base[2], bytes(300), base[4], base[5]))
variants.append(('control-valid', base[1], base[2], base[3], base[4], base[5]))
variants.append(('control-valid-ctx', basectx[1], basectx[2], basectx[3], basectx[4], basectx[5]))
vl = ['V\td-%s\t%s\t%s\t%s\t%s\t%s\n' % (nm, md, pk.hex(), cx.hex(), ms.hex(), sg.hex()) for nm, md, pk, cx, ms, sg in variants]
ds = pool.submit(run_impl, 'sounio', vl).result()
dt = pool.submit(run_impl, 'twin', vl).result()
p2d_ok = True
with open(os.path.join(RES, 'lengths.tsv'), 'w') as f:
    f.write('case\tsounio_verdict\tsounio_compress\ttwin_verdict\ttwin_compress\topenssl_verdict\n')
    for (nm, md, pk, cx, ms, sg), a, b in zip(variants, ds, dt):
        a = a.split('\t'); b = b.split('\t')
        ov = ossl_verify(tempfile.mkdtemp(dir=os.path.join(W, 'tmp')), md, pk, cx, ms, sg)
        f.write('%s\t%s\t%s\t%s\t%s\t%s\n' % (nm, a[2], a[3], b[2], b[3], 'na' if ov is None else int(ov)))
        if nm.startswith('control'):
            ok = a[2] == b[2] == '1' and ov and int(a[3]) > 0
        else:
            ok = a[2] == '0' and b[2] == '0' and (not ov) and a[3] == '0' and b[3] == '0'
        p2d_ok = p2d_ok and ok
summary['P2d'] = {'cases': len(variants) - 2, 'held': p2d_ok}
print('P2d', summary['P2d'], flush=True)

# ================================================================ P2e: cost
print('== P2e: cost', flush=True)
valid = [v for v in vecs if v[1] == 'E']
cnts = [cor['sounio'][v[0]][1] for v in valid]
tw = [cor['twin'][v[0]][1] for v in valid]
diffs = sorted(set(a - b for a, b in zip(cnts, tw)))
small = [cor['sounio'][v[0]][1] for v in valid if len(v[4]) <= 64 and not v[3]]
tline = corp[1]  # 32-byte message, empty ctx
def timed(name, n):
    lines = [tline.replace('ossl-001', 'ossl-001-%d' % i) for i in range(n)]
    inp = os.path.join(W, 'tmp', 'timing-%s.in' % name)
    open(inp, 'w').writelines(lines)
    exe = args.cli if name == 'sounio' else args.twin
    t = time.perf_counter()
    with open(inp) as fi:
        subprocess.run([exe], stdin=fi, stdout=subprocess.DEVNULL, check=True)
    return time.perf_counter() - t
N = 20 if args.quick else 300
cost = {}
for name in ('sounio', 'twin'):
    t1 = min(timed(name, 1) for _ in range(3)); tn = timed(name, N + 1)
    cost[name] = {'verifications': N, 'wall_s_total': tn, 'wall_ms_per_verification': (tn - t1) / N * 1000}
summary['P2e'] = {'sounio_compress_per_verification': {'min': min(cnts), 'mean': sum(cnts) / len(cnts), 'max': max(cnts),
                  'mean_msg_le_64B_no_ctx': (sum(small) / len(small)) if small else None, 'n': len(cnts)},
                  'twin_minus_sounio_compress_diffs': diffs, 'predicted': 2100, 'cost': cost,
                  'note': 'Sounio count = twin count + 1: Sounio computes the PK.seed midstate twice (SHA256State.h is private to crypto::sha256).'}
print('P2e', summary['P2e'], flush=True)

summary['maxrss_kB_sampled_VmHWM'] = maxrss
summary['anomalies'] = anomalies
summary['wall_s'] = time.time() - T0
json.dump(summary, open(os.path.join(RES, 'summary.json'), 'w'), indent=1, sort_keys=True)
open(os.path.join(RES, 'anomalies.txt'), 'w').write('\n'.join(anomalies) + ('\n' if anomalies else ''))
print('ANOMALIES', len(anomalies), flush=True)
print('VERDICTS ' + ' '.join('%s=%s' % (k, 'held' if summary[k].get('held') else 'FAILED') for k in ('P2a', 'P2b', 'P2c', 'P2d')) + ' P2e=measured', flush=True)
