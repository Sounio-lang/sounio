#!/usr/bin/env python3
"""Generate the OpenSSL (>= 3.5) SLH-DSA-SHA2-128s corpus. OpenSSL SIGNS here;
Sounio never signs. Output: V lines for the Sounio CLI / C++ twin and the
expected verdicts (all valid). Run on t560 (OpenSSL 3.5.x), stage the output
on CephFS with sha256 before the Slurm job.
Usage: gen_openssl_corpus.py <outdir> <openssl-binary>
"""
import os, random, subprocess, sys, tempfile
out, ossl = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
rng = random.Random(20261206)
tmp = tempfile.mkdtemp(prefix='slhgen-')

def run(args, **kw):
    return subprocess.run([ossl] + args, check=True, capture_output=True, **kw)

keys = []
for i in range(8):
    kp = os.path.join(tmp, 'k%d.pem' % i)
    run(['genpkey', '-algorithm', 'SLH-DSA-SHA2-128s', '-out', kp])
    der = run(['pkey', '-in', kp, '-pubout', '-outform', 'DER']).stdout
    keys.append((kp, der[-32:]))

edge = [0, 1, 2, 31, 32, 33, 47, 48, 49, 55, 56, 57, 63, 64, 65, 100, 127, 128, 129, 255, 256, 1000,
        4096, 8191, 8192, 8193, 65535, 65536, 65537, 69631, 69632]
lens = list(edge)
while len(lens) < 240:
    lens.append(rng.randint(0, 69632))
# The first three vectors are the "all bits" flip subjects: short message, three shapes.
lens[0:3] = [0, 32, 100]
rng.shuffle(lens[3:]) if False else None

lines, expected = [], []
n_ext = 0
for i, L in enumerate(lens):
    kp, pk = keys[i % len(keys)]
    msg = bytes(rng.getrandbits(8) for _ in range(L))
    if i == 2: ctx = bytes([1, 2, 3, 4])
    elif i < 2: ctx = b''
    elif i % 4 == 1: ctx = bytes(rng.getrandbits(8) for _ in range(rng.choice([0, 1, 7, 64, 254, 255])))
    else: ctx = b''
    mp = os.path.join(tmp, 'm.bin'); sp = os.path.join(tmp, 's.bin')
    open(mp, 'wb').write(msg)
    # `openssl dgst -sign` (pure mode) also handles the empty message, which
    # `pkeyutl -rawin` refuses ("Could not allocate 0 bytes").
    args = ['dgst', '-sign', kp, '-out', sp]
    if ctx: args += ['-sigopt', 'hexcontext-string:' + ctx.hex()]
    if i % 5 == 3: args += ['-sigopt', 'deterministic:1']
    args += [mp]
    run(args)
    sig = open(sp, 'rb').read()
    assert len(sig) == 7856
    cid = 'ossl-%03d' % i
    lines.append('V\t%s\tE\t%s\t%s\t%s\t%s\n' % (cid, pk.hex(), ctx.hex(), msg.hex(), sig.hex()))
    expected.append('%s\t1\tOpenSSL-signed external pure len=%d ctx=%d\n' % (cid, L, len(ctx)))
    n_ext += 1
# internal-interface signatures (message-encoding:0): M is signed as given
n_int = 0
for i in range(12):
    kp, pk = keys[i % len(keys)]
    L = rng.choice([1, 64, 200, 4096, 30000])  # pkeyutl -rawin refuses empty input
    msg = bytes(rng.getrandbits(8) for _ in range(L))
    mp = os.path.join(tmp, 'm.bin'); sp = os.path.join(tmp, 's.bin')
    open(mp, 'wb').write(msg)
    run(['pkeyutl', '-sign', '-inkey', kp, '-rawin', '-in', mp, '-out', sp, '-pkeyopt', 'message-encoding:0'])
    sig = open(sp, 'rb').read()
    cid = 'ossl-int-%02d' % i
    lines.append('V\t%s\tI\t%s\t\t%s\t%s\n' % (cid, pk.hex(), msg.hex(), sig.hex()))
    expected.append('%s\t1\tOpenSSL-signed internal len=%d\n' % (cid, L))
    n_int += 1
open(os.path.join(out, 'openssl_corpus.tsv'), 'w').writelines(lines)
open(os.path.join(out, 'openssl_corpus.expected.tsv'), 'w').writelines(expected)
for kp, _ in keys: os.remove(kp)
print('external=%d internal=%d keys=%d min_len=%d max_len=%d' % (n_ext, n_int, len(keys), min(lens), max(lens)))
