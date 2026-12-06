#!/usr/bin/env python3
"""Extract the SLH-DSA-SHA2-128s pure-external + internal sigVer cases from a
pinned ACVP-Server checkout into (a) a TSV corpus of V lines for the Sounio CLI
and the C++ twin and (b) an expected-verdict file. preHash is out of scope.
Usage: acvp_to_lines.py <SLH-DSA-sigVer-FIPS205 dir> <out_prefix>
"""
import json, sys, os
d, out = sys.argv[1], sys.argv[2]
ip = json.load(open(os.path.join(d, 'internalProjection.json')))
ex = json.load(open(os.path.join(d, 'expectedResults.json')))
exp = {}
for g in ex['testGroups']:
    for t in g['tests']:
        exp[(g['tgId'], t['tcId'])] = t['testPassed']
n = 0; mism = 0
with open(out + '.tsv', 'w') as f, open(out + '.expected.tsv', 'w') as e:
    for g in ip['testGroups']:
        if g['parameterSet'] != 'SLH-DSA-SHA2-128s':
            continue
        if g['signatureInterface'] == 'external' and g['preHash'] != 'pure':
            continue
        mode = 'E' if g['signatureInterface'] == 'external' else 'I'
        for t in g['tests']:
            tp = str(t['testPassed']).lower() == 'true'
            if (g['tgId'], t['tcId']) in exp and (str(exp[(g['tgId'], t['tcId'])]).lower() == 'true') != tp:
                mism += 1
            ctx = t.get('context', '') if mode == 'E' else ''
            cid = 'acvp-tg%d-tc%s-%s' % (g['tgId'], t['tcId'], 'ext' if mode == 'E' else 'int')
            f.write('V\t%s\t%s\t%s\t%s\t%s\t%s\n' % (cid, mode, t['pk'], ctx, t['message'], t['signature']))
            e.write('%s\t%d\t%s\n' % (cid, 1 if tp else 0, t['reason']))
            n += 1
print('cases=%d projection_vs_expectedResults_mismatches=%d' % (n, mism))
