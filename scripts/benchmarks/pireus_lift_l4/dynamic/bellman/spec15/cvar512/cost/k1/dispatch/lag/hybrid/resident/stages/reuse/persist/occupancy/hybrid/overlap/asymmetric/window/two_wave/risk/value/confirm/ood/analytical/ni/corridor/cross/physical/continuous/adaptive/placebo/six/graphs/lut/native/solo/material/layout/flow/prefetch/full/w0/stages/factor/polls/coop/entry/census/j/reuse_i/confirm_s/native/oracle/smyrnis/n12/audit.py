"""Publish aggregate timings and job checksums only, never the replay pool."""
import csv
import hashlib
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
expected = Path('expected.json').read_bytes()
rows = json.loads(expected)
assert len(rows) == 54
for key, images in rows.items():
    assert set(images) == {'clean', 'shock', 'checkpoint', 'restored'}
    if key.endswith('-2'):
        assert images == rows[key[:-1]+'1']
digest = hashlib.sha256(expected).hexdigest()
(out/'reference.sha').write_text(digest+'  expected.json\n')
with (out/'audit.csv').open('w') as audit, (out/'rounds.csv').open('w') as rounds:
    writer = csv.writer(audit, lineterminator='\n')
    writer.writerow(['gpu','job','id','sha256'])
    for gpu in ('l4','gb10'):
        for i in range(6):
            root = Path(gpu, str(i))
            ident = (root/'pod').read_text().strip() if gpu=='l4' else f"{Path('job8').read_text().strip()}_{i}"
            observed = (root/'observed.json').read_bytes()
            assert observed == expected
            writer.writerow([gpu,i,ident,hashlib.sha256(observed).hexdigest()])
            lines = (root/'timings.csv').read_text().splitlines()
            assert len(lines) == 649
            if gpu=='l4' and i==0:
                print('gpu,'+lines[0], file=rounds)
            for line in lines[1:]:
                print(gpu+','+line, file=rounds)
