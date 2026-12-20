"""Keep real auxiliary width frequencies while breaking batch association."""
import csv, random, sys
from pathlib import Path
for panel,base in zip((44277,44507),sys.argv[1:]):
    rows=[]
    seq=None
    with open(Path(base)/'batches.csv') as f:
        for r in csv.DictReader(f):
            if r['sequence']!=seq:
                seq=r['sequence']
                tick=0
                prev=band=0
            path=int(r['path'])
            if not prev and not path and int(r['Value_width'])==232 and int(r['Distance_width'])==0:
                if 'Corridor_width' in r:
                    assert int(r['Corridor_width'])==int(r['Union_width'])==band
                rows.append((seq,tick,band))
            prev=path
            band=232 if not path and int(r['hits'])==4 and 91<=int(r['votes'])<=97 else 0
            tick+=1
    assert len(rows)==(1477 if panel==44277 else 1462)
    shuffled=[r[2] for r in rows]
    random.Random(4473300+panel).shuffle(shuffled)
    with open('aux'+str(panel),'w') as f:
        for i,((seq,tick,band),control) in enumerate(zip(rows,shuffled)):
            print(seq,tick,band,control,i,file=f)
