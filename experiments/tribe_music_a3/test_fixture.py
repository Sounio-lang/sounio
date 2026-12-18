"""Generate lane S's three-vertex test inside an allocated job directory."""
import base64
import math
import struct
import sys
import zlib
from pathlib import Path

root = Path(sys.argv[1])
complete = len(sys.argv) > 2 and sys.argv[2] == 'complete'
nv = 101 if complete else 3
be = lambda *xs: struct.pack('>' + 'i' * len(xs), *xs)
networks = ['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'Default']
for side in ['lh', 'rh']:
    for aud in [True, False]:
        if aud:
            names = ['Unknown', 'G_temp_sup-G_T_transv', 'Else']
            dest = root / 'images/fmriprep-25.2.8/opt/freesurfer/subjects/fsaverage5/label' / (side + '.aparc.a2009s.annot')
        else:
            names = ['Unknown'] + ['7Networks_%s_%s_%d' % (side, networks[i % 7], i) for i in range(100)]
            dest = root / 'data/schaefer2018-200-fsaverage5' / (side + '.Schaefer2018_200Parcels_7Networks_order.annot')
        dest.parent.mkdir(parents=True, exist_ok=True)
        codes = ([1] + [2]*(nv-2) + [1] if aud else list(range(1,nv)) + [1])
        table = be(nv) + b''.join(be(i, code) for i,code in enumerate(codes))
        table += be(1, -2, len(names), 0, len(names))
        for k, name in enumerate(names):
            raw = name.encode() + b'\0'
            table += be(k, len(raw)) + raw + be(k, 0, 0, 0)
        dest.write_bytes(table)

def sig(t, run):
    return math.sin(2*math.pi*(t%150)/150*run) + 0.2*math.cos(2*math.pi*t/15)

def xml(samples):
    arrays = []
    for values in samples:
        payload = base64.b64encode(zlib.compress(struct.pack('<%df' % nv, *values))).decode()
        arrays.append('<DataArray Intent="NIFTI_INTENT_TIME_SERIES" DataType="NIFTI_TYPE_FLOAT32" Encoding="GZipBase64Binary" Endian="LittleEndian" Dimensionality="1" Dim0="'+str(nv)+'"><Data>'+payload+'</Data></DataArray>')
    return '<GIFTI NumberOfDataArrays="%d">%s</GIFTI>' % (len(arrays), ''.join(arrays))

for run in range(1, 7):
    samples = [(sig(.709+1.5*i-5, run), -sig(.709+1.5*i-5, run), 2.) for i in range(410)]
    if complete:
        samples = [tuple((a if v%2==0 else b) for v in range(nv-1))+(dead,) for a,b,dead in samples]
    image = xml(samples)
    for subject in range(1, 6):
        for side in ['L', 'R']:
            func = root / ('derivatives/fmriprep-25.2.8/sub-%03d/func' % subject)
            func.mkdir(parents=True, exist_ok=True)
            stem = 'sub-%03d_task-Test_run-%02d_hemi-%s_space-fsaverage5_bold' % (subject, run, side)
            (func / (stem+'.func.gii')).write_text(image)
            (func / (stem+'.json')).write_text('{"RepetitionTime":1.5,"StartTime":0.709}')
    preds = root / 'a3-q1/preds'
    preds.mkdir(parents=True, exist_ok=True)
    for kind, shift in [('true', 0), ('wrongtrack', 19), ('indexplus1', 37)]:
        values = [sign*sig(t+shift+(13 if sign<0 and not complete else 0),run) for sign in ([(-1)**v for v in range(nv-1)]+[0])*2 for t in range(615)]
        (preds / ('%s-run-%02d.f32' % (kind,run))).write_bytes(struct.pack('<%df' % len(values), *values))
    loud = root / 'a3-q1/loud'
    loud.mkdir(exist_ok=True)
    (loud / ('run-%02d.txt' % run)).write_text(''.join('%s\n' % (2+sig(t,run)) for t in range(615)))
