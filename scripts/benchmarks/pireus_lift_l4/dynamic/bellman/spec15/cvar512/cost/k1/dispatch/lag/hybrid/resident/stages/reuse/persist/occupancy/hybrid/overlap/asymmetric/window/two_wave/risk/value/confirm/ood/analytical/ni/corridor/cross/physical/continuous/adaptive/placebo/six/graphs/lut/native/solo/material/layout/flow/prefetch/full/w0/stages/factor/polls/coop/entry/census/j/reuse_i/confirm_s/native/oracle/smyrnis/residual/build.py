from pathlib import Path

d = Path(__file__).resolve().parent
s = d.parent
def edit(src,key,val):
    assert src.count(key)==1,key
    return src.replace(key,val)

init,parts = (d/'gate.ptx').read_text().split('// BEFORE')
before,after = parts.split('// AFTER')
ptx = Path('fixed.ptx').read_text()
for key,code in [('    sample:',init),('add.s64 %delivered,%base,%fast;',before),
                 ('@%off mov.s64 %vel,0;',after)]:
    ptx = edit(ptx,key,code+key if key=='    sample:' else key+code)
Path('gated.ptx').write_text(ptx)
Path('pack.ptx').write_text((d/'pack.ptx').read_text())
Path("combine.ptx").write_text((d/"combine.ptx").read_text())
Path('adaptive.ptx').write_text((s/'six/adaptive.ptx').read_text())
driver = (s/'five/run.py').read_text().split('base = alloc(')[0]
Path('run.py').write_text(driver+(d/'launch.py').read_text())
src = (s.parent/'common.sio').read_text()
for arm in ('fixed','gated'):
    if arm=='gated':
        src = edit(src,'var action:i64=0','var action:i64=0\n    var evidence:i64=0')
        src = edit(src,'if trace!=0 && t<250 { write_i64(trace,24+t,base+fast) }','''
        let beforeF=fast
        let beforeV=vel
        let beforeM=ema
        let proposal=base+fast
        if trace!=0 && t<250 {
            write_i64(trace,24+t,if evidence>0 { proposal } else { 0 })
        }''')
        key = 'fast=fast+vel+v;vel=v'
        src = edit(src,key,key+'''
        if n==250 {
            let gain=y*y-sq(y-proposal)
            if evidence>0 && gain<0 {
                fast=beforeF;vel=beforeV;ema=beforeM
            }
            evidence=((7*evidence)>>3)+gain
        }''')
    Path(arm+'.sio').write_text(src+(d/'ref.sio').read_text())
