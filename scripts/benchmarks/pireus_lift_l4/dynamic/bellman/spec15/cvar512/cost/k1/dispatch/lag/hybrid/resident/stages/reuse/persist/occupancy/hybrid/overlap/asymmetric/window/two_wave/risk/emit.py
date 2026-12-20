"""Emit a single-thread next-batch predictor and GPU-selected persistent grid."""
from pathlib import Path
import json
model=json.loads(Path('model.json').read_text())
lut=','.join(map(str,model['lut']))
cpp=['static const int margin[]={'+lut+'};',
     'unsigned score(int votes,int hits,int dv,int age,int dh,int policy,unsigned &width){',
     '  int x[]={votes,hits,dv,age,margin[129*hits+votes],dh};']
ptx=['''.version 7.8
.target sm_89
.address_size 64
.const .align 4 .s32 margin[645]={'''+lut+'''};
.visible .entry dyn(.param .u64 ctrl,.param .u64 hist,.param .u64 result,.param .u32 policy){
.reg .b64 %a,%h,%r,%addr;
.reg .b32 %x<6>,%t,%prev,%route,%score,%mode,%width;
.reg .pred %p;
ld.param.u64 %a,[ctrl]; ld.param.u64 %h,[hist]; ld.param.u64 %r,[result];
ld.param.u32 %mode,[policy];
ld.global.u32 %route,[%a]; ld.global.u32 %prev,[%h];
ld.global.u32 %x0,[%a+20]; ld.global.u32 %x1,[%a+24];
ld.global.u32 %t,[%h+12]; sub.s32 %x2,%x0,%t;
ld.global.u32 %t,[%h+16]; sub.s32 %x5,%x1,%t;
ld.global.u32 %x3,[%h+20];
setp.eq.u32 %p,%x3,0;
@%p mov.u32 %x2,0; @%p mov.u32 %x5,0;
setp.ne.u32 %p,%route,%prev; @%p mov.u32 %x3,0;
add.u32 %x3,%x3,1;
mad.lo.u32 %t,%x1,129,%x0;
mul.wide.u32 %addr,%t,4;
mov.u64 %a,margin; add.u64 %addr,%addr,%a; ld.const.s32 %x4,[%addr];
mov.u32 %score,0; mov.u32 %width,0;
setp.ne.u32 %p,%route,0; @%p bra done;''']

def emit(t,key='root',pad='  '):
    if 'score' in t:
        a,b,c=t['widths']
        cpp.append(pad+f"width=policy==0?{a}:policy==1?{b}:{c}; return {t['score']};")
        ptx.append(f"""mov.u32 %score,{t['score']};
mov.u32 %width,{a};
setp.eq.u32 %p,%mode,1; @%p mov.u32 %width,{b};
setp.eq.u32 %p,%mode,2; @%p mov.u32 %width,{c};
bra done;""")
        return
    j,x=t['j'],t['x']
    cpp.append(pad+f'if(x[{j}]<={x})'+'{')
    ptx.append(f'setp.gt.s32 %p,%x{j},{x}; @%p bra {key};')
    emit(t['left'],key+'L',pad+'  ')
    cpp.append(pad+'}else{')
    ptx.append(key+':')
    emit(t['right'],key+'R',pad+'  ')
    cpp.append(pad+'}')

emit(model['tree'])
cpp.append('}')
ptx.append('''done:
st.global.u32 [%r],%route; st.global.u32 [%r+4],%width; st.global.u32 [%r+8],%score;
st.global.u32 [%r+12],%x0; st.global.u32 [%r+16],%x1; st.global.u32 [%r+20],%x3;
ret;
}''')
Path('score.hpp').write_text('\n'.join(cpp)+'\n')
Path('Predict.ptx').write_text('\n'.join(ptx)+'\n')
for n in (16,250):
    s=Path(f'StartB{n}.ptx').read_text()
    s=s.replace('ld.param.u64 %dispatch,[unused];','''// Width zero preserves the persistent loop.
.reg .b32 %width;
ld.global.u32 %width,[%offset+12];
mov.u32 %tmp,%ctaid.x;
setp.ne.u32 %p,%width,0;
setp.ge.and.u32 %p,%tmp,%width,%p; @%p ret;
ld.param.u64 %dispatch,[unused];''')
    assert s.count('bar.sync 0; bra tileLoop;')==1
    s=s.replace('bar.sync 0; bra tileLoop;', 'setp.ne.u32 %p,%width,0; @%p ret; bar.sync 0; bra tileLoop;')
    Path(f'RiskB{n}.ptx').write_text(s)
    s=Path(f'RetryB{n}.ptx').read_text()
    s=s.replace('ld.global.u32 %tmp,[%offset+36];','''ld.global.u32 %tmp,[%offset+12];
setp.eq.u32 %p,%tmp,0;
@%p ld.global.u32 %tmp,[%offset+36];
@!%p ld.global.u32 %tmp,[%offset];''')
    Path(f'ContinueB{n}.ptx').write_text(s)
