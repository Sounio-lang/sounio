"""Emit a single-thread next-batch predictor and GPU-selected persistent grid."""
from pathlib import Path
import json
model=json.loads(Path('model.json').read_text())
risk=json.loads(Path('prior.json').read_text())
assert model['lut']==risk['lut']
lut=','.join(map(str,model['lut']))
cpp=['static const unsigned fixed[]={0,32,58,116,232,464};','static const int margin[]={'+lut+'};',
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
        if 'widths' in t:
            action=[t['widths'][1]]*6
        else:
            gains=[min(t['mean_us'][i],t['mean_us'][i+5]) for i in range(5)]
            best=max(gains)
            w=model['widths'][gains.index(best)]
            action=[0,0]+[w if best>threshold else 0 for threshold in (10,20,30)]
            action.append(232 if t['action']==232 else 0)
            assert action[2]==t['action'] and action[3]==action[4]==action[5]
        cpp.append(pad+"const unsigned a[]={"+','.join(map(str,action))+"};")
        cpp.append(pad+f"width=a[policy]; return {t['score']};")
        ptx.append(f"mov.u32 %score,{t['score']}; mov.u32 %width,0;")
        for m,w in enumerate(action):
            if w:
                ptx.append(f"setp.eq.u32 %p,%mode,{m}; @%p mov.u32 %width,{w};")
        ptx.append('bra done;')
        return
    j,x=t['j'],t['x']
    cpp.append(pad+f'if(x[{j}]<={x})'+'{')
    ptx.append(f'setp.gt.s32 %p,%x{j},{x}; @%p bra {key};')
    emit(t['left'],key+'L',pad+'  ')
    cpp.append(pad+'}else{')
    ptx.append(key+':')
    emit(t['right'],key+'R',pad+'  ')
    cpp.append(pad+'}')

cpp.append('  if(policy==1){')
ptx.append('setp.ne.u32 %p,%mode,1; @%p bra val;')
emit(risk['tree'],'risk')
cpp.append('  }')
ptx.append('val:')
emit(model['tree'])
cpp.append('}')
ptx.append('''done:
st.global.u32 [%r],%route; st.global.u32 [%r+4],%width; st.global.u32 [%r+8],%score;
st.global.u32 [%r+12],%x0; st.global.u32 [%r+16],%x1; st.global.u32 [%r+20],%x3;
ret;
}''')
Path('score.hpp').write_text('\n'.join(cpp)+'\n')
Path('Predict.ptx').write_text('\n'.join(ptx)+'\n')
