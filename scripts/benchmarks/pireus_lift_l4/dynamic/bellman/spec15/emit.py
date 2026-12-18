"""Instrument the prior frozen PTX kernels and add a one-sample shadow."""
from pathlib import Path


def edit(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)


def kernel(name, speculative):
    s = Path(name + '.ptx').read_text()
    s = edit(s, '    sample:', '''    .reg .b64 %prefix,%paid,%shadow,%action,%slowBase,%slowFast,%slowVel;
    .reg .b64 %e16,%f16,%v16,%coef16;
    mov.s64 %action,0;
    sample:
    setp.ne.u32 %p,%t,16; @%p bra step;
    mov.s64 %e16,%ema; mov.s64 %f16,%fast; mov.s64 %v16,%vel;
    mad.lo.s64 %coef16,%pk,128,%pj;
    step:''')
    # Independent raw audit stream beyond the 256 standard rows.
    fields = "k0 j0 n0 s0 k1 j1 n1 s1 active count x z vel fast ema w ev pk pj choice fresh up down trip".split()
    stores = ''.join(f'    st.global.s64 [%trace+{8*j}],%{name};\n' for j,name in enumerate(fields))
    s = edit(s, '    mov.s64 %action,0;', """    .reg .b64 %trace,%addrTrace,%delivered;
    mul.wide.u32 %trace,%i,2240; add.u64 %trace,%trace,65536;
    ld.param.u64 %addrTrace,[logbuf]; add.u64 %trace,%trace,%addrTrace;
    mov.s64 %action,0;""")
    s = edit(s, '    step:', stores+'    step:')
    s = edit(s, '    predict:', """    predict:
    setp.ge.u32 %p,%t,250; @%p bra afterTrace;
    add.s64 %delivered,%base,%fast;
    mul.wide.u32 %addrTrace,%t,8; add.u64 %addrTrace,%addrTrace,%trace;
    st.global.s64 [%addrTrace+192],%delivered;
    afterTrace:""")
    # In Late15 the sample label already carries the lag2 assignment.
    if name == 'Late15':
        s = edit(s, '    cvt.u64.u32 %stopAge,%t;', '''    cvt.u64.u32 %stopAge,%t;
    setp.ne.u32 %p,%t,15; @%p bra commitFit;
    mov.s64 %action,1;
    mul.lo.s64 %r,%x,%pk; mad.lo.s64 %r,%z,%pj,%r;
    abs.s64 %slowBase,%r; add.s64 %slowBase,%slowBase,8;
    shr.s64 %slowBase,%slowBase,4; setp.lt.s64 %p,%r,0;
    @%p neg.s64 %slowBase,%slowBase;
    mov.s64 %slowFast,%fast; mov.s64 %slowVel,%vel;
    commitFit:''')
    validate = '''    setp.lt.s64 %p,%paid,%shadow; @%p bra observe;
    mov.s64 %action,-1;
    mov.s64 %base,%slowBase; mov.s64 %fast,%slowFast; mov.s64 %vel,%slowVel;
''' if speculative else ''
    s = edit(s, '    afterTrace:', '''    afterTrace:
    setp.ne.u32 %p,%t,15; @%p bra observe;
    mov.s64 %prefix,%sse;
    sub.s64 %r,%y,%base; sub.s64 %r,%r,%fast;
    mul.lo.s64 %paid,%r,%r; mov.s64 %shadow,%paid;
    setp.ne.s64 %p,%action,1; @%p bra observe;
    sub.s64 %r,%y,%slowBase; sub.s64 %r,%r,%slowFast;
    mul.lo.s64 %shadow,%r,%r;
''' + validate + '''    observe:''')
    # On rejection consume the fixed innovation and retain the delivered loss.
    if speculative:
        s = edit(s, '    setp.ge.u32 %review,%t,10;', '''    setp.eq.u32 %p,%t,16; setp.eq.and.s64 %p,%action,-1,%p;
    @%p add.s64 %sse,%prefix,%paid;
    @%p bra refitPrefix;
    setp.ge.u32 %review,%t,10;''')
    for k, (src, dst) in enumerate(zip(
            ['l0','l1','p0','p1',None,None,None,'pk','pj','candX','candFast'],
            ['e16','f16','v16','coef16',None,None,None,'prefix','paid','shadow','action']), 21):
        if src:
            label = f'st.global.s64 [%out+{8*k}], %'
            s = edit(s, label+src+';', label+dst+';')
    return s


for arm, template in [('Fixed16','fixed'), ('Late','Late15'), ('Spec','Late15')]:
    Path(arm+'.ptx').write_text(kernel(template, arm=='Spec'))

# Independent integer oracle. The two controllers have identical state
# up to 15. Sufficient statistics and raw sample lags are shared.
s = Path('special.cpp').read_text()
s = edit(s, 'static int model_id;', 'static int model_id;\nstatic bool speculative;')
s = edit(s, '    I &e=a[20]', '''    Model slow;
    I slowFast=0,slowVel=0,action=0;
    I ema16=0,fast16=0,vel16=0,coef16=0;
    I &e=a[20]''')
s = edit(s, '        if(dyn){\n            if(!guarded', '''        if(t==16){
            ema16=ema;fast16=fast;vel16=vel;coef16=128*pred.k+pred.j;
        }
        if(t==15){
            a[28]=e;
            a[29]=a[30]=sq(y-base-fast);
            if(action){
                I control=rnd(slow.k*x+slow.j*z,16);
                a[30]=sq(y-control-slowFast);
                if(speculative && a[29]>=a[30]){
                    action=-1;
                    base=control;fast=slowFast;vel=slowVel;
                }
            }
        }
        if(dyn){
            if(!guarded''')
s = edit(s, '        e+=sq(err);', '        e+=t==15?a[29]:sq(err);')
s = edit(s, '        if(t==15)at16=e;', '''        if(t==15 && action<0){
            stopAge=16;pred=stat.fit();fast=vel=0;
        }
        if(t==15)at16=e;''')
s = edit(s, '                vetoed=fresh=true;', '''                if(probe==80 && t==14){
                    action=1;slow=pred;slowFast=fast;slowVel=vel;
                }
                vetoed=fresh=true;''')
s = edit(s, '    a[28]=pred.k;a[29]=pred.j;a[30]=x;a[31]=fast;', '    a[31]=action;')
s = edit(s, '    if(reject)assert(prev==s);', '''    a[21]=ema16;a[22]=fast16;a[23]=vel16;a[24]=coef16;
    if(reject)assert(prev==s);''')
s = edit(s, 'static bool speculative;', 'static bool speculative;\nstatic thread_local I *traceOut;')
s = edit(s, '            ema16=ema;', '''            if(traceOut){
                copy(s.begin(),s.end(),traceOut);
                I extra[]={pred.k,pred.j,choice,fresh,up,down,trip};
                copy(extra,extra+7,traceOut+17);
            }
            ema16=ema;''')
s = edit(s, '        if(t==15){\n            a[28]', '''        if(traceOut && t<250)traceOut[24+t]=base+fast;
        if(t==15){
            a[28]''')
Path('spec.cpp').write_text(s)
