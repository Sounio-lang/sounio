from pathlib import Path

def replace(s,a,b):
    assert s.count(a)==1
    return s.replace(a,b)

s=Path('spec.cpp').read_text()
s=replace(s,'static bool speculative;', 'static bool speculative,guardedRun; static int lane=-1;')
s=replace(s,'if(speculative && a[29]>=a[30])','if(speculative && (a[29]>=a[30] || (guardedRun && table[0])))')
s=replace(s,'        if(t==16){','''        if(lane>=1 && lane<=234 && t==lane+15) fast++;
        if(t==16){
            if(lane==235) fast--;
            if(lane==236) vel++;
            if(lane==237) vel--;
            if(lane==238) ema++;
            if(lane==239) ema--;
            if(lane==240) fast=vel=speculative?0:-44;''')
Path('injected.cpp').write_text(s)
for arm in ('Fixed16','Spec','Guard'):
    s=Path(('Spec' if arm=='Guard' else arm)+'.ptx').read_text()
    inject='''    sub.u32 %tmp,%t,15;
    setp.eq.u32 %p,%i,%tmp; setp.ge.and.u32 %p,%t,16,%p;
    @%p add.s64 %fast,%fast,1;
    setp.ne.u32 %p,%t,16; @%p bra step;
'''
    for i,(name,v) in enumerate([('fast',-1),('vel',1),('vel',-1),('ema',1),('ema',-1)],235):
        inject+=f'    setp.eq.u32 %p,%i,{i}; @%p add.s64 %{name},%{name},{v};\n'
    v=-44 if arm=='Fixed16' else 0
    inject+=f'    setp.eq.u32 %p,%i,240; @%p mov.s64 %fast,{v}; @%p mov.s64 %vel,{v};'
    s=replace(s,'    setp.ne.u32 %p,%t,16; @%p bra step;',inject)
    if arm=='Guard':
        s=replace(s,'    add.u64 %src,%src,1024;', '    .reg .b64 %flag; ld.global.s16 %flag,[%src]; add.u64 %src,%src,1024;')
        s=replace(s,'    setp.lt.s64 %p,%paid,%shadow; @%p bra observe;', '''    mov.s64 %r,%flag;
    setp.eq.s64 %p,%r,0; setp.lt.and.s64 %p,%paid,%shadow,%p; @%p bra observe;''')
    Path(arm+'.diag.ptx').write_text(s)

s=Path('spec.cpp').read_text()
s=replace(s,'for(int w=0;w<368;w++){','for(int w=288;w<289;w++){')
s=replace(s,'Y *tab=buf+(n+2)*256*w+i;', 'Y *tab=buf+i;')
s=replace(s,'for(int t=0;t<n;t+=50){','for(int t=0;t<50;t+=50){')
Path('firstC.cpp').write_text(s)
