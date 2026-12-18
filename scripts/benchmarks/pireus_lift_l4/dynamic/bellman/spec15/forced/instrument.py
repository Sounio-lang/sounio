from pathlib import Path

def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)

s=Path('spec.cpp').read_text()
s=replace(s,'static bool speculative;', 'static bool speculative,guardedRun; static int lane=-1; static bool inner[4000];')
s=replace(s,'if(speculative && a[29]>=a[30])','if(speculative && (a[29]>=a[30] || (guardedRun && table[0])))')
s=replace(s,'        if(t==16){','''        // Exchange the AR input for h steps, preserving controller history.
        if(t>=16 && ((lane>=1 && lane<=234 && t<16+lane) || (lane==237 && t<250)))
            base=rnd((speculative && !guardedRun?12:13)*x,16);
        if(t==16 && lane==235) fast=vel=speculative && !guardedRun?0:-142;
        if(t>=16 && lane==236) fast=vel=0;
        if(t==16){''')
s=replace(s,'I v=abs(err)<=lim?', '''if(lane==0)inner[t]=abs(err)<=lim;
            bool locked=lane==237 && t>=16 && t<250;
            I v=(locked?inner[t]:abs(err)<=lim)?''')
Path('injected.cpp').write_text(s)
for arm in ('Fixed16','Spec','Guard'):
    s=Path(('Spec' if arm=='Guard' else arm)+'.ptx').read_text()
    other=12 if arm=='Spec' else 13
    initial=0 if arm=='Spec' else -142
    s=replace(s,'    setp.ne.u32 %p,%t,16; @%p bra step;',f'''
    setp.ge.u32 %p,%t,16; setp.eq.and.u32 %p,%i,236,%p;
    @%p mov.s64 %fast,0; @%p mov.s64 %vel,0;
    setp.ne.u32 %p,%t,16; @%p bra step;
    setp.eq.u32 %p,%i,235;
    @%p mov.s64 %fast,{initial}; @%p mov.s64 %vel,{initial};''')
    s=replace(s,'    sample:', '''    .reg .pred %locked,%inner;
    sample:''')
    s=replace(s,'    ld.global.s16 %y,[%src];', '''    ld.global.s16 %y,[%src];
    setp.eq.u32 %locked,%i,237;
    setp.ge.and.u32 %locked,%t,16,%locked;
    setp.lt.and.u32 %locked,%t,250,%locked;
    setp.gt.and.s64 %inner,%y,4096,%locked;
    @%inner sub.s64 %y,%y,8192;''')
    s=replace(s,'setp.le.s64 %p,%ab,%limit;', '''setp.le.s64 %p,%ab,%limit;
    @%locked mov.pred %p,%inner;''')
    marker='    mul.lo.s64 %r,%x,%pk; mad.lo.s64 %r,%z,%pj,%r; abs.s64 %base,%r;'
    s=replace(s,marker,marker.split(' abs.')[0]+f'''
    sub.u32 %tmp,%t,16;
    setp.lt.u32 %p,%tmp,%i; setp.le.and.u32 %p,%i,234,%p;
    or.pred %p,%p,%locked; @%p mul.lo.s64 %r,%x,{other};
    abs.s64 %base,%r;''')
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
