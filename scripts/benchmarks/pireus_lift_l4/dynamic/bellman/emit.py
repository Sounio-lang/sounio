"""Specialize the Madaros Wait template and the independent integer oracle."""
import json,re
from pathlib import Path

models=json.loads(Path('models.json').read_text())
template=Path('wait.ptx').read_text()
oracle=Path('oracle.cpp').read_text()
def split(name):
    op,k=re.fullmatch('([a-z]+)([0-9]+)',name).groups()
    return op,int(k)

def cpu(t):
    if isinstance(t,int):
        return str(int(t>0))
    op,k=split(t[0])
    expr=dict(rho=f'32*det>={k}*tr*tr',energy=f'tr>={k}*var',var=f'var>={k}',
              held=f'held>={k}*256LL*var',inn=f'inn>={k}*var',grad=f'grad>={k}*tr')[op]
    return f'({expr}?{cpu(t[2])}:{cpu(t[1])})'

def gpu(t,tag):
    if isinstance(t,int):
        return 'bra '+('deferFit' if t>0 else 'refitPrefix')+';'
    op,k=split(t[0])
    a,b=dict(rho=('%det32','%tr2'),energy=('%tr','%var'),var=('%var',''),
             held=('%held','%var'),inn=('%inn','%var'),grad=('%grad','%tr'))[op]
    if op=='held':
        k*=256
    right=f'mul.lo.s64 %u,{b},{k};' if b else ''
    return f"""{right} setp.ge.s64 %p,{a},{'%u' if b else k}; @%p bra {tag};
    {gpu(t[1],tag+'L')}
    {tag}: {gpu(t[2],tag+'R')}"""

decl="""static int model_id;
static bool delayFit(int t,Stat st,I var,I held,I innovation,Model slot){
    I tr=st.xx+st.zz,det=st.xx*st.zz-st.xz*st.xz,inn=sq(innovation);
    I grad=abs(16*st.xy-slot.k*st.xx-slot.j*st.xz)+abs(16*st.zy-slot.k*st.xz-slot.j*st.zz);
    assert(tr>=0 && tr<(1LL<<29));
    switch(100*model_id+t){
"""
for i,(name,trees) in enumerate(models.items(),1):
    code="""    .reg .b64 %tr,%tr2,%det32,%grad,%inn,%held,%var;
    mov.s64 %held,%r; shr.s64 %var,%m,13;
    add.s64 %tr,%xx,%zz; mul.lo.s64 %tr2,%tr,%tr;
    mul.lo.s64 %det32,%xx,%zz; mul.lo.s64 %u,%xz,%xz;
    sub.s64 %det32,%det32,%u; shl.b64 %det32,%det32,5;
    setp.ne.s64 %p,%choice,0; selp.s64 %k,%k1,%k0,%p; selp.s64 %j,%j1,%j0,%p;
    mul.lo.s64 %m,%k,%z; mad.lo.s64 %m,%j,%lag2,%m;
    abs.s64 %u,%m; add.s64 %u,%u,8; shr.s64 %u,%u,4;
    setp.lt.s64 %p,%m,0; @%p neg.s64 %u,%u;
    sub.s64 %inn,%y,%u; mul.lo.s64 %inn,%inn,%inn;
    mul.lo.s64 %m,%k,%xx; mad.lo.s64 %m,%j,%xz,%m;
    shl.b64 %u,%xy,4; sub.s64 %m,%u,%m; abs.s64 %grad,%m;
    mul.lo.s64 %m,%k,%xz; mad.lo.s64 %m,%j,%zz,%m;
    shl.b64 %u,%zy,4; sub.s64 %m,%u,%m; abs.s64 %m,%m; add.s64 %grad,%grad,%m;
"""
    for age,tree in trees.items():
        decl+=f'    case {100*i+int(age)}: return {cpu(tree)};\n'
        code+=f'    setp.eq.u32 %p,%t,{age}; @%p bra age{age};\n'
    for age,tree in trees.items():
        code+=f'    age{age}: '+gpu(tree,'node'+age)+'\n'
    s=template.replace('setp.ge.u32 %review,%t,15;', 'setp.ge.u32 %review,%t,10;')
    s=s.replace('    sample:', '    .reg .b64 %lag2;\n    sample: mov.s64 %lag2,%z;')
    start=s.index('    add.s64 %u,%xx,%zz;',s.index('bra refitPrefix;'))
    Path(name+'.ptx').write_text(s[:start]+code+s[s.index('    deferFit:',start):])
decl+='    default: abort();\n    }\n}\n'
s=oracle.replace('struct Audit {',decl+'struct Audit {')
s=s.replace('stat.wait_value(t+1,choice?s1:s0)>0',
    '(model_id?delayFit(t+1,stat,choice?s1:s0,held,y-rnd(m[choice].k*table[(t+1)*256]+m[choice].j*table[t*256],16),m[choice]):stat.wait_value(t+1,choice?s1:s0)>0)')
s=s.replace('int main(int argc,char **argv){','int main(int argc,char **argv){\n    if(getenv("MODEL"))model_id=atoi(getenv("MODEL"));')
assert 'model_id?delayFit' in s
Path('special.cpp').write_text(s)
Path('arms').write_text('fixed 0 67\ngram 0 71\nwait 0 80\n'+''.join(
    f'{k} {i} 80\n' for i,k in enumerate(models,1)))
