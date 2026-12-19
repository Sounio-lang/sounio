"""Generate the concurrent probe, speculative workers and replay paths."""
from pathlib import Path


def extend(s, param):
    return s.replace(') {', ', .param '+param+') {', 1)


# Control words: final, changed, prediction, unused, unused, votes, hits,
# raw lookup, publication (0 pending, 1 B, 2 D), retry (2 means no retry).
s = extend(Path('Fused.ptx').read_text(),'.u32 force')
s = s.replace('    st.global.u32 [%lookup_c],%lookup_path;', """
    ld.param.u32 %lookup_i,[force];
    setp.lt.u32 %lookup_p,%lookup_i,2;
    @%lookup_p mov.u32 %lookup_path,%lookup_i;
    st.global.u32 [%lookup_c],%lookup_path;
    setp.ne.u32 %lookup_p,%lookup_last,%lookup_path;
    selp.u32 %lookup_i,%lookup_path,2,%lookup_p;
    st.global.u32 [%lookup_c+36],%lookup_i;
    add.u32 %lookup_i,%lookup_path,1;
    st.release.gpu.global.u32 [%lookup_c+32],%lookup_i;
""")
Path('Publish.ptx').write_text(s)


def speculate(s, packed):
    # Prediction is constant over the entire launch. At the validation
    # boundary drop a wrong prediction if the new route is already known.
    s = s.replace('ld.global.u32 %tmp,[%offset+0];','ld.global.u32 %tmp,[%offset+8];')
    s = s.replace('ld.global.u32 %tmp,[%offset];','ld.global.u32 %tmp,[%offset+8];')
    hook = '    setp.ne.u32 %p,%t,15; @%p bra observe;'
    assert s.count(hook)==1 and '[%offset+8]' in s
    cancel = f"""
    ld.param.u64 %offset,[control];
    ld.acquire.gpu.global.u32 %tmp,[%offset+32];
    setp.eq.u32 %p,%tmp,{1 if packed else 2};
"""
    if not packed:
        cancel += '    bar.red.or.pred %p,0,%p;\n'
    return s.replace(hook,hook+cancel+'    @%p ret;\n')


def replay(s, gather=False):
    # Corrected paths and D gather must never see provisional state.
    if not gather:
        s = s.replace('ld.global.u32 %tmp,[%offset+0];','ld.global.u32 %tmp,[%offset+36];')
        s = s.replace('ld.global.u32 %tmp,[%offset];','ld.global.u32 %tmp,[%offset+36];')
        assert '[%offset+36]' in s
    hook = 'add.u64 %state,%state,%offset;'
    assert s.count(hook)==1
    s = extend(s,'.u64 initial')
    s = s.replace(hook,hook+"""
    .reg .b64 %original;
    ld.param.u64 %original,[initial]; add.u64 %original,%original,%offset;""")
    lines = [line.replace('[%state+', '[%original+') if 'ld.global' in line else line
             for line in s.splitlines()]
    assert sum('[%original+' in line for line in lines)==34
    return '\n'.join(lines)+'\n'


for n in (16,250):
    suffix = '16' if n==16 else ''
    b = Path(f'Guard{n}.ptx').read_text()
    d = Path(f'GateSelect{suffix}.ptx').read_text()
    g = Path(f'GateGatherMax{suffix}.ptx').read_text()
    for tag, code in [('StartB',speculate(b,False)),('StartD',speculate(d,True)),
                      ('RetryB',replay(b)),('RetryD',replay(d)),('FinishD',replay(g,True))]:
        Path(f'{tag}{n}.ptx').write_text(code)
