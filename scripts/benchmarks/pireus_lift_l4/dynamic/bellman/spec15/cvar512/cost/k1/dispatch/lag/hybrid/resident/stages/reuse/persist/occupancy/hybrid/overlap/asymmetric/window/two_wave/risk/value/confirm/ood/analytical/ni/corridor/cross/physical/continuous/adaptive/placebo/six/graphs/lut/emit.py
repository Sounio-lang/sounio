"""Generate a byte LUT, ballot reduction, and exhaustive CUDA test kernel."""
from pathlib import Path
from itertools import product
import re

source=Path('Publish.ptx').read_text()
start='    shl.b32 %lookup_e'
end='    ld.global.u32 %lookup_last'
def search(s):
    return s[s.index(start):s.index(end)]
original=search(source)
points=[tuple(map(int,x)) for x in re.findall(
    r'sub.s32 %lookup_x,%lookup_e,(\d+); sub.s32 %lookup_y,%lookup_w,(\d+);.*?mov.u32 %lookup_path,(\d+);',
    original,re.S)]
policy=[tuple(map(float,r.split()[1:])) for r in Path('policy').read_text().splitlines() if r.split()[0]=='65536']
assert len(points)==len(policy)==original.count('setp.lt.u64')==38
assert points==[(int(x*65536),int(y*65536),int(g>0)) for x,y,g in policy]
table=[]
ties=0
for h,v in product(range(5),range(129)):
    distances=[(v*512-x)**2+(h*16384-y)**2 for x,y,_ in points]
    pos=distances.index(min(distances))
    ties+=distances.count(distances[pos])>1
    cpu=min(policy,key=lambda row:(row[0]-v/128)**2+(row[1]-h/4)**2)
    assert points[pos][2]==int(cpu[2]>0)
    table.append(points[pos][2])
seen=set()
for counts in product(range(33),repeat=4):
    v=sum(counts)
    h=sum(x!=0 for x in counts)
    seen.add((v,h))
assert len(seen)==315
print('policy',len(policy),'cells',len(table),'ties',ties,'reachable',len(seen),'tuples',33**4)
Path('routes.csv').write_text('votes,hits,reachable,route\n'+''.join(
    f'{v},{h},{int((v,h) in seen)},{table[h*129+v]}\n' for h,v in product(range(5),range(129))))
const='.const .align 4 .u8 routes[645] = {'+','.join(map(str,table))+'};\n'
lut="""    mad.lo.u32 %lookup_i,%lookup_w,129,%lookup_e;
    cvt.u64.u32 %lookup_off,%lookup_i;
    mov.u64 %lookup_in,routes;
    add.u64 %lookup_in,%lookup_in,%lookup_off;
    ld.const.u8 %lookup_path,[%lookup_in];
"""
reduce="""
    .shared .align 4 .u32 counts[4];
    .reg .b32 %maskV,%countV,%offV;
    .reg .pred %leaderV;
    vote.sync.ballot.b32 %maskV,%voteV,0xffffffff;
    popc.b32 %countV,%maskV;
    shl.b32 %offV,%logicalWarp,2;
    setp.eq.u32 %leaderV,%logicalLane,0;
    @%leaderV st.shared.u32 [counts+%offV],%countV;
    mul.wide.u32 %offset,%logicalWarp,4;
    add.u64 %queue,%queue,%offset;
    @%leaderV st.global.u32 [%queue],%countV;
    bar.sync 0;
    setp.ne.u32 %p,%thread,0; @%p ret;
"""
reduce=reduce.replace('    @%leaderV st.shared.u32 [counts+%offV]', '''    .reg .b32 %sharedV;
    mov.u32 %sharedV,counts;
    add.u32 %sharedV,%sharedV,%offV;
    @%leaderV st.shared.u32 [%sharedV]''')
def reduction_tail(s):
    t=s[s.index('    mov.u32 %lookup_e,0;'):s.index('    st.global.u32 [%lookup_c+20]')]
    assert t.count('ld.global.u32')==4
    return t.replace('ld.global.u32 %lookup_x,[%lookup_in+', 'ld.shared.u32 %lookup_x,[counts+')
def once(s,key,t):
    assert s.count(key)==1,key
    return s.replace(key,t)
for base in ('Publish','ProbeTime'):
    s=Path(base+'.ptx').read_text()
    assert search(s)==original
    for mode in ('Lut','Warp','Both'):
        t=s
        if mode!='Warp':
            t=once(t,'    .visible .entry',const+'    .visible .entry')
            t=once(t,original,lut)
        if mode!='Lut':
            t=once(t,'    mov.u32 %thread,%tid.x;', '''    .reg .pred %voteV;
    setp.ne.u32 %voteV,0,0;
    mov.u32 %thread,%tid.x;''')
            a=t.index('    mov.u32 %slot,%logicalWarp;')
            b=t.index('    bra done;',a)
            t=t[:a]+'    setp.eq.u32 %voteV,0,0;\n'+t[b:]
            a=t.index('done:\n    bar.sync 0;')
            b=t.index('    .reg .b64 %lookup_c',a)
            t=t[:a]+'done:'+reduce+t[b:]
            a=t.index('    mov.u32 %lookup_e,0;')
            b=t.index('    st.global.u32 [%lookup_c+20]')
            t=t[:a]+reduction_tail(s)+t[b:]
        Path(mode+base+'.ptx').write_text(t)

# One CTA per tuple. Each warp casts its prescribed number of votes.
decl=source[source.index('    .reg .b64 %lookup_c'):source.index('    ld.param.u64 %lookup_c')]
test=""".version 7.8
.target sm_89
.address_size 64
"""+const+""".visible .entry dyn(.param .u64 dst){
    .reg .b32 %logicalWarp,%logicalLane,%thread,%number,%temp,%saved,%old;
    .reg .b64 %queue,%offset,%ptr;
    .reg .pred %p,%voteV;
    mov.u32 %number,%ctaid.x;
    mov.u32 %thread,%tid.x;
    shr.u32 %logicalWarp,%thread,5;
    and.b32 %logicalLane,%thread,31;
    mov.u32 %temp,%number;
    setp.ge.u32 %p,%logicalWarp,1; @%p div.u32 %temp,%temp,33;
    setp.ge.u32 %p,%logicalWarp,2; @%p div.u32 %temp,%temp,33;
    setp.ge.u32 %p,%logicalWarp,3; @%p div.u32 %temp,%temp,33;
    rem.u32 %temp,%temp,33;
    setp.lt.u32 %voteV,%logicalLane,%temp;
    ld.param.u64 %ptr,[dst];
    mul.wide.u32 %offset,%number,20;
    add.u64 %ptr,%ptr,%offset;
    mov.u64 %queue,%ptr;
"""+reduce+decl+reduction_tail(source)+"""
    mad.lo.u32 %saved,%lookup_w,256,%lookup_e;
"""+original+"""
    mov.u32 %old,%lookup_path;
    and.b32 %lookup_e,%saved,255;
    shr.u32 %lookup_w,%saved,8;
"""+lut+"""
    mad.lo.u32 %saved,%old,65536,%saved;
    mad.lo.u32 %saved,%lookup_path,131072,%saved;
    st.global.u32 [%ptr+16],%saved;
    ret;
}
"""
Path('Exhaustive.ptx').write_text(test)
