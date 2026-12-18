"""Apply the frozen decision at the existing rollback branch."""
import sys
from pathlib import Path
def edit(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)

parent = Path(sys.argv[1])
ptx = edit(Path('Spec.ptx').read_text(), '    add.u64 %src,%src,1024;',
           '    .reg .b64 %flag; ld.global.s16 %flag,[%src]; add.u64 %src,%src,1024;')
Path('Guard.ptx').write_text(edit(ptx,'    setp.lt.s64 %p,%paid,%shadow; @%p bra observe;',
    '    setp.eq.s64 %p,%flag,0; setp.lt.and.s64 %p,%paid,%shadow,%p; @%p bra observe;'))
s = edit(Path('spec.cpp').read_text(),'static bool speculative;', 'static bool speculative,guardArm;')
Path('spec.cpp').write_text(edit(s,'if(speculative && a[29]>=a[30])',
    'if(speculative && (a[29]>=a[30] || (guardArm && table[0])))'))
s = edit((parent/'matched.cpp').read_text(),'speculative=atoi(argv[1])==1;',
         'guardArm=atoi(argv[1])==2; speculative=atoi(argv[1])!=0;')
s = edit(s,'first>=188 && first<=244 && (first-188)','first>=252 && first<=500 && (first-252)')
s = edit(s,'        send(buf.data(),buf.size()*2);','''        Model pairs[256][2]{};
        static_assert(sizeof(Model)==16);
        for(int i=0;i<p.lanes;i++){
            Stat st;
            for(int t=3;t<=16;t++){
                st.add(buf[t*256+i],buf[(t-1)*256+i],buf[(t+1)*256+i]);
                if(t>=15)pairs[i][t-15]=st.fit();
            }
            auto [a,b]=pairs[i];
            buf[i]=(a.j==-16 || abs(a.k)==16) && b.j==0 && abs(b.k)<16;
        }
        send(pairs,sizeof pairs);
        send(buf.data(),buf.size()*2);''')
s = edit(s,'reject==(result[i][29]>=fixed[29])','reject==(result[i][29]>=fixed[29] || (guardArm && buf[i]))')
s = edit(s,'%lld,%lld\\n",p.seed','%lld,%lld,%lld,%lld,%lld,%lld\\n",p.seed')
s = edit(s,'result[i][31]);','result[i][31],pairs[i][0].k,pairs[i][0].j,pairs[i][1].k,pairs[i][1].j);')
Path('matched.cpp').write_text(s)
s = edit((parent/'trace.sio').read_text(),'    var rep:', '    let pairs = heap_alloc(8192) as i64\n    var rep:')
s = edit(s,'if !receive_dyn(input,size) || ce_h2d','''if !receive_dyn(pairs,8192) || !receive_dyn(input,size) { return 18 }
        if !pack_flags(input,pairs) { return 19 }
        if ce_h2d''')
with open('trace.sio','a') as f:
    f.write(s)
