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
         'int arm=atoi(argv[1]); guardArm=arm>=2; speculative=atoi(argv[1])!=0;')
s = edit(s,'first>=188 && first<=244 && (first-188)','first>=508 && first<=1012 && (first-508)')
s = edit(s,'        send(buf.data(),buf.size()*2);','''        Model pairs[256][2]{}; I features[256][8]{};
        static_assert(sizeof(Model)==16);
        for(int i=0;i<p.lanes;i++){
            Stat st;
            for(int t=3;t<=16;t++){
                st.add(buf[t*256+i],buf[(t-1)*256+i],buf[(t+1)*256+i]);
                if(t>=15)pairs[i][t-15]=st.fit();
            }
            auto [a,b]=pairs[i];
            S prefix=states[i];
            Audit audit;
            I shadow=run(prefix,buf.data()+i,16,4292,nullptr,audit)[29];
            I x=buf[16*256+i], y=buf[17*256+i];
            I vals[]={a.k,a.j,b.k,b.j,x,y,shadow,arm};
            copy(vals,vals+8,features[i]);
            bool spectral=(a.j==-16 || abs(a.k)==16) && b.j==0 && abs(b.k)<16;
            bool forced=false;
            if(!a.j && !b.j && abs(a.k)<16 && abs(b.k)<16 && a.k!=b.k){
                I err=y-rnd(a.k*x,16), kick=(err+4)>>3;
                I next=rnd(b.k*y,16), gap=rnd(a.k*y,16)+kick-next;
                I vel=(4*kick-gap+4)>>3;
                I gap2=rnd(a.k*next,16)+2*kick+vel-rnd(b.k*next,16);
                I saved=shadow-sq(err);
                forced=saved>0 && abs(err)>128 && abs(gap)>128 && sq(gap)+sq(gap2)>saved;
            }
            buf[i]=((arm==2 || arm==4) && spectral) || (arm>=3 && forced);
        }
        send(features,sizeof features);
        send(buf.data(),buf.size()*2);''')
s = edit(s,'reject==(result[i][29]>=fixed[29])','reject==(result[i][29]>=fixed[29] || (guardArm && buf[i]))')
s = edit(s,'%lld,%lld\\n",p.seed','%lld,%lld,%lld,%lld,%lld,%lld\\n",p.seed')
s = edit(s,'%lld,%lld\\n",p.seed','%lld,%lld,%lld,%lld\\n",p.seed')
s = edit(s,'result[i][31]);','result[i][31],pairs[i][0].k,pairs[i][0].j,pairs[i][1].k,pairs[i][1].j,features[i][4],features[i][5]);')
s=edit(s,'if(speculative && result[i][31]){','''assert(features[i][6]==result[i][30]);
            if(speculative && result[i][31]){''')
Path('matched.cpp').write_text(s)
s = edit((parent/'trace.sio').read_text(),'    var rep:', '    let pairs = heap_alloc(16384) as i64\n    var rep:')
s = edit(s,'if !receive_dyn(input,size) || ce_h2d','''if !receive_dyn(pairs,16384) || !receive_dyn(input,size) { return 18 }
        if !pack_flags(input,pairs) { return 19 }
        if ce_h2d''')
with open('trace.sio','a') as f:
    f.write(s)
