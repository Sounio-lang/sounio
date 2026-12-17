// Integer CPU oracle and fixtures for the resident dynamic benchmark.
#include <string>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdint>
#include <omp.h>
using namespace std;
using I=long long;
using U=uint64_t;
using S=array<I,17>;
using Row=array<I,32>;
using Y=int16_t;
static U mix(U z) {
    z*=0x9e3779b97f4a7c15ULL;
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    return z^(z>>31);
}
static U noise(U t,U seed) {
    U block=seed%32+320*(seed/32)+32*(t/1000000);
    return mix(1+t%1000000+block*1000000);
}
static I sq(I a){return a*a;}
static I rnd(I a,I d){return (a+(a<0?-1:1)*(d/2))/d;}
struct Model { I k=0,j=0; };
struct Stat {
    I xx=0,xz=0,zz=0,xy=0,zy=0,yy=0;
    void add(I x,I z,I y) {
        xx+=x*x; xz+=x*z; zz+=z*z; xy+=x*y; zy+=z*y; yy+=y*y;
    }
    bool identifiable(I variance) const {
        I trace=xx+zz;
        return trace>=32*variance && trace<=(1LL<<30)
               && 8*(xx*zz-xz*xz)>=trace*trace;
    }
    // Q8 prediction of clipped RMSE(t) - RMSE(t+1), from wait/model.json.
    I wait_value(int age,I variance) const {
        if(age<11)return 1064;
        I tr=xx+zz;
        if(tr<=0 || tr>(1LL<<30) || 16*(xx*zz-xz*xz)<tr*tr)
            return variance>=512?554:253;
        return age<15?95:-119;
    }
    I loss(Model m) const {
        return 256*yy+sq(m.k)*xx+sq(m.j)*zz+2*m.k*m.j*xz-32*(m.k*xy+m.j*zy);
    }
    Model fit() const {
        I best=INT64_MAX;
        Model result;
        for(I j:{-16,0}) for(I k=j-16;k<=16-j;k++){
            I l=loss({k,j});
            if(l<best){best=l;result={k,j};}
        }
        assert(best>=0);
        return result;
    }
};
static void tests() {
    for(int i=0;i<15625;i++){
        int h=i;
        I y[6],values[]={-5184,-1,0,1,5184};
        for(I &v:y){v=values[h%5];h/=5;}
        Stat s;
        for(int t=2;t<6;t++)s.add(y[t-1],y[t-2],y[t]);
        I best=INT64_MAX;
        Model b;
        for(I j:{-16,0}) for(I k=j-16;k<=16-j;k++){
            I l=0;
            for(int t=2;t<6;t++)l+=sq(16*y[t]-k*y[t-1]-j*y[t-2]);
            assert(l==s.loss({k,j}));
            if(l<best){best=l;b={k,j};}
        }
        assert(b.k==s.fit().k && b.j==s.fit().j);
    }
    Stat gram{16,0,16};
    assert(gram.identifiable(1) && !gram.identifiable(2));
    gram.xz=16;
    assert(!gram.identifiable(1));
    gram={1LL<<29,0,1LL<<29};
    assert(gram.identifiable(1));
    gram.xx++;
    assert(!gram.identifiable(1));
    Stat wait{16,0,16};
    assert(wait.wait_value(10,1)==1064 && wait.wait_value(14,1)==95);
    assert(wait.wait_value(15,1)==-119);
    wait.xz=16;
    assert(wait.wait_value(15,511)==253 && wait.wait_value(15,512)==554);
    assert(rnd(-8,16)==-1 && rnd(8,16)==1);
    fprintf(stderr,"BANK_PASS 15625 x 98\n");
}
struct Audit {
    I hidden=0;
    int recalls=0;
};
static Row run(S &s,const Y *table,int n,int cfg,const Y *latent,Audit &audit) {
    const S prev=s;
    auto &[k0,j0,n0,s0,k1,j1,n1,s1,active,count,x,z,vel,fast,ema,w,ev]=s;
    if(!w)ema=1024;
    int mode=cfg&7;
    int probe=cfg>>6;
    bool guarded=probe>=64, absolute=probe>=65;
    bool decided=false, vetoed=false;
    int stopAge=0;
    bool forcedAge=probe>=73 && probe<=79;
    I preSSE=0,at16=0,trace=0,det=0;
    bool dyn=mode>=2, locked=cfg&16, fresh=false;
    I gate=w?max(32LL,6*ema/256):1024,cap=w?max(16LL,ema/64):1024;
    I sum=0,up=0,down=0,initial=fast;
    bool trip=false, reject=false;
    Model m[2]={{k0,j0},{k1,j1}},pred=m[active];
    if(mode==5)pred={table[0],table[256]};
    Stat stat;
    Row a{};
    I &e=a[20],&l0=a[21],&l1=a[22],&p0=a[23],&p1=a[24],&choice=a[25];
    choice=active;
    for(int t=0;t<n;t++) {
        I y=table[(t+2)*256];
        I base=dyn?rnd(pred.k*x+pred.j*z,16):pred.k;
        if(dyn){
            if(!guarded || t>=2)stat.add(x,z,y);
            z=x;x=y;
        } else {
            sum+=y; l0+=sq(y-k0);l1+=sq(y-k1);
        }
        I err=y-base-fast;
        if(latent)audit.hidden+=sq(latent[t*256]-base-fast);
        e+=sq(err);
        up+=y-base-initial>gate/2;
        down+=y-base-initial<-(gate/2);
        trip|=abs(err)>gate;
        reject|=abs(y)>2048;
        I lim=clamp(3*ema/256,4LL,128LL);
        ema=(63*ema+256*min(cap,abs(err))+32)/64;
        if(!(cfg&8)){
            I v=abs(err)<=lim?(err+8)>>4:(err+4*vel+4)>>3;
            fast+=vel+v;vel=v;
        }
        if(!probe && t==63)a[18]=e;
        if(t==249)a[19]=e;
        if(t==15)at16=e;
        // Challenge a retrieved slot on samples 9..16 only. Use the
        // frozen slot even for the paired V3 refit, independent of fast.
        if(probe==70 && stopAge==10 && (t==10 || t==11)){
            fast=vel=0;
            if(t==11)pred=stat.fit();
        }
        bool review=(forcedAge && t+1==probe-63) || ((probe==71 || probe==72 || probe==80) && t>=9 && t<=15)
                    || (probe==67 && t==15) || (probe==69 && (t==11 || t==15))
                    || ((probe==68 || probe==70) && (t==9 || t==11 || t==15));
        if(review && audit.recalls && !vetoed){
            I held=stat.loss(m[choice])-(choice?p1:p0);
            if(forcedAge || held>8*1024*(choice?s1:s0)){
                if(forcedAge){
                    preSSE=e;
                    trace=stat.xx+stat.zz;
                    det=stat.xx*stat.zz-sq(stat.xz);
                }
                if(probe==80 && t<15 && stat.wait_value(t+1,choice?s1:s0)>0)continue;
                bool forced=probe==71 && !stat.identifiable(choice?s1:s0);
                if(forced && t<15)continue;
                stopAge=forced?116:t+1;
                vetoed=fresh=true;
                choice=1;
                pred=(probe==70 && stopAge==10)?Model{16,0}:stat.fit();
                fast=vel=0;
            }
        }
        if(decided)continue;
        int age=t+1;
        int used=age-2*guarded;
        bool ok0=false,ok1=false;
        if(probe>=63){
            if(age!=8 && !(probe==66 && (age==16 || age==32)))continue;
            I u=stat.loss(m[0]),v=stat.loss(m[1]);
            ok0=n0 && u<=1024*used*s0;
            ok1=n1 && v<=1024*used*s1;
            if(probe==66 && age<32 && ok0 && ok1 && max(u,v)<=2*min(u,v))continue;
        } else if(probe==1) {
            if(age<2)continue;
            if(age<32){
                if(!n1)continue;
                I u=stat.loss(m[0]),v=stat.loss(m[1]);
                if(max(u,v)<2*min(u,v) || abs(u-v)<=8*256*(active?s1:s0))continue;
            }
        } else if(age!=(probe?probe:32))continue;
        decided=true;
        if(probe)a[18]=age;
        a[17]=e;
        if(!dyn)continue;
        p0=stat.loss(m[0]); p1=stat.loss(m[1]);
        if(mode==5)continue;
        Model refit=stat.fit();
        choice=n1 && p1<p0;
        I threshold=2*stat.loss(refit)+used*256*(active?s1:s0);
        fresh=!n0 || stat.loss(m[choice])>threshold;
        if(absolute){
            choice=ok1 && (!ok0 || p1<p0);
            fresh=!ok0 && !ok1;
        }
        if(fresh)choice=n0 && mode!=2;
        bool change=fresh || choice!=active;
        audit.recalls=!fresh && change;
        pred=(fresh || (change && mode==3))?refit:m[choice];
        if(change)fast=vel=0;
    }
    assert(decided);
    a[28]=pred.k;a[29]=pred.j;a[30]=x;a[31]=fast;
    if(cfg&32)reject=trip && 2*max(up,down)<=n;
    if(dyn){l0=stat.loss(m[0]);l1=stat.loss(m[1]);}
    if(reject) {
        s=prev;
        a[27]=1;
    } else if(mode==1){
        ev=l0-l1;
        if(min(abs(sum-k0*n),abs(sum-k1*n))>=32*n){
            k1=rnd(sum,n);count=1;
        } else if(ev>0){
            count=max(1LL,count)+1;
            if(count==33){swap(k0,k1);count=0;a[26]=1;}
        } else count=0;
        active=count>0;
        if(pred.k!=(active?k1:k0))vel=fast=0;
    } else if(!mode){
        I delta=sum-pred.k*n;
        if(active && abs(sum-k0*n)<=16*n) {
            active=k1=count=ev=fast=vel=0;
        } else {
            if(abs(delta)<32*n || delta*count<0)ev=count=0;
            if(abs(delta)>=32*n) {
                ev+=sum; count+=delta>0?1:-1;
                if(abs(count)==4){
                    k1=rnd(ev,4*n); active=1;
                    ev=count=vel=fast=0;
                }
            }
        }
    } else if(mode!=5){
        Model fit=stat.fit();
        ev=(l0-p0)-(l1-p1);
        count=ev>0 && n1 && !fresh?count+1:0;
        active=choice;
        if(active || !locked || !n0){
            int o=4*active;
            s[o]=fit.k;s[o+1]=fit.j;
            s[o+2]=(active && fresh?0:s[o+2])+1;
            s[o+3]=max(1LL,stat.loss(fit)/(256*(n-2*guarded)));
        }
        if(!locked && count==32){
            for(int j=0;j<4;j++)swap(s[j],s[j+4]);
            active^=1;count=0;a[26]=1;
        }
    }
    if(probe>=63 && fresh)choice=vetoed?(probe>=68?stopAge:3):2; // Audit only, after state update.
    if(forcedAge){
        a[21]=preSSE;a[22]=at16;a[23]=trace;a[24]=det;
    }
    if(reject)assert(prev==s);
    w++;
    copy(s.begin(),s.end(),a.begin());
    return a;
}
struct Panel {
    int scene,n,stress,panel,lanes;
    int seed(int i)const{return 7471104+panel*1048576+512*stress+256*(n==250)+i;}
    int boundary(int i,int r) const {
        int b[]={0,80,144,224,288};
        return b[r]+(scene==5 && r?int(mix(U(seed(i))*100+r)%9)-4:0);
    }
    int phase(int i,int w)const {
        int r=4;
        while(w<boundary(i,r))--r;
        return r;
    }
    int length()const{return scene==1||scene==3?16:scene==2||scene==4?64:0;}
    bool fake(int w)const{
        return (w>=8 && w<8+length()) || (w>=152 && w<152+length());
    }
    void generate(int i,Y *buf,Y *latent)const{
        int amp=64<<(i%5);
        array<int,50> cycle;
        for(int j=0;j<25;j++){
            cycle[j]=lround(amp*sin(acos(-1.)*j/25));
            cycle[j+25]=-cycle[j];
        }
        auto sorted=cycle;
        sort(sorted.begin(),sorted.end());
        U id=seed(i),key=id<<32;
        Model earlier[3]{},last{},fixed{};
        I ar=0;
        int prev=-1;
        for(int w=0;w<368;w++){
            int r=phase(i,w),label=r==4?2:r%2;
            if(prev!=label) {
                if(prev>=0)earlier[prev]=last;
                fixed=earlier[label];prev=label;
            }
            Y *tab=buf+(n+2)*256*w+i;
            tab[0]=fixed.k;tab[256]=fixed.j;
            int start=mix(key+10+r)%50;
            bool swapB=(fake(w)&&scene>=3)||(scene==9 && w>=8)||
                (scene==10 && ((w>=8 && w<72)||w>=152))||
                (scene==11 && ((w>=8 && w<24)||w>=152));
            int bphase=mix(key+100+(w>=152))%50;
            Stat st;
            I x=0,z=0;
            for(int t=0;t<n;t+=50){
                U index=U(w)*n+t;
                bool shuffleAll=scene==6 || (fake(w)&&scene<=2);
                array<int,50> seq=cycle;
                if(shuffleAll)for(int j=49;j>0;j--)swap(seq[j],seq[mix(key+10000000+index+j)%(j+1)]);
                array<pair<int,int>,50> rank;
                if(label==2){
                    for(int j=0;j<50;j++){
                        ar=3*ar/4+int(mix(key+20000000+index+j)%(amp/2+1))-amp/4;
                        rank[j]={ar,j};
                        if(scene==8)seq[j]=ar;
                    }
                    if(scene!=8 && !shuffleAll){
                        sort(rank.begin(),rank.end());
                        for(int j=0;j<50;j++)seq[rank[j].second]=sorted[j];
                    }
                }
                for(int j=0;j<50;j++){
                    U rv=noise(index+j,id);
                    I eps=(int((rv>>3)&15)-7-int((rv>>7)&1))*(stress?8:1);
                    I clean=(label==2?seq[j]:cycle[(start+(label?9:1)*j)%50])+eps;
                    I y=swapB?cycle[(bphase+9*j)%50]+eps:shuffleAll?seq[j]+eps:clean;
                    if(scene!=7 && (w==95||w==245) && t+j==n-1)y+=4096;
                    assert(abs(y)<=5184);
                    if(fake(w))latent[(w*n+t+j)*256+i]=clean;
                    tab[(2+t+j)*256]=y;
                    if(w==79 || w==143 || w==boundary(i,2)-1 || w==boundary(i,1)-1){
                        st.add(x,z,y);z=x;x=y;
                    }
                }
            }
            if(w==boundary(i,2)-1 || w==boundary(i,1)-1)last=st.fit();
        }
    }
};
static void send(const void *a,size_t size){assert(fwrite(a,1,size,stdout)==size);}
static void generate(Panel p){
    size_t size=368ULL*256*(p.n+2);
    vector<Y> buf(size),latent(size);
    #pragma omp parallel for
    for(int i=0;i<p.lanes;i++)p.generate(i,buf.data(),latent.data());
    send(buf.data(),size*2);
    if(p.length())send(latent.data(),size*2);
}
struct Result {
    I forkC=0,choiceB=0,choiceC=0;
    I sse[5][6]{},fork[2]{},hidden=0,seen=0;
    int rolls=0,bad=0,swaps=0,falseSwaps=0,recall[2]{},falseActive=0;
    U hash=0;
    int wrong=0,first[3]={-1,-1,-1},back[2]={-1,-1};
    U prefixes[4]{};
    string actions;
};
int main(int argc,char **argv){
    if(argc==1){tests();return 0;}
    if(argc==2 && !strcmp(argv[1],"probe-tests")){
        // Perturb the entire suffix after the stopping time, including t+1.
        vector<Y> y(252*256);
        for(int policy:{1,2,4,8,16,32,63,64,65,66,67,68,69,70,71,72,80})for(int v:{3,4})for(int id=0;id<100;id++){
            S init={32,-16,1,1,14,-16,1,1,0,0,10,15,0,0,1024,1,0};
            if(id==0)init[6]=0;
            if(id==1)init[4]=32;
            for(int t=0;t<250;t++)y[(t+2)*256]=int(mix(id*1000+t)%2001)-1000;
            Audit a; S s=init;
            auto r=run(s,y.data(),250,64*policy+v,nullptr,a);
            if(id<2 && policy==1)assert(r[18]==32);
            for(int t=policy>=67?16:r[18];t<250;t++)y[(t+2)*256]=1500;
            auto q=run(init,y.data(),250,64*policy+v,nullptr,a);
            for(int j:{17,18,23,24,25,28,29})assert(r[j]==q[j]);
        }
        // Constant prefix selects slot 1. With variance 1, a constant
        // increment of 2 is exactly on the MSE boundary, 3 contradicts it.
        for(int v:{3,4})for(int value:{2,3}){
            S init={-16,0,1,1,16,0,1,1,0,0,0,0,0,0,1024,1,0};
            for(int t=0;t<250;t++)y[(t+2)*256]=t<8?100:value;
            S copy=init;
            for(int t=8;t<250;t++)y[(t+2)*256]=100+(t<16?t-7:8)*value;
            Audit a;
            auto r=run(init,y.data(),250,64*67+v,nullptr,a);
            assert(a.recalls && r[25]==(value==2?1:3));
            for(int t=16;t<250;t++)y[(t+2)*256]=-1000;
            auto q=run(copy,y.data(),250,64*67+v,nullptr,a);
            for(int j:{17,18,23,24,25,28,29})assert(r[j]==q[j]);
        }
        // One budget of 32 squared units. A constant increment of 4
        // ties at 10 and crosses at 12. An increment of 5 crosses at 10.
        for(int policy:{68,69,70})for(int v:{3,4})for(int value:{2,3,4,5}){
            S init={-16,0,1,1,16,0,1,1,0,0,0,0,0,0,1024,1,0};
            S copy=init;
            for(int t=0;t<250;t++)y[(t+2)*256]=100+clamp(t-7,0,8)*value;
            Audit a;
            auto r=run(init,y.data(),250,64*policy+v,nullptr,a);
            int stop=value==2?1:value==5 && policy!=69?10:12;
            assert(a.recalls && r[25]==stop);
            for(int t=stop==1?16:(policy==70?max(stop,12):stop);t<250;t++)y[(t+2)*256]=-1000;
            auto q=run(copy,y.data(),250,64*policy+v,nullptr,a);
            for(int j:{17,18,23,24,25,28,29})assert(r[j]==q[j]);
        }
        for(int v:{3,4})for(int policy:{71,72})for(bool pulse:{false,true}){
            S init={-16,0,1,1,16,0,1,1,0,0,0,0,0,0,1024,1,0};
            for(int t=0;t<250;t++)y[(t+2)*256]=pulse && t==8?1000:100+clamp(t-7,0,8)*5;
            Audit a;
            auto r=run(init,y.data(),250,64*policy+v,nullptr,a);
            assert(a.recalls && r[25]==(policy==72?10:pulse?11:116));
        }
        fprintf(stderr,"PREFIX_PASS 3400\n");return 0;
    }
    int n=atoi(argv[1]),cfg=atoi(argv[5]),timed=atoi(argv[6]),rev=atoi(argv[7]);
    Panel p{atoi(argv[2]),n,atoi(argv[3]),atoi(argv[4]),n==250?256:250};
    if(cfg<0){generate(p);return 0;}
    size_t size=368ULL*256*(n+2);
    vector<Y> buf(size),latent(p.length()?size:0);
    assert(fread(buf.data(),2,size,stdin)==size);
    if(p.length())assert(fread(latent.data(),2,size,stdin)==size);
    I header[]={cfg,n,timed,rev};
    send(header,sizeof header);
    bool cf=(rev==2 || rev==3) && cfg==4292;
    int lastArm=rev==3?80:79;
    vector<array<Row,256>> clones(cf?lastArm-67:0);
    I variance[256]{};
    FILE *events=cf?fopen("events","w"):nullptr;
    assert(!cf || events);
    Result result[256];
    S states[256]{};
    Row rows[16][256]{},fork[256]{};
    if(argc>8)for(auto &s:states){s[0]=37;s[2]=1;s[3]=37;s[10]=37;s[11]=-37;}
    for(int g=0;g<23;g++){
        send(buf.data()+g*16*256*(n+2),16*256*(n+2)*2);
        bool branch=(cfg&7)==4 && (g==9 || g==14 || ((cfg>>6)>=63 && g==18));
        #pragma omp parallel for
        for(int i=0;i<p.lanes;i++){
            Result &res=result[i];
            for(int u=0;u<16;u++){
                int w=g*16+u,r=p.phase(i,w),t=w-p.boundary(i,r);
                const Y *tab=buf.data()+w*256*(n+2)+i;
                S copy=states[i];
                Audit a;
                Row &row=rows[u][i];
                row=run(states[i],tab,n,cfg,p.fake(w)?latent.data()+w*n*256+i:nullptr,a);
                if((cfg>>6)>=68 && (w==224 || w==288)){
                    S base=copy;
                    Audit audit;
                    auto fixed=run(base,tab,n,67*64+(cfg&63),nullptr,audit);
                    assert((fixed[25]==3)==(row[25]>=10));
                    if(row[25]<10 || row[25]>=16){
                        if(row[25]>=16)fixed[25]=row[25];
                        assert(row==fixed);
                    }
                }
                if(cf && (w==224 || w==288)){
                    variance[i]=copy[4*(1-copy[8])+3];
                    for(int arm=68;arm<=lastArm;arm++){
                        S base=copy;
                        Audit extra;
                        auto &q=clones[arm-68][i];
                        q=run(base,tab,n,arm*64+4,nullptr,extra);
                        assert(q[17]==row[17] && a.recalls==extra.recalls);
                        if(arm>=73 && arm<=79 && a.recalls)assert(q[25]==arm-63);
                    }
                }
                if(branch && !u){
                    Audit extra;
                    fork[i]=run(copy,tab,n,cfg-1,nullptr,extra);
                    assert(fork[i][17]==row[17] && fork[i][25]==row[25] && (!(cfg>>6) || fork[i][18]==row[18]));
                }
                if((cfg>>6)>=63){
                    if(w==224)res.choiceB=row[25];
                    if(w==288){
                        res.choiceC=row[25];
                        if(branch)res.forkC=fork[i][19];
                    }
                }
                if((cfg&7)==4 && !t && (r==2||r==3)){
                    Audit extra;
                    if(branch && !u)res.fork[r-2]=fork[i][19];
                    else res.fork[r-2]=run(copy,tab,n,cfg-1,nullptr,extra)[19];
                    res.recall[r-2]=a.recalls;
                }
                for(int j=0;j<4;j++)if(!t)res.sse[r][j]=row[17+j];
                res.sse[r][t<4?4:5]+=row[20];
                if(p.fake(w)){
                    res.hidden+=a.hidden;res.seen+=row[20];
                    res.falseSwaps+=row[26];
                    res.falseActive+=row[8];
                }
                res.rolls+=row[27];res.bad+=row[27] && w!=95 && w!=245;
                res.swaps+=row[26];
                if(row[26] || row[27] || row[25]!=row[8] || a.recalls){
                    res.actions+=to_string(w)+(row[27]?"r":row[26]?"p":"s")+";";
                }
                for(I v:row)res.hash=mix(res.hash+v+1);
                int at[]={23,71,167,215};
                for(int k=0;k<4;k++)if(w==at[k])res.prefixes[k]=res.hash;
                // Classify temporal fits by the nearer clean lag-one gain.
                auto regime=[](I k,I j){return k*1000>710*(16-j)?0:1;};
                if((cfg&7)>=2 && (cfg&7)<5){
                    int current=regime(row[4*row[8]],row[4*row[8]+1]);
                    if(r<4 && regime(row[0],row[1])!=r%2)res.wrong++;
                    if(r>=1 && r<4 && current==r%2 && res.first[r-1]<0)res.first[r-1]=t;
                    for(int b=0;b<2;b++){
                        int age=w-(b?152:8)-p.length();
                        if(p.length() && age>=0 && age<72-p.length() && current==0 && res.back[b]<0)
                            res.back[b]=age;
                    }
                }
            }
        }
        if(cf && (g==14 || g==18)){
            for(auto &batch:clones)send(batch.data(),sizeof batch);
            for(int i=0;i<p.lanes;i++){
                auto &base=rows[0][i];
                // One row per stream, including those without a switch.
                fprintf(events,"%d,%d,%d,%d,%d,%d,%lld",p.panel,p.seed(i),n,p.stress,64<<(i%5),16*g,variance[i]);
                for(int arm=67;arm<=lastArm;arm++){
                    const auto &q=arm==67?base:clones[arm-68][i];
                    fprintf(events,",%lld,%lld",q[25],q[19]);
                    if(arm>=73 && arm<=79)for(int j=21;j<=24;j++)fprintf(events,",%lld",q[j]);
                }
                fprintf(events,",%lld,%lld\n",base[23],base[24]);
            }
        }
        if(branch)send(fork,sizeof fork);
        send(rows,sizeof rows);
    }
    if(events)assert(!fclose(events));
    FILE *out=fopen("score","w");
    assert(out);
    for(int i=0;i<p.lanes;i++){
        auto &r=result[i];
        fprintf(out,"%d,%d,%d,%d,%d,%d,%d",p.panel,p.scene,cfg,p.seed(i),n,p.stress,64<<(i%5));
        for(auto &phase:r.sse)for(I v:phase)fprintf(out,",%lld",v);
        fprintf(out,",%lld,%lld,%d,%d,%d,%d,%d,%d,%d,%lld,%lld,%llu,%s",
                r.fork[0],r.fork[1],r.recall[0],r.recall[1],r.rolls,r.bad,r.swaps,r.falseSwaps,r.falseActive,
                r.hidden,r.seen,(unsigned long long)r.hash,r.actions.c_str());
        for(U hash:r.prefixes)fprintf(out,",%llu",(unsigned long long)hash);
        fprintf(out,",%d,%d,%d,%d,%d,%d",r.wrong,r.first[0],r.first[1],r.first[2],r.back[0],r.back[1]);
        if((cfg>>6)>=63)fprintf(out,",%lld,%lld,%lld",r.forkC,r.choiceB,r.choiceC);
        fputc(10,out);
    }
    assert(!fclose(out));
    return 0;
}
