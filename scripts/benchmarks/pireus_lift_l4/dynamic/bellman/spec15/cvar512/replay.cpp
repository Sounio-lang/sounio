#define main original_main
#include "spec.cpp"
#undef main
#include <fstream>

struct Snapshot { S state; Y samples[4002]; };
static_assert(sizeof(Snapshot)==8144);
struct Record { I seed,w,n; Snapshot snap; };

static void compact(char** dirs){
    ofstream packed("records",ios::binary),events("events.csv");
    for(int start=1020;start<=1524;start+=8){
        string root=string(dirs[(start-1020)/128])+"/";
        ifstream in(root+"events"+to_string(start));
        ifstream raw(root+"states"+to_string(start),ios::binary);
        assert(in && raw);
        string line;
        getline(in,line);
        I index=0;
        for(int p=start;p<start+8;p++)
        for(int n:{250,4000})for(int noise=0;noise<2;noise++)for(int w:{224,288}){
            Panel panel{0,n,noise,p,n==250?256:250};
            for(int i=0;i<panel.lanes;i++,index++){
                if(line.empty())continue;
                int a,b,c,d,e,f;
                assert(sscanf(line.c_str(),"%d,%d,%d,%d,%d,%d",&a,&b,&c,&d,&e,&f)==6);
                if(b!=panel.seed(i)||f!=w)continue;
                assert(a==p && c==n && d==noise);
                Record r{b,w,n,{}};
                raw.seekg(index*sizeof(Snapshot));
                raw.read((char*)&r.snap,sizeof(Snapshot));
                assert(raw && r.snap.state[15]==w);
                packed.write((char*)&r,sizeof r);
                events<<line<<'\n';
                if(!getline(in,line))line.clear();
            }
        }
        assert(index==16192 && line.empty() && in.eof());
    }
    packed.close();events.close();assert(packed && events);
}

// Reference calls the original full update on every hypothetical prefix.
static pair<I,I> risk(S state,const Y *tab,int h,int k){
    I losses[16]{},saving=0;
    Y path[34*256]{};
    for(int t=2;t<18;t++)path[256*t]=tab[256*t];
    for(int r=0;r<16;r++){
        for(int t=0;t<h;t++)path[(18+t)*256]=path[(2+(r+t)%16)*256];
        S a=state,b=state;
        Audit x,y;
        auto f=run(a,path,16+h,4292,nullptr,x);
        auto s=run(b,path,16+h,5124,nullptr,y);
        if(s[31]!=1)return {0,0};
        saving=f[29]-s[29];
        assert(saving>0);
        losses[r]=s[20]-f[20]+saving;
    }
    sort(losses,losses+16);
    I sum=0;
    for(int i=0;i<k;i++)sum+=losses[15-i];
    return {sum,k*saving};
}

int main(int argc,char** argv){
    if(argc==6){compact(argv+2);return 0;}
    assert(argc==3);
    int h=atoi(argv[1]),k=atoi(argv[2]);
    guardArm=speculative=h!=0;
    model_id=2;
    I cfg=h?5124:4292;
    send(&cfg,8);
    ifstream packed("records",ios::binary);
    ofstream scores("scores");
    assert(packed && scores);
    vector<Record> lists[2];
    Record r;
    while(packed.read((char*)&r,sizeof r))lists[r.n==4000].push_back(r);
    assert(packed.eof());
    for(auto &list:lists){
        if(list.empty())continue;
        int n=list[0].n, lanes=n==250?256:250;
        vector<Y> buf((n+2)*256);
        for(int begin=0;begin<int(list.size());begin+=lanes){
            int count=min(lanes,int(list.size())-begin);
            I len=k?-n:n;
            send(&len,8);
            S states[256]{};
            I features[256][8]{};
            for(int i=0;i<lanes;i++){
                auto &rec=list[begin+i%count];
                states[i]=rec.snap.state;
                for(int j=0;j<n+2;j++)buf[j*256+i]=rec.snap.samples[j];
                Stat st;
                Model a,b;
                for(int t=3;t<=16;t++){
                    st.add(buf[t*256+i],buf[(t-1)*256+i],buf[(t+1)*256+i]);
                    if(t==15)a=st.fit();
                }
                b=st.fit();
                S prefix=states[i];
                Audit audit;
                I shadow=run(prefix,buf.data()+i,16,4292,nullptr,audit)[29];
                I x=buf[16*256+i],y=buf[17*256+i];
                I vals[]={a.k,a.j,b.k,b.j,x,y,shadow,h?4:0};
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
                buf[i]=h && (spectral || forced);
                buf[i+256]=b.k+32+(b.j==0?128:0)+256*k+(h==16?8192:0);
            }
            send(states,sizeof states);
            send(features,sizeof features);
            send(buf.data(),buf.size()*2);
            Row result[256]{};
            I traces[256][280]{};
            #pragma omp parallel for
            for(int i=0;i<lanes;i++){
                auto start=states[i];
                if(k && !buf[i]){
                    auto [sum,budget]=risk(start,buf.data()+i,h,k);
                    traces[i][274]=sum;traces[i][275]=budget;
                    buf[i]=sum>budget; // CPU only, after sending the original input.
                }
                Audit audit;
                traceOut=traces[i];
                Row &row=result[i];
                row=run(states[i],buf.data()+i,n,cfg,nullptr,audit);
                assert(row[30]==features[i][6]);
                if(!h)assert(row[25]==3);
                if(row[31]){
                    assert((row[31]<0)==(row[29]>=row[30] || buf[i]));
                    if(row[31]<0){
                        Audit other;
                        I ref[280]{};
                        traceOut=ref;
                        Row f=run(start,buf.data()+i,n,4292,nullptr,other);
                        assert(f[25]==3 && states[i]==start && row[19]-row[29]==f[19]-f[29]);
                        for(int j=0;j<274;j++)if(j!=39)assert(ref[j]==traces[i][j]);
                    }
                }
                traceOut=nullptr;
            }
            send(result,sizeof result);send(traces,sizeof traces);
            for(int i=0;i<count;i++){
                auto &rec=list[begin+i];
                scores<<rec.seed<<','<<rec.w;
                for(int j:{25,19,28,29,30,31})scores<<','<<result[i][j];
                scores<<','<<traces[i][274]<<','<<traces[i][275]<<'\n';
            }
        }
    }
    I end=0;send(&end,8);
    scores.close();assert(scores);
}
