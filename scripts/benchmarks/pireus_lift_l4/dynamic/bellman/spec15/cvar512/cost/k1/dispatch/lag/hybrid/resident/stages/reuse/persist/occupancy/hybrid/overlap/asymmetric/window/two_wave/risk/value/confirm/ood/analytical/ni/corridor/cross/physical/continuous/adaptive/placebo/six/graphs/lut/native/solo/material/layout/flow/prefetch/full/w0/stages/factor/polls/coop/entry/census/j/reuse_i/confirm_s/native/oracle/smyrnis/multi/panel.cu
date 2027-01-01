// Correctness replay. Per-subject state layouts exclude batch inputs and audit outputs.
#ifdef __CUDACC__
#define FN __device__
#else
#include <cmath>
#include <cstdio>
#define FN
#endif
using I = long long;
struct AR {
    I n,x,z,sx,sz,sy,xx,xz,zz,xy,zy;
    FN void push(I y) {
        ++n; sx+=x; sz+=z; sy+=y; xx+=x*x; xz+=x*z; zz+=z*z;
        xy+=x*y; zy+=z*y; z=x; x=y;
    }
    FN double predict() const {
        double a=n*xx-sx*sx,b=n*xz-sx*sz,c=n*zz-sz*sz,d=n*xy-sx*sy,e=n*zy-sz*sy;
        double det=a*c-b*b;
        return (sy+((d*c-b*e)/det)*(n*x-sx)+((a*e-b*d)/det)*(n*z-sz))/n;
    }
};
struct Scalar { I c; double gain; };
struct Var { double coef[9][4]; I x[4],z[4]; };
struct Fast { I f,v,m; };
struct Gain { I num,den; };
struct Model {
    I x,z,k,j,cap,s,xx,xz,zz,xy,zy,yy;
    FN I loss(I a,I b) const {
        return 256*yy+a*a*xx+b*b*zz+2*a*b*xz-32*(a*xy+b*zy);
    }
    FN I predict() const {
        I v=k*x+j*z;
        return (v+(v<0?-8:8))/16;
    }
    // All 104 warmups have exactly one occupied active profile.
    // Only the first eight samples can trigger a profile change.
    FN bool push(int t,I y) {
        if(t>=2 && t<=7){
            xx+=x*x; xz+=x*z; zz+=z*z; xy+=x*y; zy+=z*y; yy+=y*y;
        }
        z=x; x=y;
        if(t!=7 || loss(k,j)<=6144*s) return false;
        I best=0x7fffffffffffffffLL;
        for(I b=-16;b<=0;b+=16) for(I a=b-16;a<=16-b;++a){
            I l=loss(a,b);
            if(l<best){best=l;k=a;j=b;}
        }
        return true;
    }
};
// Dyads follow sedenion_adaptation.sio. Adjacent ROIs share both
// physical coordinates, using complementary signed projections.
struct Bank {
    volatile I h[16];
    FN I slot(int a) const { return a==0?6:a==1?4:a==2?5:7; }
    FN I sign(int a,int r) const {return ((a^r)&1)?1:-1;}
    FN I get(int r,int component) const {
        int a=(r&2)+component,i=slot(a);
        return (h[i]+sign(a,r)*h[i^9])/2;
    }
    FN Fast read(int r) const {return {get(r,0),get(r,1),h[r]};}
    FN void put(int r,Fast f) {
        for(int q=0;q<2;++q){
            int a=(r&2)+q,i=slot(a);
            I delta=(q?f.v:f.f)-get(r,q);
            h[i]=h[i]+delta;
            h[i^9]=h[i^9]+sign(a,r)*delta;
        }
        h[r]=f.m;
    }
};
struct A { AR ar[4]; Scalar ew[4]; };
struct C { AR ar[4]; Model gp[4]; Fast fast[4]; };
struct D { AR ar[4]; Model gp[4]; Bank bank; };
struct E { AR ar[4]; Model gp[4]; Bank bank; Gain gain[4]; };
FN I lo(I a,I b){return a<b?a:b;}
FN I hi(I a,I b){return a>b?a:b;}
FN Fast update(Fast old,I err,I cap) {
    I ab=err<0?-err:err,lim=lo(128,hi(4,3*old.m/256));
    I v=ab<=lim?(err+8)>>4:(err+4*old.v+4)>>3;
    return {old.f+old.v+v,v,(63*old.m+256*lo(cap,ab)+32)>>6};
}
FN void replay(int id,const I* data,const I* warm,const double* coef,double* pred,I* trace){
    int subject=id/5,source=id%5-1;
    data+=subject*4*292; warm+=subject*4*21; coef+=subject*36;
    // Fuse identical immutable models and common AR updates in the audit.
    // Report standalone sizes, including a private AR for each arm.
    AR ar[4]={}; Model gp[4]={}; Scalar ew[4]; Fast independent[4];
    Bank shared={},gated={}; Gain gain[4]; Var var;
    for(int t=0;t<9;++t) for(int r=0;r<4;++r) var.coef[t][r]=coef[4*t+r];
    for(int r=0;r<4;++r){
        const I* y=data+292*r;
        const I* w=warm+21*r;
        ar[r].z=y[0]; ar[r].x=y[1];
        for(int t=2;t<146;++t) ar[r].push(y[t]);
        var.x[r]=y[145];var.z[r]=y[144];
        union {I i;double d;} bits;
        bits.i=w[20];
        ew[r]={w[19],bits.d}; gain[r]={w[17],w[18]};
        gp[r]={w[10],w[11],w[0],w[1],hi(16,w[14]>>6),w[3]};
        independent[r]={w[13],w[12],w[14]};
        shared.put(r,independent[r]);gated.put(r,independent[r]);
    }
    for(int t=0;t<146;++t){
        I obs[4];
        for(int r=0;r<4;++r){
            int row=(id*146+t)*4+r;
            double* out=pred+row*5;
            I* log=trace+row*16;
            double a=ar[r].predict();
            out[0]=a+ew[r].gain*ew[r].c;
            double value=var.coef[0][r]*128;
            for(int p=0;p<4;++p) value+=var.coef[1+p][r]*var.x[p];
            for(int p=0;p<4;++p) value+=var.coef[5+p][r]*var.z[p];
            out[1]=value;
            Fast b=shared.read(r),g=gated.read(r);
            I base=gp[r].predict(),ci=base+independent[r].f,cd=base+b.f,cg=base+g.f;
            bool open=gated.h[8+r]>0;
            I issued=open?cg:0;
            double scale=double(lo(hi(0,gain[r].num),gain[r].den))/hi(1,gain[r].den);
            out[2]=a+0.25*ci;out[3]=a+0.25*cd;out[4]=a+scale*issued;

            obs[r]=data[292*r+146+t]+((source==r && t>=64 && t<68)?512:0);
            I y=(I)nearbyint(obs[r]-a);
            ar[r].push(obs[r]);
            ew[r].c=(7*ew[r].c+y+4)>>3;
            gain[r].num+=issued*y;gain[r].den+=issued*issued;
            I cap=gp[r].cap;
            independent[r]=update(independent[r],y-ci,cap);
            shared.put(r,update(b,y-cd,cap));
            I diff=y*y-(y-cg)*(y-cg);
            bool undo=open && diff<0;
            // Snapshot is verification instrumentation. Undo needs only g.
            I before[16];
            for(int j=0;j<16;++j) before[j]=gated.h[j];
            gated.put(r,update(g,y-cg,cap));
            Fast tentative=gated.read(r);
            if(undo) gated.put(r,g);
            I mismatch=0;
            if(undo) for(int j=0;j<16;++j) mismatch+=(before[j]!=gated.h[j]);
            Fast committed=gated.read(r);
            gated.h[8+r]=((7*gated.h[8+r])>>3)+diff;
            log[0]=ci;log[1]=cd;log[2]=issued;log[3]=open;log[4]=undo;log[5]=mismatch;
            log[6]=g.f;log[7]=g.v;log[8]=g.m;
            log[9]=tentative.f;log[10]=tentative.v;log[11]=tentative.m;
            log[12]=committed.f;log[13]=committed.v;log[14]=committed.m;
            bool reset=gp[r].push(t,y);
            log[15]=reset;
            if(reset){
                independent[r].f=independent[r].v=0;
                shared.put(r,{0,0,independent[r].m});
                gated.put(r,{0,0,committed.m});
            }
        }
        for(int r=0;r<4;++r){var.z[r]=var.x[r];var.x[r]=obs[r];}
    }
}
#ifdef __CUDACC__
extern "C" __global__ void dyn(I* data,I* warm,double* coef,double* pred,I* trace,I* sizes){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<130) replay(i,data,warm,coef,pred,trace);
    if(!i){
        sizes[0]=sizeof(A);sizes[1]=sizeof(Var);sizes[2]=sizeof(C);
        sizes[3]=sizeof(D);sizes[4]=sizeof(E);sizes[5]=sizeof(Fast);
    }
}
#else
int main(){
    I data[26*4*292],warm[26*4*21];double coef[26*36];
    static double pred[130*146*4*5];static I trace[130*146*4*16];
    if(!fread(data,sizeof(data),1,stdin)||!fread(warm,sizeof(warm),1,stdin)||
       !fread(coef,sizeof(coef),1,stdin)) return 1;
    for(int i=0;i<130;++i) replay(i,data,warm,coef,pred,trace);
    if(!fwrite(pred,sizeof(pred),1,stdout)||!fwrite(trace,sizeof(trace),1,stdout)) return 2;
}
#endif
