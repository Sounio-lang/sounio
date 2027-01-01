// One thread per quartet. A warp spans 32 independent banks.
using I=long long;
template<int K> struct Data { using T=int; };
template<> struct Data<3>{using T=I;};
template<> struct Data<4>{using T=I;};
template<> struct Data<5>{using T=I;};
template<int K> using W=typename Data<K>::T;

template<int K> struct Quartet {
    W<K>* a;
    int B;
    int* fail;
    __device__ void store(int i,I x){
        if(K<3 && I(int(x))!=x) atomicAdd(fail,1);
        a[B*i]=x;
    }
    __device__ int slot(int axis){
        if constexpr(K%3==1) return 2*axis;
        return axis==0?6:axis==1?4:axis==2?5:7;
    }
    __device__ int sign(int axis,int r){
        if constexpr(K%3==1) return 1-2*(r&1);
        return ((axis^r)&1)?1:-1;
    }
    __device__ I get(int r,int q){
        if constexpr(K%3==0) return a[B*(3*r+q)];
        if(q==2) return a[B*((K%3==1?8:0)+r)];
        int axis=(r&2)+q,i=slot(axis),j=K%3==1?i+1:i^9;
        return (I(a[B*i])+sign(axis,r)*I(a[B*j]))/2;
    }
    __device__ void put(int r,int q,I x){
        if constexpr(K%3==0){store(3*r+q,x);return;}
        if(q==2){store((K%3==1?8:0)+r,x);return;}
        int axis=(r&2)+q,i=slot(axis),j=K%3==1?i+1:i^9;
        I delta=x-get(r,q);
        store(i,I(a[B*i])+delta);
        store(j,I(a[B*j])+sign(axis,r)*delta);
    }
};
template<int K> __device__ void setup(W<K>* init,short* drive,const I* pool,int B,int stride,int* fail){
    int id=blockIdx.x*blockDim.x+threadIdx.x,b=id%B,g=id/B;
    Quartet<K> a{init+g*stride*B+b,B,fail};
    for(int i=0;i<stride;++i) a.store(i,0);
    const I* row=pool+(((b+7*g)%26)*16+(b/26+3*g)%16)*48;
    for(int r=0;r<4;++r){
        for(int q=0;q<3;++q) a.put(r,q,row[12*r+q]);
        for(int t=0;t<9;++t) drive[((g*4+r)*9+t)*B+b]=row[12*r+3+t];
    }
}
template<int K> __device__ void advance(W<K>* state,const short* drive,int B,int stride,int n,int shock,int* fail){
    int id=blockIdx.x*blockDim.x+threadIdx.x,b=id%B,g=id/B;
    Quartet<K> a{state+g*stride*B+b,B,fail};
    #pragma unroll
    for(int r=0;r<4;++r){
        int channel=g*4+r;
        const short* d=drive+channel*9*B+b;
        I cap=d[0],f=a.get(r,0),v=a.get(r,1),m=a.get(r,2);
        #pragma unroll
        for(int t=0;t<8;++t){
            I err=d[(t+1)*B]-f;
            if(t==0 && shock && b%n==channel) err+=512;
            I ab=err<0?-err:err,lim=3*m>>8;
            lim=lim<4?4:lim>128?128:lim;
            I nv=ab<=lim?(err+8)>>4:(err+4*v+4)>>3;
            m=(63*m+256*(ab<cap?ab:cap)+32)>>6;
            f+=v+nv; v=nv;
        }
        a.put(r,0,f); a.put(r,1,v); a.put(r,2,m);
    }
}
template<int K> __device__ void rollback(W<K>* state,W<K>* snap,int B,int stride,int n,int* fail){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    int ch=b%n,r=ch%4,off=(ch/4)*stride*B+b;
    Quartet<K> a{state+off,B,fail},s{snap+off,B,fail};
    #pragma unroll
    for(int q=0;q<3;++q) a.put(r,q,s.get(r,q));
}
#define SPECIALIZE(K) \
extern "C" __global__ void init##K(W<K>* a,short* d,const I* p,int b,int w,int* f){setup<K>(a,d,p,b,w,f);} \
extern "C" __global__ void step##K(W<K>* a,const short* d,int b,int w,int n,int s,int* f){advance<K>(a,d,b,w,n,s,f);} \
extern "C" __global__ void undo##K(W<K>* a,W<K>* h,int b,int w,int n,int* f){rollback<K>(a,h,b,w,n,f);}
SPECIALIZE(0)
SPECIALIZE(1)
SPECIALIZE(2)
SPECIALIZE(3)
SPECIALIZE(4)
SPECIALIZE(5)
extern "C" __global__ void checkpoint(const int4* a,int4* b){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    b[i]=a[i];
}
// Queue the timed region before the device reaches its start event.
extern "C" __global__ void lead(){
    unsigned long long now,start;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));} while(now-start<150000);
}
