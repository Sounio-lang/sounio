// Logical 8..11 are reserved for gate evidence and absent in PIREUS-12.
// Compact offsets 8..11 represent logical 12..15.
#include "slots.h"
using I=long long;
template<int K> using W=int;
template<int K> struct Quartet {
    W<K>* a;
    int B;
    int* fail;
    __device__ void store(int i,I x){
        if(I(int(x))!=x) atomicAdd(fail,1);
        a[B*i]=x;
    }
    __device__ int ema(int r){
        if constexpr(K==0) return 8+r;
        if constexpr(K==3) return r==0?P12_0:r==1?P12_1:r==2?P12_2:P12_3;
        return r;
    }
    __device__ int left(int axis){
        if constexpr(K==0) return 2*axis;
        if constexpr(K==3) return axis==0?P12_4:axis==1?P12_5:axis==2?P12_6:P12_7;
        return axis==0?6:axis==1?4:axis==2?5:7;
    }
    __device__ int right(int axis){
        if constexpr(K==0) return 2*axis+1;
        if constexpr(K==1) return left(axis)^9;
        if constexpr(K==3) return axis==0?P12_8:axis==1?P12_9:axis==2?P12_10:P12_11;
        return axis==0?11:axis==1?9:axis==2?8:10;
    }
    __device__ int sign(int axis,int r){
        if constexpr(K==0) return 1-2*(r&1);
        return ((axis^r)&1)?1:-1;
    }
    __device__ I get(int r,int q){
        if(q==2) return a[B*ema(r)];
        int axis=(r&2)+q;
        return (I(a[B*left(axis)])+sign(axis,r)*I(a[B*right(axis)]))/2;
    }
    __device__ void put(int r,int q,I x){
        if(q==2){store(ema(r),x);return;}
        int axis=(r&2)+q,i=left(axis),j=right(axis);
        I delta=x-get(r,q);
        store(i,I(a[B*i])+delta);
        store(j,I(a[B*j])+sign(axis,r)*delta);
    }
};
