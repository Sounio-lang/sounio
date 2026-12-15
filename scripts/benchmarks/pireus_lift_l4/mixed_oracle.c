// Independent Q20 oracle. Count branches and disagreements with unguarded
// Q18 on the exact operands observed along the Q20 trajectory.
#include <stdint.h>
#include <stdlib.h>
#include <assert.h>
typedef int64_t I;
typedef uint64_t U;
static U mix(U t,U seed) {
    U blocks=seed%32+320*(seed/32)+32*(t/1000000);
    U z=(1+t%1000000+blocks*1000000)*UINT64_C(0x9e3779b97f4a7c15);
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    return z^(z>>31);
}
static I delta(I x,I k,int q) {
    assert(llabs(x)<(1LL<<40));
    I p=x*k;
    return (p<0?-2:2)*((llabs(p)+(1LL<<q))>>(q+1));
}
static I guarded_site(I x,I k20,I k18,I bound,I *stats) {
    assert(x&1);
    I u=delta(x,k20,20),v=delta(x,k18,18);
    stats[0]+=llabs(x)>bound;
    stats[1]+=u!=v;
    assert(llabs(x)>bound||u==v);
    return u;
}
void run(I *out,I *stats,I stress0,I stress3) {
    #pragma omp parallel for num_threads(12) schedule(dynamic)
    for(int z=0;z<512;z++){
        int seed=768+z%256;
        I a[]={z<256?-9:stress0,2,-6,z<256?5:stress3};
        I b=5,*cnt=stats+4*z;
        int h=0;
        for(int t=0;t<10000000;t++){
            U rv=mix(t,seed);
            I eta=(I)((rv>>3)&15)*2-14-2*(I)((rv>>7)&1);
            b+=2*(I)(rv&7)-6;
            int j=1+(t&1),k=3-j,s=(t&1)?-1:1;
            a[0]+=eta;
            a[k]+=delta((a[0]%256)*(a[j]%256),2,16);
            a[0]+=delta(a[j],-524288,20);
            a[j]+=guarded_site(a[0],838861,209715,262148,cnt);
            a[0]+=delta(a[j],-524288,20);
            a[k]+=s*guarded_site(a[3],699051,174763,262146,cnt+2);
            a[3]-=s*delta(a[k],967916,20);
            a[k]+=s*guarded_site(a[3],699051,174763,262146,cnt+2);
            if(t==0||t==249||t==3999||t==999999||t==9999999){
                I *p=out+(z*5+h++)*6;
                for(int i=0;i<4;i++)p[i]=a[i];
                p[4]=b;p[5]=0;
            }
        }
    }
}

#ifdef PIREUS_STANDALONE
#include <stdio.h>
// Native host layout [panel][stream][checkpoint][a0,a1,a2,a3,b0,status].
int main(void) {
    static I out[2][256][5][6], stats[512][4];
    run(&out[0][0][0][0], &stats[0][0], 262149, 262147);
    return fwrite(out, sizeof(out), 1, stdout) != 1;
}
#endif
