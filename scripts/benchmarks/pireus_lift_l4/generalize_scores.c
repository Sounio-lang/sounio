// Verify matched states using the exact audit records consumed by the L4 host.
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef int64_t Row[19];
#ifdef SIX_PHASE
enum { MODELS=7 };
#else
enum { MODELS=6 };
#endif
static Row rows[MODELS][256];
static void equivalent(const Row b, const Row d) {
    for (int j=0;j<=6;j+=6) {
        assert(d[j]==-b[j]-2*b[j+1] && d[j+1]==0);
        assert(d[j+2]==b[j+2] && d[j+3]==-b[j+2]-2*b[j+3]);
        assert(d[j+4]==b[j+4] && d[j+5]==b[j+5]);
    }
    assert(!memcmp(b+12,d+12,7*sizeof(int64_t)));
}

#ifdef SIX_PHASE
static void phase_scores(FILE **f) {
    FILE *known=fopen("known.bin","rb");
    assert(known);
    Row oracle[256];
    puts("panel,lanes,window,phase,reject,model,samples,sse,rmse,next_threshold,session");
    for(int p=0;p<2;p++) for(int s=0;s<2;s++) {
        int n=s?4000:250;
        for(int w=0;w<368;w++) {
            int phase=w<64?1:w<128?2:w<131?3:w<192?4:w<256?5:6;
            int reject=(w>=131&&w<139)||(w>=155&&w<163)||(w>=179&&w<187);
            for(int k=0;k<MODELS;k++) {
                assert(fread(rows[k],sizeof(Row),256,f[k])==256);
                int64_t sum=0,threshold=0,session=0;
                for(int i=0;i<n;i++) {
                    const int64_t *r=rows[k][i%256];
                    assert(r[13]==reject);
                    assert(!memcmp(r+14,rows[0][i%256]+14,3*sizeof(int64_t)));
                    sum+=r[17];
                    session+=r[14];
                    int64_t v=3*r[18]/256;
                    threshold+=k>=5?(v<4?4:v>128?128:v):(k==2||k==4)?12:0;
                }
                printf("%d,%d,%d,%d,%d,%c,1000000,%lld,%.9f,",p,n,w,phase,reject,
                       'A'+k,(long long)sum,sqrt(sum/1e6));
                if(k==2||k>=4) printf("%.6f",(double)threshold/n);
                printf(",%.6f\n",(double)session/n);
            }
            assert(fread(oracle,sizeof(Row),256,known)==256);
            int64_t total=0;
            for(int i=0;i<n;i++) total+=oracle[i%256][17];
            printf("%d,%d,%d,%d,%d,CPU_known,1000000,%lld,%.9f,%d,\n",p,n,w,phase,reject,
                   (long long)total,sqrt(total/1e6),w>=63 && w<191 ? 96 : 12);
            for(int j=0;j<(s?256:250);j++) {
                equivalent(rows[1][j],rows[3][j]);
                equivalent(rows[2][j],rows[4][j]);
                equivalent(rows[5][j],rows[6][j]);
            }
        }
    }
    assert(fgetc(known)==EOF && !ferror(known));
    fclose(known);
}
#endif
int main(void) {
    FILE *f[MODELS];
    for(int k=0;k<MODELS;k++) {
        char name[]="A.bin";
        name[0]+=k;
        f[k]=fopen(name,"rb");
        assert(f[k]);
    }
#ifdef SIX_PHASE
    phase_scores(f);
#else
    puts("panel,lanes,noise,amplitude,dwell,period,model,group,samples,sse,rmse");
    for(int p=0;p<2;p++) for(int s=0;s<2;s++) {
        int n=s?4000:250, steps=1000000/n;
        int64_t sum[16][6][3]={0}, count[16][3]={0};
        for(int w=0;w<368;w++) {
            for(int k=0;k<MODELS;k++) assert(fread(rows[k],sizeof(Row),256,f[k])==256);
            for(int i=0;i<n;i++) {
                int j=i%256, cell=i%16;
                int reject=w%((i&8)?32:8)==3;
                int jump=w%((i&4)?32:8)==0;
                int g=reject?2:jump;
                count[cell][g]+=steps;
                equivalent(rows[1][j],rows[3][j]);
                equivalent(rows[2][j],rows[4][j]);
                for(int k=0;k<MODELS;k++) {
                    assert(rows[k][j][13]==reject);
                    assert(!memcmp(rows[k][j]+14,rows[0][j]+14,3*sizeof(int64_t)));
                    sum[cell][k][g]+=rows[k][j][17];
                }
            }
        }
        for(int i=0;i<16;i++) for(int k=0;k<MODELS;k++) for(int g=0;g<3;g++) {
            printf("%d,%d,%d,%d,%d,%d,%c,%s,%lld,%lld,%.9f\n",p,n,i&1?4:1,
                   i&2?128:48,i&4?32:8,i&8?32:8,'A'+k,g==2?"reject":g?"jump":"steady",
                   (long long)count[i][g],(long long)sum[i][k][g],
                   sqrt((double)sum[i][k][g]/count[i][g]));
        }
    }
#endif
    for(int k=0;k<MODELS;k++) {
        assert(fgetc(f[k])==EOF && !ferror(f[k]));
        fclose(f[k]);
    }
}
