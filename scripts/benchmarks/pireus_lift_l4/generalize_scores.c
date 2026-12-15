// Verify matched states using the exact audit records consumed by the L4 host.
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef int64_t Row[19];
static Row rows[6][256];
static void equivalent(const Row b, const Row d) {
    for (int j=0;j<=6;j+=6) {
        assert(d[j]==-b[j]-2*b[j+1] && d[j+1]==0);
        assert(d[j+2]==b[j+2] && d[j+3]==-b[j+2]-2*b[j+3]);
        assert(d[j+4]==b[j+4] && d[j+5]==b[j+5]);
    }
    assert(!memcmp(b+12,d+12,7*sizeof(int64_t)));
}

int main(void) {
    FILE *f[6];
    for(int k=0;k<6;k++) {
        char name[]="A.bin";
        name[0]+=k;
        f[k]=fopen(name,"rb");
        assert(f[k]);
    }
    puts("panel,lanes,noise,amplitude,dwell,period,model,group,samples,sse,rmse");
    for(int p=0;p<2;p++) for(int s=0;s<2;s++) {
        int n=s?4000:250, steps=1000000/n;
        int64_t sum[16][6][3]={0}, count[16][3]={0};
        for(int w=0;w<368;w++) {
            for(int k=0;k<6;k++) assert(fread(rows[k],sizeof(Row),256,f[k])==256);
            for(int i=0;i<n;i++) {
                int j=i%256, cell=i%16;
                int reject=w%((i&8)?32:8)==3;
                int jump=w%((i&4)?32:8)==0;
                int g=reject?2:jump;
                count[cell][g]+=steps;
                equivalent(rows[1][j],rows[3][j]);
                equivalent(rows[2][j],rows[4][j]);
                for(int k=0;k<6;k++) {
                    assert(rows[k][j][13]==reject);
                    assert(!memcmp(rows[k][j]+14,rows[0][j]+14,3*sizeof(int64_t)));
                    sum[cell][k][g]+=rows[k][j][17];
                }
            }
        }
        for(int i=0;i<16;i++) for(int k=0;k<6;k++) for(int g=0;g<3;g++) {
            printf("%d,%d,%d,%d,%d,%d,%c,%s,%lld,%lld,%.9f\n",p,n,i&1?4:1,
                   i&2?128:48,i&4?32:8,i&8?32:8,'A'+k,g==2?"reject":g?"jump":"steady",
                   (long long)count[i][g],(long long)sum[i][k][g],
                   sqrt((double)sum[i][k][g]/count[i][g]));
        }
    }
    for(int k=0;k<6;k++) {
        assert(fgetc(f[k])==EOF && !ferror(f[k]));
        fclose(f[k]);
    }
}
