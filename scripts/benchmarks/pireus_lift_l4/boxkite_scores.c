// Run in the benchmark directory. Pool exact pre-update SSE by physical lane.
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef int64_t Row[18];
static Row rows[4][256];
static const char *names[]={"SCALAR_ONLY","BOXKITE","ADAPTIVE","DIRECT2D"};

static void check_direct(const int64_t *b, const int64_t *d) {
    // Map both candidate and committed pairs into the direct basis.
    for (int j=0;j<=6;j+=6) {
        assert(d[j]==-b[j]-2*b[j+1] && d[j+1]==0);
        assert(d[j+2]==b[j+2] && d[j+3]==-b[j+2]-2*b[j+3]);
        assert(d[j+4]==b[j+4] && d[j+5]==b[j+5]);
    }
    assert(!memcmp(b+12,d+12,6*sizeof(int64_t)));
}

int main(void) {
    FILE *files[4];
    for (int k=0;k<4;k++) {
        char path[64];
        snprintf(path,sizeof path,"%s.bin",names[k]);
        files[k]=fopen(path,"rb");
        assert(files[k]);
    }
    puts("stress,lanes,window,group,model,sse,rmse");
    for (int stress=0;stress<2;stress++) for (int shape=0;shape<2;shape++) {
        int lanes=shape ? 4000 : 250;
        for (int w=0;w<368;w++) {
            int jump=w==32 || w==80 || w==128 || w==144 || w==192 || w==240;
            for (int k=0;k<4;k++) {
                assert(fread(rows[k],sizeof(Row),256,files[k])==256);
                int64_t sum=0;
                for (int i=0;i<lanes;i++) {
                    const int64_t *a=rows[k][i%256];
                    assert(a[13]==rows[0][0][13]);
                    sum+=a[17];
                }
                printf("%d,%d,%d,%s,%s,%lld,%.9f\n",stress,lanes,w,
                       rows[k][0][13]?"reject":jump?"jump":"steady",names[k],
                       (long long)sum,sqrt(sum/1e6));
            }
            for (int i=0;i<(shape?256:250);i++) check_direct(rows[1][i],rows[3][i]);
        }
    }
    for (int k=0;k<4;k++) {
        assert(fgetc(files[k])==EOF && !ferror(files[k]));
        fclose(files[k]);
    }
}
