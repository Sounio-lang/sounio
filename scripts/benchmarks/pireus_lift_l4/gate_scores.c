// One record per distinct stream and scenario. Never count replay replicas as new seeds.
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef int64_t I;
typedef I Row[19];
static Row audit[4][368][256];
static I latent[4][368][256];
static const char *scene[]={"clean","spike","step","plateau"};

static void report(int panel,int steps,int robust,int z,int i) {
    int amp=64<<(i%5), len=1<<(2*((i/5)%4));
    int onset=0, after=0, rejected=0, commits=0, first=-1, clean=0;
    I drift=0, peak=0, observed=0, truth=0, following=0, initial=0;
    for(int w=0;w<368;w++) {
        const I *a=audit[z][w][i], *base=audit[0][w][i];
        if(w<64) assert(!memcmp(a,base,sizeof(Row)));
        if(w==64 && z) assert(!memcmp(a,audit[1][w][i],sizeof(Row)));
        if(z==3 && w<64+len) assert(!memcmp(a,audit[2][w][i],sizeof(Row)));
        if(a[13]) {
            assert(w>0);
            const I *prev=audit[z][w-1][i];
            assert(!memcmp(a+6,prev+6,6*sizeof(I)));
            assert(!memcmp(a+14,prev+14,3*sizeof(I)) && a[18]==prev[18]);
        }
        if(w && a[14]!=audit[z][w-1][i][14]) {
            commits++;
            if(first<0) first=w;
        }
        clean+=a[13];
        if(w==64) onset=a[13];
        if(w>64) after+=a[13];
        if(w>=64 && w<64+len) {
            rejected+=a[13];
            I distance=llabs(a[18]-base[18]);
            drift+=distance;
            if(distance>peak) peak=distance;
        }
        if(w>=64 && w<64+len+1) {
            observed+=a[17];
            truth+=latent[z][w][i];
        }
        if(w>=65 && w<65+len) following+=latent[z][w][i];
        if(w>=65 && w<69) initial+=a[17];
    }
    printf("%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%lld,%lld,%lld,%lld,%lld,%lld\n",
           robust?"robust":"current",scene[z],panel?8:1,steps,i,amp,len,
           onset,after,rejected,clean,commits,first,(long long)drift,(long long)peak,
           (long long)observed,(long long)truth,(long long)following,(long long)initial);
}
int main(void) {
    puts("gate,scene,noise,steps,lane,amp,len,onset_fp_or_hit,reject_65_367,reject_exposed,reject_total,transfers,first_transfer,abs_ema_q8_sum,peak_abs_ema_q8,observed_sse,latent_sse,following_latent_sse,step_sse_65_68");
    for(int r=0;r<2;r++) {
        FILE *f[4], *g[4];
        for(int z=0;z<4;z++) {
            char name[64];
            snprintf(name,sizeof name,"%s-%s.bin",r?"robust":"current",scene[z]);
            f[z]=fopen(name,"rb");
            strcat(name,".latent");
            g[z]=fopen(name,"rb");
            assert(f[z] && g[z]);
        }
        for(int p=0;p<2;p++) for(int s=0;s<2;s++) {
            for(int z=0;z<4;z++) {
                assert(fread(audit[z],sizeof audit[z],1,f[z])==1);
                assert(fread(latent[z],sizeof latent[z],1,g[z])==1);
            }
            for(int z=0;z<4;z++) for(int i=0;i<(s?256:250);i++) report(p,s?250:4000,r,z,i);
        }
        for(int z=0;z<4;z++) {
            assert(fgetc(f[z])==EOF && fgetc(g[z])==EOF);
            fclose(f[z]); fclose(g[z]);
        }
    }
}
