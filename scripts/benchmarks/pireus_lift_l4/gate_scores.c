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
static const char *modes[]={"current","robust","provisional"};
static const char *scene[]={"clean","spike","step","plateau"};

static void report(int panel,int steps,int robust,int z,int i,int compare) {
    int amp=64<<(i%5), len=1<<(2*((i/5)%4));
    int back=64+len;
    int writes=0, active=0, near=-1, exact=-1, output=-1;
    I first_sse=0, recovery_sse=0, late_sse=0;
    int onset=0, after=0, rejected=0, commits=0, first=-1, clean=0;
    I drift=0, peak=0, observed=0, truth=0, following=0, initial=0;
    for(int w=0;w<368;w++) {
        const I *a=audit[z][w][i], *base=audit[0][w][i];
        assert(a[6]+a[7]==a[14]);
        if(robust==2) assert(a[0]==0 && a[6]==0);
        writes+=a[6]!=0;
        active+=a[7]!=0;
        if(w==back+1) first_sse=a[17];
        if(w>back && w<=back+4) recovery_sse+=a[17];
        if(w>back+4 && w<=back+16) late_sse+=a[17];
        if(w>back) {
            if(near<0 && llabs(a[14])<=16) near=w-back;
            if(exact<0 && a[14]==0) exact=w-back;
            if(output<0 && llabs(a[14]+a[11])<=16) output=w-back;
        }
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
    if(compare) {
        printf("%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%lld,%lld,%lld,%lld,%lld,%lld,%lld\n",
               modes[robust],scene[z],panel?8:1,steps,i,amp,len,writes,active,first,near,exact,output,
               (long long)first_sse,(long long)recovery_sse,(long long)late_sse,
               (long long)observed,(long long)truth,(long long)audit[z][367][i][14],
               (long long)audit[z][367][i][6]);
        return;
    }
    printf("%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%lld,%lld,%lld,%lld,%lld,%lld\n",
           modes[robust],scene[z],panel?8:1,steps,i,amp,len,
           onset,after,rejected,clean,commits,first,(long long)drift,(long long)peak,
           (long long)observed,(long long)truth,(long long)following,(long long)initial);
}
int main(int argc,char **argv) {
    int compare=argc==2 && strcmp(argv[1],"--provisional")==0;
    if(compare) puts("gate,scene,noise,steps,lane,amp,len,session_changed_windows,overlay_windows,first_transfer,near,exact,output,first_sse,recovery_sse,late_sse,observed_sse,latent_sse,final_effective,final_session");
    else puts("gate,scene,noise,steps,lane,amp,len,onset_fp_or_hit,reject_65_367,reject_exposed,reject_total,transfers,first_transfer,abs_ema_q8_sum,peak_abs_ema_q8,observed_sse,latent_sse,following_latent_sse,step_sse_65_68");
    for(int r=compare;r<2+compare;r++) {
        FILE *f[4], *g[4];
        for(int z=0;z<4;z++) {
            char name[64];
            snprintf(name,sizeof name,"%s-%s.bin",modes[r],scene[z]);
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
            for(int z=0;z<4;z++) for(int i=0;i<(s?256:250);i++) report(p,s?250:4000,r,z,i,compare);
        }
        for(int z=0;z<4;z++) {
            assert(fgetc(f[z])==EOF && fgetc(g[z])==EOF);
            fclose(f[z]); fclose(g[z]);
        }
    }
}
