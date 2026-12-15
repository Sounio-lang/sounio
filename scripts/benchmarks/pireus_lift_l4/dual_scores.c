// Score CPU traces after comparing all 19 words on the device.
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int64_t I;
typedef I Row[19];
static FILE *decisions;
static Row rows[368][256];
static I truth[368][256];

static void report(const char *mode,int length,int noise,int steps) {
    int dual=!strcmp(mode,"dual"), lanes=steps==4000?250:256;
    I loss[2][3]={{0}}, hidden=0;
    int wins[5]={0}, switches=0, rolls=0, false_promotions=0, recalls[2]={0};
    int promotions[368]={0}, changes[368]={0};
    for(int i=0;i<lanes;i++) {
        int amp=64<<(i%5);
        for(int w=0;w<368;w++) {
            I *a=rows[w][i], *prev=rows[w?w-1:0][i];
            int plateau=(w>=8 && w<8+length)||(w>=152 && w<152+length);
            int phase=w<80?0:w<144?1:w<224?2:w<288?3:4;
            if(plateau) hidden+=truth[w][i];
            if(a[13]) {
                rolls++;
                assert(w && !memcmp(a+6,prev+6,6*sizeof(I)));
                assert(!memcmp(a+14,prev+14,3*sizeof(I)) && a[18]==prev[18]);
            }
            if(dual) {
                assert(a[14]==a[6+(a[15]>0)]);
                if(a[6]!=prev[6]) {
                    assert(!a[13] && a[16]>0 && prev[15]==32 && !a[15]);
                    assert(a[6]==prev[7] && a[7]==prev[6]);
                    promotions[w]++;
                    if(plateau) false_promotions++;
                    else {
                        int target=(phase==1||phase==3)?amp:phase==4?2*amp:0;
                        assert(llabs(a[6]-target)<=16);
                        wins[phase]++;
                    }
                }
            } else assert(!a[6] && a[14]==a[7]);
            changes[w]+=a[14]!=prev[14];
            switches+=a[14]!=prev[14];
            for(int r=0;r<2;r++) {
                int t=w-(r?224:144);
                if(t<0 || t>=4) continue;
                if(!t) {
                    loss[r][0]+=a[17];
                    recalls[r]+=llabs(a[14]-r*amp)<=16;
                } else loss[r][2]+=a[17];
                loss[r][1]+=a[17];
            }
        }
    }
    for(int w=0;w<368;w++) if(promotions[w] || changes[w])
        fprintf(decisions,"%s,%d,%d,%d,%d,%d,%d\n",mode,length,noise,steps,w,changes[w],promotions[w]);
    printf("%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d",mode,length,noise,steps,lanes,
           rolls,switches,false_promotions,wins[0],wins[1],wins[2],wins[3],wins[4],recalls[0],recalls[1]);
    for(int r=0;r<2;r++) for(int j=0;j<3;j++) printf(",%lld",(long long)loss[r][j]);
    printf(",%lld\n",(long long)hidden);
}
int main(void) {
    decisions=fopen("decisions.csv","w");
    assert(decisions);
    fprintf(decisions,"mode,length,noise,steps,window,level_changes,promotions\n");
    puts("mode,length,noise,steps,lanes,rollbacks,switches,false_promotions,A0,B1,A2,B3,C4,near_A,near_B,A_first,A_four,A_tail,B_first,B_four,B_tail,latent_plateau_sse");
    for(int m=0;m<2;m++) for(int z=0;z<3;z++) {
        const char *mode=m?"dual":"provisional";
        char file[80];
        snprintf(file,sizeof file,"%s-ababc%s.bin",mode,z==0?"":z==1?"16":"64");
        FILE *in=fopen(file,"rb"), *side=fopen(strcat(file,".latent"),"rb");
        assert(in && side);
        for(int p=0;p<4;p++) {
            assert(fread(rows,sizeof rows,1,in)==1 && fread(truth,sizeof truth,1,side)==1);
            report(mode,z==0?0:z==1?16:64,p<2?1:8,p%2?250:4000);
        }
        fclose(in); fclose(side);
    }
    assert(!fclose(decisions));
}
