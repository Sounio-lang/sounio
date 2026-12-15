// Independent direct-form G oracle. Only the simulator sees the scenario.
#include "mixed_oracle.c"
#include <stdio.h>
#include <string.h>
enum { CLEAN, SPIKE, STEP, PLATEAU, ABABC, SHORT, LONG };
static const char *names[]={"clean","spike","step","plateau","ababc","ababc16","ababc64"};
typedef I Row[19];
static Row audit[368][256];
static I latent[368][256];
static FILE *metrics;
#ifndef SESSION_PRIOR
#define SESSION_PRIOR 0
#endif
static I floor_div(I x,I d) { return x/d-(x%d<0); }
static I max_i(I x,I y) { return x>y?x:y; }
static I min_i(I x,I y) { return x<y?x:y; }

static void panel(int stress,int steps,int scenario,int mode) {
    int robust=mode!=0, provisional=mode==2, dual=mode==3;
    memset(audit,0,sizeof audit);
    int lanes=steps==4000?250:256;
    #pragma omp parallel for num_threads(12)
    for(int i=0;i<lanes;i++) {
        I state[6]={SESSION_PRIOR,0,0,0,5,0}, ema=1024, streak=0, evidence=0;
        I amp=64LL<<(i%5), length=1LL<<(2*((i/5)%4));
        U seed=7471104+stress*512+(steps==250)*256+i;
        for(int w=0;w<368;w++) {
            I *a=audit[w][i], prior=ema, sum=0, up=0, down=0;
            memcpy(a,state,sizeof state);
            I gate=robust && w>0 ? max_i(32,6*prior/256) : 1024;
            I cap=w==0?1024:max_i(16,prior/64);
            int trip=0;
            I clean_sse=0, loss0=0, loss1=0;
            for(int j=0;j<steps;j++) {
                int t=w*steps+j;
                U rv=mix(t,seed);
                I noise=((I)((rv>>3)&15)-7-(I)((rv>>7)&1))*(stress?8:1);
                I age=t-(65*steps-1);
                int active=age>=0 && (scenario==STEP ||
                    (age<length*steps && (scenario==PLATEAU ||
                    (scenario==SPIKE && j==steps-1))));
                I y=5+SESSION_PRIOR+noise+(active?amp:0);
                I corruption=(scenario!=STEP && active)?amp:0;
                if(scenario>=ABABC) {
                    int n=scenario==SHORT?16:scenario==LONG?64:0;
                    int plateau=(w>=8 && w<8+n) || (w>=152 && w<152+n);
                    I regime=w>=288?2*amp:((w>=80 && w<144)||w>=224)?amp:0;
                    corruption=plateau?amp:((w==95 || w==245) && j==steps-1)?4096:0;
                    y=5+noise+regime+corruption;
                }
                I base=dual?a[streak>0]:a[0]+a[1];
                if(dual) {
                    I e0=y-a[4]-a[0], e1=y-a[4]-a[1];
                    loss0+=e0*e0;
                    loss1+=e1*e1;
                }
                I err=y-a[4]-base-a[3];
                I truth=err-corruption;
                clean_sse+=truth*truth;
                a[17]+=err*err;
                sum+=y-a[4];
                I anchor=y-state[4]-base-state[3];
                up+=anchor>gate/2;
                down+=anchor<-(gate/2);
                trip|=llabs(err)>gate;
                I limit=min_i(128,max_i(4,3*ema/256));
                I obs=robust?min_i(cap,llabs(err)):llabs(err);
                ema=(63*ema+256*obs+32)/64;
                I old=a[2];
                a[2]=llabs(err)<=limit?floor_div(err+8,16):floor_div(err+4*old+4,8);
                a[3]+=old+a[2];
                a[5]=a[3];
            }
            int reject=trip && (!robust || 2*max_i(up,down)<=steps);
            if(reject) {
                ema=prior;
            } else if(dual) {
                I old=state[streak>0];
                memcpy(state,a,sizeof state);
                evidence=loss0-loss1;
                if(llabs(sum-state[0]*steps)>=32*steps &&
                   llabs(sum-state[1]*steps)>=32*steps) {
                    state[1]=(sum+(sum<0?-1:1)*(steps/2))/steps;
                    streak=1;
                } else if(loss1<loss0) {
                    streak=max_i(1,streak)+1;
                    if(streak==33) {
                        I tmp=state[0]; state[0]=state[1]; state[1]=tmp;
                        streak=0;
                    }
                } else streak=0;
                if(old!=state[streak>0]) state[2]=state[3]=state[5]=0;
            } else {
                memcpy(state,a,sizeof state);
                I shift=sum-(state[0]+state[1])*steps;
                if(provisional && state[1] && llabs(sum-state[0]*steps)<=16*steps) {
                    state[1]=state[2]=state[3]=state[5]=0;
                    shift=0;
                }
                if(llabs(shift)<32*steps || shift*streak<0) evidence=streak=0;
                if(llabs(shift)>=32*steps) {
                    streak+=shift>0?1:-1;
                    evidence+=sum;
                    if(llabs(streak)==4) {
                        I level=(evidence+(evidence<0?-2:2)*steps)/(4*steps);
                        if(provisional) state[1]=level-state[0];
                        else state[0]=level;
                        evidence=streak=state[2]=state[3]=state[5]=0;
                    }
                }
            }
            memcpy(a+6,state,sizeof state);
            a[12]=w+1; a[13]=reject; a[14]=dual?state[streak>0]:state[0]+state[1]; a[15]=streak;
            a[16]=evidence; a[18]=ema;
            latent[w][i]=clean_sse;
        }
    }
}
int main(int argc,char **argv) {
    int compare=argc==2 && strcmp(argv[1],"--provisional")==0;
    int pair=argc==2 && !strcmp(argv[1],"--dual");
    int start=pair?2:compare;
    for(int r=start;r<start+2;r++) for(int z=pair?ABABC:0;z<(pair?7:4);z++) {
        if(SESSION_PRIOR && (r!=2 || z!=PLATEAU)) continue;
        char path[64];
        snprintf(path,sizeof path,"%s-%s.bin",r==3?"dual":r==2?"provisional":r?"robust":"current",names[z]);
        char side[80]; snprintf(side,sizeof side,"%s.latent",path);
        metrics=fopen(side,"wb"); assert(metrics);
        FILE *out=fopen(path,"wb");
        assert(out);
        for(int p=0;p<2;p++) for(int s=0;s<2;s++) {
            panel(p,s?250:4000,z,r);
            assert(fwrite(audit,sizeof audit,1,out)==1);
            assert(fwrite(latent,sizeof latent,1,metrics)==1);
        }
        assert(fclose(out)==0);
        assert(fclose(metrics)==0);
    }
}
