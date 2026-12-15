// Independent integer Q20 reference. Reuse only the CPU drive and rounding.
#include "mixed_oracle.c"
#include <stdio.h>
#include <string.h>
#include <math.h>

static void dark_step(I *a, int t, I err) {
    int j=1+(t&1), k=3-j, s=(t&1)?-1:1;
    a[0] += 2*err;
    a[k] += delta((a[0]%256)*(a[j]%256),2,16);
    a[0] -= delta(a[j],524288,20);
    a[j] += delta(a[0],838861,20);
    a[0] -= delta(a[j],524288,20);
    a[k] += s*delta(a[3],699051,20);
    a[3] -= s*delta(a[k],967916,20);
    a[k] += s*delta(a[3],699051,20);
}

#ifndef THREE_TIER
enum { LANES = 256, WINDOWS = 368, WORDS = 14 };
static I audit[WINDOWS][LANES][WORDS];

static void panel(int stress, int steps) {
    int lanes = steps == 4000 ? 250 : LANES;
    I accepted = 0, rejected = 0, clean = 0, sq = 0, frozen = 0;
    memset(audit, 0, sizeof audit);
    #pragma omp parallel for num_threads(12) reduction(+:accepted,rejected,clean,sq,frozen)
    for (int i = 0; i < lanes; i++) {
        I state[6] = {stress ? 262149 : -9, 2, -6, stress ? 262147 : 5, 5, 0};
        for (int w = 0; w < WINDOWS; w++) {
            I *a = audit[w][i];
            memcpy(a, state, sizeof state);
            int reject = 0;
            int burst = ((i+w)%8 == 0);
            for (int t=w*steps; t<(w+1)*steps; t++) {
                U rv = mix(t, 768+i);
                I target = (I)((rv>>3)&15)-7-(I)((rv>>7)&1) + ((w/8)%2 ? -64 : 64);
                if (burst && t%steps == steps-1) target += 4096;
                I err = target - a[5];
                if (llabs(err)>1024) reject = 1;
                if (!burst) {
                    sq += err*err;
                    frozen += target*target;
                    clean++;
                }
                // Mathematical floor((err+4)/8), including negative errors.
                a[5] += err+4 >= 0 ? (err+4)/8 : -((3-err)/8);
                a[4] += 2*(I)(rv&7)-6;
                dark_step(a,t,err);
            }
            assert(reject == burst);
            if (reject) {
                assert(a[5] != state[5] && memcmp(a,state,4*sizeof(I)));
                rejected++;
            } else {
                memcpy(state,a,sizeof state);
                accepted++;
            }
            memcpy(a+6,state,sizeof state);
            a[12]=w+1;
            a[13]=reject;
        }
    }
    fprintf(stderr,"stress=%d steps=%d unique=%d accepted=%ld rejected=%ld clean=%ld frozen_rmse=%.6f online_rmse=%.6f\n",
            stress,steps,lanes,accepted,rejected,clean,sqrt((double)frozen/clean),sqrt((double)sq/clean));
    if (fwrite(audit,sizeof audit,1,stdout)!=1) exit(1);
}

#else
#include "three_tier_panel.h"
#endif

int main(void) {
    for (int stress=0; stress<2; stress++) {
        panel(stress,4000);
        panel(stress,250);
    }
    return 0;
}
