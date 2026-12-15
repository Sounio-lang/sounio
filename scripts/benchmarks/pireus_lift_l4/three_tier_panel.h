// Alternate panel for persistent_oracle.c. All predictions precede learning.
#ifdef GENERALIZE
enum { LANES = 256, WINDOWS = 368, WORDS = 19 };
#else
enum { LANES = 256, WINDOWS = 368, WORDS = 18 };
#endif
static I audit[WINDOWS][LANES][WORDS];
#ifdef TRACE_SCALE
static I trace[2][LANES][500];
#endif

static int level(int w) {
    if (w < 32) return 0;
    if (w < 144) return (w >= 80 && w < 128) ? 80 : 64;
    return (w >= 192 && w < 240) ? -80 : -64;
}

#if defined(ADAPTIVE) && !defined(DIRECT2D)
#define BOXKITE
#endif
#ifdef BOXKITE
static I read_plane(const I *x) { return -x[0]-2*x[1]; }
static void lift(I *x, I k, I eta) {
    x[0]+=eta+k*x[1];
    x[1]-=x[0];
}
#endif

static void panel(int stress, int steps) {
    int lanes = steps == 4000 ? 250 : LANES;
    memset(audit,0,sizeof audit);
    #pragma omp parallel for num_threads(12) schedule(dynamic)
    for (int i=0;i<lanes;i++) {
        I state[6] = {stress ? 262149 : -9, 2, -6, stress ? 262147 : 5, 5, 0};
#ifdef DIRECT2D
        memset(state,0,4*sizeof(I));
#elif defined(BOXKITE)
        state[0]=stress ? 262144 : 0;
        state[1]=-state[0]/2;
        state[2]=state[3]=0;
#endif
        I session=0, streak=0, pending=0;
#ifdef GENERALIZE
#ifdef SIX_PHASE
        U seed=7405568+stress*512+(steps==250)*256+i;
#else
        int dwell=(i&4)?32:8, period=(i&8)?32:8;
        int amplitude=(i&2)?128:48, noise=(i&1)?4:1;
        U seed=7340032+stress*512+(steps==250)*256+i;
#endif
#ifdef DISPERSION
        I ema=1024;
#else
        I ema=0;
#endif
#endif
        for (int w=0;w<WINDOWS;w++) {
            I *a=audit[w][i];
            memcpy(a,state,sizeof state);
            I prior=session, sum=0;
            int reject=0;
#ifdef GENERALIZE
            I saved=ema;
#ifdef SIX_PHASE
            int noise=w>=64 && w<192 ? 8 : 1;
            int burst=(w>=131 && w<139)||(w>=155 && w<163)||(w>=179 && w<187);
            I target=5+(w>=128 && w<256 ? -128 : 128);
#else
            int burst=w%period==3;
            I target=5+((w/dwell)%2 ? -amplitude : amplitude);
#endif
#else
            int burst=(w>=96 && w<112) || w==147 || (w>=208 && w<224);
#endif
            for (int t=w*steps;t<(w+1)*steps;t++) {
#ifdef GENERALIZE
                U rv=mix(t,seed);
                I y=target+noise*((I)((rv>>3)&15)-7-(I)((rv>>7)&1));
#else
                U rv=mix(t,768+i);
                I y=5+level(w)+(I)((rv>>3)&15)-7-(I)((rv>>7)&1);
#endif
                if (burst && t%steps==steps-1) y+=4096;
                sum+=y-a[4];
#ifdef DIRECT2D
                session=a[0];
                a[5]=a[3];
#elif defined(BOXKITE)
                session=read_plane(a);
                a[5]=read_plane(a+2);
#endif
                I err=y-(a[4]+session+a[5]);
                a[17]+=err*err;
                reject |= llabs(err)>1024;
#ifdef ADAPTIVE
                I limit=12;
#ifdef KNOWN_SCALE
                limit=12*noise;
#endif
#ifdef DISPERSION
                limit=3*ema/256;
                if (limit<4) limit=4;
                if (limit>128) limit=128;
#ifdef TRACE_SCALE
                for (int edge=0;edge<2;edge++) {
                    int pos=t-(edge?192:64)*steps;
                    if (pos>=0 && pos<500) trace[edge][i][pos]=limit;
                }
#endif
                ema=(63*ema+256*llabs(err)+32)/64;
#endif
#endif
#ifdef DIRECT2D
                I old=a[2], z=4*old+err+4;
                a[2]=z>=0 ? z/8 : -((7-z)/8);
#ifdef ADAPTIVE
                if (llabs(err)<=limit) {
                    I rounded=err+8;
                    a[2]=rounded>=0 ? rounded/16 : -((15-rounded)/16);
                }
#endif
                a[3]+=old+a[2];
                a[5]=a[3];
#elif defined(BOXKITE)
                I z=err-4*a[2]+4;
                I du=z>=0 ? z/8 : -((7-z)/8);
#ifdef ADAPTIVE
                if (llabs(err)<=limit) {
                    I rounded=err+8;
                    du=(rounded>=0 ? rounded/16 : -((15-rounded)/16))-a[2];
                }
#endif
                lift(a+2,1,du-a[3]);
                a[5]=read_plane(a+2);
#else
                a[5]+=err+4>=0 ? (err+4)/8 : -((3-err)/8);
#ifndef SCALAR_ONLY
                dark_step(a,t,err);
#endif
#endif
            }
            assert(reject==burst);
            if (reject) {
                assert(a[5]!=state[5]);
#if defined(BOXKITE) || defined(DIRECT2D)
                assert(!memcmp(a,state,2*sizeof(I)) && memcmp(a+2,state+2,2*sizeof(I)));
#elif !defined(SCALAR_ONLY)
                assert(memcmp(a,state,4*sizeof(I)));
#endif
#ifdef GENERALIZE
                ema=saved;
#else
                if (w==147) assert(streak==-3 && session>=62);
#endif
            } else {
                memcpy(state,a,sizeof state);
                I shift=sum-session*steps;
                if (llabs(shift)<32*steps || shift*streak<0) pending=streak=0;
                if (llabs(shift)>=32*steps) {
                    streak+=shift>0 ? 1 : -1;
                    pending+=sum;
                    if (llabs(streak)==4) {
                        session=(pending+(pending<0 ? -2 : 2)*steps)/(4*steps);
#ifdef DIRECT2D
                        state[0]=session;
                        state[2]=state[3]=0;
#elif defined(BOXKITE)
                        lift(state,2,session-state[0]);
                        assert(read_plane(state)==session);
                        state[2]=state[3]=0;
#endif
                        pending=streak=state[5]=0;
                    }
                }
            }
#ifdef GENERALIZE
#ifdef SIX_PHASE
            assert((session!=prior)==(w==3 || w==139 || w==259));
            if(w>=131 && w<139) assert(streak==-3 && session>120);
#else
            int start=w-w%dwell;
            assert((session!=prior)==(w==start+3+(start%period==0)));
#endif
            a[18]=ema;
#else
            assert((session!=prior)==(w==35 || w==148));
            if (w>=35) assert(llabs(session-(w<148 ? 64 : -64))<=2);
#endif
            memcpy(a+6,state,sizeof state);
            a[12]=w+1; a[13]=reject; a[14]=session; a[15]=streak; a[16]=pending;
        }
    }
#ifndef GENERALIZE
    // Compare with core-only and session-only readouts at the start of
    // each window. The fast predictor uses all pre-update residuals.
    if (!stress) for (int w=0;w<WINDOWS;w++) {
        I sq=0,core=0,slow=0,session=0,weight=0;
        for (int i=0;i<lanes;i++) {
            I *a=audit[w][i];
            I s=w ? audit[w-1][i][14] : 0;
            sq+=a[17]; session+=a[14]; weight+=a[11];
            for (int t=w*steps;t<(w+1)*steps;t++) {
                U rv=mix(t,768+i);
                I y=level(w)+(I)((rv>>3)&15)-7-(I)((rv>>7)&1);
                if (a[13] && t%steps==steps-1) y+=4096;
                core+=y*y; slow+=(y-s)*(y-s);
            }
        }
        double m=(double)lanes*steps;
        fprintf(stderr,"%d,%d,%d,%ld,%.6f,%.6f,%.6f,%.6f,%.6f\n",steps,w,level(w),
                audit[w][0][13],(double)session/lanes,(double)weight/lanes,
                sqrt(core/m),sqrt(slow/m),sqrt(sq/m));
    }
#endif
#ifdef TRACE_SCALE
    for (int edge=0;edge<2;edge++) for (int pos=0;pos<500;pos++) {
        I total=0;
        for (int i=0;i<lanes;i++) total+=trace[edge][i][pos];
        fprintf(stderr,"%d,%d,%d,%d,%.9f\n",stress,steps,edge?192:64,pos,(double)total/lanes);
    }
#endif
    if (fwrite(audit,sizeof audit,1,stdout)!=1) exit(1);
}
