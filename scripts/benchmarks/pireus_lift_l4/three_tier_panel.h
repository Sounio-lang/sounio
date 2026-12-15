// Alternate panel for persistent_oracle.c. All predictions precede learning.
enum { LANES = 256, WINDOWS = 368, WORDS = 18 };
static I audit[WINDOWS][LANES][WORDS];

static int level(int w) {
    if (w < 32) return 0;
    if (w < 144) return (w >= 80 && w < 128) ? 80 : 64;
    return (w >= 192 && w < 240) ? -80 : -64;
}

#ifdef ADAPTIVE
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
        for (int w=0;w<WINDOWS;w++) {
            I *a=audit[w][i];
            memcpy(a,state,sizeof state);
            I prior=session, sum=0;
            int reject=0;
            int burst=(w>=96 && w<112) || w==147 || (w>=208 && w<224);
            for (int t=w*steps;t<(w+1)*steps;t++) {
                U rv=mix(t,768+i);
                I y=5+level(w)+(I)((rv>>3)&15)-7-(I)((rv>>7)&1);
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
#ifdef DIRECT2D
                I old=a[2], z=4*old+err+4;
                a[2]=z>=0 ? z/8 : -((7-z)/8);
                a[3]+=old+a[2];
                a[5]=a[3];
#elif defined(BOXKITE)
                I z=err-4*a[2]+4;
                I du=z>=0 ? z/8 : -((7-z)/8);
#ifdef ADAPTIVE
                if (llabs(err)<=12) du=(err>=8)-(err < -8)-a[2];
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
                if (w==147) assert(streak==-3 && session>=62);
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
            assert((session!=prior)==(w==35 || w==148));
            if (w>=35) assert(llabs(session-(w<148 ? 64 : -64))<=2);
            memcpy(a+6,state,sizeof state);
            a[12]=w+1; a[13]=reject; a[14]=session; a[15]=streak; a[16]=pending;
        }
    }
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
    if (fwrite(audit,sizeof audit,1,stdout)!=1) exit(1);
}
