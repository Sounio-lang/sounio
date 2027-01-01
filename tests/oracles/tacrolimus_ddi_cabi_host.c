#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>

extern double sounio_tac_pbox_lo_ng_ml(double trough_lo, double trough_hi, double siro_ng_ml, double cyp3a4_inhib_lo);
extern double sounio_tac_pbox_hi_ng_ml(double trough_lo, double trough_hi, double siro_ng_ml, double cyp3a4_inhib_hi);
extern int64_t sounio_tac_guardrail_verdict(double trough_lo, double trough_hi, double siro_ng_ml, double cyp3a4_inhib_lo, double cyp3a4_inhib_hi);
extern int64_t sounio_tac_pbpk28_anchor_tag(void);
extern int64_t sounio_tac_sporos_prov_tag(void);

struct WorkerResult {
    int tid;
    int status;
};

static double ref_boost(double siro) {
    return 1.0 + (0.45 * siro) / (10.0 + siro);
}

static int check_case(
    double tlo, double thi, double siro, double ilo, double ihi, int64_t want_verdict
) {
    double b = ref_boost(siro);
    double want_lo = tlo * b * ilo;
    double want_hi = thi * b * ihi;
    double got_lo = sounio_tac_pbox_lo_ng_ml(tlo, thi, siro, ilo);
    double got_hi = sounio_tac_pbox_hi_ng_ml(tlo, thi, siro, ihi);
    int64_t got_v = sounio_tac_guardrail_verdict(tlo, thi, siro, ilo, ihi);
    if (fabs(got_lo - want_lo) >= 1e-12) return 1;
    if (fabs(got_hi - want_hi) >= 1e-12) return 2;
    if (got_v != want_verdict) return 3;
    return 0;
}

static void *worker_fn(void *arg) {
    struct WorkerResult *res = (struct WorkerResult *)arg;
    for (int i = 0; i < 128; ++i) {
        int rc = 0;
        switch (i % 8) {
            case 0:
                rc = check_case(7.5, 11.2, 6.0, 1.0, 1.0, 0);
                break;
            case 1:
                rc = check_case(8.5, 12.5, 12.0, 1.0, 1.0, 2);
                break;
            case 2:
                rc = check_case(7.5, 11.2, 40.0, 1.0, 1.0, 2);
                break;
            case 3:
                rc = check_case(6.0, 8.0, 0.0, 1.8, 2.4, 2);
                break;
            case 4:
                rc = check_case(3.2, 7.0, 0.0, 1.0, 1.0, 3);
                break;
            case 5:
                rc = check_case(5.1, 14.5, 0.0, 1.0, 1.0, 4);
                break;
            case 6:
                if (sounio_tac_pbpk28_anchor_tag() != 20815064LL) rc = 4;
                if (sounio_tac_sporos_prov_tag() != 6401329534552970379LL) rc = 5;
                break;
            case 7:
                if (sounio_tac_guardrail_verdict(NAN, 10.0, 6.0, 1.0, 1.0) != -1) rc = 6;
                if (sounio_tac_guardrail_verdict(-1.0, 10.0, 6.0, 1.0, 1.0) != -1) rc = 7;
                if (sounio_tac_guardrail_verdict(11.0, 9.0, 6.0, 1.0, 1.0) != -1) rc = 8;
                if (sounio_tac_guardrail_verdict(6.0, 9.0, 6.0, 2.0, 1.5) != -1) rc = 9;
                if (sounio_tac_pbox_lo_ng_ml(NAN, 10.0, 6.0, 1.0) != -1.0) rc = 10;
                if (sounio_tac_pbox_hi_ng_ml(5.0, 250.0, 6.0, 1.0) != -1.0) rc = 11;
                break;
        }
        if (rc != 0) {
            res->status = rc;
            return NULL;
        }
    }
    res->status = 0;
    return NULL;
}

int main(void) {
    pthread_t threads[4];
    struct WorkerResult results[4];
    for (int t = 0; t < 4; ++t) {
        results[t].tid = t;
        results[t].status = -99;
        if (pthread_create(&threads[t], NULL, worker_fn, &results[t]) != 0) {
            fprintf(stderr, "pthread_create failed\n");
            return 1;
        }
    }
    for (int t = 0; t < 4; ++t) {
        if (pthread_join(threads[t], NULL) != 0 || results[t].status != 0) {
            fprintf(stderr, "worker %d failed with status %d\n", t, results[t].status);
            return 2;
        }
    }
    printf("TACROLIMUS_CABI_C_PTHREAD_PASS threads=4 evals=512\n");
    return 0;
}
