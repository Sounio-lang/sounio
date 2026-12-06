#include <inttypes.h>
#include <stdio.h>
#include <time.h>

uint64_t p1_nanos(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}
void p1_report(uint64_t start) {
    static uint64_t row;
    uint64_t elapsed = p1_nanos() - start;
    printf("P1TIME\t%" PRIu64 "\t%" PRIu64 "\n", elapsed, ++row);
}
