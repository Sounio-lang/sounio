#include <stdint.h>
#include <signal.h>
#include <unistd.h>
static _Thread_local uint8_t disable_acceleration;
static void deadline(int signal_number) {
    (void)signal_number;
    /* Exit code 124 is emitted only when the selected declaration has run for 1800 seconds. */
    _exit(124);
}
void *p1_enter_decl(uint8_t selected, uint8_t off, void *env) {
    alarm(0);
    disable_acceleration = selected && off;
    if (selected) { signal(SIGALRM, deadline); alarm(1800); }
    return env;
}
uint8_t p1_skip_nat(void *expr) { (void)expr; return disable_acceleration; }
void *p1_leave_decl(void *env) { alarm(0); disable_acceleration = 0; return env; }
#ifdef P1_INTERP
/* The instrument build uses stock acceleration during Lean elaboration. */
void *lp_lean4lean_Lean4Lean_TypeChecker_Inner_skipGuardedNat___boxed(void *expr) {
    (void)expr;
    return (void *)(uintptr_t)1; /* lean_box(0), i.e. Bool.false */
}
#endif
