#include <stdint.h>
static _Thread_local uint8_t flags;
void *p1_mark_nat(void *expr) { flags |= 1; return expr; }
void *p1_mark_string(void *expr) { flags |= 2; return expr; }
/* Both arguments are borrowed. Making the result depend on the accepted
   environment keeps the observation after the kernel's result. */
uint8_t p1_take_flags(void *env, void *decl) {
    (void)env; (void)decl;
    uint8_t result = flags;
    flags = 0;
    return result;
}
#ifdef P1_INTERP
/* Lean's build-time interpreter requests the package-qualified boxed names
   while elaborating the instrument's own primitive tests. */
void *lp_lean4lean_Lean_Expr_markNatOp___boxed(void *e) { return p1_mark_nat(e); }
void *lp_lean4lean_Lean_Expr_markStringOp___boxed(void *e) { return p1_mark_string(e); }
#endif
