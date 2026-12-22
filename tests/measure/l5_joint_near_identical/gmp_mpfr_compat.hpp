#pragma once

// The worker image has libgmp/libmpfr but not their development headers.
// These are the stable public object layouts and C entry points needed by the
// measurement.  The job links the installed libraries and uses 512-bit MPFR.
#include <cstddef>

extern "C" {
using gmp_limb_t = unsigned long;
using gmp_exp_t = long;
struct gmpz_struct { int _mp_alloc; int _mp_size; gmp_limb_t* _mp_d; };
using mpz_t = gmpz_struct[1];
using mpz_ptr = gmpz_struct*;
using mpz_srcptr = const gmpz_struct*;
struct gmpq_struct { gmpz_struct _mp_num; gmpz_struct _mp_den; };
using mpq_t = gmpq_struct[1];
using mpq_ptr = gmpq_struct*;
using mpq_srcptr = const gmpq_struct*;

void __gmpq_init(mpq_ptr);
void __gmpq_clear(mpq_ptr);
void __gmpq_set(mpq_ptr, mpq_srcptr);
int __gmpq_set_si(mpq_ptr, long, unsigned long);
void __gmpq_add(mpq_ptr, mpq_srcptr, mpq_srcptr);
void __gmpq_sub(mpq_ptr, mpq_srcptr, mpq_srcptr);
void __gmpq_mul(mpq_ptr, mpq_srcptr, mpq_srcptr);
void __gmpq_div(mpq_ptr, mpq_srcptr, mpq_srcptr);
void __gmpq_neg(mpq_ptr, mpq_srcptr);
void __gmpq_canonicalize(mpq_ptr);
int __gmpq_cmp(mpq_srcptr, mpq_srcptr);
int __gmpq_cmp_ui(mpq_srcptr, unsigned long, unsigned long);
void __gmpq_mul_2exp(mpq_ptr, mpq_srcptr, unsigned long);
void __gmpq_div_2exp(mpq_ptr, mpq_srcptr, unsigned long);

using mpfr_prec_t = unsigned long;
using mpfr_exp_t = long;
struct mpfr_struct { mpfr_prec_t _mpfr_prec; int _mpfr_sign; mpfr_exp_t _mpfr_exp; gmp_limb_t* _mpfr_d; };
using mpfr_t = mpfr_struct[1];
using mpfr_ptr = mpfr_struct*;
using mpfr_srcptr = const mpfr_struct*;
int mpfr_init2(mpfr_ptr, mpfr_prec_t);
void mpfr_clear(mpfr_ptr);
int mpfr_set_si(mpfr_ptr, long, int);
int mpfr_set_d(mpfr_ptr, double, int);
int mpfr_set(mpfr_ptr, mpfr_srcptr, int);
int mpfr_add(mpfr_ptr, mpfr_srcptr, mpfr_srcptr, int);
int mpfr_sub(mpfr_ptr, mpfr_srcptr, mpfr_srcptr, int);
int mpfr_mul(mpfr_ptr, mpfr_srcptr, mpfr_srcptr, int);
int mpfr_div(mpfr_ptr, mpfr_srcptr, mpfr_srcptr, int);
int mpfr_zero_p(mpfr_srcptr);
int mpfr_set_q(mpfr_ptr, mpq_srcptr, int);
int mpfr_sqrt(mpfr_ptr, mpfr_srcptr, int);
char* mpfr_get_str(char*, mpfr_exp_t*, int, std::size_t, mpfr_srcptr, int);
void mpfr_free_str(char*);
}

static constexpr int MPFR_RNDN = 0;
