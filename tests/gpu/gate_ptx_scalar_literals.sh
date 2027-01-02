#!/usr/bin/env bash
# Gate for scalar literals, and for constructs the emitter used to drop, in
# `kernel fn` bodies through `souc build --backend gpu`
# (P0.8.1: a wrong number that prints is worse than a refusal).
#
# Before this gate, `let b = a * 2.0` emitted `mov.u64 %rd2, 0` and a multiply that
# read the never-written `%fd2`; `-x` emitted `sub dst, %rd0, src` (register 0 is the
# first kernel parameter); a bool literal branched on an unwritten predicate.
#
# A `var` local is a register slot in the slot's own class. The slot used to be tagged
# from the pointer type of the slot and the read site passed a blanket i64, so an f64
# `var` was stored to %fd and loaded from %rd while the kernel still assembled.
#
# Each LOWERED case must reproduce its golden PTX byte for byte
# (tests/golden/gpu_ptx_literals/<case>.ptx) AND carry the exact literal encoding
# checked below. Each REFUSED case must exit non-zero, write no PTX, and say why.
#
# Structural check only: no ptxas / driver run (see gate_public_gpu_cfg_build.sh).
# Regenerate goldens after an intended emitter change with:
#   SOUNIO_GPU_LITERAL_GOLDEN_UPDATE=1 bash tests/gpu/gate_ptx_scalar_literals.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

SOUC="${SOUC:-./bin/souc}"
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"
CASES="tests/gpu/literals"
GOLDEN="tests/golden/gpu_ptx_literals"
UPDATE="${SOUNIO_GPU_LITERAL_GOLDEN_UPDATE:-0}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

PASS=0
FAIL=0
pass() { PASS=$((PASS + 1)); echo "PASS  $1"; }
fail() { FAIL=$((FAIL + 1)); echo "FAIL  $1: $2"; }

build() { # case -> sets RC, OUT, LOG
    OUT="$TMP_DIR/$1.ptx"
    LOG="$TMP_DIR/$1.log"
    RC=0
    # These literal goldens describe sm50; default sm80 selection is exercised
    # separately by scripts/dev/public_kernel_vec_add_gate.sh.
    timeout 60 "$SOUC" build "$CASES/$1.sio" --backend gpu --gpu-target cuda-sm50 -o "$OUT" >"$LOG" 2>&1 || RC=$?
}

# lowered <case> <egrep pattern that must match> [<egrep pattern that must not match>]
lowered() {
    local c="$1" must="$2" mustnot="${3:-}"
    build "$c"
    if [ "$RC" -ne 0 ] || [ ! -s "$OUT" ]; then
        fail "$c" "expected PTX, got rc=$RC: $(tail -3 "$LOG" | tr '\n' ' ')"
        return
    fi
    if [ "$UPDATE" = "1" ]; then
        cp "$OUT" "$GOLDEN/$c.ptx"
    fi
    if ! cmp -s "$OUT" "$GOLDEN/$c.ptx"; then
        fail "$c" "PTX differs from $GOLDEN/$c.ptx: $(diff "$GOLDEN/$c.ptx" "$OUT" | head -6 | tr '\n' ' ')"
        return
    fi
    if ! grep -Eq "$must" "$OUT"; then
        fail "$c" "missing literal encoding /$must/"
        return
    fi
    if [ -n "$mustnot" ] && grep -Eq "$mustnot" "$OUT"; then
        fail "$c" "forbidden pattern /$mustnot/ present"
        return
    fi
    pass "$c lowered"
}

# refused <case> <egrep pattern for the diagnostic>
refused() {
    local c="$1" why="$2"
    build "$c"
    if [ "$RC" -eq 0 ]; then
        fail "$c" "expected a refusal, compiler exited 0"
        return
    fi
    if [ -s "$OUT" ]; then
        fail "$c" "refused but still wrote PTX"
        return
    fi
    if ! grep -Eq "$why" "$LOG"; then
        fail "$c" "refused without the expected diagnostic /$why/: $(tail -3 "$LOG" | tr '\n' ' ')"
        return
    fi
    pass "$c refused"
}

if [ ! -x "$SOUC" ]; then
    echo "FATAL: souc not executable: $SOUC"
    exit 1
fi

echo "=== GPU scalar-literal PTX gate ==="
echo "SOUC: $SOUC"
echo ""

# No integer move may feed a float register, and nothing may read %rd0/%fd0 as a zero.
NOT_INT_INTO_FLOAT='mov\.u64 %rd[0-9]+, 0;'

# a * 2.0 : 2.0 = 0x4000000000000000
lowered scalar_param_lit 'mov\.f64 %fd2, 0d4000000000000000;' "$NOT_INT_INTO_FLOAT"
lowered f64_lit_rhs      'mov\.f64 %fd[0-9]+, 0d4000000000000000;' "$NOT_INT_INTO_FLOAT"
# 0.1 + a : 0.1 = 0x3FB999999999999A (literal on the left)
lowered f64_lit_lhs      'mov\.f64 %fd[0-9]+, 0d3FB999999999999A;' "$NOT_INT_INTO_FLOAT"
# a * -2.5 : 2.5 = 0x4004000000000000, negated as x * -1.0 (0xBFF0000000000000)
lowered f64_lit_neg      'mov\.f64 %fd[0-9]+, 0dBFF0000000000000;' "sub\\.[su]64 %rd[0-9]+, %rd0,"
# -x on an f64 value
lowered f64_neg_value    'mul\.rn\.f64 %fd[0-9]+, %fd[0-9]+, %fd[0-9]+;' "sub\\.[su]64 %rd[0-9]+, %rd0,|st\\.global\\.s64"
# a * 0.1 with a: f32 : 0.1f = 0x3DCCCCCD, multiply and store in f32
lowered f32_lit          'mov\.f32 %f[0-9]+, 0f3DCCCCCD;' "mul\\.rn\\.f64|st\\.global\\.f64"
# tid + -5 : integer negation from its own zero, never from %rd0
lowered int_lit_neg      'sub\.s64 %rd[0-9]+, %rd[0-9]+, %rd[0-9]+;' "sub\\.[su]64 %rd[0-9]+, %rd0,"

# A bool literal materialises as a predicate (`mov.pred`), never as an integer 0.
lowered bool_lit          'mov\.pred %p[0-9]+, 1;' 'mov\.u64 %rd[0-9]+, 0;'
refused int_lit_float_ctx 'E004|cannot be combined'

# Constructs the emitter used to drop without a word (follow-up to P0.8.1).
# gpu_thread_id_y() was matched by prefix and read %tid.x.
lowered thread_id_y       'mov\.u32 %r[0-9]+, %tid\.y;' 'tid\.x'
# Scalar locals stay in registers. Check the updated accumulator is written back.
lowered var_local          'add\.u64 %rd4, %rd6, 0;' '(ld|st)\.local'
# A `var` of a non-i64 type keeps the slot's own register class. The slot used to be
# tagged from the pointer type (hlir_type_ptr), so an f64 `var` was stored to %fd and
# loaded from %rd: the arithmetic and the global store then read registers nothing
# ever wrote. The read site's blanket i64 guess is gone too.
lowered var_local_f64      'st\.global\.f64 \[%rd[0-9]+\], %fd[0-9]+;' 'add\.[su]64 %rd[0-9]+, %fd[0-9]+'
# An f64 literal initialising an f32 slot is converted, never moved across register files.
lowered var_local_f32      'st\.global\.f32 \[%rd[0-9]+\], %f[0-9]+;' 'mov\.f32 %f[0-9]+, %fd[0-9]+'
# ... and an i64 literal into an i32 slot is truncated into the slot's class.
lowered var_local_i32      'cvt\.s32\.s64 %r[0-9]+, %rd[0-9]+;' 'st\.global\.s64'
# An operand of another class is converted to the operation's class before the opcode
# reads it: the i32 local is widened for the i64 add, never read out of the unwritten %rd.
lowered var_local_compound_i32 'cvt\.s64\.s32 %rd[0-9]+, %r[0-9]+;' 'st\.global\.s64'
# A compound update on an f32 local: the literal takes the target's width at the
# checker, so the update is accepted and the value comes back as f32 for the store.
lowered var_local_compound_f32 'cvt\.rn\.f32\.f64 %f[0-9]+, %fd[0-9]+;' 'st\.global\.f64'
# A compound update on an f64 local stays in %fd end to end.
lowered var_local_compound_f64 'mul\.rn\.f64 %fd[0-9]+, %fd[0-9]+, %fd[0-9]+;' 'mul\.rn\.f64 %fd[0-9]+, %rd'
# An omitted annotation takes the initializer's type: 0.5 must not truncate to an
# integer slot (it used to become cvt.rzi.u64.f64 and store 0).
lowered var_local_inferred 'st\.global\.f64 \[%rd[0-9]+\], %fd[0-9]+;' 'cvt\.rzi\.u64\.f64'
# An array literal lives in the per-thread local frame: the frame is declared, the
# elements are stored into it, and an index reads back through the same space.
lowered array_local        'st\.local\.s64 \[%rd[0-9]+\], %rd[0-9]+;' 'st\.global\.s64 \[%rd[0-9]+\], %rd[0-9]+;\n.*\[%rd[0-9]+\], %rd'
# ... and the element class follows the literal, with a variable index.
lowered array_local_f64    'ld\.local\.f64 %fd[0-9]+, \[%rd[0-9]+\];' 'ld\.global\.f64'
# A struct literal is 16 eight-byte slots in the same local frame; a field read is
# typed by the field, not by a blanket i64.
lowered struct_local       'ld\.local\.f64 %fd[0-9]+, \[%rd[0-9]+\];' 'ld\.global\.f64'
# A `var` struct is read through its slot: the slot keeps the local space and the
# field assign writes back into it.
lowered struct_local_assign 'st\.local\.f64 \[%rd[0-9]+\], %fd[0-9]+;' 'ld\.global\.f64'
# A tuple is a struct whose field names are the indices: `t.0` and `t.1` hash to the
# slots the literal wrote, and both read back as f64.
lowered tuple_local        'ld\.local\.f64 %fd[0-9]+, \[%rd[0-9]+\];' 'ld\.global\.f64'
# A handler clause in scope substitutes the perform: the clause body is lowered in its
# place, and `resume(x)` is the identity for a tail handler.
lowered handle_resume      'mov\.u64 %rd[0-9]+, 7;' 'GPU codegen refused'
lowered handle_plain       'mov\.u64 %rd[0-9]+, 7;' 'GPU codegen refused'
# Without a clause in scope, `perform E.op()` lowers to a call to `op`, so the refusal
# names the operation. It still refuses: an effect declaration is a signature with no
# body, and a kernel has no handler stack to dispatch through.
refused perform_op         'call `bump`|HLIR_LOWERING_REFUSED'
# An i32 value used as an index, a remainder operand or a shift count is widened first.
# Each of these read an unwritten %rd before: the address multiply, the division, and
# the shift-amount conversion all assumed a 64-bit operand.
lowered i32_index_rem_shift 'shl\.b64 %rd[0-9]+, %rd[0-9]+, %r[0-9]+;' 'mul\.lo\.u64 %rd[0-9]+, %r[0-9]+,|div\.s64 %rd[0-9]+, %rd[0-9]+, %r[0-9]+'
# A bool `var` is a predicate slot: literal, load, store and branch all stay in %p.
lowered var_local_bool     'mov\.pred %p[0-9]+, 1;' 'mov\.pred %p[0-9]+, %rd'
# `cvt` has no predicate form, so a bool cast goes through selp between 1 and 0.
lowered bool_to_int        'selp\.b64 %rd[0-9]+, %rd[0-9]+, %rd[0-9]+, %p[0-9]+;' 'cvt\.[a-z0-9]+\.pred'
# A call to a user fn is inlined, not dropped: the callee body appears in the kernel.
lowered unknown_call       'mul\.rn\.f64 %fd[0-9]+, %fd[0-9]+, %fd[0-9]+;' 'GPU codegen refused'
# A user fn named like an intrinsic is inlined, never read as %tid.x.
lowered thread_id_bad_axis 'mov\.u64 %rd[0-9]+, 0;' 'tid\.x'
# A call inlines the callee's blocks under a register and block-id offset, and each
# return copies into the call's result register.
lowered call_inline        'add\.s64 %rd[0-9]+, %rd[0-9]+, %rd[0-9]+;' 'GPU codegen refused'
# Nested calls and control flow inside the callee inline too, in the callee's classes.
lowered call_inline_nested 'setp\.lt\.f64 %p[0-9]+, %fd[0-9]+, %fd[0-9]+;' 'cvt\.[a-z0-9.]+ %f[0-9]+, %rd[0-9]+,'
# An if-expression value is a phi: the merged register is written at the end of each
# predecessor, before its branch, and read in the merge block. The golden pins that
# placement; the pattern only checks the copy form exists at all.
lowered if_value           'selp\.f64 %fd[0-9]+, %fd[0-9]+, %fd[0-9]+, %p[0-9]+;' 'cvt\.[a-z0-9]+\.pred'
# The same, nested and on f64: every merged register stays in %fd.
lowered if_value_nested    'selp\.f64 %fd[0-9]+, %fd[0-9]+, %fd[0-9]+, %p[0-9]+;' 'cvt\.[a-z0-9]+\.pred'
# A block expression's value is its tail; it used to be unit, so `y` stored 0.
lowered block_value        'st\.global\.f64 \[%rd[0-9]+\], %fd[0-9]+;' 'st\.global\.s64'
# `match` used to lower only its first arm, unconditionally, for every thread. It is
# now a comparison chain with a predicated branch per case and a branch to the
# wildcard; a value match merges through a phi. The goldens pin the chain.
lowered match_stmt         'setp\.eq\.s64 %p[0-9]+, %rd[0-9]+, %rd[0-9]+;' 'HLIR_LOWERING_REFUSED'
lowered match_value        'setp\.eq\.s64 %p[0-9]+, %rd[0-9]+, %rd[0-9]+;' 'HLIR_LOWERING_REFUSED'
# A predicate scrutinee is widened with selp first: `setp.eq` has no predicate form.
lowered match_bool         'selp\.b32 %r[0-9]+, %r[0-9]+, %r[0-9]+, %p[0-9]+;' 'setp\.eq\.u32 %p[0-9]+, %r[0-9]+, %r[0-9]+;\n.*%rd'

echo ""
echo "Summary: pass=$PASS fail=$FAIL"
[ "$FAIL" -eq 0 ]
