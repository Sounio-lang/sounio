#!/usr/bin/env bash
# Exercise the same .sio program on the native and FPGA paths. Never edit the emitted C++.
set -eo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/resolve_souc.sh
source scripts/lib/classify_compile.sh
set -u
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
src=examples/fpga/hr63_reversible_batch.sio
"$SOUC_BIN" compile "$src" -o "$tmp/native"
"$tmp/native" | grep -Fx HR63_NATIVE_PASS
"$SOUC_BIN" compile "$src" -t fpga-u250 -o "$tmp/kernel.cpp"
grep -F 'translate__rev_inv(s, delta);' "$tmp/kernel.cpp"
grep -F 'ARRAY_PARTITION variable=s complete' "$tmp/kernel.cpp"
grep -F 'PIPELINE II=1' "$tmp/kernel.cpp"
test "$(grep -c 'INTERFACE m_axi' "$tmp/kernel.cpp")" -eq 2
# A nonzero array initializer must never be silently replaced by zero.
sed 's/var s: \[i64; 15\] = \[0; 15\]/var s: [i64; 15] = [1; 15]/' "$src" >"$tmp/nonzero.sio"
grep -qF 'var s: [i64; 15] = [1; 15]' "$tmp/nonzero.sio"
"$SOUC_BIN" check "$tmp/nonzero.sio" >"$tmp/check.log" 2>&1 || { cat "$tmp/check.log" >&2; exit 1; }
sounio_capture_rc rc_init "$tmp/nonzero.log" -- "$SOUC_BIN" compile "$tmp/nonzero.sio" -t fpga-u250 -o "$tmp/nonzero.cpp"
sounio_expect_failed_exit "$rc_init" "$tmp/nonzero.log" || { cat "$tmp/nonzero.log" >&2; exit 1; }
test ! -e "$tmp/nonzero.cpp"
cat >"$tmp/check.cpp" <<'CPP'
#include "kernel.cpp"
#include <algorithm>
#include <cassert>
#include <initializer_list>
int main() {
    constexpr int64_t minus=1LL<<32, negzero=1LL<<31, one=0x3f800000,
        h=0x7e800000, inf=0x7f800000, nan=0x7fc00001;
    int64_t xs[4096]={}, out[16]={};
    auto check=[&](std::initializer_list<int64_t> seq,int64_t expected){
        std::copy(seq.begin(),seq.end(),xs);
        std::fill_n(out,16,-37);
        hr63(xs,seq.size(),out);
        assert(out[15]==expected);
    };
    check({},0);
    check({negzero,one,minus+one},negzero);
    assert(out[13]==1 && out[14]==0);
    check({inf,inf,minus+inf},inf);
    assert(out[11]==1);
    check({nan,nan,minus+nan},0x7fc00000);
    assert(out[10]==1);
    check({inf,negzero+inf,minus+inf},negzero+inf);
    assert(out[11]==0 && out[12]==1);
    check({h,one,negzero+h,minus+one},0);
    check({h,1,minus+h},1);
    for(int i=0;i<15;i++) assert(out[i]==(i==0 || i==14));
    check({one,0x33800000,0x33800000,minus+0x33800000},one);
    for(int i=0;i<4096;i+=2){ xs[i]=one; xs[i+1]=minus+one; }
    hr63(xs,4096,out);
    for(auto v:out) assert(v==0);
}
CPP
"${CXX:-g++}" -std=c++17 -O2 -Wno-unknown-pragmas "$tmp/check.cpp" -o "$tmp/check"
"$tmp/check"
echo HR63_REVERSIBLE_BATCH_PASS
