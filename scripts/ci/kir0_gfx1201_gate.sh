#!/usr/bin/env bash
# scripts/ci/kir0_gfx1201_gate.sh
#
# kir 0-draft -> gfx1201 lowering gate (first slice, rmsnorm).
#
# Chain under test, all Sounio compiled by Madaros:
#   self-hosted/gpu/kir/rmsnorm.kir
#     --kir0_gfx1201.sio-->  encoder lines  --amdgpu_gfx1201_encode.sio-->  dwords
# Independent twin (diversity rule): tests/oracles/kir0/rmsnorm_target_r3.s, the gfx1201
# program written by hand from the PTX kernel cuda_rmsnorm, assembled by LLVM
# (llvm-mc -mcpu=gfx1201, labels resolved by LLVM). Its words are committed in
# rmsnorm_target_r3.words; the lowering must reproduce them exactly, and the encoder
# must accept every line the lowering emits (exit 0).
#
# The reader must also refuse (exit 1) every mutant in this script: non-canonical text,
# a wrong numeric contract, type and scope errors, shape and role violations, and the
# slice limits.
#
#   --selftest   mutate the lowering (butterfly distance 16 -> 8 first) and require the
#                gate to catch it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
D="$ROOT/tests/oracles/kir0"
K="$ROOT/self-hosted/gpu/kir"
SOUC="${SOUC:-$ROOT/bin/souc}"
LOWER="$K/kir0_gfx1201.sio"
ENC="$ROOT/self-hosted/gpu/amdgpu_gfx1201_encode.sio"
W="$(mktemp -d)"
trap 'rm -rf "$W"' EXIT

selftest=0
[[ "${1:-}" == "--selftest" ]] && selftest=1
if (( selftest )); then
  sed 's/var d: i64 = 16/var d: i64 = 8/' "$LOWER" >"$W/mutant.sio"
  grep -q 'var d: i64 = 8' "$W/mutant.sio" || { echo "kir0 selftest: mutation not applied" >&2; exit 1; }
  LOWER="$W/mutant.sio"
fi

compile() {
  if ! SOUNIO_SOUC_ENGINE=madaros "$SOUC" compile "$1" -o "$2" >"$W/souc.log" 2>&1; then
    tail -20 "$W/souc.log" >&2
    echo "FAIL: Madaros could not compile $1" >&2
    exit 1
  fi
  if ! grep -q '^Madaros v' "$W/souc.log"; then
    echo "FAIL: $1 was not compiled by Madaros" >&2
    exit 1
  fi
  chmod +x "$2"
}
compile "$LOWER" "$W/kir0.elf"
compile "$ENC" "$W/enc.elf"

fail=0
rl=0; re=0
"$W/kir0.elf" "$K/rmsnorm.kir" >"$W/rms.tsv" || rl=$?
"$W/enc.elf" "$W/rms.tsv" >"$W/rms.words" || re=$?
if [[ $rl -ne 0 || $re -ne 0 ]]; then
  echo "FAIL: lowering or encoder did not exit 0 (lower=$rl enc=$re)" >&2
  head -5 "$W/rms.tsv" >&2 || true
  exit 1
fi
tr ' ' '\n' <"$W/rms.words" >"$W/rms.flat"
if ! cmp -s "$W/rms.flat" "$D/rmsnorm_target_r3.words"; then
  echo "FAIL: lowered words differ from the hand target assembled by llvm-mc:" >&2
  diff "$D/rmsnorm_target_r3.words" "$W/rms.flat" | head -10 >&2 || true
  fail=1
fi
meta="$("$W/kir0.elf" --meta "$K/rmsnorm.kir")"
expect_meta=$'vgprs 17\nsgprs 27\nwords 181\nlanes 32\nkernarg_bytes 64'
if [[ "$meta" != "$expect_meta" ]]; then
  echo "FAIL: kernel facts differ: $meta" >&2
  fail=1
fi

# refusals: each mutant of rmsnorm.kir must exit 1
refused=0; total=0
mutant() {  # name, perl substitution applied to the whole file
  total=$((total + 1))
  perl -0pe "$2" "$K/rmsnorm.kir" >"$W/m.kir"
  if cmp -s "$W/m.kir" "$K/rmsnorm.kir"; then
    echo "FAIL: mutant '$1' did not change the file" >&2; fail=1; return
  fi
  r=0; "$W/kir0.elf" "$W/m.kir" >"$W/m.out" 2>&1 || r=$?
  if [[ $r -eq 1 ]]; then refused=$((refused + 1)); else
    echo "FAIL: mutant '$1' not refused (exit $r)" >&2; fail=1; fi
}
mutant tab               's/  guard/\tguard/'
mutant crlf              's/\n/\r\n/'
mutant blank-line        's/use simt 0\n/use simt 0\n\n/'
mutant trailing-space    's/use simt 0\n/use simt 0 \n/'
mutant double-space      's/param ng u64/param ng  u64/'
mutant bad-indent        's/\n    guard/\n   guard/'
mutant no-final-lf       's/\n\z//'
mutant version           's/kir 0-draft/kir 0/'
mutant contract-no-daz   's/rne,daz,ftz/rne,ftz/'
mutant contract-nan      's/nan=0x7fc00000/nan=0x7fffffff/'
mutant order-distances   's/bfly 16 8 4 2 1/bfly 8 16 4 2 1/'
mutant order-incomplete  's/bfly 16 8 4 2 1/bfly 16 8 4 2/'
mutant order-unknown     's/block_reduce<canonical32>/block_reduce<other32>/'
mutant runtime-dtype     's/buf<wfmt> \[dim\]/buf<f32|bf16> [dim]/'
mutant store-read-buf    's/simt.store out/simt.store x/'
mutant load-write-buf    's/%xm f32 = simt.load x/%xm f32 = simt.load out/'
mutant index-swapped     's/simt.store out \[row,i\]/simt.store out [i,row]/'
mutant shape-mismatch    's/param w buf<wfmt> \[dim\]/param w buf<wfmt> [ng]/'
mutant missing-requires  's/  requires dim < 0x40000000\n//'
mutant type-mismatch     's/%wv f32 = det.widen<wfmt,f32> %wr/%wv f32 = det.widen<wfmt,f32> %xm/'
mutant redefinition      's/%t f32 = det.mul<f32> %xm %inv/%xm f32 = det.mul<f32> %xm %inv/'
mutant out-of-scope      's/%t f32 = det.mul<f32> %xm %inv/%t f32 = det.mul<f32> %xv %inv/'
mutant undefined         's/det.div<f32> %ss %n/det.div<f32> %ss %nn/'
mutant unknown-op        's/det.sqrt<f32> %a/det.rsqrt<f32> %a/'
mutant abi-missing-param 's/ eps:lo32 / /'
mutant abi-f32-no-lo32   's/eps:lo32/eps/'
mutant abi-twice         's/ pad$/ x/m'
mutant claim-unknown     's/claim=det/claim=exact/'
mutant no-yield          's/      yield %xv %xv\n//'
mutant literal-short     's/0x3f800000 %r/0x3f8 %r/'
# review of #3793: every lowering limit is a refusal, never a silent miscompile
mutant rank2-variant      's/param w buf<wfmt> \[dim\]/param w buf<wfmt> [ng,dim]/; s/simt.load w \[i\]/simt.load w [row,i]/'
mutant abi-7-slots        's/ pad\n/\n/'
mutant rank1-write        's/param out buf<f32> \[ng,dim\]/param out buf<f32> [dim]/; s/simt.store out \[row,i\]/simt.store out [i]/'
mutant variant-store      's/param out buf<f32> \[ng,dim\] write/param out buf<wfmt> [dim] write/; s/simt.store out \[row,i\] %o/simt.store out [i] %wr/'
mutant inner-extents      's/param x buf<f32> \[ng,dim\]/param x buf<f32> [ng,ng]/'
mutant div-literal        's/det.div<f32> 0x3f800000 %r/det.div<f32> 0x3f800001 %r/'
mutant map-no-ssa         's/%t f32 = det.mul<f32> %xm %inv/%t f32 = det.mul<f32> eps eps/'
mutant widen-twice        's/(      %t f32 = det.mul<f32> %xm %inv\n)/      %wv2 f32 = det.widen<wfmt,f32> %wr\n$1/'
mutant loop-bound-2p32    's/requires dim < 0x40000000/requires dim < 0x100000000/'
mutant yield-param        's/yield %xv %xv/yield eps eps/'
mutant sqrt-param         's/det.sqrt<f32> %a/det.sqrt<f32> eps/'
mutant store-literal      's/simt.store out \[row,i\] %o/simt.store out [row,i] 0x3f800000/'
mutant reduce-load-token  's/%xv f32 = simt.load/%xv f32 := simt.load/'
mutant sqrt-operand-live  's/%inv f32 = det.div<f32> 0x3f800000 %r/%inv f32 = det.div<f32> %a %r/'
mutant reduce-delimiter   's/block_reduce<canonical32>/block_reduce<canonical32!/'
mutant name-byte-ff      's/kernel rmsnorm /kernel rmsnorm\xff /'
mutant name-utf8-accent  's/kernel rmsnorm /kernel rmsnorm\xc3\xa9 /'
mutant bom               's/\Akir/\xef\xbb\xbfkir/'
mutant control-byte      's/param ng u64/param ng\x01 u64/'
# 3 header lines + 509 order lines = the 512-line table, and no kernel
mutant no-kernel-512      's/(order canonical32 = [^\n]*\n).*\z/$1 x 509/se'

if (( selftest )); then
  if (( fail )); then echo "PASS (selftest): the butterfly mutant of the lowering is caught"; exit 0; fi
  echo "FAIL (selftest): the butterfly mutant survived the gate" >&2
  exit 1
fi
if (( fail )); then exit 1; fi
echo "PASS: kir rmsnorm -> gfx1201 == hand target r3 via llvm-mc ($(wc -l <"$D/rmsnorm_target_r3.words") words); $refused/$total refusals"
