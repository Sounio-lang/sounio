#!/usr/bin/env bash
# Build deliberately broken copies of the C3 module and require the corpus to
# catch each one. Usage: planted-defects.sh <repo-root> <corpus-dir> <work-dir>
# Exit 0 only if every defect changes at least one verdict, stage or call count.
set -euo pipefail
root=$1 corpus=$2 work=$3
rc=0
cat "$corpus"/cases.*.tsv > "$work.cases"
plant() {
  local name=$1 expr=$2 d=$work/$1
  mkdir -p "$d/stdlib" "$d/tools"
  cp -r "$root/stdlib/crypto" "$d/stdlib/"
  cp "$root/tools/c3-cose/cose_verify_cli.sio" "$d/tools/"
  sed -i "$expr" "$d/stdlib/crypto/cose_sign1_slh.sio"
  if cmp -s "$d/stdlib/crypto/cose_sign1_slh.sio" "$root/stdlib/crypto/cose_sign1_slh.sio"; then
    echo "$name: PATTERN DID NOT APPLY"; rc=1; return
  fi
  if ! (cd "$d" && SOUNIO_STDLIB_PATH="$d/stdlib" "$root/bin/souc" compile tools/cose_verify_cli.sio -o "$d/cli.elf" > build.log 2>&1); then
    echo "$name: BUILD FAILED"; rc=1; return
  fi
  "$d/cli.elf" < "$work.cases" > "$d/out.tsv"
  local n
  n=$(awk -F'\t' 'NR==FNR{a[$1]=$3; s[$1]=$4; c[$1]=$5; next} $1=="R" && ($3!=a[$2] || $4!=s[$2] || $5!=c[$2]){n++} END{print n+0}' "$corpus/expected.tsv" "$d/out.tsv")
  echo "$name: cases_detecting=$n"
  [[ $n -gt 0 ]] || rc=1
}
plant alg-unchecked 's/while i < 6 {/while i < 2 {/'
plant kid-unchecked 's/if !cose_kid_matches(obj, prot.off + 6, pk) { return COSE_SLH_ERR_KID }/let unused_kid = 0/'
plant unprotected-unchecked 's/if cose_byte(obj, unprot_at) != 0xA0 { return COSE_SLH_ERR_PROFILE }/let unused_u = 0/'
plant context-one-zero-byte 's/^        0, 0,$/        0, 1,/'
plant signature-length-unchecked 's/if sig.off < 0 || sig.len != SLH_SIG_BYTES {/if sig.off < 0 || sig.len < SLH_SIG_BYTES {/'
plant untagged-accepted 's/if cose_byte(obj, 0) != 0xD2 { return COSE_SLH_ERR_PROFILE }/var base: i64 = 1\n    if cose_byte(obj, 0) == 0x84 { base = 0 }/; s/if cose_byte(obj, 1) != 0x84 /if cose_byte(obj, base) != 0x84 /; s/cose_bstr_at(obj, 2)/cose_bstr_at(obj, base + 1)/'
plant nil-payload-as-empty 's/    let initial = cose_byte(obj, at)/    let initial = cose_byte(obj, at)\n    if initial == 0xF6 { return CoseSpan { off: at + 1, len: 0 } }/'
exit $rc
