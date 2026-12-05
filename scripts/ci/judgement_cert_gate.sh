#!/usr/bin/env bash
# scripts/ci/judgement_cert_gate.sh
#
# Certified judgement S3a: the independent C++23 checker
# (tests/oracles/judgement/check_cert.cpp) recomputes every decision printed by
# the Sounio kernel from the exact bit patterns in the certificate.
#
# Checks: (1) all certificates of tests/run-pass/decide_cert_grid.sio and of
# decide_el_inferred.sio are accepted; (2) a battery of single-field mutations
# of a real certificate is rejected (the rule swap with w = 0 is the one
# documented exception: the numbers do not identify the rule); (3) control: a
# kernel with a strict lower bound is rejected, and only at boundary cases.
# Not checked: that derivation steps are entailed (S3b; the certificate does
# not carry the source axioms yet).
#
# Inputs: MADAROS_RAW_BIN (Madaros ELF to run through ./bin/souc), optional.
set -uo pipefail
cd "$(dirname "$0")/../.."
W="$(mktemp -d)"; trap 'rm -rf "$W"' EXIT
fail=0
g++ -std=c++23 -O2 -Wall -Wextra -o "$W/check" tests/oracles/judgement/check_cert.cpp || { echo "JUDGEMENT_CERT_GATE: checker does not build"; exit 1; }

run() { ./bin/souc run "$1" 2>&1; }
# produce SRC OUT [SENTINEL]: run the producer, require exit 0 and the completion sentinel.
produce() {
  run "$1" > "$2"; local rc=$?
  [[ $rc -eq 0 ]] || { echo "FAIL: producer $1 exited $rc"; return 1; }
  if [[ -n "${3:-}" ]] && ! grep -qx "$3" "$2"; then echo "FAIL: producer $1 did not print '$3'"; return 1; fi
  return 0
}
# Control 0: a failing producer / empty stream must be detected (else the gate proves nothing).
if produce "$W/does_not_exist.sio" "$W/ctl0.out" "decide_cert_grid: DONE" >/dev/null 2>&1; then echo "FAIL: control0: broken producer not detected"; fail=1; fi
if "$W/check" --extract "$W/ctl0.out" >/dev/null 2>&1; then rc0=0; else rc0=$?; fi
[[ $rc0 -eq 2 ]] || { echo "FAIL: control0: empty stream must exit 2, got $rc0"; fail=1; }
produce tests/run-pass/decide_cert_grid.sio "$W/grid.out" "decide_cert_grid: DONE" || fail=1
produce tests/run-pass/decide_el_inferred.sio "$W/inf.out" || fail=1
produce tests/run-pass/decide_theory_certs.sio "$W/th.out" "decide_theory_certs: DONE" || fail=1
nth=$(grep -c '^sounio-judgement' "$W/th.out")
[[ "$nth" -eq 6 ]] || { echo "FAIL: theory test produced $nth certificates (want exactly 6)"; fail=1; }
for f in grid inf th; do
  if ! "$W/check" --extract "$W/$f.out" > "$W/$f.res"; then echo "FAIL: $f certificates rejected"; grep -m5 '^REJECT' "$W/$f.res"; fail=1; fi
done
ng=$(grep -c '^sounio-judgement' "$W/grid.out")
echo "grid certificates: $ng"
[[ "$ng" -eq 1314 ]] || { echo "FAIL: grid produced $ng certificates (want exactly 1314)"; fail=1; }

sed -n '/^sounio-judgement/,/^outcome/p' "$W/inf.out" > "$W/cert.txt"
mut() { # sed-script name expect(reject|accept)
  sed "$1" "$W/cert.txt" > "$W/mut.txt"
  if "$W/check" "$W/mut.txt" > /dev/null; then got=accept; else got=reject; fi
  [[ "$got" == "$3" ]] || { echo "FAIL: mutation '$2' expected $3, got $got"; fail=1; }
}
mut 's/^outcome conform/outcome nonconform/' flip-outcome reject
mut 's/^y_bits .*/y_bits 4617315517961601025/' y-hi-plus-1ulp reject
mut 's/^lo_bits .*/lo_bits 4617315517961601024/' lo-gt-hi reject
mut 's/^U_k2 .*/U_k2 0.400000/' Uk2 reject
mut 's/^derivation 9/derivation 8/' deriv-count-low reject
mut 's/^derivation 9/derivation 10/' deriv-count-high reject
mut '/^step S(Aliquot ⊑ ReleasableSerum)/d' drop-last-step reject
mut 's/^item Aliquot/item Tube/' item-changed reject
mut 's/^target ReleasableSerum/target Specimen/' target-changed reject
mut '/^lo /d' missing-key reject
mut 's/^sounio-judgement v1/sounio-judgement v2/' version reject
mut 's/^y 4.600000/y 4.700000/' decimal-vs-bits reject
mut 's/^y 4.600000/y nan/' decimal-nan-y reject
mut 's/^U_k2 .*/U_k2 nan/' decimal-nan-Uk2 reject
mut 's/^y 4.600000/y inf/' decimal-inf-y reject
mut '$a\
extra' trailing reject
mut 's/^admissibility .*/admissibility asserted/' admissibility reject
mut 's/^rule simple-acceptance/rule guarded-acceptance/' rule-swap-with-w0 accept

# Theory block (S3b-1): mutations of a certificate that carries a fresh role and
# three source axioms (item Deep).
awk '/^sounio-judgement/{buf=""} {buf=buf $0 "\n"} /^outcome/{ if (buf ~ /\nitem Deep\n/) printf "%s", buf }' "$W/th.out" > "$W/cert.txt"
grep -q '^fresh _:r' "$W/cert.txt" || { echo "FAIL: theory base certificate has no fresh role"; fail=1; }
mut 's/^theory 9/theory 8/' theory-count-low reject
mut 's/^theory 9/theory 10/' theory-count-high reject
mut '/^fresh _:r/d' drop-fresh-role reject
mut '/^axiom 11 /d' drop-axiom reject
mut 's/^axiom 12 SubClassOf(Deep /axiom 12 SubClassOf(Other /' change-axiom reject
mut 's/^digest sha256 ./digest sha256 0/' digest-first-char reject
mut 's/^digest sha256 /digest md5 /' digest-algorithm reject
mut '/^digest /d' missing-digest reject
# Documented exception: edit a theory line AND recompute the digest consistently.
# S3b-1 binds the theory to the digest, not to the derivation; S3b-2 closes this.
python_free_rehash() {
  sed 's/^axiom 12 SubClassOf(Deep /axiom 12 SubClassOf(Other /' "$W/cert.txt" > "$W/rh.txt"
  n=$(sed -n 's/^theory //p' "$W/rh.txt")
  d=$(sed -n '/^theory /,/^digest /{/^theory /d;/^digest /d;p}' "$W/rh.txt" | sha256sum | cut -d' ' -f1)
  sed -i "s/^digest sha256 .*/digest sha256 $d/" "$W/rh.txt"
  if "$W/check" "$W/rh.txt" > /dev/null; then echo accept; else echo reject; fi
}
[[ "$(python_free_rehash)" == "accept" ]] || { echo "FAIL: rehashed theory edit expected accept (documented S3b-1 limit)"; fail=1; }

# Control: a kernel whose guarded acceptance is strict at the lower bound.
cp -r stdlib "$W/stdlib_mut"
sed -i 's/if y >= acc_lo \&\& y <= acc_hi {/if y > acc_lo \&\& y <= acc_hi {/' "$W/stdlib_mut/metrology/judgement.sio"
if ! grep -q 'y > acc_lo' "$W/stdlib_mut/metrology/judgement.sio"; then echo "FAIL: control mutation did not apply"; fail=1; fi
SOUNIO_STDLIB_PATH="$W/stdlib_mut" produce tests/run-pass/decide_cert_grid.sio "$W/grid_mut.out" "decide_cert_grid: DONE" || fail=1
ngm=$(grep -c '^sounio-judgement' "$W/grid_mut.out")
[[ "$ngm" -eq "$ng" ]] || { echo "FAIL: control: mutant produced $ngm certificates, baseline $ng"; fail=1; }
"$W/check" --extract "$W/grid_mut.out" > "$W/grid_mut.res"; rcm=$?
nrej=$(grep -c '^REJECT' "$W/grid_mut.res")
nout=$(grep -c '^REJECT.*but the recomputed decision' "$W/grid_mut.res")
echo "control: mutated kernel rejected in $nrej of $ng certificates (exit $rcm)"
[[ $rcm -eq 1 ]] || { echo "FAIL: control: checker exit $rcm (want exactly 1)"; fail=1; }
# Expected set: the boundary certificates with y == lo + w under guarded acceptance (observed 18).
[[ "$nrej" -eq 18 && "$nout" -eq 18 ]] || { echo "FAIL: control: expected 18 outcome-mismatch rejects, got $nrej ($nout outcome)"; fail=1; }

if [[ $fail -eq 0 ]]; then echo "JUDGEMENT_CERT_GATE: PASS"; else echo "JUDGEMENT_CERT_GATE: FAIL"; exit 1; fi
