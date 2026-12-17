#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=20 OMP_WAIT_POLICY=passive
./oracle 250 0 0 0 -1 0 0 >table
cp dyn.ptx clean
# A nonzero synthetic initial state checks that rejection restores real data.
sed '/^    ld.global.s64 %ev, /a\    setp.eq.s64 %p,%w,0; @%p mov.s64 %k0,37; @%p mov.s64 %n0,1; @%p mov.s64 %s0,37; @%p mov.s64 %x,37; @%p mov.s64 %z,-37;' clean >dyn.ptx
./oracle 250 0 0 0 4548 0 0 canary <table | ./host
echo CANARY_PASS
./oracle 250 0 0 0 4548 0 0 <table >input
for trigger in reject promote; do
    for item in k0:0 x:10 active:8 ev:16 s0:3 k1:4; do
        reg=${item%:*}
        word=${item#*:}
        sed "/^    commit:/a\\    setp.ne.s64 %p,%$trigger,0; @%p xor.b64 %$reg,%$reg,1;" clean >dyn.ptx
        status=0
        ./host <input >negative || status=$?
        test "$status" = 18
        echo INJECT "$trigger $reg"
        awk -v w="$word" '/^DIFF / {print; ok=($4==w)} /^GROUP / {print} END{exit !ok}' negative
    done
done
# Corrupt the audited decision time without touching the predictor.
sed "/st.global.s64 \[.*+144\], %tau;/i\\    xor.b64 %tau,%tau,1;" clean >dyn.ptx
status=0
./host <input >negative || status=$?
test "$status" = 18
grep -E "^DIFF 0 0 18 " negative
mv clean dyn.ptx
echo CONTROLS_PASS
