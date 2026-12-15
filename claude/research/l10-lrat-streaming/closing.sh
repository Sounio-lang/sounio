#!/usr/bin/env bash
set -euo pipefail
cd "$work"
export checkers='cs ct as at cs_main as_main' limit=180s
compare=$work/src/claude/research/l10-lrat-streaming/compare.sh
if [[ $1 == valid ]]; then
    for width in 4 8 12 16 24 32; do
        label=miter_w$width
        awk '$2!="d" && $1!="c" {for(i=2;i<NF;i++) if($i==0){h+=NF-i-1;break}} END{print FILENAME,h}' "data/$label.lrat" >> "$out/hints"
        bash "$compare" "$label" 6 3 0
        cat "$out/$label-valid-6"/{cs,ct}.out
    done
    exit 0
fi
# Disjoint seed ranges. Deduplicate by content within each width and kind.
for pair in 32:4 24:10 16:30 12:44 8:56 4:60; do
    for kind in {0..5}; do
        echo "miter_w${pair%:*} $kind ${pair#*:} $((100000 * ${pair%:*}))"
    done
done | xargs -n4 -P "$SLURM_CPUS_PER_TASK" bash "$compare"
cat "$out"/miter_w*-*.tsv > "$out/rows.tsv"
awk '$2!="valid" {n++; s[$5]++; d[$4]++; if($6!="SAME") x5++;
    if($5=="AGREE" && $7!="V" && ($7!=$9 || $8!=$10)) cross_reason++
    if($5=="AGREE" && $7!="V" && ($7!=$8 || $9!=$10)) within_reason++}
    END {for(h in d) distinct++;
         print "rows",n,"distinct",distinct,"agree",s["AGREE"]+0,"anomaly",s["ANOMALY"]+0,"censored",s["CENSORED"]+0,"error",s["ERROR"]+0,"compiler_diff_or_missing",x5+0,"cross_arm_RM",cross_reason+0,"within_arm_RM",within_reason+0;
         if(n!=1224 || distinct<1200) exit 1}' "$out/rows.tsv" | tee "$out/summary"
