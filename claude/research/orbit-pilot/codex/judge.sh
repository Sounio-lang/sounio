#!/usr/bin/env bash
# Evaluate frozen predictions only on complete generation data. Results with
# unobservable comparisons carry UNKNOWN, even for two identical timeout codes.
set -euo pipefail
arm=$1; r=$2; base=$3; tc=$4
fixed=consistent
for g in {3..7}; do
    if ! cmp -s "$r/g2.sha256" "$r/g$g.sha256" || [[ -s $r/g$g.adjacent ]]; then fixed=refuted; fi
done
if [[ $arm != M4 ]]; then echo "gen2..7 fixed point $fixed"; fi
case "$arm" in
 M0) for g in {2..7}; do cmp -s "$r/g2.table" "$r/g$g.table" || fixed=refuted; done
     echo "P1 $fixed";;
 M1) p=$fixed
     # At the pinned revision the statically measured IrHyperMulO user set is empty.
     for g in {2..7}; do [[ ! -s $r/g$g.fnchanged ]] || p=refuted; done
     echo "P2 $p";;
 M2) for g in {1..7}; do
         awk -v g="$g" -v fixed="$fixed" 'NR==FNR{want[$1]=1;next}
             $2=="censored"{unknown++; next}
             {if (($2=="fail")!=($1 in want)) bad++}
             END {print "P3 gen" g, (bad || fixed=="refuted")?"refuted":unknown?"unknown":"consistent",
                         "absolute_failure_set_mismatches=" bad+0, "censored=" unknown+0}' "$tc" "$r/g$g.corpus"
         awk 'NR==FNR{old[$1]=$2;next} old[$1]=="pass" && $2=="fail"{print $1}' "$base/g$g.corpus" "$r/g$g.corpus" | sort >"$r/g$g.new-failures"
     done;;
 M3) for g in {1..7}; do
         awk -v g="$g" -v fixed="$fixed" '$NF=="censored"{c++;next}{bad++}
             END{print "P4 gen" g,(bad || fixed=="refuted")?"refuted":c?"unknown":"consistent",
                       "observed_differences=" bad+0,"censored_comparisons=" c+0}' "$r/g$g.corpus-delta"
     done;;
 M4) neq=1; cmp -s "$r/g2.sha256" "$r/g3.sha256" && neq=0
     read -r lost unknown < <(awk 'NR==FNR{old[$1]=$2;next}
         old[$1]=="pass" && $2=="fail"{bad++}
         old[$1]=="censored" || (old[$1]=="pass" && $2=="censored"){u++}
         END{print bad+0,u+0}' "$base/g1.corpus" "$r/g1.corpus")
     read -r failed censored < <(awk '$2=="fail"{f++}$2=="censored"{c++} END{print f+0,c+0}' "$r/g2.corpus")
     paired=$(awk 'NR==FNR{old[$1]=$2;next}old[$1]=="pass" && $2=="fail"{n++}END{print n+0}' "$base/g2.corpus" "$r/g2.corpus")
     p=consistent
     if ((neq==0 || lost || (failed==0 && censored==0))); then p=refuted
     elif ((unknown || failed==0)); then p=unknown; fi
     echo "P5 $p gen2_ne_gen3=$neq gen1_lost_pass=$lost gen1_unknown=$unknown gen2_fail=$failed paired_new_gen2_fail=$paired";;
esac
