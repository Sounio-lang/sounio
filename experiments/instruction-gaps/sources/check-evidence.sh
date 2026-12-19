#!/bin/bash
#SBATCH -p cpu-hpc
#SBATCH --qos=normal
#SBATCH --time=00:10:00
#SBATCH --mem=1G
#SBATCH --chdir=/orangefs/training/claude/n10-arith-paper/instruction-gaps
#SBATCH --output=/orangefs/training/claude/n10-arith-paper/instruction-gaps/results/%x-%j.log
#SBATCH -J gaps-evidence
set -euo pipefail
export LC_ALL=C
q=/orangefs/training/llm-qwen3-n10
x=../underflow-apple-arm-2026-12-16/x86.txt
echo "2d47e4499c0d50d2845dbb78a3c4f1cf48a061675970002e202183334ab09628  $x" | sha256sum -c -
paste "$x" results/gb10.txt | awk '
function nan(w) { return length(w)==8 && substr(w,1,2) ~ /^(7f|ff)$/ && ("x" substr(w,3)) > "x800000" }
{ if (NF!=10 || $1!=$6 || $2!=$7 || $3!=$8 || $4!=$9) exit 2
  rows++; if ($5!=$10) { if (nan($5) && nan($10)) payload++; else value++ } }
END { print "rows",rows,"unequal NaN payloads",payload+0,"value mismatches",value+0
      if(rows!=106992) exit 3 }'
for tsv in "$q/audit-36690/cuda.tsv" "$q/metal-leg/metal.tsv"; do
    head -1 "$tsv"
    awk -F '\t' '!/^#/ { if($1!=n || $3!=128) exit 1; if($2>max) max=$2; n++ }
      END {print "prompts",n,"longest",max,"last position",max+128-2; if(max!=30 || n!=480) exit 2}' "$tsv"
done
cat "$q/audit-36690/build-audit.log"
sha256sum "$q/audit-36690/audit" "$q/qwen3-8b/config.json"
