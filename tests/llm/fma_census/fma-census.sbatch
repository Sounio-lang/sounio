#!/bin/bash
#SBATCH -J fma-census
#SBATCH -p gpu-orangefs
#SBATCH --qos=gpuorangefs
#SBATCH --gres=gpu:quadro_rtx_8000:1
#SBATCH --chdir=/tmp
#SBATCH --time=00:22:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=/orangefs/training/claude/n10-arith-paper/fma-census/%x-%j.log
# Hold for founder approval. The fixture and timing job did not submit this job.
# Prediction for prompt 0 (19 tokens), 8 outputs with SIMT prefill:
# FMA = 185680764928 + B + 9E; mul = 97828864 + O + 2E.
# B is the GQA new-max thread-key count, at most 11980800.
# E is the number of calls entering the exp body, at most 23482368.
# O is the GQA output mul count, 3833856 with finite scores.
# See PREDICTION.md for all fixed and dependent cells.
# Both top IDs and logit words match the first 8 entries of run 36690.
# Limit: 10x the upper aggregate scaled from timing job 58375
# (573725 ns per 16777216 FMA instructions), plus 20 min for setup and input checks.
build=58374
stride=128
binary_sha=6263dace6e26b65ffb1a9234b492b81d4397548e0629aeeda77f7a9924497815
set -euo pipefail
ulimit -s unlimited
D=/orangefs/training/claude/n10-arith-paper/fma-census
Q=/orangefs/training/llm-qwen3-n10
art="$D/census-$SLURM_JOB_ID"
model="$Q/qwen3-8b"
prompts="$Q/qwen3_480_prompts.txt"
ref="$Q/audit-36690/cuda.tsv"
mkdir "$art"

gpu=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' '$1=="Quadro RTX 8000" {print $2}')
[[ "$gpu" == GPU-* && "$gpu" != *$'\n'* ]]
export CUDA_VISIBLE_DEVICES="$gpu" SOUNIO_CUDA_DEVICE=0 SOUNIO_AUDIT_BACKEND=cuda
export SOUNIO_MAX_SEQ=512
gpu_available() {
    local free used processes
    read -r free used < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,memory.used --format=csv,noheader,nounits | tr -d ',')
    processes=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
    if [[ -n "$processes" ]] || ((free * 1048576 < 16513574008 || used > 256)); then
        echo "GPU occupied or insufficient free memory: free=$free MiB used=$used MiB"
        return 75
    fi
}
nvidia-smi -i "$gpu" --query-gpu=name,uuid,driver_version,memory.free --format=csv
gpu_available
echo "$binary_sha  $D/build-$build/census" | sha256sum -c
echo "4e427287d5b9d7a5cbb048a2498e0a830b207155a83a9adc32813689f937cf81  $D/build-$build/production.ptx" | sha256sum -c
sha256sum -c <<HASHES
e14ac28d67b08146f5640c08a820620ceffcf0734527e1699d158245a58f85bf  $prompts
0a1382e55633c56b92f30860426e31c3f0ede1a2f1ca6d5477abc16b2bef9850  $ref
HASHES
(cd "$model" && sha256sum -c SHA256SUMS)
gpu_available

log="$art/census.log"
out="$art/cuda.tsv"
"$D/build-$build/census" --arch qwen3 --dtype bf16 --model-dir "$model" \
    --prompts-file "$prompts" --out "$out" --prompts 1 --tokens 8 \
    --census-stride "$stride" > "$log" 2>&1 &
pid=$!
rc=0
# Limit process handling to the native runtime launched above.
while kill -0 "$pid" 2>/dev/null; do
    status=$(awk '$3=="Z" {print $52}' "/proc/$pid/stat" 2>/dev/null || true)
    if [[ "$status" =~ ^[0-9]+$ ]]; then
        printf 'zombie_leader_wait_status=%s\n' "$status" > "$art/exit"
        kill -KILL "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        if ((status & 127)); then rc=$((128+(status & 127))); else rc=$((status >> 8)); fi
        break
    fi
    sleep 1
done
if [[ ! -f "$art/exit" ]]; then wait "$pid" || rc=$?; fi

# Record the native exit and extract the observations before any comparison.
# Keep the native log and TSV as emitted, including on incomplete runs.
printf '%s\n' "$rc" > "$art/native-status.txt"
capture_failed=0
awk -v cells="$art/cells.tsv" -v counters="$art/counters.tsv" '
    BEGIN {
        OFS="\t"
        print "site_id", "kernel", "local_site", "count" > cells
        print "counter", "count" > counters
    }
    /^CENSUS_SITE / {
        print $2, $3, $4, $5 > cells
        if (NF!=5 || $2 !~ /^[0-9]+$/ || $2>=206 || seen[$2+0]++ ||
            $4 !~ /^[0-9]+$/ || $5 !~ /^[0-9]+$/) invalid=1
        n++
    }
    /^MUL_AUDIT_V2 prompt=0 / {
        split($3,a,"="); split($4,b,"=")
        print a[1], a[2] > counters
        print b[1], b[2] > counters
        if (a[1]!="mul_min_norm_hits" || b[1]!="mul_separating_hits" ||
            a[2] !~ /^[0-9]+$/ || b[2] !~ /^[0-9]+$/) invalid=1
        nmul++
    }
    /^AUDIT_61440_DONE backend=cuda new_prompts=1 / {
        split($4,a,"=")
        print a[1], a[2] > counters
        if (a[1]!="TOTAL_CUDA_FMA_MIN_NORM_HITS" || a[2] !~ /^[0-9]+$/) invalid=1
        nfma++
    }
    END {
        close(cells); close(counters)
        if (invalid || n!=206 || nmul!=1 || nfma!=1) {
            printf "CAPTURE_INCOMPLETE cells=%d mul_records=%d fma_records=%d\n", n,nmul,nfma
            exit 1
        }
    }
' "$log" > "$art/capture-status.txt" || capture_failed=1
if [[ ! -s "$out" ]]; then
    echo "CAPTURE_INCOMPLETE missing or empty cuda.tsv" >> "$art/capture-status.txt"
    capture_failed=1
fi
(
    cd "$art"
    inputs=(census.log cells.tsv counters.tsv native-status.txt capture-status.txt)
    if [[ -f cuda.tsv ]]; then inputs+=(cuda.tsv); fi
    sha256sum "${inputs[@]}" > capture.sha256
    sha256sum --quiet -c capture.sha256
)

seal_artifacts() {
    (cd "$art" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
}
if ((rc != 0 || capture_failed != 0)); then
    cat "$art/capture-status.txt"
    tail -40 "$log"
    seal_artifacts
    if ((rc != 0)); then exit "$rc"; fi
    exit 1
fi
echo "CENSUS_CAPTURED $art"

# Run all comparisons against the sealed observations. Every report is
# available together even if both the logits and the counts differ.
compare_failed=0
words() {
    awk -F '\t' -v census="$2" '
        NR==1 && /^# run_header / {next}
        { if ($1!=0 || $2!=19 || (census && ($3!=8 || NF!=5))) exit 1
          n=split($5, step, ",")
          if (n<8 || (census && n!=8)) exit 1
          for (i=1; i<=8; i++) {
              if (split(step[i], field, ":")<4) exit 1
              for (j=1; j<=4; j++) if (field[j] !~ /^[0-9]+$/) exit 1
              print i, field[1], field[2], field[3], field[4]
          }
          ok=1
          exit
        }
        END {if (!ok) exit 1}
    ' "$1"
}
{
    words_ok=1
    if ! words "$ref" 0 > "$art/reference-words.txt"; then
        echo "REFERENCE_MISMATCH malformed reference row"
        words_ok=0
    fi
    if ! words "$out" 1 > "$art/census-words.txt" || [[ "$(wc -l < "$out")" != 2 ]]; then
        echo "REFERENCE_MISMATCH malformed census TSV"
        words_ok=0
    fi
    if ((words_ok)); then
        if diff -u "$art/reference-words.txt" "$art/census-words.txt"; then
            echo "REFERENCE_WORDS_PASS"
        else
            words_ok=0
        fi
    fi
    if ((words_ok == 0)); then compare_failed=1; fi
} > "$art/reference-check.txt"
cat "$art/reference-check.txt"

# Build the expected name and local site catalogue from the verified production
# PTX. A lexical operation scan independently checks the reported cell order.
awk '
    /^\.func .*sounio_exp_f32\(/ {kernel="sounio_exp_f32"; local_site=0}
    /^\.visible \.entry / {kernel=$3; sub(/\(.*/, "", kernel); local_site=0}
    { sub(/\/\/.*/, "")
      line=$0
      while (match(line, /(fma|mul)\.rn\.ftz\.f32 /)) {
          print id+0, kernel, local_site++, substr(line, RSTART, 3)
          id++
          line=substr(line, RSTART+RLENGTH)
      }
    }
    END {if (id!=206) exit 1}
' "$D/build-$build/production.ptx" > "$art/site-map.txt" || compare_failed=1

if ! awk '
    function require(ok, label) {
        if (!ok) {print "CENSUS_MISMATCH", label; bad=1}
    }
    function check(id, expected) {
        if (count[id]!=expected) {
            printf "CENSUS_CELL_MISMATCH id=%d kernel=%s local_site=%d op=%s observed=%.0f expected=%.0f delta=%+.0f\n",
                id,names[id],local_site[id],kind[id],count[id],expected,count[id]-expected
            mismatches++
            bad=1
        }
    }
    FILENAME==ARGV[1] {names[$1]=$2; local_site[$1]=$3; kind[$1]=$4; next}
    FILENAME==ARGV[2] {
        if (FNR==1) next
        id=$1+0
        require($2==names[id] && $3==local_site[id], "cell identity for site " id ": " $2 " " $3)
        require(id==FNR-2, "cell order for site " id " at input row " FNR)
        count[id]=$4+0
        if (kind[id]=="fma") fma+=$4
        else mul+=$4
        next
    }
    FILENAME==ARGV[3] {
        if (FNR>1) totals[$1]=$2+0
        next
    }
    FILENAME==ARGV[4] && FNR==2 {tsv_fma=$4; tsv_seen=1}
    END {
        E=count[0]; B=count[36]; O=count[38]
        global_fma=totals["TOTAL_CUDA_FMA_MIN_NORM_HITS"]
        global_mul=totals["mul_min_norm_hits"]
        exact_tiny=totals["mul_separating_hits"]
        require(E>=0 && E<=23482368, "site 0 exponential range, observed " E)
        require(B>=0 && B<=11980800, "site 36 new max range, observed " B)
        require(O>=0 && O<=3833856 && O%4==0, "site 38 GQA output range, observed " O)
        require(23482368-E>=(3833856-O)/4, "GQA output suppression needs an early exp exit")
        for(i=0;i<=10;i++) check(i,E)
        for(i=11;i<=13;i++) check(i,0)
        check(14,11501568)
        for(i=15;i<=17;i++) check(i,5636096)
        check(18,0); check(19,2064384); check(20,0); check(21,0)
        check(22,2064384); check(23,2064384)
        check(24,4792320)
        for(i=25;i<=32;i++) check(i,2396160)
        check(33,51757056); check(34,51757056)
        check(35,47923200-4*B); check(37,4*B)
        for(i=39;i<=42;i++) check(i,13399752704)
        for(i=43;i<=46;i++) check(i,0)
        for(i=47;i<=125;i++) check(i,0)
        for(i=126;i<=137;i++) check(i,5209325568)
        for(i=138;i<=157;i++) check(i,3472883712)
        for(i=158;i<=205;i++) check(i,0)
        require(fma==185680764928+B+9*E, sprintf("FMA site sum %.0f vs prediction %.0f",fma,185680764928+B+9*E))
        require(mul==97828864+O+2*E, sprintf("mul site sum %.0f vs prediction %.0f",mul,97828864+O+2*E))
        require(fma==global_fma, sprintf("FMA site sum %.0f vs global %.0f",fma,global_fma))
        require(mul==global_mul, sprintf("mul site sum %.0f vs global %.0f",mul,global_mul))
        require(exact_tiny<=global_mul, "mul exact-tiny subset exceeds global mul")
        require(tsv_seen && tsv_fma~/^[0-9]+$/ && tsv_fma+0==global_fma, "TSV FMA count differs from global FMA")
        printf "CENSUS_COUNTS_%s cell_mismatches=%d FMA=%.0f mul=%.0f B=%.0f E=%.0f O=%.0f exact_tiny_products=%.0f\n",
            (bad?"FAIL":"PASS"),mismatches,fma,mul,B,E,O,exact_tiny
        if (bad) exit 1
    }
' "$art/site-map.txt" "$art/cells.tsv" "$art/counters.tsv" "$out" > "$art/count-check.txt"; then
    compare_failed=1
fi
cat "$art/count-check.txt"
seal_artifacts
if ((compare_failed)); then
    echo "FMA_CENSUS_COMPARISON_FAILED $art"
    exit 1
fi
echo "FMA_CENSUS_PASS"
