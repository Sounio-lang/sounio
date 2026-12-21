#!/bin/bash
#SBATCH -p cpu-hpc
#SBATCH --qos=selfcompile
#SBATCH --mem=56G
#SBATCH -c 8
#SBATCH -t 05:00:00
#SBATCH --gres=none
set -euo pipefail
ulimit -s unlimited
r=$PWD/$SLURM_JOB_ID
mkdir "$r"
work=$(mktemp -d)
cp -r self-hosted stdlib bin scripts tests "$work/"
cd "$work"
unset SOUC_BIN SOUNIO_SOUC_BIN SOUNIO_SEED_CLI MADAROS_RAW_BIN SOUNIO_MODULE_IR_CACHE_DIR
export SOUNIO_STDLIB_PATH=$PWD/stdlib SOUNIO_NV2_HANDLE_LOG2=28 SOUNIO_MADAROS_CACHE=$PWD/bootstrap
sha256sum bin/souc-linux-x86_64 self-hosted/compiler/lean_single.sio > "$r/bootstrap.sha256"
bash scripts/ci/build_modular_madaros.sh "$r/A" > "$r/A.build" 2>&1
grep 'deriving source-tracking seed' "$r/A.build"
seed=(bootstrap/seed/*/artifact)
sha256sum "${seed[@]}" >> "$r/bootstrap.sha256"
read -r a ir _ < "$r/A.manifest"
# Equivalent Boolean condition, distinct checker implementation.
sed -i 's/if !mod_hit {/if mod_hit == false {/' self-hosted/check/mod.sio
grep 'if mod_hit == false' self-hosted/check/mod.sio
mkdir probe
cp -r self-hosted stdlib probe/
bash scripts/ci/smdc_v3_build.sh "${seed[0]}" "$r/probe" "$PWD/probe"
read -r b lower _ < "$r/probe.manifest"
[[ $a != "$b" && $ir == "$lower" ]]
printf '\n4 %s %s %s\n' "$a" "$b" "$a" >> scripts/ci/smdc_compat.tsv
cp scripts/ci/smdc_compat.tsv "$r/"
bash scripts/ci/build_modular_madaros.sh "$r/B" > "$r/B.build" 2>&1
read -r actual lower domain _ < "$r/B.manifest"
[[ $actual == "$b" && $lower == "$ir" && $domain == "$a" ]]
sha256sum "$r/A" "$r/B"
for c in A B; do
    MADAROS_RAW_BIN="$r/$c" bash scripts/ci/madaros_sub60s_turbo_v2_gate.sh > "$r/$c.gate" 2>&1
done
export SOUNIO_MODULE_IR_CACHE_TRACE=1
fixture=$PWD/tests/multimodule/madaros_imported_call_arity_13_main.sio
run() {
    "$r/$1" compile "$fixture" -o "$r/$2.elf" > "$r/$2.log" 2>&1
    sha256sum "$r/$2.elf"
    cmp "$r/ref.elf" "$r/$2.elf"
}
run A ref
run B uncached
for writer in A B; do
    reader=A
    [[ $writer == B ]] || reader=B
    export SOUNIO_MODULE_IR_CACHE_DIR=$PWD/cache-$writer
    mkdir "$SOUNIO_MODULE_IR_CACHE_DIR"
    run "$writer" "$writer-cold"
    run "$writer" "$writer-self"
    grep 'hit mode=frontend' "$r/$writer-self.log"
    SOUNIO_MODULE_IR_CACHE_READONLY=1 run "$reader" "$writer-fe"
    SOUNIO_MODULE_IR_CACHE_READONLY=1 SOUNIO_MODULE_FE_CACHE=0 run "$reader" "$writer-tc"
done
grep 'hit mode=frontend' "$r/A-fe.log"
grep 'module_tc_cache: hits=3 misses=0' "$r/A-tc.log"
if grep -q 'hit mode=frontend' "$r/B-fe.log"; then exit 1; fi
for mode in fe tc; do
    grep 'module_tc_cache: hits=0 misses=3' "$r/B-$mode.log"
    grep 'hit mode=into_acc' "$r/B-$mode.log"
done
echo SMDC_DIRECTIONAL_OK
