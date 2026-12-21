#!/bin/bash
#SBATCH -p cpu-hpc
#SBATCH --qos=selfcompile
#SBATCH --mem=56G
#SBATCH -c 8
#SBATCH -t 06:00:00
#SBATCH --gres=none
set -euo pipefail
ulimit -s unlimited
r=$PWD/$SLURM_JOB_ID
baseline=$PWD/v2.original
mkdir "$r"
work=$(mktemp -d)
cp -r self-hosted stdlib bin scripts tests "$work/"
cd "$work"
export SOUNIO_STDLIB_PATH=$PWD/stdlib SOUNIO_NV2_HANDLE_LOG2=28 XDG_CACHE_HOME=$work/home
mkdir "$XDG_CACHE_HOME"
seed=$PWD/bin/madaros-linux-x86_64
cp self-hosted/ir/module_cache.sio "$work/v3.original"
cp "$baseline" self-hosted/ir/module_cache.sio
"$seed" compile "$PWD/self-hosted/compiler/main.sio" -o "$r/V2" > "$r/V2.build" 2>&1
chmod +x "$r/V2"
sha256sum "$baseline" "$seed" "$r/V2" > "$r/V2.manifest"
cp "$work/v3.original" self-hosted/ir/module_cache.sio
export SOUC_BIN="$seed"
MADAROS_RAW_BIN="$seed" ./bin/souc check self-hosted/ir/module_cache.sio > "$r/cache.check" 2>&1
bash scripts/ci/build_modular_madaros.sh "$r/A" > "$r/A.build" 2>&1
cp self-hosted/check/mod.sio "$work/check.orig"
sed -i '/if !mod_hit {/a\            if i == 0 \&\& str_eq(read_env("SOUNIO_SMDC_TEST_POLICY"), "refuse-fixture") { print("SMDC_TEST_POLICY_REFUSAL\\n") heap_free(checker_ptr as i64) return 1 }' self-hosted/check/mod.sio
grep SMDC_TEST_POLICY_REFUSAL self-hosted/check/mod.sio
bash scripts/ci/build_modular_madaros.sh "$r/B" > "$r/B.build" 2>&1
cp "$work/check.orig" self-hosted/check/mod.sio
for compiler in A B; do
    MADAROS_RAW_BIN="$r/$compiler" bash scripts/ci/madaros_sub60s_turbo_v2_gate.sh > "$r/$compiler.gate" 2>&1
done
bash scripts/ci/smdc_v3_test.sh "$r"
