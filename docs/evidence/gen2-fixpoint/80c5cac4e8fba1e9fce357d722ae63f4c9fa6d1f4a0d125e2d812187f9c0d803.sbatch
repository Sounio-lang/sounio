#!/usr/bin/env bash
#SBATCH --job-name=s34-pr4180-gen2-r2
#SBATCH --partition=cpu-hpc
#SBATCH --qos=selfcompile
#SBATCH --cpus-per-task=4
#SBATCH --mem=54G
#SBATCH --time=06:00:00
#SBATCH --chdir=/tmp
#SBATCH --exclude=gpuorangefs-multi-spark-3c59,gpuorangefs-multi-spark-8e54
#
# Executed via srun allocation as Slurm job 65202 on r740b-r740b-proxmox.
# Inner payload (fed via srun ... bash -s):

PIN="24312f463ae90915ae6593217e411b4d0cf990a2"
EXPECTED_KEY="80c5cac4e8fba1e9fce357d722ae63f4c9fa6d1f4a0d125e2d812187f9c0d803"
JOB_ID="${SLURM_JOB_ID:-unknown}"
NODE="${SLURM_NODELIST:-$(hostname)}"
WORK="/tmp/gen2-s34-pr4180-r2-$JOB_ID"
mkdir -p "$WORK/home" "$WORK/tmp"
export HOME="$WORK/home" TMPDIR="$WORK/tmp" LC_ALL=C
export WORK
export XDG_CACHE_HOME="$WORK/home/.cache"
ulimit -s 1048576 || true
unset SOUC_BIN SOUNIO_SOUC_BIN MADAROS_BIN MADAROS_RAW_BIN || true

fail_job() {
  echo "GEN2_JOB_FAIL: $*"
  for f in "$WORK"/*.log "$WORK/build.log"; do
    if [[ -f "$f" ]]; then
      echo "--- tail $f ---"
      tail -n 50 "$f"
    fi
  done
  exit 2
}

echo "START node=$NODE job=$JOB_ID date=$(date -u +%Y-%m-%dT%H:%M:%SZ) arch=$(uname -m)"
CA_ARGS=()
if [[ -f /etc/ssl/certs/ca-certificates.crt ]]; then
  CA_ARGS=(-c "http.sslCAInfo=/etc/ssl/certs/ca-certificates.crt")
fi

git init -q "$WORK/src" || fail_job git-init
git -C "$WORK/src" remote add origin https://github.com/Sounio-lang/sounio.git
git -C "$WORK/src" "${CA_ARGS[@]}" fetch -q --depth 1 --no-tags https://github.com/Sounio-lang/sounio.git "$PIN" || fail_job git-fetch
git -C "$WORK/src" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD || fail_job git-checkout
GOT="$(git -C "$WORK/src" rev-parse HEAD)"
[[ "$GOT" == "$PIN" ]] || fail_job "commit mismatch $GOT != $PIN"

cd "$WORK/src"
export SOUNIO_STDLIB_PATH="$WORK/src/stdlib"
export SOUNIO_MADAROS_NOCACHE=1
export SOUNIO_BUILD_LOCK="$WORK/build.lock"
export SOUNIO_MADAROS_CACHE="$WORK/cache"

bash scripts/ci/gen2_receipt_gate.sh --pending-ok > "$WORK/input.log" 2>&1 || true
KEY="$(awk '/^gen2 inputs key at HEAD:/ {print $NF}' "$WORK/input.log" | tail -1)"
echo "INPUTS_KEY=$KEY"
[[ "$KEY" == "$EXPECTED_KEY" ]] || fail_job "inputs key $KEY != expected $EXPECTED_KEY"

echo "Building gen1..."
bash scripts/ci/build_modular_madaros.sh "$WORK/gen1" > "$WORK/build.log" 2>&1 || fail_job gen1-build
[[ -x "$WORK/gen1" ]] || fail_job "gen1 missing"
GEN1_SHA="$(sha256sum "$WORK/gen1" | awk '{print $1}')"
echo "GEN1_SHA256=$GEN1_SHA"

export FP_DIR="$WORK/fp"
export SOUNIO_MADAROS_FP_DIR="$WORK/fp"
export SOUNIO_MADAROS_FP_EXPECT=fixpoint
export SOUNIO_MADAROS_FP_MIN_INTO_ACC_DONE=122
export MADAROS_BIN="$WORK/gen1"

python3 - <<'PYEOF'
import os, resource, subprocess, time
t0 = time.time()
with open(os.path.join(os.environ["WORK"], "gate.log"), "w") as out:
    p = subprocess.run(["bash", "scripts/ci/madaros_fixed_point_gate.sh"], stdout=out, stderr=subprocess.STDOUT, env=dict(os.environ))
wall = int(round(time.time() - t0))
maxrss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
with open(os.path.join(os.environ["WORK"], "stats.txt"), "w") as sf:
    sf.write(f"gate_rc={p.returncode}\nwall_s={wall}\nmaxrss_kb={maxrss}\n")
PYEOF

source "$WORK/stats.txt"
export WORK
GEN2_BIN="$WORK/fp/madaros.gen2"
GEN3_BIN="$WORK/fp/madaros.gen3"
[[ -f "$GEN2_BIN" && -f "$GEN3_BIN" ]] || fail_job "gen2 or gen3 binary missing (gate_rc=$gate_rc)"
G2="$(sha256sum "$GEN2_BIN" | awk '{print $1}')"
G3="$(sha256sum "$GEN3_BIN" | awk '{print $1}')"
PARITY=fail
grep -Fq '[madaros-ir-parity] PASS:' "$WORK/fp/ir_parity.log" 2>/dev/null && PARITY=pass
grep -Fq 'gen2 == gen3' "$WORK/gate.log" || fail_job "gate.log missing 'gen2 == gen3' (rc=$gate_rc)"
[[ "$gate_rc" == "0" ]] || fail_job "gate rc=$gate_rc"
[[ "$PARITY" == "pass" ]] || fail_job "IR parity not pass"
[[ "$G2" == "$G3" ]] || fail_job "not a fixed point: $G2 != $G3"

echo "===RECEIPT_BEGIN==="
echo "inputs_key=$KEY"
echo "commit=$GOT"
echo "slurm_job=$JOB_ID"
echo "node=$NODE"
echo "rung=fixpoint"
echo "gate_rc=0"
echo "ir_parity=pass"
echo "gen1_sha256=$GEN1_SHA"
echo "gen2_sha256=$G2"
echo "gen3_sha256=$G3"
echo "maxrss_kb=$maxrss_kb"
echo "wall_s=$wall_s"
echo "date=$(date -u +%F)"
echo "===RECEIPT_END==="
echo "SLURM_RUN_RC=0"
exit 0
