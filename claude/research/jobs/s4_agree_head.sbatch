#!/usr/bin/env bash
#SBATCH --job-name=s4-agree-head
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:50:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/fusion-s4/agree-head/slurm-%j.out
#SBATCH --error=/orangefs/training/claude/fusion-s4/agree-head/slurm-%j.err

: <<'PREDICTION'
# S4 diversity-rule prediction

Sounio 030fdf33e1bd64ea804f06c54d19fc0c09296045 uses binary64. The independent C++23 twin a226849dbd5ed322249a97976fe797471172564f uses exact rational arithmetic. I predict agreement for W1 through W5 on common inputs, within 1e-12 relative to each rational numeric field (zero must match exactly), and exact identity of refusal kinds R1 through R5.

- W1 uses means (1,2,3) and Sigma=[[1,1,0],[1,3,1],[0,1,1]]. Both sequential trees give mean 2, variance 1/2 and weights (1/2,0,1/2). Joint GLS gives mean 2, variance 1/3 and weights (2/3,-1/3,2/3).
- W2 gives mean 2, variance 1 and weights (1/2,1/2) for AB, (AB)A and A(BA).
- W3 is the M3 tree (z*x)*(y*z), with means (1,2,3) and independent variances (1,2,1/2) in x,y,z order. I expect mean 16/7, variance 2/7 (about 0.2857), weights (2/7,1/7,4/7) and one correction naming z. Sounio records the observation ID and the twin records the name. The literal-binary control should give variance 14/45. The Sounio run-pass derives this control variance from the children, while the twin also returns the literal mean and weights. I expect only the variance to have direct Sounio control-test coverage.
- W4 uses the same tree with a source shared by x and z. I expect R3. W5 adds five distinct unit sources and fuses the truncated operand. I expect Sounio dropped=1 and twin truncation, followed by R1. The lost identity must be refused at fusion.
- I expect R2 for missing common z, R4 for a non-PSD matrix or two zero variances, and R5 for five observations. The twin tests some refusals through a combined self-check. Its four randomized exact properties should each show 0 failures over 200000 instances. The pinned Sounio tests have no matching randomized campaign. Those counts and any twin-only fields are single-sided evidence.

A timeout, missing output or failed execution cannot establish agreement. Record each disagreement with the exact inputs and both observations before interpretation.
PREDICTION
set -euo pipefail
export LC_ALL=C
impl=030fdf33e1bd64ea804f06c54d19fc0c09296045
substrate=70ab2271bd71d43db5d107182335cd0fbf04f171
twin=a226849dbd5ed322249a97976fe797471172564f
remote=https://github.com/Sounio-lang/sounio.git
root=/orangefs/training/claude/fusion-s4/agree-head
out=$root/job-$SLURM_JOB_ID
work=/tmp/s4-agree-head-$SLURM_JOB_ID
mkdir -m 700 "$work"
mkdir "$out"
mkdir "$work/home" "$work/bin" "$out/inputs"
export HOME=$work/home XDG_CACHE_HOME=$work/home/.cache
export GIT_TERMINAL_PROMPT=0 GIT_SSL_CAINFO=$work/ca.crt
export SSL_CERT_FILE=$GIT_SSL_CAINFO
unset SOUNIO_SOUC_BIN SOUNIO_SOUC_ENGINE SOUNIO_MADAROS_BIN MADAROS_RAW_BIN
# Keep streams separate in Slurm and on the shared mount. Command-specific files
# are closed before the exit trap hashes them.
exec > >(tee "$out/job.stdout") 2> >(tee "$out/job.stderr" >&2)
finish() {
    local rc=$?
    trap - EXIT
    printf '%s\n' "$rc" > "$out/exit-code"
    (cd "$out" && find . -type f ! -name SHA256SUMS ! -name job.stdout ! -name job.stderr -print0 |
        sort -z | xargs -0 sha256sum > SHA256SUMS) || exit 1
    rm -rf -- "$work"
    exit "$rc"
}
trap finish EXIT
cd "$work"
awk 'p {print} /^__CA_BUNDLE__$/ {p=1}' "$0" > "$GIT_SSL_CAINFO"
grep -q 'BEGIN CERTIFICATE' "$GIT_SSL_CAINFO"
sed '/^__CA_BUNDLE__$/q' "$0" > "$out/inputs/s4_agree_head.sbatch"
sed -n "/^: <<'PREDICTION'$/,/^PREDICTION$/{ /^: <</d; /^PREDICTION$/d; p; }" "$0" > "$out/inputs/PREDICTION.md"
(cd "$root" && sha256sum -c PREDICTION.sha256)
cmp "$root/PREDICTION.md" "$out/inputs/PREDICTION.md"
printf 'node=%s\njob=%s\npartition=%s\n' "$(hostname)" "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION" | tee "$out/allocation.txt"

checkout() {
    local dir=$1 sha=$2
    shift 2
    git init -q "$dir"
    git -C "$dir" remote add origin "$remote"
    git -C "$dir" config remote.origin.promisor true
    git -C "$dir" config remote.origin.partialclonefilter blob:none
    git -C "$dir" sparse-checkout set --no-cone "$@"
    git -C "$dir" fetch --depth 1 --filter=blob:none --no-tags origin "$sha"
    git -C "$dir" checkout -q --detach FETCH_HEAD
    local got
    got=$(git -C "$dir" rev-parse HEAD)
    printf '%s HEAD=%s expected=%s\n' "$dir" "$got" "$sha" | tee -a "$out/revisions.txt"
    [[ $got == "$sha" ]]
}
checkout impl "$impl" '/CHANGELOG.md' '/CITATION.cff' '/bin/souc' '/bin/madaros' '/bin/madaros-linux-x86_64.*' '/scripts/lib/' '/stdlib/' '/tests/run-pass/fusion_identity*.sio' '/tests/run-pass/correlated_identity_complete.sio'
# Expand only the pinned history needed for the merge-parent ancestry proof.
git -C impl fetch --deepen=4 --filter=blob:none --no-tags origin "$impl"
git -C impl merge-base --is-ancestor "$substrate" "$impl"
printf 'git merge-base --is-ancestor %s %s exit=0\n' "$substrate" "$impl" | tee -a "$out/revisions.txt"
cpp=tests/oracles/fusion/fuse_identity_twin.cpp
checkout twin "$twin" "/$cpp"
cp "twin/$cpp" "$out/inputs/"
cd impl
export SOUNIO_STDLIB_PATH=$PWD/stdlib
bash scripts/lib/materialize_madaros_prebuilt.sh
export MADAROS_RAW_BIN=$PWD/bin/madaros-linux-x86_64
(cd bin && sha256sum madaros-linux-x86_64) > "$out/compiler.sha256"
cp stdlib/epistemic/{correlation,fusion_identity}.sio "$out/inputs/"
./bin/souc --version > "$out/souc-version.txt"
ulimit -s unlimited
fail=0
# No pipeline around the measured process. tee only replays closed files.
measure() {
    local tag=$1 deadline=$2 rc=0
    shift 2
    timeout -k 10s "$deadline" "$@" </dev/null > "$out/$tag.stdout" 2> "$out/$tag.stderr" || rc=$?
    printf '%s\t%d\n' "$tag" "$rc" | tee -a "$out/processes.tsv"
    return "$rc"
}
for src in tests/run-pass/fusion_identity*.sio tests/run-pass/correlated_identity_complete.sio; do
    name=$(basename "$src" .sio)
    cp "$src" "$out/inputs/"
    marker=$(sed -n 's|^//@ expect-stdout: ||p' "$src")
    if [[ -n $marker ]] && measure "build-$name" 330 ./bin/souc compile "$src" -o "$work/bin/$name" &&
       measure "$name" 60 "$work/bin/$name" && grep -Fxq "$marker" "$out/$name.stdout"; then
        printf '%s\tPASS\n' "$name" >> "$out/run-pass.tsv"
    else
        printf '%s\tFAIL\n' "$name" >> "$out/run-pass.tsv"
        fail=1
    fi
done

# Separate caller using public Sounio operations on the twin's fixed inputs.
# Bits survive stdout formatting. IDs 1/2/3 correspond to x/y/z for W3 and W4.
cat > "$work/measure.sio" <<'SOUNIO'
use epistemic::correlation::{correlated_from_source, correlated_independent, correlated_variance, covariance, add_correlated, scale_correlated}
use epistemic::fusion_identity::{Fused, fusion_observation, fusion_weight, fusion_correction, fusion_subtracted, fuse_seq, fuse_seq_overlap, fuse_joint, fuse_joint2, fuse_joint3}

fn integer(v: i64) with IO { print(" "); print_int(v) }
fn number(v: f64) with IO { integer(f64_to_bits(v)) }
fn row(label: string, f: Fused, n: i64) with IO, Mut, Panic {
    print(label)
    integer(f.status)
    number(f.cv.value)
    number(correlated_variance(f.cv))
    var i = 1
    while i <= n { number(fusion_weight(f, i)); i = i + 1 }
    println("")
}
fn status(label: string, f: Fused) with IO { print(label); integer(f.status); println("") }
fn main() -> i32 with IO, Mut, Div, Panic {
    let p = correlated_from_source(1.0, 1, 1.0, 1.0)
    let q = correlated_from_source(1.0, 2, 1.0, 1.0)
    let r = correlated_from_source(1.0, 3, 1.0, 1.0)
    var middle = add_correlated(add_correlated(p, q), r)
    middle.value = 2.0
    var last = r
    last.value = 3.0
    let a = fusion_observation(1, p)
    let b = fusion_observation(2, middle)
    let c = fusion_observation(3, last)
    row("W1_seq_left", fuse_seq(fuse_seq(a,b),c), 3)
    row("W1_seq_right", fuse_seq(a,fuse_seq(b,c)), 3)
    row("W1_joint", fuse_joint3(a,b,c), 3)
    let t = fusion_observation(2, correlated_from_source(3.0,1,1.0,1.0))
    let ab = fuse_seq(a,t)
    row("W2_AB", ab, 2)
    row("W2_ABA_left", fuse_seq(ab,a), 2)
    row("W2_ABA_right", fuse_seq(a,fuse_seq(t,a)), 2)
    let y = fusion_observation(2, correlated_from_source(2.0,2,sqrt(2.0),1.0))
    let z = fusion_observation(3, correlated_from_source(3.0,3,sqrt(0.5),1.0))
    let zx = fuse_seq(z,a)
    let yz = fuse_seq(y,z)
    let corrected = fuse_seq_overlap(zx,yz,z)
    row("W3_chong_mori", corrected, 3)
    let record = fusion_correction(corrected,0)
    print("W3_provenance"); integer(corrected.corrections); integer(record.count); integer(fusion_subtracted(record,0)); println("")
    let va = correlated_variance(zx.cv)
    let vb = correlated_variance(yz.cv)
    let cov = covariance(zx.cv,yz.cv)
    print("W3_plain_binary"); number((va*vb-cov*cov)/(va+vb-2.0*cov)); println("")
    status("R2_missing_z", fuse_seq(zx,yz))
    var shared = add_correlated(scale_correlated(p,0.5),correlated_from_source(0.0,3,0.5,1.0))
    shared.value = 3.0
    let sz = fusion_observation(3,shared)
    status("W4", fuse_seq_overlap(fuse_seq(sz,a),fuse_seq(y,sz),sz))
    let s = correlated_from_source(1.0,4,1.0,1.0)
    let t5 = correlated_from_source(1.0,5,1.0,1.0)
    let five = add_correlated(add_correlated(add_correlated(add_correlated(p,q),r),s),t5)
    print("W5_dropped"); integer(five.dropped); println("")
    status("W5", fuse_seq(fusion_observation(5,five),fusion_observation(6,correlated_from_source(2.0,6,1.0,1.0))))
    // Preserve shared observation residuals (4 * 1/2 = 2), then
    // supply inconsistent unit marginals to realize Sigma=[[1,2],[2,1]].
    var base = fusion_observation(1,correlated_independent(1.0,2.0,1.0))
    let peer = fusion_observation(2,correlated_independent(3.0,2.0,1.0))
    var mix = fuse_seq(base,peer)
    base.cv = correlated_independent(1.0,1.0,1.0)
    mix.cv = correlated_independent(2.0,1.0,1.0)
    status("R4_matrix", fuse_joint2(base,mix))
    let zero = correlated_independent(1.0,0.0,1.0)
    let d1 = fusion_observation(1,zero)
    let d2 = fusion_observation(2,zero)
    status("R4_zero_seq", fuse_seq(d1,d2))
    status("R4_zero_joint", fuse_joint2(d1,d2))
    let o1 = fusion_observation(1,correlated_independent(1.0,1.0,1.0))
    let o2 = fusion_observation(2,correlated_independent(2.0,1.0,1.0))
    let o3 = fusion_observation(3,correlated_independent(3.0,1.0,1.0))
    let o4 = fusion_observation(4,correlated_independent(4.0,1.0,1.0))
    let o5 = fusion_observation(5,correlated_independent(5.0,1.0,1.0))
    status("R5_seq", fuse_seq(fuse_seq(fuse_seq(o1,o2),fuse_seq(o3,o4)),o5))
    status("R5_joint", fuse_joint(5,o1,o2,o3,o4))
    return 0
}
SOUNIO
cp "$work/measure.sio" "$out/inputs/"
if ! measure probe-check 330 ./bin/souc check "$work/measure.sio" ||
   ! measure probe-build 330 ./bin/souc compile "$work/measure.sio" -o "$work/bin/probe" ||
   ! measure probe 60 "$work/bin/probe"; then fail=1; fi

# Minimal CPU worker images may omit the native C++ compiler. Bootlin's
# relocatable x86-64 GNU compiler builds a static executable for those nodes.
cd "$work"
link_flags=()
if ! command -v g++ >/dev/null; then
    sdk=x86-64--musl--stable-2024.05-1
    archive=$sdk.tar.xz
    if [[ -f $root/toolchain/$archive ]]; then
        cp "$root/toolchain/$archive" "$archive"
    else
        python3 - "$archive" <<'DOWNLOAD'
import sys, urllib.request
name = sys.argv[1]
url = "https://toolchains.bootlin.com/downloads/releases/toolchains/x86-64/tarballs/" + name
urllib.request.urlretrieve(url, name)
DOWNLOAD
    fi
    echo "f3cf417d28e7df95bdab632ff837de66ac03145bd0e1dd78cc89aadfa6e31526  $archive" > "$out/gcc-archive.sha256"
    sha256sum -c "$out/gcc-archive.sha256"
    python3 -m tarfile -e "$archive" .
    printf '#!/bin/sh\nexec "%s/bin/x86_64-linux-g++" "$@"\n' "$work/$sdk" > bin/g++
    chmod +x bin/g++
    export PATH="$work/bin:$PATH"
    link_flags=(-static)
fi
g++ --version > "$out/gcc-version.txt"
if ! measure twin-build 180 g++ -std=c++23 -O2 -Wall -Wextra -Werror "${link_flags[@]}" "twin/$cpp" -o bin/twin ||
   ! measure twin 1200 bin/twin --table "$out/twin.tsv"; then fail=1; fi
# Preserve hashes of the actual executables, which run from node-local /tmp.
(cd bin && sha256sum -- * | sort -k2) > "$out/executables.sha256"
git -C impl diff --exit-code
git -C twin diff --exit-code

cat > "$out/inputs/compare.py" <<'PYTHON'
import csv
import json
import struct
import sys
from fractions import Fraction
from pathlib import Path

out = Path(sys.argv[1])
tolerance = Fraction(1, 10**12)
inputs = {
    "W1": "means=(1,2,3); sources x1=e1,x2=e1+e2+e3,x3=e3, unit variances; Sigma=[[1,1,0],[1,3,1],[0,1,1]]. Row identifies (12)3, 1(23), or joint(1,2,3).",
    "W2": "means A=1,B=3; both have amplitude 1 on source 1 of variance 1; row identifies AB,(AB)A,A(BA).",
    "W3": "(z*x)*(y*z); means=(1,2,3), independent sources 1,2,3 with variances=(1,2,1/2); z=ID 3. Plain control bypasses overlap correction only in twin; Sounio computes the scalar GLS variance from child variances and covariance.",
    "W4": "W3 tree and means; x=(s1,1,1), y=(s2,1,2), z=[(s1,1/2,1),(s3,1,1/4)] as (ID,sensitivity,variance).",
    "W5": "add in order five mean-1 readings on independent unit sources IDs 1..5, then fuse with mean 2 on independent unit source 6. Sounio wraps the sum as observation 5; twin retains its constituent observations.",
    "R2": "W3 inputs; omit common z at the final node.",
    "R4": "matrix case: means=(1,2), Sigma=[[1,2],[2,1]]. Zero cases: two distinct residual-only mean-1 observations with variance 0.",
    "R5": "independent residual-only observations IDs and means 1..5, all unit variance; sequential tree=((12)(34))5; joint cardinality=5 (Sounio rejects n=5 before reading axes).",
}
observations = []
anomalies = []

def compare(name, field, sio, twin, passed, error=""):
    observations.append([name, field, str(sio), str(twin), error, "PASS" if passed else "DISAGREE"])
    if not passed:
        anomalies.append(dict(witness=name, field=field, sounio=str(sio), twin=str(twin),
                              error=error, inputs=inputs[name[:2]],
                              source_files=["inputs/measure.sio", "inputs/fuse_identity_twin.cpp"]))

def numeric(name, field, signed_bits, rational):
    value = struct.unpack(">d", struct.pack(">q", int(signed_bits)))[0]
    ref = Fraction(rational)
    if not float("-inf") < value < float("inf"):
        compare(name, field, value, rational, False, "nonfinite")
        return
    diff = abs(Fraction(value) - ref)
    passed = diff <= tolerance * abs(ref)
    error = str(float(diff/abs(ref))) if ref else ("0" if not diff else "undefined at zero")
    compare(name, field, repr(value), rational, passed, error)

def unique_rows(rows):
    result = {}
    for name, *fields in rows:
        if name in result:
            raise ValueError(f"duplicate witness {name}")
        result[name] = fields
    return result

def kind(code):
    return "OK" if code == "0" else "R" + code

def run():
    processes = dict(csv.reader((out / "processes.tsv").open(), delimiter="\t"))
    for tag in ("probe-check", "probe-build", "probe", "twin-build", "twin"):
        if processes.get(tag) != "0":
            raise ValueError(f"{tag} exit={processes.get(tag, 'missing')}; see command streams")
    s = unique_rows(line.split() for line in (out / "probe.stdout").read_text().splitlines())
    t = unique_rows(csv.reader((out / "twin.tsv").open(), delimiter="\t"))
    expected = {"W1_seq_left", "W1_seq_right", "W1_joint", "W2_AB", "W2_ABA_left",
                "W2_ABA_right", "W3_chong_mori", "W3_plain_binary", "W4", "W5"}
    refusal = {"R2_missing_z", "R4_matrix", "R4_zero_seq", "R4_zero_joint", "R5_seq", "R5_joint"}
    if set(t) != expected or set(s) != expected | refusal | {"W3_provenance", "W5_dropped"}:
        raise ValueError(f"incomplete or unexpected witness set: Sounio={sorted(s)}, twin={sorted(t)}")
    for name, (status, mean, var, weights, prov) in t.items():
        if name == "W3_plain_binary":
            numeric(name, "variance (derived Sounio control)", s[name][0], var)
            continue
        got = kind(s[name][0])
        compare(name, "kind", got, status, got == status)
        if status == "OK" and got == "OK":
            fields = ["mean", "variance"] + [f"weight[{i}]" for i in range(1, 1+len(weights.split(",")))]
            for field, bits, target in zip(fields, s[name][1:], [mean,var]+weights.split(","), strict=True):
                numeric(name, field, bits, target)
        if name == "W3_chong_mori":
            got_prov = "chong_mori(subtracted=z)" if s["W3_provenance"] == ["1","1","3"] else repr(s["W3_provenance"])
            compare(name, "subtracted observation", got_prov, prov, got_prov == prov)
    report = (out / "twin.stdout").read_text().splitlines()
    # Each branch in the unmodified run_refusal_self_checks returns false on
    # a different kind. PASS entails the individual statuses used below.
    if "# REFUSALS_R2_R4_R5 PASS" not in report or "# WITNESSES_W1_W5 PASS" not in report:
        raise ValueError("twin did not certify all fixed witnesses and refusal self-checks")
    for name in sorted(refusal):
        got = kind(s[name][0])
        compare(name, "kind (twin self-check)", got, name[:2], got == name[:2])
    dropped = int(s["W5_dropped"][0])
    compare("W5", "lost identity", f"dropped={dropped}", "truncated=true (self-check)", dropped > 0)
    if "# RANDOM_PD N=200000 fail_a=0 fail_b=0 fail_c=0 fail_d=0" not in report:
        raise ValueError("twin randomized property counts differ; see twin.stdout and pinned RNG source")

failure = None
try:
    run()
except (OSError, ValueError, KeyError, IndexError, struct.error) as err:
    failure = str(err)
    anomalies.append(dict(execution_or_coverage_failure=failure, inputs=inputs))
for name, verdict in csv.reader((out / "run-pass.tsv").open(), delimiter="\t"):
    if verdict != "PASS":
        anomalies.append(dict(test=name, inputs=f"inputs/{name}.sio", verdict=verdict))
(out / "anomalies.json").write_text(json.dumps(anomalies, indent=2) + "\n")
with (out / "comparison.tsv").open("w") as f:
    writer = csv.writer(f, delimiter="\t", lineterminator="\n")
    writer.writerow(["witness","field","sounio","twin","relative_error","verdict"])
    writer.writerows(observations)
print(f"{len(observations)} fields; {len(anomalies)} anomalies")
if failure:
    print(failure, file=sys.stderr)
sys.exit(1 if anomalies else 0)
PYTHON
if ! python3 "$out/inputs/compare.py" "$out"; then fail=1; fi
exit "$fail"
__CA_BUNDLE__
