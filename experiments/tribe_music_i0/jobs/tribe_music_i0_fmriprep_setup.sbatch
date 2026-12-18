#!/usr/bin/env bash
# I0 item 7: private, unprivileged Apptainer install and fMRIPrep sandbox.
# Preparation parent: 9089102ae; no setuid, root, system path, SIF, or FUSE mount.
# The image source is Docker Hub nipreps/fmriprep:25.2.8; the Docker manifest
# digest and build log are recorded by the job before the sandbox is built.
# Submit with: cat this-file /etc/ssl/certs/ca-certificates.crt | sbatch -

#SBATCH --job-name=tribe-i0-fmriprep-setup
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
# dl380p and 5860 host the CI runners; dl380 is left to the active lane.
#SBATCH --exclude=dl380-dl380-proxmox,dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --output=/orangefs/training/claude/tribe-music/receipts/fmriprep/slurm-%x-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music/receipts/fmriprep/slurm-%x-%j.err

set -euo pipefail

BASE=/orangefs/training/claude/tribe-music
TOOLS="$BASE/tools/apptainer"
IMAGE="$BASE/images/fmriprep-25.2.8"
RESULT_ROOT="$BASE/receipts/fmriprep/setup"
RESULT_DIR="$RESULT_ROOT/job-${SLURM_JOB_ID}"
PKG="$TOOLS/cache/apptainer_1.6.0_amd64.deb"
PKG_URL='https://github.com/apptainer/apptainer/releases/download/v1.6.0/apptainer_1.6.0_amd64.deb'
PKG_SHA='39f4a8f102e1922a90ba13f8b18fb6a0f8cc20958f5c4e51e1926c728fb337be'
LIBSUBID_PKG="$TOOLS/cache/libsubid4_4.13+dfsg1-1+deb12u2_amd64.deb"
LIBSUBID_URL='https://deb.debian.org/debian/pool/main/s/shadow/libsubid4_4.13+dfsg1-1+deb12u2_amd64.deb'
LIBSUBID_SHA='5c1c214484e57bcfaff4136e6cdbe4e8108776c7159ce7c9087218896a5eb12d'
LIBSUBID_ROOT="$TOOLS/deps/libsubid4"
LIBSUBID_DIR="$LIBSUBID_ROOT/usr/lib/x86_64-linux-gnu"
PATCHELF_PKG="$TOOLS/cache/patchelf_0.14.3-1+b1_amd64.deb"
PATCHELF_URL='https://deb.debian.org/debian/pool/main/p/patchelf/patchelf_0.14.3-1+b1_amd64.deb'
PATCHELF_SHA='0364b90e81faabbb9569076063952c7bcbf07f83d954a2f2602a163d65be60e6'
PATCHELF_ROOT="$TOOLS/deps/patchelf"
PATCHELF="$PATCHELF_ROOT/usr/bin/patchelf"
APP="$TOOLS/usr/bin/apptainer"
STARTER="$TOOLS/usr/libexec/apptainer/bin/starter"
FMRIPREP_BIN="$IMAGE/opt/conda/envs/fmriprep/bin/fmriprep"

mkdir -p "$TOOLS/cache" "$RESULT_DIR"

if [[ ! -f "$PKG" ]]; then
  python3 - "$PKG_URL" "$PKG.part" <<'PY'
import pathlib
import sys
import urllib.request

urllib.request.urlretrieve(sys.argv[1], pathlib.Path(sys.argv[2]))
PY
  mv "$PKG.part" "$PKG"
fi
printf '%s  %s\n' "$PKG_SHA" "$PKG" | sha256sum -c -

if [[ ! -f "$LIBSUBID_PKG" ]]; then
  python3 - "$LIBSUBID_URL" "$LIBSUBID_PKG.part" <<'PY'
import pathlib
import sys
import urllib.request

urllib.request.urlretrieve(sys.argv[1], pathlib.Path(sys.argv[2]))
PY
  mv "$LIBSUBID_PKG.part" "$LIBSUBID_PKG"
fi
printf '%s  %s\n' "$LIBSUBID_SHA" "$LIBSUBID_PKG" | sha256sum -c -
if [[ ! -f "$LIBSUBID_DIR/libsubid.so.4" ]]; then
  mkdir -p "$LIBSUBID_ROOT"
  dpkg-deb -x "$LIBSUBID_PKG" "$LIBSUBID_ROOT"
fi
if [[ ! -f "$PATCHELF_PKG" ]]; then
  python3 - "$PATCHELF_URL" "$PATCHELF_PKG.part" <<'PY'
import pathlib
import sys
import urllib.request

urllib.request.urlretrieve(sys.argv[1], pathlib.Path(sys.argv[2]))
PY
  mv "$PATCHELF_PKG.part" "$PATCHELF_PKG"
fi
printf '%s  %s\n' "$PATCHELF_SHA" "$PATCHELF_PKG" | sha256sum -c -
if [[ ! -x "$PATCHELF" ]]; then
  mkdir -p "$PATCHELF_ROOT"
  dpkg-deb -x "$PATCHELF_PKG" "$PATCHELF_ROOT"
fi

dpkg-deb -f "$PKG" Package Version Architecture Depends > "$RESULT_DIR/package-metadata.txt"
dpkg-deb -x "$PKG" "$TOOLS"
test -x "$APP"
mkdir -p "$TOOLS/usr/etc"
if [[ ! -e "$TOOLS/usr/etc/apptainer" ]]; then
  ln -s "$TOOLS/etc/apptainer" "$TOOLS/usr/etc/apptainer"
fi
if [[ ! -e "$TOOLS/usr/var" ]]; then
  ln -s "$TOOLS/var" "$TOOLS/usr/var"
fi
"$PATCHELF" --set-rpath "$LIBSUBID_DIR" "$STARTER"

export APPTAINER_CONFDIR="$TOOLS/etc/apptainer"
export APPTAINER_CACHEDIR="$TOOLS/cache"
export APPTAINER_LOCALCACHEDIR="$TOOLS/cache/local"
export APPTAINER_TMPDIR="/tmp/tribe-apptainer-${SLURM_JOB_ID}"
export LD_LIBRARY_PATH="$LIBSUBID_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$APPTAINER_LOCALCACHEDIR" "$APPTAINER_TMPDIR"

ldd "$APP" > "$RESULT_DIR/apptainer-ldd.txt" 2>&1 || true
set +e
VERSION="$($APP --version 2>&1)"
VERSION_RC=$?
set -e
printf '%s\n' "$VERSION" > "$RESULT_DIR/apptainer-version.txt"
printf '%s\n' "$VERSION_RC" > "$RESULT_DIR/apptainer-version.rc"
test "$VERSION_RC" -eq 0
sha256sum "$APP" > "$RESULT_DIR/apptainer.sha256"

resolve_docker_manifest_digest() {
  python3 - <<'PY'
import json
import urllib.parse
import urllib.request

token_url = "https://auth.docker.io/token?" + urllib.parse.urlencode({
    "service": "registry.docker.io",
    "scope": "repository:nipreps/fmriprep:pull",
})
with urllib.request.urlopen(token_url, timeout=60) as response:
    token = json.load(response)["token"]
request = urllib.request.Request(
    "https://registry-1.docker.io/v2/nipreps/fmriprep/manifests/25.2.8",
    method="HEAD",
    headers={
        "Authorization": f"Bearer {token}",
        "Accept": ",".join([
            "application/vnd.oci.image.index.v1+json",
            "application/vnd.docker.distribution.manifest.list.v2+json",
            "application/vnd.oci.image.manifest.v1+json",
            "application/vnd.docker.distribution.manifest.v2+json",
        ]),
    },
)
with urllib.request.urlopen(request, timeout=60) as response:
    print(response.headers["Docker-Content-Digest"])
PY
}

DOCKER_DIGEST="$(resolve_docker_manifest_digest)"
case "$DOCKER_DIGEST" in
  sha256:*) : ;;
  *) echo "could not resolve Docker manifest digest" >&2; exit 2 ;;
esac
printf 'docker_reference=docker://nipreps/fmriprep:25.2.8\ndocker_manifest_digest=%s\n' \
  "$DOCKER_DIGEST" > "$RESULT_DIR/image-digest.txt"

if [[ -e "$IMAGE" ]]; then
  test -x "$FMRIPREP_BIN" || {
    echo "refusing to overwrite an existing incomplete sandbox: $IMAGE" >&2
    exit 3
  }
else
  mkdir -p "$(dirname "$IMAGE")"
  "$APP" build --userns --sandbox "$IMAGE" 'docker://nipreps/fmriprep:25.2.8' \
    > "$RESULT_DIR/apptainer-build.log" 2>&1
fi

grep -Eo 'Digest: sha256:[0-9a-f]+' "$RESULT_DIR/apptainer-build.log" \
  | sort -u >> "$RESULT_DIR/image-digest.txt" || true

{
  echo 'status=ESTABLISHED'
  echo "job_id=${SLURM_JOB_ID}"
  echo "node=${SLURMD_NODENAME:-unknown}"
  echo "partition=${SLURM_JOB_PARTITION}"
  echo "qos=${SLURM_JOB_QOS:-unknown}"
  echo "prepared_from_commit=9089102ae"
  echo "apptainer_root=$TOOLS"
  echo "apptainer_version=$VERSION"
  echo "apptainer_sha256=$(cut -d' ' -f1 "$RESULT_DIR/apptainer.sha256")"
  echo "package_sha256=$PKG_SHA"
  echo "libsubid_package_sha256=$LIBSUBID_SHA"
  echo "patchelf_package_sha256=$PATCHELF_SHA"
  echo "sandbox=$IMAGE"
  echo 'build_mode=directory sandbox; userns=yes; sif_mount=no; squashfuse_mount=no'
  echo 'smoke_version_begin'
  "$APP" exec --userns \
    "$IMAGE" fmriprep --version
  echo 'smoke_version_end'
  echo 'smoke_help_syn_sdc_begin'
  "$APP" exec --userns \
    "$IMAGE" fmriprep --help | grep -iE 'syn-sdc|no-msm|--force|fs-subjects-dir|mem-mb'
  echo 'smoke_help_syn_sdc_end'
  echo "finished=$(date --iso-8601=seconds)"
} | tee "$RESULT_DIR/receipt.txt"

sha256sum "$RESULT_DIR"/* > "$RESULT_DIR/SHA256SUMS"
printf 'ESTABLISHED fmriprep_setup=%s sha256=%s\n' \
  "$RESULT_DIR/receipt.txt" "$(sha256sum "$RESULT_DIR/receipt.txt" | cut -d' ' -f1)"
exit 0

# --- I0_CA_BUNDLE_FOLLOWS ---
