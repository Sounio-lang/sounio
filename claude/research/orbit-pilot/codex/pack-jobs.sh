#!/usr/bin/env bash
# Deterministic embedding. The compute node needs bash, git, coreutils,
# diffutils, awk, gzip, sed, grep and Slurm. No compiler installation.
set -euo pipefail
cd "$(dirname "$0")"
ca=${SSL_CERT_FILE:-/etc/ssl/certs/ca-certificates.crt}
pack() {
    local name=$1 file=$2
    printf "unpack %s %s <<'ORBIT_B64'\n" "$name" "$(sha256sum "$file" | cut -d' ' -f1)"
    gzip -n -c "$file" | base64
    echo ORBIT_B64
}
for arm in M{0..4}; do
    {
        sed -n '1,/^@PAYLOAD@$/{/^@PAYLOAD@$/!p;}' arm.template | sed "s/@ARM@/$arm/g"
        pack slice evidence/orbit_slice.madaros
        pack compare.awk compare.awk
        pack judge judge.sh
        pack m2tc evidence/M2.T_C
        pack corpus corpus.txt
        pack ca "$ca"
        if [[ $arm != M0 ]]; then pack patch "$arm.patch"; fi
        sed -n '/^@PAYLOAD@$/,$ { /^@PAYLOAD@$/!p; }' arm.template | sed "s/@ARM@/$arm/g"
    } >"$arm.sbatch"
    bash -n "$arm.sbatch"
done
