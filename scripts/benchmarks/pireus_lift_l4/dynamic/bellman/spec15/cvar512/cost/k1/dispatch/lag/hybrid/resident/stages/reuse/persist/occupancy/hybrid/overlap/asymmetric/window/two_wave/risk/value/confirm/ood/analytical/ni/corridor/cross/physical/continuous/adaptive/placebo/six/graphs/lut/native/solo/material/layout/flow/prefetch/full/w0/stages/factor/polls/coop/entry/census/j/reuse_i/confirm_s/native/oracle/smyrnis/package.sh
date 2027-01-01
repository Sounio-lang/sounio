#!/bin/bash
# Usage: package.sh <arch-package-directory> <native-binaries> <bold|novel>
# Run from the study scratch root. Prior control packages must be pristine.
set -euo pipefail
src=$(realpath "$1")
bin=$(realpath "$2")
kind=$3
arch=$(basename "$src")
case $kind in bold|novel) ;; *) exit 2;; esac
dest="$kind/$arch"
mkdir -p "$dest"/bin
cp -r "$src"/{scripts,confirm,*.cubin,confirm.sha,frozen.sha,inputs,expected,policy,schedule.txt} "$dest/"
cp "$src/bin"/{inputs.sha,run.sh} "$dest/bin/"
cp "$bin"/{bank,maps,score} "$dest/bin/"
for c in {0..4};do
    mkdir -p "$dest/$c"
    cp "$kind/$c"/{fresh,cohort,panel.sha,data.sha} "$dest/$c/"
    if [[ $kind == bold ]]; then
        { echo panel,seed; seq 1 26 | sed 's/^/bold,/'; } >"$dest/$c/seeds.csv"
    else
        cp "x/$c/seeds.csv" "$dest/$c/"
    fi
    (cd "$kind/$c"; sha256sum scores) >"$dest/$c/score.sha"
done
cd "$dest"
# Score the very bank subsequently passed to the mirror, outside GPU timing.
cat >>bin/run.sh <<'EOS'
"$bin/score" <bank >scores
sha256sum -c score.sha
EOS
sha256sum bin/* scripts/job.sh scripts/native/e2e.sh >runtime.sha
sha256sum --quiet -c confirm.sha frozen.sha
tar czf "../$arch.tgz" bin scripts *.sha *.cubin confirm expected policy schedule.txt inputs {0..4}
