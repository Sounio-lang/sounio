#!/bin/bash
# Stage one shared control set and five seeded panels in a new run directory.
set -euo pipefail
bin=$(cd "$(dirname "$0")" && pwd)
frozen=$(realpath "$1")
panels=$(realpath "$2")
[[ ! -e inputs && ! -e expected && ! -e 0 ]] || exit 2
(cd "$panels" && sha256sum -c "$bin/panels.sha")
cp "$frozen"/{expected,policy,schedule.txt} .
tail -3 "$bin/inputs.sha" | sha256sum -c -
bash "$bin/control.sh" "$bin/control"
sha256sum -c "$bin/inputs.sha"
for c in {0..4};do
    mkdir "$c"
    cp "$panels/$c"/{panel.sha,data.sha,seeds.csv} "$c/"
    (
        cd "$c"
        echo "$c" >cohort
        ln -s ../inputs ../expected ../schedule.txt ../policy .
        bash "$bin/generate.sh" "$bin/generate"
        head -2 panel.sha | sha256sum -c -
    )
done
