#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
dir=$(cat remote_dir)
for name in job count;do
    id=$(cat "${name}id")
    bash "$x/../../../../../../../../../../../../remote.sh" gzip -cn "$dir/$id.log" >"$name.log.gz"
    test "$(gzip -dc "$name.log.gz" |tail -1)" == PASS
done
bash "$x/../../../../../../../../../../../../remote.sh" gzip -cn "$dir/$(cat jobid).sensors" >sensors.gz
