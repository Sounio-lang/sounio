#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
dir=$(cat remote_dir)
id=$(cat jobid)
for suffix in log sensors;do
    bash "$x/../../../../../../../../../../../../../../../../../../remote.sh" gzip -cn "$dir/$id.$suffix" >"job.$suffix.gz"
done
test "$(gzip -dc job.log.gz |tail -1)" == PASS
slurm-live sacct -X -j"$id" -nPo JobID,State,Elapsed,ExitCode,NodeList >accounting.txt
sha256sum job.*gz >logs.sha
