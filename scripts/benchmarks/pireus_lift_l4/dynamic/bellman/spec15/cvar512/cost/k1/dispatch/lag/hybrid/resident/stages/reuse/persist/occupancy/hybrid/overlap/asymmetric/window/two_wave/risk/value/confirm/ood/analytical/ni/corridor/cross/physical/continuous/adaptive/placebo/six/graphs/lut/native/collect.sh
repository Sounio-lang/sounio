#!/bin/bash
# Fetch only completed blocks. Run from the submission directory.
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
dir=$(cat remote_dir)
remote(){ bash "$x/../../../../../../../../../../remote.sh" bash -c 'cd "$1";shift;exec "$@"' read "$dir" "$@"; }
remote cat job.log >job.log
remote cat job.err >job.err
remote cat logs.sha >logs.sha
while read -r digest file;do
    [[ "$file" =~ ^native-[0-3]\.log$ || "$file" == sensors.csv ]]
    if ! test -f "$file.gz";then
        remote gzip -cn "$file" </dev/null >temp.gz
        gzip -dc temp.gz | sha256sum | grep -q "^$digest "
        mv temp.gz "$file.gz"
    fi
done <logs.sha
wc -l logs.sha
