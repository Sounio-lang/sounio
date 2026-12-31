#!/bin/bash
# Run inside a disposable panel directory. The bank and map writers open
# no files themselves. Their file descriptors are explicit here.
set -euo pipefail
bin=$(realpath "$1")
[[ "$bin" != "$PWD" ]] || exit 2
sha256sum -c "$bin/inputs.sha"
head -2 panel.sha | sha256sum -c -
c=$(cat cohort)
[[ $c =~ ^[0-4]$ ]] || exit 2
cat inputs expected fresh | "$bin/bank" 3>bank 4>eligibility 5>size >oracle.log
cat cohort eligibility | "$bin/maps" 3>ids 4>groups 6<policy 7<schedule.txt >>oracle.log
sha256sum -c panel.sha data.sha
