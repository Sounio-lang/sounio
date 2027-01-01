#!/bin/bash
# Reference in a private scratch directory. Hash the lane stream without saving it.
set -euo pipefail
bin=$(realpath "$1")
frozen=$(realpath "$2")
c=$3
echo "$c" >cohort
cat "$frozen/inputs" "$frozen/expected" fresh | "$bin/bank" 3>bank 4>eligibility 5>size >oracle.log
"$bin/score" <bank >scores
sha256sum fresh cohort size >panel.sha
mkfifo ids
trap 'rm -f ids' EXIT
sha256sum ids >id.sha &
pid=$!
cat cohort eligibility | "$bin/maps" 3>ids 4>groups 6<"$frozen/policy" 7<"$frozen/schedule.txt" >>oracle.log
wait "$pid"
sha256sum groups bank oracle.log >data.sha
cat id.sha >>data.sha
