#!/bin/bash
# Secondary protocol. Preserve the committed primary sources and train only on development.
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
mkdir -p protocol
cp "$p"/{base.sha,value.patch,build.sh,emit.py,train.py,run.sh,panels.sh,report.py} protocol/
sed -i 's/mu-stdev(col)\/math.sqrt(len(rows))-10/mu-10/;s/One empirical standard error and 10/Secondary analysis with only 10/' protocol/train.py
sed -i 's/1920/1986/g;s/1924/1990/g;s/1928/1994/g;s/1932/1998/g;s/1936/2002/g;s/+ids(\x27riskpanel\x27)/+ids(\x27riskpanel\x27)+ids(\x27firstpanel\x27)/' protocol/{panels.sh,run.sh,report.py}
sed -i 's/20604753/20604757/;s/854517/854527/' protocol/value.patch
