#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
sha256sum -c build.sha
sha256sum -c workers.sha
cat workers.sha >tested.sha
sha256sum six fresh >>tested.sha
(cd "$d"; sha256sum build.sh runner.py design.md panels.sh freeze.sh job.sh submit.sh collect.sh) >protocol.sha
