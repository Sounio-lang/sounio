#!/bin/bash
# Run from a staged directory containing the native bin/, five regenerated
# panels and the already assembled CUDA modules. No legacy oracle required.
set -euo pipefail
export GP2_ORACLE_DIR="$PWD/bin"
for dir in . bin {0..4};do
    [[ ! -e "$dir/oracle" && ! -L "$dir/oracle" ]] || exit 2
done
sha256sum -c runtime.sha confirm.sha frozen.sha
for c in {0..4}; do
    (cd "$c"; head -2 panel.sha | sha256sum -c -)
done
bash "$(dirname "$0")/../job.sh"
