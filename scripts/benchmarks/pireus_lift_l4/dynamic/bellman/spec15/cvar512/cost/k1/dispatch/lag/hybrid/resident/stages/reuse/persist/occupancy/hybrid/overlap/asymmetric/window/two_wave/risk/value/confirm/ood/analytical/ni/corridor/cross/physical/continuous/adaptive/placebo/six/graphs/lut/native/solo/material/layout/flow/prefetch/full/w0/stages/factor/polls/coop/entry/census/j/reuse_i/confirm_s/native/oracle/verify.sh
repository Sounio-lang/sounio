#!/bin/bash
# Verify one panel in scratch with the pinned C++ executable as a second pass.
set -euo pipefail
bin=$(realpath "$1")
ref=$(realpath "$2")
case $(sha256sum "$ref" | cut -d" " -f1) in
    5d2d5f54d6d80aecad2d371370ff1120f6806ca475e67b2e3024f16a572415ba|e89e562c3548bf90a50542e51055eae38847e9368f3f712dac181617d8a5a0a8) ;;
    *) echo "Unknown C++ oracle" >&2; exit 2 ;;
esac
bash "$bin/run.sh" "$bin"
mkdir reference
(
    cd reference
    ln -s ../inputs ../expected ../fresh ../policy ../schedule.txt .
    "$ref" "$(cat ../cohort)" >oracle.log
    for file in oracle.log groups bank ids;do
        cmp "$file" "../$file"
        echo "identical $file $(stat -c %s "$file")"
    done
)
