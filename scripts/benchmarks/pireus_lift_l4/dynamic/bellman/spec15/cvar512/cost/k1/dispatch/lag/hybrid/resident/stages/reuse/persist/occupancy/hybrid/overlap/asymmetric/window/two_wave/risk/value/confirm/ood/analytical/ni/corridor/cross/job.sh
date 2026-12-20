#!/bin/bash
set -euo pipefail
echo JOB=$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
sha256sum -c tested.sha
store=$PWD
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp $(awk '{print $2}' tested.sha) tested.sha "$work"
cd "$work"
sha256sum -c tested.sha
orders=(ABDC BCAD CDBA DACB)
for block in 0 1 2 3; do
    for pos in 0 1 2 3; do
        cell=${orders[block]:pos:1}
        case $cell in A|B) panel=44277;; C|D) panel=44507;; esac
        case $cell in A|C) arms=4;; B|D) arms=10;; esac
        ln -sfn "panel$panel" fresh
        name=$cell$block
        echo START "$name" "$panel" "$arms" "$(date -u +%FT%TZ)"
        "./run$arms" "$panel" "$block" >"$store/$name.log"
        grep -qx PASS "$store/$name.log"
        test "$(grep -c '^batch ' "$store/$name.log")" = 5504
        echo END "$name" "$(date -u +%FT%TZ)"
        (cd "$store";sha256sum "$name.log" >>logs.sha)
    done
done
echo PASS
