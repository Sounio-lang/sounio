#!/bin/bash
#SBATCH -p cpu-hpc
#SBATCH --qos=normal
#SBATCH --time=00:10:00
#SBATCH --mem=1G
#SBATCH -J divb-cpu
#SBATCH --chdir=/orangefs/training/claude/n10-arith-paper/div-boundary
#SBATCH --output=/orangefs/training/claude/n10-arith-paper/div-boundary/%x-%j.log
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
hostname
lscpu | grep 'Model name'
if [[ $# == 1 ]]; then
    cp "$1"/{generate,x86,compare} "$tmp/"
else
    g++ --version | head -1
    for tool in generate x86 compare; do
        g++ -O2 -std=c++23 "sources/$tool.cpp" -o "$tmp/$tool"
    done
fi
"$tmp/generate"
"$tmp/x86" on > x86-on.txt
"$tmp/x86" off > x86-off.txt
for mode in on off; do
    rule=A
    if [[ $mode == off ]]; then rule=G; fi
    status=0
    "$tmp/compare" "$rule" x86-$mode.txt > x86-$mode-summary.txt || status=$?
    (( status <= 1 ))
done
awk '{NF-=4; print}' reference.txt | cmp - vectors.txt
awk '{print substr($0,1,length($0)-36),$(NF-1)}' reference.txt > "$tmp/C"
awk '{print substr($0,1,length($0)-36),$(NF-3)}' reference.txt > "$tmp/A"
"$tmp/compare" A "$tmp/A" > /dev/null
sed '1s/00000000$/00000001/' "$tmp/A" > "$tmp/corrupted"
for control in C corrupted; do
    status=0
    "$tmp/compare" A "$tmp/$control" > control-$control.txt || status=$?
    [[ $status == 1 ]]
done
