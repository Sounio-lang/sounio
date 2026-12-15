#!/usr/bin/env bash
# One valid proof or one mutation family. Run inside an allocation.
# Each worker owns its ledger and scratch directory. Persist divergent bytes
# immediately, including outputs from both compiler profiles.
set -euo pipefail
label=$1
kind=$2
count=$3
base=$4
cd "$work"
tmp=$(mktemp -d "$TMPDIR/case.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
kinds=(hint_dropped hint_reordered literal_flipped clause_id_perturbed truncated trailing_junk valid)
family=${kinds[kind]}
cnf=data/$label.cnf
original=data/$label.lrat
prefix=$label-$family
ledger="$out/$prefix.tsv"
declare -A seen=()
read -ra tools <<< "$checkers"
declare -a results
for ((i=0,attempt=0; i<count; attempt++)); do
    seed=$((6*(base+attempt)+kind))
    proof=$original
    if ((kind!=6)); then
        ((attempt < count*50)) || { echo "exhausted $prefix" >&2; exit 1; }
        proof=$tmp/change.lrat
        bin/mutate "$original" "$proof" "$seed"
        if cmp -s "$proof" "$original"; then exit 1; fi
    fi
    digest=$(sha256sum "$proof" | cut -c1-64)
    if ((kind!=6)) && [[ ${seen[$digest]+yes} ]]; then continue; fi
    seen[$digest]=1
    id=$prefix-$seed
    status=AGREE
    yes_count=0 no_count=0
    : > "$tmp/usage"
    for tool in "${tools[@]}"; do
        rc=0
        bin/usage "$tool" "$tmp/usage" --stdout "$tmp/$tool.out" --stderr "$tmp/$tool.err" -- \
            timeout -k 5s "$limit" "bin/$tool" "$cnf" "$proof" || rc=$?
        first=''
        read -r first < "$tmp/$tool.out" || true
        case "$rc:$first" in
            0:VERIFIED) v=V; ((++yes_count));;
            1:REFUTED\ *|1:REFUTED\(*) v=R; ((++no_count));;
            2:MALFORMED|2:MALFORMED\ *) v=M; ((++no_count));;
            124:*|137:*) v=T; status=CENSORED;;
            *) v=E; status=ERROR;;
        esac
        results+=("$v")
    done
    version=NA
    if ((${#tools[@]}==6)); then
        version=SAME
        if [[ ${results[0]} != "${results[4]}" || ${results[2]} != "${results[5]}" ]]; then version=DIFF; fi
        if [[ ${results[*]} == *[TE]* ]]; then version=UNKNOWN; fi
    fi
    if ((yes_count && no_count)); then status=ANOMALY; fi
    if [[ $status != AGREE || $version == DIFF ]]; then
        dir=$out/anomalies/$id
        mkdir -p "$dir"
        cp "$cnf" "$dir/input.cnf"
        cp "$proof" "$dir/input.lrat"
        cp "$tmp/"*.out "$tmp/"*.err "$tmp/usage" "$dir/"
    fi
    if ((kind==6)); then
        mkdir -p "$out/$id"
        cp "$tmp/"*.out "$tmp/"*.err "$tmp/usage" "$out/$id/"
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s' "$label" "$family" "$seed" "$digest" "$status" "$version" >> "$ledger"
    printf '\t%s' "${results[@]}" >> "$ledger"
    printf '\n' >> "$ledger"
    results=()
    ((++i))
done
