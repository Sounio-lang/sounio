#!/usr/bin/env bash
# Stamp only the caller's private snapshot.
set -euo pipefail
seed=$1
out=$2
cache=self-hosted/ir/module_cache.sio
tmp=$3
cache=$tmp/$cache
export LC_ALL=C
(cd "$tmp" && find self-hosted stdlib -name '*.sio' -type f -print0 | sort -z | xargs -0 sha256sum) > "$out.sources"
sha256sum < "$seed" >> "$out.sources"
# Only the admission driver can vary independently in this initial contract.
grep -v '  self-hosted/check/mod.sio$' "$out.sources" > "$tmp/lower"
id_for() {
    local digest
    digest=$(sha256sum "$1")
    printf '%d' "0x${digest:0:15}"
}
tc=$(id_for "$out.sources")
ir=$(id_for "$tmp/lower")
tc_domain=$tc
ir_domain=$ir
rows=$tmp/rows
touch "$rows"
# Directed edges share a lookup domain. Each reader checks the actual writer.
declare -A domains
while read -r kind writer reader domain extra; do
    [[ -z $kind || $kind == '#'* ]] && continue
    [[ $kind =~ ^(1|4)$ && -z $extra ]] || exit 2
    for id in "$writer" "$reader" "$domain"; do
        [[ $id =~ ^[1-9][0-9]{0,17}$|^1[0-9]{18}$ ]] || exit 2
    done
    for id in "$writer" "$reader"; do
        [[ ${domains[$kind,$id]:-$domain} == "$domain" ]] || exit 2
        domains[$kind,$id]=$domain
    done
    printf '    if kind == %s && writer == %s && reader == %s { return true }\n' "$kind" "$writer" "$reader" >> "$rows"
done < scripts/ci/smdc_compat.tsv
tc_domain=${domains[4,$tc]:-$tc}
ir_domain=${domains[1,$ir]:-$ir}
printf '%s %s %s %s\n' "$tc" "$ir" "$tc_domain" "$ir_domain" > "$out.manifest"
sha256sum scripts/ci/smdc_compat.tsv >> "$out.manifest"
producer=$(id_for "$out.manifest")
sed -i -e "s/SMDC_PRODUCER: i64 = 0/SMDC_PRODUCER: i64 = $producer/" \
       -e "s/SMDC_TC_DOMAIN: i64 = 0/SMDC_TC_DOMAIN: i64 = $tc_domain/" \
       -e "s/SMDC_IR_DOMAIN: i64 = 0/SMDC_IR_DOMAIN: i64 = $ir_domain/" \
       -e "/SMDC_COMPAT_ROWS/r $rows" \
       -e "s/SMDC_CHECKER: i64 = 0/SMDC_CHECKER: i64 = $tc/" \
       -e "s/SMDC_LOWER: i64 = 0/SMDC_LOWER: i64 = $ir/" "$cache"
grep '^pub let SMDC_' "$cache" >> "$out.manifest"
