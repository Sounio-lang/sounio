#!/usr/bin/env bash
set -euo pipefail
cert=${1:?certificate required}
shift
allow=false elf= peer=
while (($#)); do
  case "$1" in
    --allow-unknown) allow=true; shift ;;
    --elf) elf=$2; shift 2 ;;
    --fixed-point-with) peer=$2; shift 2 ;;
    *) exit 2 ;;
  esac
done
check() {
  jq -e --argjson allow "$allow" '
    .version == 1 and ([.phases[].id]|sort) == ["Check","Codegen","Lower","Parse"] and
    all(.phases[]; (.bound_bytes|type)=="number" and .bound_bytes>=0 and
        (.bound_bytes|floor)==.bound_bytes and
        (.bound_kind as $k | (["Exact","UpperBound","Estimated"]|index($k)) != null or
         ($allow and $k=="Unknown")))' "$1" >/dev/null
}
check "$cert"
if [[ -n $elf ]]; then
  [[ $(jq -r .elf_sha256 "$cert") == "$(sha256sum "$elf" | cut -d' ' -f1)" ]]
fi
if [[ -n $peer ]]; then
  check "$peer"
  jq -es 'def bounds: [.phases[]|{id,bound_bytes,bound_kind}] | sort_by(.id);
    (.[0]|bounds)==(.[1]|bounds) and
    (.[0].elf_sha256=="" or .[1].elf_sha256=="" or .[0].elf_sha256==.[1].elf_sha256)' "$cert" "$peer" >/dev/null
fi
echo VERIFY_OK
