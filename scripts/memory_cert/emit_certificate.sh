#!/usr/bin/env bash
set -euo pipefail
repo=. elf= bounds= kind=Estimated confidence=0.5 notes="Declared phase budgets." generation= out=
while (($#)); do
  case "$1" in
    --generation) generation=$2 ;; --out) out=$2 ;; --repo) repo=$2 ;;
    --elf) elf=$2 ;; --bounds) bounds=$2 ;; --kind) kind=$2 ;;
    --confidence) confidence=$2 ;; --notes) notes=$2 ;; *) exit 2 ;;
  esac
  shift 2
done
[[ $generation =~ ^(0|[1-9][0-9]*)$ && -n $out ]] || exit 2
case "$kind" in Estimated|UpperBound|Exact|Unknown) ;; *) exit 2 ;; esac
provenance=declared_phase_budget_v1
if [[ -n $bounds ]]; then
  provenance="bounds_file:$(basename "$bounds")"
else
  bounds="$(dirname "$0")/../../artifacts/memory_certs/madaros_phase_bounds.v1.json"
fi
digest=''
if [[ -n $elf ]]; then digest=$(sha256sum "$elf" | cut -d' ' -f1); fi
mkdir -p "$(dirname "$out")"
tmp=$(mktemp "$out.XXXXXX")
trap 'rm -f "$tmp"' EXIT
jq -e --argjson generation "$generation" --argjson confidence "$confidence" \
  --arg kind "$kind" --arg sha "$digest" --arg tree "$(git -C "$repo" rev-parse HEAD || echo unknown)" \
  --arg date "$(date -u +%FT%TZ)" --arg provenance "$provenance" --arg notes "$notes" '
  (.phases // .) as $bounds |
  {version:1, generation:$generation, kind:($kind|ascii_downcase), source_tree:$tree,
   elf_sha256:$sha, created_utc:$date, notes:$notes,
   phases:[("Parse","Check","Lower","Codegen") as $id |
     ($bounds[$id] | if type=="object" then .bound_bytes else . end) as $b |
     if ($b|type) != "number" or $b < 0 or ($b|floor) != $b then error("invalid budget for "+$id) else
       {id:$id,bound_bytes:$b,bound_kind:$kind,confidence:$confidence,
        provenance:$provenance,measured_peak_bytes:null} end]}' "$bounds" > "$tmp"
mv "$tmp" "$out"
