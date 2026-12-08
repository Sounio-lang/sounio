#!/usr/bin/env bash
set -euo pipefail

# I0 station: Sato (external inputs)
# Source: OSF node 2zwkt through the public OSF v2 API.

DEST=/var/lib/cephfs-slurm/training/claude/tribe-music/data/osf-2zwkt
API=https://api.osf.io/v2/nodes/2zwkt/files/osfstorage/
SIZES="$DEST/OSF-SIZES.tsv"
SUMS="$DEST/SHA256SUMS"

mkdir -p "$DEST"
metadata=$(mktemp /tmp/tribe-osf-2zwkt.XXXXXX.json)
curl --fail --silent --show-error --location --retry 3 --retry-delay 2 \
  --output "$metadata" "$API"
: > "$SIZES.tmp"

for name in CutInto15s.m MakeExpFile.m RMSnormalizer.m ExpTrnOrder.mat ExpValOrder.mat; do
  row=$(jq -r --arg name "$name" '
    .data[] | select(.attributes.name == $name) |
    [.attributes.name, (.attributes.size | tostring), .attributes.extra.hashes.sha256, .links.download] | @tsv
  ' "$metadata")
  test -n "$row"
  IFS=$'\t' read -r remote_name remote_size expected_sha url <<< "$row"
  target="$DEST/$remote_name"
  curl --fail --silent --show-error --location --retry 3 --retry-delay 2 \
    --output "$target.part" "$url"
  test "$(stat -c '%s' "$target.part")" = "$remote_size"
  test "$(sha256sum "$target.part" | awk '{print $1}')" = "$expected_sha"
  mv "$target.part" "$target"
  printf '%s\t%s\t%s\t%s\n' "$remote_name" "$remote_size" "$expected_sha" "$url" >> "$SIZES.tmp"
done

mv "$SIZES.tmp" "$SIZES"
test "$(wc -l < "$SIZES")" -eq 5
(
  cd "$DEST"
  sha256sum CutInto15s.m MakeExpFile.m RMSnormalizer.m ExpTrnOrder.mat ExpValOrder.mat
) > "$SUMS"

printf 'ESTABLISHED osf_files=%s sums=%s\n' "$(wc -l < "$SUMS")" "$SUMS"
