#!/usr/bin/env bash
set -euo pipefail

# I0 station: Sato (external inputs)
# Source: public openneuro-derivatives S3 bucket, accessed over HTTPS from t560 only.
# Scope is the five sourcedata/freesurfer subject trees required by the demo.

DEST=/var/lib/cephfs-slurm/training/claude/tribe-music/data/freesurfer
BASE=https://openneuro-derivatives.s3.us-west-2.amazonaws.com
PREFIX=fmriprep/ds003720-fmriprep/sourcedata/freesurfer
SIZES="$DEST/S3-SIZES.tsv"
SUMS="$DEST/SHA256SUMS"

download_one() {
  local rel="$1"
  local expected="$2"
  local url="$3"
  local target="$DEST/$rel"
  local actual

  mkdir -p "$(dirname "$target")"
  if test -f "$target" && test "$(stat -c '%s' "$target")" = "$expected"; then
    return 0
  fi
  curl --fail --silent --show-error --location --retry 3 --retry-delay 2 \
    --output "$target.part" "$url"
  actual=$(stat -c '%s' "$target.part")
  test "$actual" = "$expected"
  mv "$target.part" "$target"
}

if [[ "${1:-}" == __download ]]; then
  download_one "$2" "$3" "$4"
  exit 0
fi

mkdir -p "$DEST"
: > "$SIZES.tmp"

for subject in sub-001 sub-002 sub-003 sub-004 sub-005; do
  xml=$(mktemp "/tmp/tribe-freesurfer-${subject}.XXXXXX")
  curl --fail --silent --show-error --location --retry 3 --retry-delay 2 \
    --output "$xml" \
    "$BASE/?list-type=2&prefix=${PREFIX}/${subject}/&max-keys=1000"
  tr '<' '\n' < "$xml" \
    | awk -F '>' '/^Key>/{key=$2; sub(/<.*/, "", key)} /^Size>/{size=$2; sub(/<.*/, "", size); print key "\t" size}' \
    | while IFS=$'\t' read -r key size; do
        rel="${key#${PREFIX}/}"
        encoded_key="${key//+/%2B}"
        printf '%s\t%s\t%s/%s\n' "$rel" "$size" "$BASE" "$encoded_key" >> "$SIZES.tmp"
      done
done

test "$(wc -l < "$SIZES.tmp")" -eq 1685

export DEST
export -f download_one
cut -f1-3 "$SIZES.tmp" \
  | xargs -P 8 -d '\n' -I LINE bash -c '
      IFS=$'"'"'\t'"'"' read -r rel size url <<< "$1"
      download_one "$rel" "$size" "$url"
    ' _ LINE

mv "$SIZES.tmp" "$SIZES"

test "$(wc -l < "$SIZES")" -eq 1685
test "$(find "$DEST" -type f ! -name 'S3-SIZES.tsv' ! -name 'SHA256SUMS' ! -name '*.part' | wc -l)" -eq 1685

(
  cd "$DEST"
  find . -type f ! -name 'S3-SIZES.tsv' ! -name 'SHA256SUMS' ! -name '*.part' -print0 \
    | sort -z | xargs -0 sha256sum
) > "$SUMS"

printf 'ESTABLISHED freesurfer_files=%s bytes=%s sums=%s\n' \
  "$(wc -l < "$SIZES")" "$(du -sb "$DEST" | awk '{print $1}')" "$SUMS"
