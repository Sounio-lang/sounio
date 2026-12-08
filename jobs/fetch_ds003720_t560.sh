#!/usr/bin/env bash
set -euo pipefail

# I0 station: Sato (external inputs)
# Source: public OpenNeuro S3 bucket, accessed over HTTPS from t560 only.
# Scope is intentionally limited to the 157 files required by the TRIBE-v2 demo.

DEST=/var/lib/cephfs-slurm/training/claude/tribe-music/data/ds003720
BASE=https://s3.amazonaws.com/openneuro.org/ds003720
SIZES="$DEST/S3-SIZES.tsv"
SUMS="$DEST/SHA256SUMS"

mkdir -p "$DEST"

: > "$SIZES.tmp"

download_file() {
  local rel="$1"
  local expected="$2"
  local target="$DEST/$rel"
  local parent
  local remote_size
  local actual_size
  local url="$BASE/$rel"

  parent=$(dirname "$target")
  mkdir -p "$parent"
  remote_size=$(curl --fail --silent --show-error --head --location --retry 3 --retry-delay 2 "$url" \
    | tr -d '\r' | awk 'tolower($1) == "content-length:" { print $2; exit }')
  test -n "$remote_size"
  if [[ "$expected" != "-" && "$remote_size" != "$expected" ]]; then
    printf 'size-mismatch-remote\t%s\texpected=%s\tobserved=%s\n' "$rel" "$expected" "$remote_size" >&2
    return 1
  fi

  if test -f "$target" && test "$(stat -c '%s' "$target")" = "$remote_size"; then
    printf '%s\t%s\t%s\n' "$rel" "$remote_size" "$url" >> "$SIZES.tmp"
    return 0
  fi

  curl --fail --silent --show-error --location --retry 3 --retry-delay 2 \
    --output "$target.part" "$url"
  actual_size=$(stat -c '%s' "$target.part")
  test "$actual_size" = "$remote_size"
  mv "$target.part" "$target"
  printf '%s\t%s\t%s\n' "$rel" "$remote_size" "$url" >> "$SIZES.tmp"
}

download_file README -
download_file dataset_description.json -

for subject in sub-001 sub-002 sub-003 sub-004 sub-005; do
  download_file "$subject/anat/${subject}_T1w.nii" 54526304
  for run in 01 02 03 04 05 06; do
    download_file "$subject/func/${subject}_task-Test_run-${run}_bold.nii" 513884512
    download_file "$subject/func/${subject}_task-Test_run-${run}_bold.json" -
    download_file "$subject/func/${subject}_task-Test_run-${run}_events.tsv" -
  done
  for run in 01 02 03 04 05 06 07 08 09 10 11 12; do
    download_file "$subject/func/${subject}_task-Training_run-${run}_events.tsv" -
  done
done

mv "$SIZES.tmp" "$SIZES"

test "$(wc -l < "$SIZES")" -eq 157
test "$(find "$DEST" -type f \( -name '*.nii' -o -name '*.json' -o -name '*.tsv' -o -name 'README' \) ! -name 'S3-SIZES.tsv' ! -name 'SHA256SUMS' | wc -l)" -eq 157

for subject in sub-002 sub-003 sub-004 sub-005; do
  for run in 01 02 03 04 05 06; do
    test_events="$DEST/$subject/func/${subject}_task-Test_run-${run}_events.tsv"
    reference_events="$DEST/sub-001/func/sub-001_task-Test_run-${run}_events.tsv"
    cmp -s "$reference_events" "$test_events"
  done
done

tmpdir=$(mktemp -d /tmp/tribe-ds003720.XXXXXX)
test_keys="$tmpdir/test.keys"
training_keys="$tmpdir/training.keys"

for run in 01 02 03 04 05 06; do
  awk -F '\t' 'NR > 1 { print $3 "\t" $4 }' \
    "$DEST/sub-001/func/sub-001_task-Test_run-${run}_events.tsv" >> "$test_keys"
done
test_unique=$(sort -u "$test_keys" | wc -l)
test "$test_unique" -eq 60

for subject in sub-001 sub-002 sub-003 sub-004 sub-005; do
  for run in 01 02 03 04 05 06 07 08 09 10 11 12; do
    awk -F '\t' 'NR > 1 { print $3 "\t" $4 }' \
      "$DEST/$subject/func/${subject}_task-Training_run-${run}_events.tsv" >> "$training_keys"
  done
done
if comm -12 <(sort -u "$test_keys") <(sort -u "$training_keys") | grep -q .; then
  echo 'test-training-overlap' >&2
  exit 1
fi

(
  cd "$DEST"
  find . -type f \( -name '*.nii' -o -name '*.json' -o -name '*.tsv' -o -name 'README' \) ! -name 'S3-SIZES.tsv' ! -name 'SHA256SUMS' -print0 \
    | sort -z | xargs -0 sha256sum
) > "$SUMS"

printf 'ESTABLISHED ds003720 files=%s test_unique_clips=%s sums=%s\n' \
  "$(wc -l < "$SIZES")" "$test_unique" "$SUMS"
