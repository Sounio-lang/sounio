#!/usr/bin/env bash
set -euo pipefail

# I0 station: Sato (external inputs)
# GTZAN is NON-REDISTRIBUTABLE here. Never copy this directory or its audio
# outside the restricted path, and never commit it.

DEST=/var/lib/cephfs-slurm/training/claude/tribe-music/restricted/gtzan
EVENT_ROOT=/var/lib/cephfs-slurm/training/claude/tribe-music/data/ds003720
URL='https://huggingface.co/datasets/marsyas/gtzan/resolve/main/data/genres.tar.gz?download=true'
ARCHIVE="$DEST/genres.tar.gz"
SIZES="$DEST/HF-SIZES.tsv"
SUMS="$DEST/SHA256SUMS"

mkdir -p "$DEST"
chmod 700 "$DEST"

remote_size=$(curl --fail --silent --show-error --head --location --retry 3 --retry-delay 2 "$URL" \
  | tr -d '\r' | awk 'tolower($1) == "content-length:" { value=$2 } END { print value }')
test -n "$remote_size"
if ! test -f "$ARCHIVE" || test "$(stat -c '%s' "$ARCHIVE")" != "$remote_size"; then
  curl --fail --silent --show-error --location --retry 3 --retry-delay 2 \
    --output "$ARCHIVE.part" "$URL"
  test "$(stat -c '%s' "$ARCHIVE.part")" = "$remote_size"
  mv "$ARCHIVE.part" "$ARCHIVE"
fi
chmod 600 "$ARCHIVE"
printf 'genres.tar.gz\t%s\t%s\n' "$remote_size" "$URL" > "$SIZES"

top_level=$(tar --warning=no-unknown-keyword -tzf "$ARCHIVE" 2>/dev/null \
  | rg '^genres/(blues|classical|country|disco|hiphop|jazz|metal|pop|reggae|rock)/' \
  | sed -n '1p' | cut -d/ -f1)
test "$top_level" = genres
tar --warning=no-unknown-keyword --exclude='._*' --exclude='*/._*' --exclude='*.DS_Store' \
  -xzf "$ARCHIVE" --strip-components=1 -C "$DEST"
chmod 700 "$DEST"

required="$DEST/GTZAN-REQUIRED.tsv"
: > "$DEST/ANOMALIES.log"
: > "$required.tmp"
for events in $(find "$EVENT_ROOT" -type f -name '*_events.tsv' | sort); do
  awk -F '\t' 'NR > 1 {
    genre=$3
    gsub(/\047/, "", genre)
    if ($4 !~ /^[0-9]+$/) { exit 2 }
    printf "%s\t%05d\n", genre, $4
  }' "$events" >> "$required.tmp"
done
sort -u "$required.tmp" > "$required"
mv "$required.tmp" "$required.raw"

awk -F '\t' '
  BEGIN {
    valid["blues"]=1; valid["classical"]=1; valid["country"]=1;
    valid["disco"]=1; valid["hiphop"]=1; valid["jazz"]=1;
    valid["metal"]=1; valid["pop"]=1; valid["reggae"]=1; valid["rock"]=1;
    bad=0
  }
  !($1 in valid) { print "invalid-genre", $0 > "/dev/stderr"; bad=1 }
  ($2 !~ /^[0-9][0-9][0-9][0-9][0-9]$/ || $2+0 < 0 || $2+0 > 99) {
    print "invalid-track", $0 > "/dev/stderr"; bad=1
  }
  END { exit bad }
' "$required"

for events in $(find "$EVENT_ROOT" -type f -name '*_task-Test*_events.tsv' | sort); do
  awk -F '\t' 'NR > 1 { genre=$3; gsub(/\047/, "", genre); printf "%s\t%05d\n", genre, $4 }' "$events"
done | sort -u > "$DEST/GTZAN-TEST-UNIQUE.tsv"
test_unique=$(wc -l < "$DEST/GTZAN-TEST-UNIQUE.tsv")
test "$test_unique" -eq 60

for events in $(find "$EVENT_ROOT" -type f -name '*_task-Training*_events.tsv' | sort); do
  awk -F '\t' 'NR > 1 { genre=$3; gsub(/\047/, "", genre); printf "%s\t%05d\n", genre, $4 }' "$events"
done | sort -u > "$DEST/GTZAN-TRAINING-UNIQUE.tsv"
training_unique=$(wc -l < "$DEST/GTZAN-TRAINING-UNIQUE.tsv")
if comm -12 "$DEST/GTZAN-TEST-UNIQUE.tsv" "$DEST/GTZAN-TRAINING-UNIQUE.tsv" | grep -q .; then
  echo 'test-training-overlap' >&2
  exit 1
fi

anomaly_count=0
while IFS=$'\t' read -r genre track; do
  wav="$DEST/$genre/$genre.$track.wav"
  if ! test -f "$wav"; then
    printf 'missing-required\t%s\n' "$wav" >> "$DEST/ANOMALIES.log"
    anomaly_count=$((anomaly_count + 1))
    continue
  fi
  if ! rate=$(ffprobe -v error -select_streams a:0 -show_entries stream=sample_rate \
    -of default=nw=1:nk=1 "$wav"); then
    printf 'ffprobe-failure\t%s\n' "$wav" >> "$DEST/ANOMALIES.log"
    anomaly_count=$((anomaly_count + 1))
    continue
  fi
  if ! duration=$(ffprobe -v error -select_streams a:0 -show_entries stream=duration \
    -of default=nw=1:nk=1 "$wav"); then
    printf 'ffprobe-duration-failure\t%s\n' "$wav" >> "$DEST/ANOMALIES.log"
    anomaly_count=$((anomaly_count + 1))
    continue
  fi
  if test "$rate" != 22050; then
    printf 'sample-rate\t%s\t%s\n' "$wav" "$rate" >> "$DEST/ANOMALIES.log"
    anomaly_count=$((anomaly_count + 1))
  fi
  if ! awk -v duration="$duration" 'BEGIN { exit !(duration >= 29.9 && duration <= 30.1) }'; then
    printf 'duration\t%s\t%s\n' "$wav" "$duration" >> "$DEST/ANOMALIES.log"
    anomaly_count=$((anomaly_count + 1))
  fi
  if ! ffmpeg -nostdin -v error -i "$wav" -f null - 2>> "$DEST/ANOMALIES.log"; then
    printf 'decode-failure\t%s\n' "$wav" >> "$DEST/ANOMALIES.log"
    anomaly_count=$((anomaly_count + 1))
  fi
done < "$required"

(
  cd "$DEST"
  find . -type f \( -name '*.wav' -o -name 'genres.tar.gz' \) -print0 \
    | sort -z | xargs -0 sha256sum
) > "$SUMS"

if test "$anomaly_count" -ne 0; then
  printf 'BLOCKED gtzan_anomalies=%s log=%s\n' "$anomaly_count" "$DEST/ANOMALIES.log"
  exit 1
fi

printf 'ESTABLISHED gtzan_required=%s test_unique=%s training_unique=%s archive_bytes=%s sums=%s\n' \
  "$(wc -l < "$required")" "$test_unique" "$training_unique" "$remote_size" "$SUMS"
