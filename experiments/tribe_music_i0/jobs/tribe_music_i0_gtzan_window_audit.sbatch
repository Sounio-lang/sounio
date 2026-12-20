#!/usr/bin/env bash
# I0 follow-up: classify every one of the 22 logged GTZAN duration anomalies.
# The audit decodes each WAV and checks every matching row in all 90 events TSVs.
# No audio leaves the restricted tree and no row is padded.
# I0-P2 follow-up prediction: all anomaly windows fit after decoded-sample check.
# Source branch: research/tribe-music-i0-codex; preparation parent: 4f0615f69.
# Submit with: cat this-file /etc/ssl/certs/ca-certificates.crt | sbatch -

#SBATCH --job-name=tribe-i0-gtzan-audit
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --output=/orangefs/training/claude/tribe-music/receipts/followups/slurm-%x-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music/receipts/followups/slurm-%x-%j.err

set -euo pipefail

RESULT_ROOT=/orangefs/training/claude/tribe-music/receipts/followups/gtzan-window-audit
RESULT_DIR="$RESULT_ROOT/job-${SLURM_JOB_ID}"
mkdir -p "$RESULT_DIR"
TABLE="$RESULT_DIR/anomaly-window-table.tsv"
LOG="$RESULT_DIR/audit-log.txt"

GTZAN=/orangefs/training/claude/tribe-music/restricted/gtzan
EVENT_ROOT=/orangefs/training/claude/tribe-music/data/ds003720

python3 - "$GTZAN" "$EVENT_ROOT" "$TABLE" "$LOG" <<'PY'
import csv
import math
import pathlib
import sys
import wave

gtzan = pathlib.Path(sys.argv[1])
event_root = pathlib.Path(sys.argv[2])
table_path = pathlib.Path(sys.argv[3])
log_path = pathlib.Path(sys.argv[4])

anomalies = []
anomaly_log = gtzan / "ANOMALIES.log"
for raw in anomaly_log.read_text().splitlines():
    if not raw.strip():
        continue
    fields = raw.split("\t")
    if len(fields) < 2:
        raise RuntimeError(f"malformed anomaly line: {raw!r}")
    path = pathlib.Path(fields[1])
    rel = pathlib.Path(path.parent.name) / path.name
    anomalies.append((rel.as_posix(), path))

if len(anomalies) != 22:
    raise RuntimeError(f"expected 22 anomaly rows, found {len(anomalies)}")

refs = {name: [] for name, _ in anomalies}
events = sorted(event_root.rglob("*_events.tsv"))
if len(events) != 90:
    raise RuntimeError(f"expected 90 events files, found {len(events)}")

for event_path in events:
    rel_event = event_path.relative_to(event_root).as_posix()
    with event_path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"genre", "track", "start"}
        if not required.issubset(reader.fieldnames or []):
            raise RuntimeError(f"missing columns in {event_path}: {reader.fieldnames}")
        for line_no, row in enumerate(reader, start=2):
            genre = (row["genre"] or "").strip().strip("'")
            track = int(row["track"])
            name = f"{genre}/{genre}.{track:05d}.wav"
            if name not in refs:
                continue
            start = float(row["start"])
            start_sample = math.floor(start * 22050.0 + 0.5)
            window_end = start_sample + 330750
            refs[name].append(
                f"{rel_event}:line={line_no}:start={row['start']}:window_end={window_end}"
            )

rows = []
with log_path.open("w") as log:
    log.write("status=OBSERVED\n")
    log.write(f"event_files={len(events)}\n")
    log.write(f"anomalies={len(anomalies)}\n")
    for name, logged_path in anomalies:
        wav = gtzan / name
        try:
            with wave.open(str(wav), "rb") as handle:
                sample_rate = handle.getframerate()
                channels = handle.getnchannels()
                sample_width = handle.getsampwidth()
                expected_frames = handle.getnframes()
                frame_bytes = channels * sample_width
                frames_read = 0
                while True:
                    block = handle.readframes(65536)
                    if not block:
                        break
                    if len(block) % frame_bytes:
                        raise RuntimeError(f"partial PCM frame for {name}")
                    frames_read += len(block) // frame_bytes
            if frames_read != expected_frames:
                raise RuntimeError(
                    f"truncated WAV for {name}: header={expected_frames} decoded={frames_read}"
                )
            decoded_samples = frames_read if channels == 1 else frames_read * channels
            decode_rc = 0
        except Exception as exc:
            decoded_samples = "DECODE_FAIL"
            decode_rc = 1
            decode_error = str(exc)
        seconds = (decoded_samples / 22050.0) if isinstance(decoded_samples, int) else "NOT_COMPUTED"
        fits = all(
            int(ref.rsplit("window_end=", 1)[1]) <= decoded_samples
            for ref in refs[name]
        ) if isinstance(decoded_samples, int) else False
        rows.append((name, decoded_samples, seconds, refs[name], fits))
        log.write(
            f"file={name}\treturncode={decode_rc}\tdecoded_samples={decoded_samples}"
            f"\tsample_rate={sample_rate if decode_rc == 0 else 'NOT_COMPUTED'}"
            f"\tchannels={channels if decode_rc == 0 else 'NOT_COMPUTED'}"
            f"\trows={len(refs[name])}\tfits={'yes' if fits else 'no'}\n"
        )
        if decode_rc != 0:
            log.write(f"decode_error={decode_error}\n")

with table_path.open("w", newline="") as handle:
    writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
    writer.writerow(["file", "decoded_samples", "seconds", "rows_using_it", "window_fits"])
    for name, decoded_samples, seconds, row_refs, fits in rows:
        writer.writerow([
            name,
            decoded_samples,
            f"{seconds:.6f}" if isinstance(seconds, float) else seconds,
            ";".join(row_refs) if row_refs else "NONE",
            "yes" if fits else "no",
        ])

if not all(row[4] for row in rows):
    raise SystemExit(2)
PY

sha256sum "$TABLE" "$LOG" > "$RESULT_DIR/SHA256SUMS"
{
  echo 'status=ESTABLISHED'
  echo "job_id=${SLURM_JOB_ID}"
  echo "node=${SLURMD_NODENAME:-unknown}"
  echo "partition=${SLURM_JOB_PARTITION}"
  echo "qos=${SLURM_JOB_QOS:-unknown}"
  echo 'prediction.I0-P2-followup=all 22 anomaly windows fit'
  echo 'result=all_windows_fit=yes'
  echo "table=$TABLE"
  echo "table_sha256=$(sha256sum "$TABLE" | cut -d' ' -f1)"
  echo "finished=$(date --iso-8601=seconds)"
} | tee "$RESULT_DIR/receipt.txt"
sha256sum "$RESULT_DIR/receipt.txt" >> "$RESULT_DIR/SHA256SUMS"
exit 0

# --- I0_CA_BUNDLE_FOLLOWS ---
