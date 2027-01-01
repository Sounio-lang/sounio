# GP2 transfer experiment

The [protocol](protocol.md) keeps the frozen control unchanged. Use the
existing native E2E control packages with inputs, expected, policy and
schedule.txt. Only the transfer conditions use the alternate bank and
lane generator. This directory does not contain participant time series.

## Reproduction

Use absolute paths and a private working directory. Here is this source
directory, arch89 and arch121 are the pristine native control package
directories named 89 and 121. Set DS000102_ROOT to the local S4 derivative
root. The ARM compiler is the pinned cross compiler from build_arm.sh.

```bash
mkdir native arm
(cd native && bash "$here/build.sh" x86)
(cd arm && MADAROS_BIN="$compiler" bash "$here/build.sh" arm)
bash "$here/prepare.sh" "$PWD/native" "$DS000102_ROOT"
work=$PWD
for c in {0..4}; do
    mkdir -p "control/$c"
    (
        cd "control/$c"
        cat "$arch89/inputs" "$arch89/expected" "$arch89/$c/fresh" |
            "$work/native/bank" 3>bank 4>eligibility 5>size >oracle.log
        grep '  bank$' "$arch89/$c/data.sha" | sha256sum -c -
        "$work/native/score" <bank >scores
    )
    for kind in novel bold; do
        (cd "$kind/$c" && bash "$here/reference.sh" "$work/native" "$arch89" "$c")
    done
done
for kind in novel bold; do
    bash "$here/package.sh" "$arch89" "$PWD/native" "$kind"
    bash "$here/package.sh" "$arch121" "$PWD/arm" "$kind"
done
python3 "$here/accuracy.py" control novel bold >accuracy.csv
```

Run each original control and each transfer archive in a separate empty
directory on the corresponding device. Execute
`bash scripts/native/e2e.sh >progress 2>errors` there. Transfer
packages add an SSE check to the bank step. Participant data and scores
remain private scratch artifacts. Collect with
`python3 "$here/timing.py" "$kind" "$arch" "$results/$kind/$arch"`
from each run directory after checking package manifests against the
staged originals. Run timing.py without arguments in the results root
to regenerate throughput.csv. Keep both devices for each workload.

The bank checks speculative rollback against the matched Fixed16 state
and tail except for the issued speculative prediction. The loss uses
that issued prediction. The GPU validates the full trace against the
native CPU bank under natural and forced routes. Neither I nor S changes
the predictor. Thus they have one common RMSE. Last predicts the initial
sample from the last state observation and then uses the previous sample.
For the real run the last state observation is the final Run 1 sample.
The helper scripts keep the controller and score computation native.
Python verifies input provenance, normalizes the real series and performs
offline analysis. The rounded fixture is shared by both architectures.
