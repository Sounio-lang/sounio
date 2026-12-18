# Resident timing freeze

Pin Guard (the two existing vetoes) and Stress (H16K1 and H16K8) from
ea76a694b. Use the original runtime k parameter. Keep the same posterior
state inputs and scenario code. Replay the C crossings from the parent
receipt in matched order and separately exercise only the 486 prefixes
that made it past the existing two vetoes. Include a single active lane.
Time the 16-sample decision and the first 250 samples. Keep snapshots,
inputs, working state and output resident across replays. Restore the
same starting state by device copy outside kernel timing. Check outputs
against the independent integer oracle and verify rollbacks vs Fixed16.
Measure the original launch geometry and a larger tiled grid changing
addressing only. Separate preparation, report device timing, resource
limits and the scope of any occupancy estimate.
