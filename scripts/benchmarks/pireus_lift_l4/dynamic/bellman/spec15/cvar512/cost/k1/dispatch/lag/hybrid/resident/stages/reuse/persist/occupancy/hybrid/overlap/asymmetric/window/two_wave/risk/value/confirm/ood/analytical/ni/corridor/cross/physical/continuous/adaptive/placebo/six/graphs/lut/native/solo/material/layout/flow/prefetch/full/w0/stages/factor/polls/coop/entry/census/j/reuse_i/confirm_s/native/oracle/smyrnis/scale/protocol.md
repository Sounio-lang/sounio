# Fast-state scaling replay

Freeze the four-region GP2 quarter-gain trajectory. Replay 8-step
windows of the unscaled fast controller after the 16-step prefix.
Use 4096 banks per batch. Four channels use a participant's four actual
ROI streams. For 8 through 64 channels concatenate groups of four from
different people, for systems testing only. Keep every layout on the
same schedule. No claim of new ROIs or independent participants.

A direct i64 triplets. B linear sum/difference on pairs, 12 i64 per
group of four. C signed PIREUS dyads, 16 i64 per group. D same with
checked i32 storage and widened arithmetic. E C with an eight-step
inverse log (previous velocity, EMA increment as two i32 per channel
per step). Invert the fast recurrence via f_old=f_new-v_new-v_old.
Checkpoint A-D with a device snapshot. E logs during update. Maintain
a synchronized epoch for the batch. Recover a single rotating channel
per bank without reverting other updates. Test all channel indices.
Compare full physical states against CPU, require nontrivial source
response under +512 at window start and bitwise unchanged foreign states.

Use CUDA events on resident buffers, no transfers or JIT in timings.
Report medians over 15 rotated rounds, 3 warmups. Separate checkpoint,
8-step advance, recovery-ready throughput (checkpoint plus advance),
one-channel rollback for all 4096 banks and a single bank. Include
8-step history maintenance in E advance. Also time E without logging
to estimate incremental logging cost. Memory counts payload only,
excluding common drive, caps, batch index, audit and dispatch storage.
