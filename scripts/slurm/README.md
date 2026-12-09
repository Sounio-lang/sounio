# Canonical Slurm job templates

These templates are the validated Gen2 and CHECKS jobs for the single merge
lane. They fetch the requested commit on the Slurm node, use node-local
scratch under `/tmp`, and write artifacts under `/orangefs/training`.
The `/var/lib/cephfs-slurm` path is a controller-side source location, never
a path used inside a submitted job.

Instantiate both jobs by replacing only the commit and output directory:

```bash
commit=<40-hex-commit>
output_dir=/orangefs/training/claude/train/integrator
sed -e "s/@COMMIT@/$commit/g" -e "s#@OUTPUT_DIR@#$output_dir#g" \
  scripts/slurm/gen2.sbatch.in > "$output_dir/gen2-$commit.sbatch"
sed -e "s/@COMMIT@/$commit/g" -e "s#@OUTPUT_DIR@#$output_dir#g" \
  scripts/slurm/checks.sbatch.in > "$output_dir/checks-$commit.sbatch"
```

Agents change only the commit. Do not alter the node placement, resource
limits, environment reset sequence, commands, test list, or timeout policy.
Any other change requires a new founder/coordinator decision and validation.
