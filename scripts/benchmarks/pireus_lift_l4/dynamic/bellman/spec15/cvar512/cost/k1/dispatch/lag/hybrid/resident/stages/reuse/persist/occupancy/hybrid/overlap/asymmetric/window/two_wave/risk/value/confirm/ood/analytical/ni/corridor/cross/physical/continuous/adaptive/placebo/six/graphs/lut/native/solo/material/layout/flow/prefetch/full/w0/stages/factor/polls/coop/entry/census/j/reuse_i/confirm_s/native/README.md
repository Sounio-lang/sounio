# GP2 W0 native StartD

Use the frozen confirm_s build and its five input directories. The deployment
host probes the compute capability of CUDA visible device zero during
graph setup. With the default `auto` policy, sm_89 tries Final (S)
and falls back to Initial (I) if the module or dyn symbol is unavailable.
Other SMs and failed probes select I conservatively. The capability
identifies an SM family, so this policy also covers untested sm_89 boards.
Pass `i` or `s` as the second argument of build.sh to require exactly
one worker in deploy. The mirror always requires both arms and ignores
the deployment override. Run `bash "$here/select.sh"` for the CPU-only
driver stub checks, including missing modules, probe failure and strict
overrides. No GPU timing comes from that stub.

The previously published W0 harness
and its input digest stay intact.

The compiler surface is `--emit-gp2-startd`, with `--fallback-i` and
`--control-250` selecting the cooperative entry and the audit stride.
The bootstrap ELF predates those flags. Like GP2 Warp, emit.sh compiles
the actual emitter through a small Sounio main. The 16 and 250 PTX files
for both paths must match the archived source bytes before retargeting.
Keep ptxas 12.9 on PATH for all four workers and their companions.

Run each stage in an empty directory. Use absolute paths for variables.

```bash
(cd "$host" && bash "$here/build.sh" "$frozen")
(cd "$ptx" && bash "$here/prepare.sh" "$frozen")
(cd "$run" && bash "$here/assemble.sh" "$arch" "$ptx" "$frozen" 2>assembly.txt)
cd "$run"
cp "$frozen"/{inputs,expected,policy,schedule.txt,oracle} .
cp "$host/mirror" confirm
cp "$host"/{loader,deploy} .
cp -r "$data"/{0..4} .
sha256sum inputs expected policy schedule.txt oracle confirm >frozen.sha
bash "$here/loader.sh"
bash "$here/job.sh"
```

Use arch 86, 89 or 121. The example above targets Linux x86-64 hosts.
The 86 assembly lowers the PTX target directive only. The 121 assembly
uses the same virtual instructions as 89. For ARM64 the pinned compiler
cannot lower this whole host. Its indirect call emitter handles the first
eight register arguments and the CUDA launch has eleven. The separate
ARM64 Driver API port uses the same device modules. Build both the
standalone oracle and this host locally on ARM64 using the CUDA headers
and regenerate frozen.sha before submission.

```bash
g++ -O3 -std=c++17 -I. w0.cpp -o oracle
g++ -O3 -std=c++17 -Wall -Werror=return-type -I. "$here/arm.cpp" -lcuda -ldl -o confirm
```

Each panel directory starts with fresh, size, cohort, data.sha and
panel.sha from the confirmation. Use a disposable copy. job.sh checks
the generated lane maps against the frozen digests, runs all five modes
and removes the regenerated ids and bank files after each pass.
For a single deployment run pipe size, groups, bank and ids in that order
into deploy before compression. The mirrored run also reads cohort.

For collection, put the original seeds.csv in each numbered directory,
then run `python3 -B "$here/analyze.py" "$original" "NVIDIA L4"` or
substitute the exact device name. Raw logs are validated before reduction.
To replay in a per-GPU receipt directory, run the same command without
arguments and verify replay.sha. Each paired.npy holds 192 sequences
by three metrics (wall, D → D, D → B) by 17 columns (batch count and
16 integer nanosecond totals in layout then slot order).
