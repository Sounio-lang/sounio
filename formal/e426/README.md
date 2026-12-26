# E426 optional-reference replay

Run from the repository root on Linux x86-64 with Bash, GNU coreutils, Python
3.10+ and Lean 4.33.0 via elan. Use a temporary directory that allows native
execution. Set SOUC_BIN to a current-source Madaros to reuse a build.
Otherwise the script builds one for the live checks. Standalone native
and trace modes can still use the repository prebuilt.

## Certify one source file

    export SOUC_BIN="$(mktemp -d)/madaros"
    bash scripts/ci/build_modular_madaros.sh "$SOUC_BIN"
    replay=formal/e426/runtimeop/replay.sh
    src=formal/e426/multioption/panel/c24.sio
    out="$(mktemp -d)/case.lean"
    bash "$replay" live "$src" "$out"
    bash "$replay" verify "$src" "$out"

Both commands check the current source. The optional output of live is a
Lean module containing the input digest, decimal streams and proofs.
Verify regenerates that module and requires byte equality before checking
the regenerated module. It never executes a supplied file. Editing even a
comment in the entry file changes the digest. The digest identifies only
that file. Imported dependencies are reloaded during each check. The source
spelling and working directory are preserved for imports. With SOUC_BIN
set, run `bash formal/e426/runtimeop/test_live.sh` for symlink, working
directory and modified-certificate regressions.

The driver requires exactly one supported client, one complete packet and
either success or the single corresponding E091. A verified rejection is
a successful replay. The verdict theorem for c24 proves existence of an
escaping world. The one for c54 rules out all such worlds. These commands
also work on new sources without the panel or its labels.

## Replay the full experiment

    bash formal/e426/runtimeop/replay.sh

The optional modes isolate failures.

| Mode | What runs |
| --- | --- |
| producer | Check legacy packet digest, CLI, diagnostics and cache controls |
| kernel | Capture fresh units, rebuild the Lean model and prove the first exit and reference of each generated trial |
| native | Compile and run 497 comparisons, then check 115 unchanged-client cases and six negative controls |
| trace | Instrument each distinct probe with an IO marker at its actual return and check the marker and result |

The 55 panel IDs represent 50 different input texts. The 497 trials include
11 concrete counterexamples, 146 individual exits, 332 binary guard assignments
and eight additional alias controls. These sets overlap. They generate **328
distinct probe sources**. The trace joins each probe digest back to every case
that uses it. The guard sweep reaches 146 of 154 indexed exits, or 136 of 144
after deduplicating inputs. The sweep covers the tested binary classes only.

## What the checks establish

The panel contains closed Sounio controls and restricted projections. Its
original main functions are placeholders. The generated driver initializes
objects from a matrix and calls the same selector in the original argument
order. The observer checks the address or absence before the client frame
ends. It never follows a reference after that frame expires. A second function
returns the index of the first enabled arm. Success is process exit 40 plus
that index. Direct traces independently distinguish equal outcomes in c40 and
c70. In c24, flags zero and one at distinct addresses select the local copy.
Passing the same object twice excludes that outcome.

The live driver invokes Madaros twice per source. The first check exports
E426AST and E426OP2. The second uses the packet-only interface. The driver
requires identical packets and verdicts and passes their decimal words to
Lean. The kernel decodes the projection and checks the packet against it.
The 497 trials import the generated LiveUnits module. The archived
multioption/Instances.lean is never read. The separate producer regression
retains a digest of the original numeric packet vectors.

### E426AST version 1 and the trust boundary

A name is a byte count followed by bytes. Zero ends each list of named
entries. A declaration carries its signature ID, span, name and parameter
names with their reference types. The stream contains, in order,

1. Version, caller module ID plus one, caller declaration and record layout.
2. Optional local name, record type and initializer triples (destination,
   source object, source field). An empty name means no copy.
3. Resolved signature ID, defining module ID plus one, resolved site span,
   target spelling, call span and actuals with a borrow bit.
4. Selected declaration and ordered exits. Each exit contains a zero-test
   object and field, payload position and payload. Payload tags 0, 1 and 2
   encode absence, a named immutable i64 global and a field reference.
   An empty test name marks the final default.

The checker exports these facts while walking the resolved syntax. Its
grammar admits only i64 fields and immutable i64 global payloads. Lean
checks the module, signature, call site, names, argument bindings, copy
shape, guard correlations, first exits, lifetime substitution, diagnostic
and entire packet. Live.sound connects the result to the object semantics.
Live.unique proves packet and verdict uniqueness for a fixed projection.
Neither theorem verifies the parser, the extraction of this restricted
projection, the native backend or the authenticity of an arbitrary pair
of streams. Fresh replay supplies the source anchor. The independent
native observations cover the concrete trials only.

The manifests pin all supplied panel texts, oracle data, and digests of the
generated cases and Lean trials. Keep these inputs fixed when testing a new
compiler. To inspect an individual generated source, run the following from
formal/e426/runtimeop with a zero-based case number.

    python3 -B -c 'import plan; print(plan.emit(list(plan.cases())[81]))'

## Check the diagnostic producer

Use the following regression for the original packet format and CLI behavior.

    export SOUC_BIN="$(mktemp -d)/madaros"
    bash scripts/ci/build_modular_madaros.sh "$SOUC_BIN"
    bash formal/e426/runtimeop/replay.sh producer

For one packet, run the following command. Expect exit status 1 and E091.
Replace c24 with c54 to see the same selector with an unreachable local arm.

    "$SOUC_BIN" --check formal/e426/multioption/panel/c24.sio --emit-e426-returns

The flag only controls output. Normal checking rejects a reachable local
reference with E091. E426OP2 identifies the replay format. Diagnostic E426
remains reserved for persistent services.

The producer recognizes one direct same-module call between functions
returning `Option<&i64>`, with one to eight shared references to one record
of i64 fields. The caller may copy its first argument field by field in
declaration order. The selector tests up to 32 fields for equality to zero
before a default exit. Results are None, a borrowed field or a reference to
an immutable i64 global. Passing the copy preserves the first argument's
field values but gives the copy a separate lifetime. A repeated test of the
same field on the same value source cannot win after its first occurrence.

Only complete packets of at most 4096 words with the selector declared before
the client are printed. The headers use actual signature IDs. The paired
export additionally limits projections to 16,384 words. The kernel gate
also shifts both signature IDs in a fresh probe and tests packet swaps,
truncation, extra words and altered module, signature and verdict data. A missing packet
provides no safety evidence. Other shapes remain subject to ordinary checking.

The module typecheck cache stores clean verdicts without packets and omits
global mutability from its key. Modules declaring candidate functions are
rechecked even on warm runs. The producer gate verifies that a separate
helper module still hits the cache.
