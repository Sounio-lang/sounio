# kir 0-draft — Sounio kernel IR, textual form (unstable)

Status: **draft, unstable.** Nothing here is frozen; the version line is `kir 0-draft` and a reader must
refuse any other. Design: `claude/backlog/2026-12-02-adr-draft-sounio-kernel-ir.md` (founder decisions
1–29). This text form was reviewed adversarially before the first line of the parser (two independent
reviews, 2026-12-02); the changes they forced are recorded at the end.

Scope of the draft: the dialects `det` (f32) and `simt` (grid, `block_reduce`, `map`, `load`, `store`),
enough for `rmsnorm.kir`. Not yet in the grammar: `gather`, `scatter`, `block_argmax2`, f64, `cd`.
Before the format is frozen, each of those gets a stub that the parser must accept.

## Canonical-only text

A file is valid only in canonical form, so the sha256 of the file is the identity of the kernel that
receipts and proofs cite (no separate pretty-printer, no normalisation step):

- Printable ASCII only (bytes 0x20-0x7E) plus LF: no BOM, no other control byte, no byte above 0x7E.
  UTF-8 beyond ASCII is refused because Unicode admits several spellings of one name
  (normalisation forms, confusables), and the sha256 of the text must name exactly one kernel.
- LF line ends, final LF, no blank lines, no tabs, no trailing spaces.
- Tokens are separated by exactly one space.
- Indentation is two spaces per open `{`; a line that closes a block is `}` alone at the outer depth.
- No comments.

## Header

```
kir 0-draft
use det 0 f32=rne,daz,ftz_after_round nan=0x7fc00000
use simt 0
order canonical32 = strided 32 init=0x00000000 then bfly 16 8 4 2 1
```

- `use <dialect> <version> <attrs>`: every dialect used must be declared; an unknown dialect, version or
  attribute is a hard error. The `det` line **is** the numeric contract and must read exactly as above:
  binary32, round-to-nearest-even, subnormal inputs read as zero (sign kept), subnormal results flushed
  to zero after rounding (sign kept), and every NaN result is `0x7FC00000` (`Det.Binary32.canonNaN`).
  A backend whose instructions produce other NaN bits must canonicalise before any value leaves the
  kernel (stores), so the claim "bit-identical on every input" is well formed, NaN inputs included.
- `order <name> = strided L init=<bits> then bfly d1 … dk`: a named reduction order, spelled
  structurally; the name is only an alias inside this file. Meaning, for a reduction of `n` elements
  with step `s` and combine `c`: logical lane `ℓ ∈ [0, L)` starts at `init` and folds
  `acc ← s(e_i, acc)` over `i ≡ ℓ (mod L)`, `i < n`, in increasing `i`; then for each distance `d` in
  the listed order every lane does `acc ← c(acc, acc_partner)` with `partner = ℓ xor d`. The listed
  distances must be the powers of two below `L` in decreasing order (so every lane ends with the same
  value). `L` is a logical width: a wave64 machine runs two logical reductions per wavefront.
  `canonical32` is decision 16 of the ADR.

## Kernel

```
kernel <name> claim=det|plain {
  variant <v> <alt1> <alt2> …          static type parameter; one instantiation per alternative
  param <p> buf<T> [<e1>,<e2>] read|write
  param <p> u64 | f32
  abi <slot> … <slot>                  kernarg layout, one u64 per slot, in order
  requires <pred>                      launch precondition
  result counters <c> …
  grid <row> < <param> { … }
}
```

- `claim=det` is a **claim**, not an admission: whether a (backend, primitive) is admitted as `@Det`
  is decided by the evidence registry (decisions 21–24), keyed by the sha256 of this file. A
  primitive without proof + receipt on a backend downgrades the result to plain there.
- **Buffers have shapes** (`[ng,dim]`, row-major) and are indexed by their axes (`x [row,i]`), never
  by raw address arithmetic. A write-owned buffer is written only at the index of the current
  `(row, i)`; with the shape, injectivity holds by construction (decision 18).
- **`variant`** makes the element type a static parameter. `det.widen<bf16,f32>` is exact
  (`bits << 16`); `det.widen<f32,f32>` is the identity. A backend may emit both instantiations in one
  code object behind the ABI flag; the semantics is still two kernels.
- **`abi`** separates the binding from the semantics: `eps:lo32` reads the low 32 bits of the slot as
  f32 bits (the high 32 bits are ignored); `wfmt:nonzero=bf16` selects the `bf16` instantiation when the
  whole 64-bit slot is nonzero; `pad` is an unused slot.
- **`requires`** is a launch precondition (`<p> < <hex>`, `disjoint <a> <b>`), checked by the launcher
  identically for every backend; a failed check is a defined launch error with no write. A backend may
  also check it on the device, and must then exit with no write. A lowering may use a `requires` as a
  fact (e.g. `dim < 2^32` lets `cvt<u64,f32>` read the low word).
- **`guard`** is in-domain: when it is false the grid row does nothing (no write).
- **`result counters`** lists the counters the result carries (decision 25). `det_uncovered` is set by
  the runtime; this kernel has no device-side counter (NaN is canonicalised, not counted; every index is
  in bounds by shape + `requires`).

## Body

One statement per line, SSA with globally unique names, every value typed:
`%<name> <type> = <op> <operands>`. Operands are SSA values, parameters, axis variables or hex literals
(`0x3f800000` is f32 1.0; a literal's type is the operand type of the op). Regions are `{ … }`;
`yield` ends a reduction body. Scalar values in this draft are `f32`, `i32`, and `pred`; `u64` is
parameter-only. A `pred` is the result of a comparison and is consumed by `select`; its only values are
false and true.

| Op | Meaning |
|---|---|
| `simt.block_reduce<order> step=<op> combine=<op> i < <n> { …; yield a b }` | the order above, with step `acc ← step(a, b, acc)` |
| `simt.map i < <n> { … }` | for each `i < n`, the body (any assignment of `i` to lanes; the body has no cross-`i` effect) |
| `simt.load <buf> [<idx>]`, `simt.store <buf> [<idx>] <v>` | element access through the shape |
| `det.fma<f32>`, `det.add<f32>`, `det.mul<f32>`, `det.div<f32>`, `det.sqrt<f32>` | `Det.Binary32` (fma, add, mul) and RNE div / sqrt under the contract |
| `det.sub<f32>` | `Det.Binary32.sub` under the contract; every NaN result is `0x7FC00000` |
| `det.bitcast<f32,i32>`, `det.bitcast<i32,f32>` | exact payload-preserving reinterpretation of the 32 bits, with no NaN canonicalisation: a bitcast does not create an arithmetic f32 result, so canonicalisation remains at f32 arithmetic results and stores |
| `det.add<i32>`, `det.sub<i32>` | two's-complement wrapping 32-bit integer addition and subtraction |
| `det.ashr<i32>`, `det.shl<i32>` | i32 arithmetic right shift and left shift by a literal amount in `0..31`, with 32-bit wrapping |
| `det.cmp_le<f32>`, `det.cmp_ge<f32>`, `det.cmp_unordered<f32>` | f32 comparison with DAZ applied to both inputs, producing a `pred`; ordered comparisons are false for an unordered input |
| `det.select<f32>` | select the second operand when the first `pred` is true and the third when it is false; the selected f32 bits are returned unchanged |
| `det.cvt<u64,f32>` | RNE conversion |
| `det.widen<wfmt,f32>` | exact widening of the variant element |

## Changes forced by review (2026-12-02)

1. The order is spelled structurally (`strided … then bfly …`) and the reduction names its step and
   combine; `fma` is not a reduction op.
2. The numeric contract, including the NaN pattern, is in the header; values are typed; literals are bits.
3. `buf<f32|bf16 @flag>` (type depending on a runtime value) was replaced by a static `variant`.
4. Raw affine indices were replaced by shaped buffers; disjointness is a `requires`.
5. `requires` (launch precondition) is separate from `guard` (in-domain no-op); the gfx1201 high-word
   exits are `requires`, no longer a backend accident.
6. ABI separated from semantics; counters declared; per-dialect versions; canonical-only text for a
   stable hash; one term grammar (SSA lines + regions).
7. (2026-12-10) The det contract surface is explicit: integer/bitcast/comparison/select primitives are
   admitted, while derived functions such as `exp` are written from those primitives; the typed alphabet
   is narrowed to `f32`, `i32`, and `pred` for scalar SSA values.
