# HR11.2 · Information contracts on i64 functions

The first parameter is the state to recover. The sole observable is the
return value. A second parameter, when present, ranges independently over
all words. Retaining it changes the question the compiler must answer.

```sio
@information_preserving
fn restore(s: i64, x: i64) -> i64 { (s ^ x) ^ x }

@information_preserving(given = pad)
fn mask(s: i64, pad: i64) -> i64 { s ^ pad }

@information_erasing
fn clear(s: i64) -> i64 { s ^ s }
```

| Contract | Obligation on f |
| --- | --- |
| preserving | Equal outputs imply equal states even when the side words differ. |
| preserving given x | For every fixed x, equal outputs imply equal states. |
| erasing | Some fixed x and two distinct states give equal outputs. |

For a unary function, omit x. Erasing describes loss of **at least one**
distinction. For example, `s & x` loses all state bits at x = 0 and preserves
all of them at x = −1. The contract says nothing about secure deletion,
other copies, energy dissipation or physical reversibility.

## Compiler behavior

Place one contract on an ordinary top-level function. Use one or two
distinct parameters and an explicit return type, all spelled `i64`.
The body must be one expression of depth at most 32 (root at zero)
built from those parameters, integer literals, parentheses, `^`, `&`
and `|`. A generic declaration or an explicit effect list is unsupported.
The parser checks the declaration before dead-code elimination, including
in imported modules. It consumes the annotation without changing the
function ABI or emitting an inverse. Normal type checking still applies.

| Diagnostic | Meaning |
| --- | --- |
| E429 | Invalid signature, attribute or side name. Incomplete syntax can fail earlier in preflight. |
| E430 | Outside the supported expression fragment. No information verdict. |
| E431 | Different states collide with the same side word. |
| E432 | Erasure claimed for a function injective at every fixed side word. |
| E433 | Recovery needs the second word. |

For example, removing `(given = pad)` from `mask` yields E433. The compiler
prints `collision (state,side)=(0,0) and (-1,-1) -> 0`. For unary functions
the displayed side is a dummy zero. Diagnostics use signed decimal words.

## Why four evaluations suffice

Each output bit depends only on the corresponding input bits and the bit
of each literal at that position. The checker applies the expression at
all four combinations of zero and all ones. For each uniform side x,
`~(f(0,x) ^ f(-1,x))` selects exactly the lanes that ignore the state.
A nonzero mask itself collides with state zero. If both masks vanish,
the function is XOR with the zero image for each fixed side. The state
can be recovered from the output alone exactly when both zero images
coincide. Otherwise their XOR supplies a collision across side words.

The [Lean proof](../../formal/SCInformationContract.lean) establishes these
claims for an abstract expression tree with 64-bit literals. Parsing, name
binding and machine-code generation remain outside that proof. The
[HR11.1 trace analyzer](ir-information.md) remains available separately.
Its modular arithmetic assumption does not justify accepting checked
signed arithmetic in a declaration.

## Reproduce

Use a rebuilt Madaros ELF and the repository Lean toolchain.

```bash
MADAROS_RAW_BIN=/absolute/path/to/madaros bash scripts/ci/hr112_contracts_gate.sh
```

The gate checks the [example](../../tests/fixtures/hr112/contracts.sio)
through the resolver and exercises check, compile, --native-v2-compile and
build directly. It executes positive binaries, checks that failed compiles
produce no binary, replays collision witnesses, compares 16 expression
families with exhaustive three-bit enumeration and audits six Lean theorems.
