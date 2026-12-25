# Bootstrap root S: the Sporos interpreter

The stage-1 interpreter of bootstrap root A (design decisions 24, 31–39):
a static Linux x86-64 ELF, written by hand byte by byte in format A, like
`seed-a`. No assembler, compiler or third-party code produces it.

| File | What it is |
|---|---|
| `sporos-stage0.hex` | Source of record: the annotated listing, in format A. Stage 0 is the loader: `open(argv[1])`, `mmap`, read-all with `mremap` growth, write to stdout. Exit 0/1/2. |
| `sporos-stage0` | The committed binary: exactly the bytes the listing describes (assembled by `seed-a` on the Linux gate; see below). |
| `sporos.hex` | Later slices: checker, dispatch table, handlers. One file per slice, same discipline. |
| `l1-0.sexp` | Source of record of L1₀, the seed assembler of stage 2, written in its own S-expression language (spec: `formal/Sporos/Asm.lean`). |
| `l1-0.hex` | Its bytecode, `Prog.enc (asm l1-0.sexp)`, as an annotated format-A listing written by `sporos-asm --listing`; `seed-a` turns it into the `SPR1` file. Gate: `bootstrap/model/l1_0_diff.sh`. |
| `l1.sexp` | Typed L1 assembler, written in L1₀. It checks the units and lower-bound provenance labels of `formal/Sporos/Asm1.lean` and emits SPR1 with the annotations erased. |

## Verify L1

Run `python3 bootstrap/model/l1_diff.py` from the repository root. It builds the
Lean oracle and kernel-checks `Asm1Examples.lean`, including the raw bytecode
signature witness W10. The gate reconstructs L1₀ from its shipped listing with
`seed-a`, assembles L1 on `sporos_vm`, and checks the L1 image with
`spr1_check`. Source witnesses must match the oracle's SPR1 bytes on
acceptance or exit 1 with empty output on refusal. The final comparison is
between L1 assembled by L1₀ and L1 assembled by that first L1 image.

The self-hosted assembler keeps the L1₀ emitter and records the instruction
ranges for conditionals and loops alongside the emitted code. The type checker
uses these ranges to finish each loop's analysis before checking its successor.
The normal form of dimension exponents uses signed integers with 32-bit limbs.
The gate gives evidence for the tested texts and the self-recompilation.

## Verify L2

Run `MSIZE=268435456 bash bootstrap/model/l2_diff.sh --no-lean-single`
on Linux x86-64 for the complete gate using independent fixture expectations.
The gate rebuilds L1 from the shipped L1₀ listing, assembles
`bootstrap/roots/sporos/l2.sexp` with L1, and checks its SPR1 image with
`spr1_check`. It reports `L2_NATIVE_PASS` after checking the exact ELF
digests, native execution and refusals. Madaros compiles the Sounio verifier.
A C++23 twin repeats each observation and the gate compares both transcripts.
The ordered fixtures in `bootstrap/model/l2-corpus/cases.tsv` record the
case ID, group, operation, input, exit, stdout and stderr digests, product,
arguments, initial and final files, and environment. Content addresses in
`inputs.tar.gz` identify source and fixture bytes. The expectations come
from a passing run of the independently encoded ELF fixtures at
`2f365b940d8b827d71dde43e01dcdf7281a951e3`.
Omit `--no-lean-single` to also compare the historical fixtures with the
pinned `lean_single` seed.

Run `MSIZE=268435456 bash bootstrap/model/l2_diff.sh --return-only`
to check the explicit-return fixtures independently of the `lean_single`
seed. This mode checks refusals, exact ELF bytes, and native exit status
and output against the fixture expectations.

Run `MSIZE=268435456 bash bootstrap/model/l2_diff.sh --code-capacity-only`
to compare the ELF just inside the 32 MiB code limit byte for byte, execute
it, and verify that a program just beyond the limit is refused.

### Verify the whole-source bootstrap

Prepare an input packet from the repository root, then run the verification
on a Linux x86-64 CPU worker with the packet staged in worker-local scratch.
Both paths below must be new directories.

```sh
MSIZE=268435456 bash bootstrap/model/l2_ddc.sh prepare /path/to/packet
bash /path/to/packet/l2_ddc.sh verify /path/to/packet /path/to/results
```

Preparation checks the L1 fixed point and validates the L2 SPR1 image.
The current compiler imports four modules. To compile them from the
single-unit L2 language, the gate first builds the last standalone
frontend twice from source. Reproduce the pinned input with

```sh
git show 7fb5dca1eb8c528c31e0e40cd84e4a8d8ea3a03d:self-hosted/compiler/lean_single.sio | gzip -n -9 > bootstrap/model/l2-corpus/standalone.sio.gz
```

The two L2 outputs must agree and reproduce the historical seed digest
by self-compilation. The L2-built frontend then compiles the full live
source twice for byte equality. The packet hashes the frontend source,
its executable and each imported module. Each live build must report
the same import list. No historical executable is needed.

The reference seed defaults to `bin/souc-lean-single-x86_64`. An archived seed can be
supplied with `--seed` and `--seed-receipt`. Verification compiles the
same source with the reference seed and the independently built live compiler, compares
the results byte for byte, then repeats through generation 7. The gate
records function intervals from `--debug-fn-map` and checks that enabling
the map leaves the ELF bytes unchanged. It writes `receipt.json` and
`function-intervals.tsv` to the results directory. The independent
`l2_diff.sh --no-lean-single` gate covers the L2 language corpus.

### Supported source

L2 collects global declarations and helper signatures before emitting function
bodies. A helper can access globals declared later in the file. Global storage
and initializers follow declaration order. The file ends with
`fn main() -> i64 { ... }`. A scalar global has the form
`var NAME: i64 = value` and can be read or assigned from any function. An array global has the form
`var NAME: [i8; N] = [value; M]` or uses `i64` elements. Both lengths must
be positive. A zero initializer may use any `M` up to `N`. Other values
require `M = N`. Initializer values support signed integer literals and
checked addition and subtraction of literals.

The compiler supports up to 1024 globals and 1 GiB of storage. The ELF
maps a separate writable, zero-filled segment with zero file bytes and
fills nonzero initializers at entry. Global arrays support indexed reads
and assignments. An index can end with `as usize`, as in
`NAME[(base + i) as usize]`. The native code checks bounds before reading
an element or evaluating the right side of an indexed assignment. Byte
reads sign-extend to `i64`. Byte assignments require a value from -128
through 127. A failed check exits with status 1.

A local array has the same `[i8; N]` or `[i64; N]` type and repeated
initializer syntax. Each call owns its local arrays, which live on the stack
until their scope ends. An indexed assignment requires a `var` binding.
Scalar locals and arrays share a 1 MiB limit on live stack storage per
function.

`write_file(path, buffer, count)` requires `IO`. It takes a string path, a
named `i8` array and an integer count, then creates or truncates the file
and writes that many bytes. It checks the count and rejects paths with
embedded zero bytes before opening the file. The result is the number of
bytes requested on success or a negative errno on failure.

`file_size(path)` requires `IO`. It accepts a string or a named `i8`
array containing a NUL-terminated Linux path. It returns the signed
64-bit size in bytes, or `-1` for directories, invalid paths and lookup
failures. Array scanning is bounded by the buffer and the Linux path limit.

`read_file(path)` requires `IO` and accepts the same path types. It reads
through EOF and returns a length-prefixed string with the original bytes.
An invalid path or failed open yields an empty string. A read error returns
the bytes already read. An allocation failure or a file too large for the
string length field exits with status 42.

A string can be indexed with `s[i]` or `s[i as usize]`. Like
`str_char_at(s, i)`, it uses a zero-based byte index and sign-extends the
byte to `i64`. A negative index or an index at or beyond the byte length
exits with status 1.

`arg_count()` returns the number of arguments excluding the executable.
`get_arg(i)` returns the zero-based argument as a string, or the empty
string for an out-of-range index. Argument bytes are preserved verbatim.

A helper takes zero to 32 comma-separated parameters of type `i64`, `f64`, `bool`, or `string`.
A helper with `-> i64`, `-> f64`, or `-> bool` supplies a value through a final expression or
explicit `return`. A terminal `if` needs no trailing value when every arm
returns and a final `else` covers the remaining path. Boolean helper results are normalized to 0 or 1 and
are available in conditions, boolean arguments, and boolean result expressions.
A boolean argument is evaluated with the same comparison and short-circuit
rules as a condition. A helper
without a return type runs for its effects
and is called as a statement. It may fall through its body or use bare
`return`, including inside a loop. A return inside a loop in a value-returning
function still leaves a possible fallthrough path that requires a value.
String values can come from literals, parameters, bindings, or a conditional
whose branches both produce strings. Use `str_len(s)` to count its bytes and
`str_char_at(s, i)` to read a
sign-extended byte. A negative index or an index at or beyond the length
exits with status 1. The byte count includes embedded zero bytes.

An optional `with` clause accepts `Mut`, `Panic`, `IO`, and `Div`. An explicit
clause must cover global writes (`Mut`), output with `print`, `print_int`, and `print_char` (`IO`), and the effects of every
called helper. L2 propagates effects through unannotated callers until they
stabilize across the call graph. `Panic` and `Div` enter this check through
explicit clauses. Native arithmetic and bounds checks still apply at runtime.
The statement `print(s)` writes a string value to stdout without adding a newline. String literals accept `\n`, `\r`, `\t`, `\0`, `\"`, `\\`, and `\xHH` escapes. The native write loop retries interrupted writes
and advances the buffer after a partial write. The statement `print_int(x)`
writes the signed decimal representation of an `i64`. The statement
`print_char(x)` writes its low byte, including zero or a byte above 127.
Both statements write only the requested bytes.
A declaration uses `let` for an
immutable local or `var` for a mutable local, with an optional `: i64`, `: f64`, `: bool`, or `: string`
annotation and a required initializer. An assignment has the form
`name = expression` and targets a visible `var`. A `while` body may contain
assignments, nested loops, conditional commands, `break`, `continue`,
and `return`. A conditional command `if condition { ... }` can also appear
directly in a function body. It executes its
block when the signed comparison is true. An `else if` chain tests signed
comparisons in order and executes the first matching block. An optional
final `else` executes if every comparison is false. The command has no
expression result. In a function body, the first item of the first arm
distinguishes the command form from a value-producing expression. Command
blocks support declarations, assignments, calls, nested control flow, and
`return`. Calls used as commands discard any result. A semicolon or a
newline before the next statement also separates a call command from the
expression that supplies a function's result. `break` and `continue` require an enclosing loop.
`break` exits the innermost enclosing loop and `continue` returns to its
condition, including when either appears inside a conditional block.
Declarations, assignments,
`break`, `continue` and `return` end with a semicolon or line break.
A statement in a loop and a `return` in a function body can also end
immediately before the closing brace. In a command block, a call or an
assignment can be followed by a whitespace-separated command on the same line. The closing brace
ends the loop and can be followed by a semicolon. Tokens may be separated
by ASCII space, tab, CR or LF. A `//` comment between tokens runs to the next
CR, LF or end of input. Block comments use `/* ... */`, may nest, and must
close before end of input. A line break inside a block comment, or at the
end of a line comment, can separate statements. The loop and expression
grammar is:

```text
loop        = "while" condition "{" loop_item* "}" [";"]
loop_item   = declaration | assignment | loop | loop_if | "break" | "continue" | return_stmt
loop_if     = "if" condition "{" loop_item* "}"
              ("else" "if" condition "{" loop_item* "}")*
              ["else" "{" loop_item* "}"] [";"]
return_stmt = "return" [expression | condition]
expression = bit_xor ("|" bit_xor)*
bit_xor    = bit_and ("^" bit_and)*
bit_and    = shift ("&" shift)*
shift      = additive (("<<" | ">>") additive)*
additive   = product (("+" | "-") product)*
product    = cast (("*" | "/" | "%") cast)*
cast       = unary ("as" "i64")*
unary      = "-" unary | primary
primary     = decimal | binary | octal | hexadecimal | identifier | call
              | identifier index | "(" expression ")" | conditional
index       = "[" expression ["as" "usize"] "]"
call        = identifier "(" [expression ("," expression)*] ")"
conditional = "if" condition "{" expression "}" "else" ("{" expression "}" | conditional)
condition   = conjunction ("||" conjunction)*
conjunction = test ("&&" test)*
test        = expression comparison expression | bool_operand [("==" | "!=") bool_operand]
bool_operand = "!"* ("true" | "false" | bool_call | bool_name | "(" condition ")")
bool_call   = call
comparison  = "==" | "!=" | "<" | "<=" | ">" | ">="
decimal     = [0-9] ("_"? [0-9])*
binary      = ("0b" | "0B") [01] ("_"? [01])*
octal       = ("0o" | "0O") [0-7] ("_"? [0-7])*
hexadecimal = ("0x" | "0X") hex_digit ("_"? hex_digit)*
hex_digit   = [0-9A-Fa-f]
identifier  = [A-Za-z_][A-Za-z_0-9]*
```

A binding becomes visible after its initializer and remains visible through
the end of its block. Leaving a block releases its stack slots. A loop
transfer releases only slots created since entry to the target loop body.
Later bindings of the same
name shadow earlier ones and can shadow parameters. A shadowing `let`
also hides an earlier `var` from assignment. Locals and parameters belong
to their own function. L2 reads all helper signatures before emitting bodies.
A call can target any helper, including itself or one defined later, and
requires the declared number of arguments. The opening parenthesis must
follow the name on the same line. Arguments are evaluated left to
right and passed in one stack slot each. The compiler supports
2,048 helpers, 256 bindings per function, and 64-byte identifiers. Decimal
integer literals range from zero through `i64::MAX`. Binary, octal, and
hexadecimal literals can spell any 64-bit pattern, interpreted as a signed
`i64`. One underscore may separate any two consecutive digits in the
literal's base. A literal directly after unary minus is a magnitude
limited to 2⁶³, allowing `-9223372036854775808` and
`-0x8000_0000_0000_0000`.
Unary minus binds more tightly than multiplication, division and remainder.
Binary operators are left associative within their precedence level.
The bitwise operators `&`, `^`, and `|` operate on all 64 bits, in that
order of precedence, below arithmetic and above comparisons.
Shifts bind between arithmetic and bitwise AND. Left shift retains the
low 64 bits, and signed right shift preserves the sign bit. L2 exits with
status 1 on a shift count outside 0 through 63. The `as i64` cast can
follow an operand on the same line. It preserves the value of an integer
operand, including an already sign-extended byte load. On a boolean source,
`as i64` yields 0 for false and 1 for true. The `as i8` cast keeps
the low byte and sign-extends it back to the stack width.
Fixed-point decimal `f64` literals have a decimal point followed by one to
18 digits. Decimal literals are rounded to IEEE 754 binary64 with ties to
even. `f64` operands support `+`, `-`, `*`, `/`, unary minus, and the same
six comparisons as integers. Operations and comparisons require operands
of the same type. With an unordered operand, only `!=` is true.
`as f64` converts a signed integer to binary64 with nearest-even rounding.
On a binary64 operand it preserves the value. `f64_to_bits(x)` returns the
binary64 bit pattern as an `i64`, including the sign of zero.
Signed division truncates toward zero. A nonzero remainder has the sign
of the dividend. Division and remainder check for a zero divisor and for
the pair `i64::MIN` and `-1` before executing the native instruction.
L2 checks a zero divisor at runtime, including a literal zero. The gate
also records that `lean_single` rejects a bare literal zero during compilation.
Arithmetic executes with signed 64-bit overflow checks. The freestanding
Linux x86-64 ELF exits with the low byte of the result, or exits 1 and
writes the operator-specific diagnostic to stderr on overflow or division
or remainder by zero. Syntax errors
and capacity limits exit 1 during compilation with empty stdout. Every arm of
a conditional and every loop body are checked during compilation. A conditional
expression can chain `else if` clauses and requires a final braced `else`.
Conditions and boolean results can join comparisons, boolean literals,
and boolean helper calls with `&&` and `||`. Both operands of boolean equality
(`==`) and inequality (`!=`) may be boolean literals, locals, parameters,
helper calls, or groups, optionally negated by `!`. Negation binds before comparison, then `&&` and
`||`. All operands are checked during compilation. At runtime `&&` and `||`
short-circuit, and operands are evaluated from left to right. Parentheses
group a boolean or numeric expression. A leading `!` can negate a boolean group.
The native ELF compares signed operands, runs only the selected conditional arm and
re-evaluates each loop condition before every iteration. L2 supports a
combined depth of 256 for nested parentheses, unary minus, conditionals, loops,
and argument expressions, a 4 MiB source buffer and a 32 MiB program code buffer. Global storage
starts at `0x500000` or the first page after the executable segment, whichever
address is higher. Each
`else if` counts as another conditional level in that budget.

The gate preserves the published digests of the original 100 ELFs for inputs
`00` through `99` and the expression, binding, conditional, function, parameter,
mutable-local, loop, negation, division/remainder, loop-control, return, and
single-arm loop conditional, loop `else`, loop `else if`, and expression
`else if` corpora and the hexadecimal, binary, octal, and separated decimal
literal corpora, as well as the line comment, block comment, and conjunction
corpora, as well as the global array, initializer, indexed store, and
unit helper corpora, plus the bitwise expression, body conditional, shift,
boolean, scoped local, print and negation, forward-call, boolean comparison, string parameter, helper capacity, parameter capacity, f64, boolean parameter, integer output, boolean local, grouped boolean, byte output, assignment syntax, forward global, discarded call, string output, local array, radix bit pattern, adjacent call, binary64 conversion, boolean cast, string value, and file output corpora.
It compares both emissions for acceptance cases with independent ELF bytes
derived from hand-written postfix instructions. It also compares native exit status
and output, including overflow diagnostics, against fixture expectations.
In differential mode, it also compares the historical cases with the committed
`bin/souc-lean-single-x86_64` seed after checking its SHA-256 receipt. The
refusal cases exercise shared errors and the L2 grammar and capacity limits.
For example, L2 requires a statement separator between `continue` and a
following assignment on the same line, which the pinned `lean_single`
accepts without a separator.

## Decisions → bytes

- 24: hand-written hex, format A. This directory.
- 31: the checker runs inside the interpreter (slice 2: `sporos.hex`).
- 32: binary bytecode, one opcode byte + fixed immediates (`formal/Sporos/Bytecode.lean`).
- 33: program by file (`argv[1]`, `open`), input by stdin. Stage 0 opens the file; later slices read stdin into the input buffer.
- 34: one Hoare triple per handler, over symbolic x86 state. Triples live in `formal/Bootstrap/SporosX*.lean` and follow the `seed-a` pattern (`entryCheck`/`iterCheck`/`decide`); they need instruction semantics over `X86Env` memory (queued behind `formal/Bootstrap/X86Env.lean` "Next"), so stage 0 ships with the differential story first.
- 35: no fixed ceiling. Stage 0 already grows with `mremap` (double on full); `ENOMEM` exits 2 and writes nothing more.
- 38: dispatch through a 256-entry jump table with one indirect jump (slice 2; needs `X86Min.jmpReg`, this branch).
- 39: a Sporos value is two 64-bit words (value + DAG node index); stacks move in 16-byte steps (slice 2+).

## Register use (all slices)

| Reg | Holds |
|---|---|
| `rbx` | base of the file/region being filled |
| `r12` | capacity of that region, in bytes |
| `r13` | bytes held so far |
| `r14` | input file descriptor |
| `rax` | syscall number, then its return |
| `rdi rsi rdx r10 r8 r9` | syscall arguments (Linux convention) |

## Exit statuses

| Code | Meaning |
|---|---|
| 0 | done; output is complete |
| 1 | refused input, failed `open`/`read`, or short `write` (fail closed) |
| 2 | the kernel refused memory (`mmap`/`mremap`); nothing more is written |
| 3 | reserved: all three copies differ (decision 49, TMR slices) |

## Stage 0 layout (`sporos-stage0.hex`)

ELF64 header + one `PT_LOAD` (read+execute), exactly like `seed-a` (load at
`0x400000`, code at file offset `0x78`). Entry: pop `argc`, require `argc ≥ 2`,
pop `argv[0]` and `argv[1]` (the path); `open(path, O_RDONLY)`; `mmap` 64 KiB
anonymous; read loop (`read` → append; partial reads accumulate; full region →
`mremap` double); `write(1, base, total)` with a length check (short write →
exit 1); `exit(0)`.

Only instruction forms the model decodes are used; the two forms stage 0 needs
beyond the seeds — register `add`/`sub` (`01`/`29`, `81`/`83` `/0` `/5`) and
nothing else — are added to `formal/Bootstrap/X86Min.lean` on this branch, with
differential cases owed in `bootstrap/model/x86diff_cpu.cpp`.

## Verification story

1. Static: every byte is commented; instruction boundaries, jump targets and
   ELF/`load` constraints are checked mechanically (throwaway script; the gate
   re-checks).
2. Differential: the binary runs on Linux against fixed vectors (empty file,
   one byte, exactly 64 KiB, 64 KiB + 1, missing file, `argc < 2`) and fuzz.
3. Proof: triples per handler once instruction semantics over `X86Env` memory
   lands; stage 0's loader triple is the first one.

## Slices

- Stage 0 (this file): loader. No ceiling, fail-closed statuses.
- Stage 1: SPR1 header check + bytecode decode + the Lean `Check` logic in hex; refuses with exit 1.
- Stage 2: 256-entry dispatch + echo-subset handlers (`getb putb exit` + stack plumbing), single copy.
- Stage 3: all 70 words, single copy, proved against `dstep`.
- Stage 4: TMR triplication (decisions 43–51): three mappings, vote after every step, triple output, reported bound.
