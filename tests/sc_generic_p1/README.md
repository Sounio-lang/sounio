# sc_generic_p1 — P1 corpus (L2/E10, ADR-033 decision 9)

Nine surface witnesses, one per shape point of
[`SC_GENERIC_SHAPE_P1.md`](../../docs/compiler/SC_GENERIC_SHAPE_P1.md) §6.
They pin **elaborator inputs**, not new-pipeline outputs.

Status in P1: **not wired to CI**. Each valid witness must
`./bin/souc check` clean on the old pipeline today; `p1_bound_refused.sio`
must be refused (it pins the E315 ⟺ lint coincidence requirement).

Wiring to the shadow-comparison harness (layers a–c) and to the three-way
lint agreement is E12–E13 work, after the founder approves the shape.

Canonical ids: every fixture header carries one (`P1-*` for the nine
shape witnesses above, `N*-*` for the negatives below). Numbered `P1-1..9`
labels are not used.

Four negative witnesses (E13 condition pending; fixtures only, no E13):

- `n1_capture.sio` (N1-CAPTURE): use site capturing the enclosing `V`
  into `needs`' bound. Refused with E315 (captured `V` vs `Shape`,
  bound of `T` of `needs`).
- `n2_borrowed_bound.sio` (N2-BORROWED-BOUND): bound checked at a call
  through a borrowed (`&`) receiver. Refused with E315 (`bool` vs
  `Shape`, bound of `U` of `keep`).
- `n3_qualified_callee.sio` (N3-QUALIFIED-CALLEE): callee qualified with
  explicit type arguments (`needs::<bool>`), the explicit twin of the
  inferred `P1-BOUND-REFUSED`. Refused with E315 (`bool` vs `Shape`,
  bound of `T` of `needs`).
- `n4_uninferable_arg.sio` (N4-UNINFERABLE-ARG): `T` occurs in no value
  position, so the bare call passes silently and the argument can only be
  given explicitly; pinned with `mk::<bool>(5)`. Refused with E315
  (`bool` vs `Shape`, bound of `T` of `mk`).
