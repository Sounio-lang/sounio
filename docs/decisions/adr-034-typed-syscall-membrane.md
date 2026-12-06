<!-- docs:meta
topic_id: repo.docs.decisions.adr-034-typed-syscall-membrane
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-034-typed-syscall-membrane
-->

# ADR-034: The typed syscall membrane

- Status: **Proposed** (2026-12-04). Decisions taken by the founder in the 2026-12-04 session; slice 0 implemented, slice 1 designed.
- Decided by: the founder, choosing among options presented in the session.

## Context

Every runtime that reaches silicon is C++23: `kfd_rmsnorm.cpp` (AMD KFD), `cuda_rmsnorm_runner.cpp` (dlopen libcuda), `nv_ioctl_rmsnorm.cpp` (NVIDIA RM by ioctl, PR #3816). The cause is not carelessness: Madaros has no `ioctl`, `mmap` or `dlopen` surface, so a `.sio` program has no honest way to leave the process. A runtime written in Sounio needs that surface, and the surface should say, in the type, which device each call goes to and which kernel object each handle belongs to — the part neither seccomp nor Landlock can see.

## Decision

1. **Syscalls are declared effects.** A program that leaves the process names the effect in its signature, and the effect is discharged only by a handler written in the program text. There is no ambient OS signature: the root of the effect tree is empty until the program installs a handler.
2. **Granularity: device and request code.** The intended label is `Ioctl<D, CODE>`.
3. **Device identity lives in a linear fd.** A typed `open` returns `Fd<D>`, a `linear struct` with a phantom class parameter `D`. It cannot be duplicated, it is closed exactly once, and an operation typed for `Fd<NvCtl>` does not accept `Fd<NvUvm>`.
4. **RM handles are linear with the parent in the type**, and a parent's type carries its number of live children: `Rm<Group, n>`. Allocating a child turns `Rm<Group, n>` into `Rm<Group, n + 1>`; freeing it gives back `Rm<Group, n - 1>`; freeing the parent type-checks only at `Rm<Group, 0>`.
5. **The index comes from `self-hosted/check/dependent.sio`, minimal fragment only**: variables, integer literals, `+`, `-`, `=`, and solving `var ± lit = lit` during unification. Lambda, application, Π, Σ and fuel-limited normalization stay unreachable from user types (fuel would make checking incomplete in a way that depends on how much fuel is left). Widening is a separate decision.
6. **A failing read returns no value** (closes the gap where `read_file` returns `""` for a failed open).
7. **Diversity.** The first object on the membrane is the NVIDIA ioctl runtime. Its independent twin is the C++23 runtime of PR #3816; a receipt is both producing the same output sha.

## Slice 0 (this ADR's first PR)

Implemented with the existing checker, which already supports what slice 0 needs:

- `linear struct Fd<D> { raw: i64 }` with a phantom `D`; instances are built with a turbofish (`Fd::<NvCtl> { raw: 3 }`) because no field names `D` (without it the literal is E317).
- Tests: `tests/run-pass/membrane_fd_phantom_open_ioctl_close.sio` (open → ioctl as a performed effect → close), `tests/run-pass/membrane_fd_phantom_effect_signature.sio` (check-only, no `fn main`, because the cross-function perform does not lower yet: an ioctl wrapper typed `Fd<NvCtl> -> (Fd<NvCtl>, i64) with NvIoctl`), and three refusals: used twice (E039), wrong device class (E009), never closed (E040).
- A perform with a live linear binding is refused (E298): the wrapper is consumed before the perform and rebuilt after, so no live linear binding crosses it. This is a statement about the **wrapper**, not about the OS resource (see "Wrapper vs resource").

Found and fixed on the way: an effect named with seven or more bytes (`NvIoctl`) aborted the compiler with `integer overflow (i64 *)`, because `fx_op_key` in `self-hosted/ir/lower.sio` used a checked multiply on the name hash. Test: `tests/run-pass/fx_effect_name_seven_bytes.sio`.

## Wrapper vs resource (slice 0 scope)

What slice 0 establishes is the absence of a live **linear binding** across a perform. It does **not** establish that the underlying OS resource is closed exactly once. The slice-0 witnesses convert the fd to a copyable `i64` (`raw`), pass it to `perform`, and rebuild a new `Fd` from the same integer; `close_ctl` only returns the integer. So, today, nothing stops two wrappers being built from one raw handle, a raw handle being re-tagged with another device class, or a non-resuming handler leaving a live OS fd behind: decision 3 ("closed exactly once") holds for the wrapper only.

Obligations on the real membrane (the slice that performs actual syscalls), each with a negative control and an actual close/ownership witness before the claim is made:
- raw handles do not leave the trusted boundary: no public constructor of `Fd<D>` from an integer, so two wrappers cannot be built from one handle and a handle cannot be re-tagged with another `D`;
- on a non-resuming or failing handler path, the resource is closed or its ownership is explicitly transferred, never dropped.

## Not yet done

- **Parametric effect labels.** Sounio effects take no type or value parameters, so `Ioctl<D, CODE>` cannot be written yet; slice 0 uses one non-parametric `NvIoctl` effect. Needs its own decision.
- **Cross-function perform at run time.** The SIO-417 v1 handler backend runs a perform only in the function that holds the handle; the cross-function form is checked but not executed.
- **Slice 1**: values in type-argument positions, a `TypeEntry` slot for a `DepTerm`, mangling with the index, and `dep_unify` in the type-argument comparison.
- **Real syscalls**: the handler that performs `ioctl`/`mmap` needs a runtime intrinsic.
- **mmap outlives close**: a mapping stays valid after its fd is closed (POSIX); its lifetime is not the fd's.
- Kernel-side enforcement (seccomp-bpf on request codes, Landlock `LANDLOCK_ACCESS_FS_IOCTL_DEV` on device paths) is from memory and must be checked against kernel and driver sources before it is relied on.
