Linux x86-64 hosted ELF now stages spilled scalar arguments, relocates writable
word globals and borrowed global addresses, and provides a per-call heap for
temporary managed values. Managed values must stay inside the call. Linux
AArch64 object and shared-library emission supports scalar functions with up
to eight arguments and local calls. Checked i32 arithmetic is refused on that
route rather than wrapping.
