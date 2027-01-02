Madaros can emit an arm64 Mach-O object for local scalar calls on Apple
Silicon. Linux AArch64 hosted exports now support checked signed i32
arithmetic and mixed scalar arguments on the stack. Linux x86-64 hosted
exports support writable global word arrays and an opt-in `--copy-box-i64`
ABI that returns a copy of the payload by value.
