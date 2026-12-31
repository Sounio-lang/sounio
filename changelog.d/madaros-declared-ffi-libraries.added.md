On x86-64 Linux, Madaros supports user-declared shared libraries through
`extern "C" from "libname.so" { ... }`. It emits ELF dependencies for the
declared sonames. The scalar ABI supports up to six `i64` or `u64` parameters
or up to two `f64` parameters, with `i64`, `u64`, `f64`, or unit returns.
Conflicting declarations and other ABIs are refused. Implicit declarations retain the
ELF loader's global scope.
