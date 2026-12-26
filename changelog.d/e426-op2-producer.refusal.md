Madaros now reports E091 when a supported direct selector can return a
reference to a field of a local copy through `Option<&i64>`. Pass a
caller-owned object or return an owned value. Use `--check file.sio
--emit-e426-returns` to inspect the OP2 packet on supported inputs.
