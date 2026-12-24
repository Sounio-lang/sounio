Madaros now scans for live linear bindings only when a callee has a user
effect that could trigger E402. Builtin-only calls still check effect
declarations and inference.
