Madaros refuses out-of-range constant addition, subtraction, and multiplication
with E300 for i8, u8, i32, u32, and u64, including return expressions without
a local binding. The u64 check handles values above i64::MAX without signed
overflow in the checker.
