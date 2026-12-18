fn main() -> i64 {
    FNSIG_SCRATCH_ARITY = 23
    let first = fnsig_intern_scratch()
    if first <= 0 || fnsig_intern_scratch() != first { return 11 }
    FNSIG_SCRATCH_PARAM_TY[22] = 1
    FNSIG_SCRATCH_PARAM_HASH[22] = 42
    let second = fnsig_intern_scratch()
    if second <= 0 || second == first || fnsig_intern_scratch() != second { return 12 }
    scan_fnsig_param_type(second, 22)
    if SCAN_TY != 1 || SCAN_TY_HASH != 42 { return 13 }
    scan_fnsig_param_type(second, 23)
    if SCAN_TY != 0 || SCAN_TY_HASH != 0 { return 14 }
    FNSIG_SCRATCH_ARITY = 32
    FNSIG_SCRATCH_PARAM_TY[31] = 2
    let last = fnsig_intern_scratch()
    if last <= 0 { return 15 }
    scan_fnsig_param_type(last, 31)
    if SCAN_TY != 2 { return 16 }
    FNSIG_SCRATCH_ARITY = 33
    if fnsig_intern_scratch() != 0 { return 17 }
    42
}
