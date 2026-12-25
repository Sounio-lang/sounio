// Appended to self-hosted/check/sc_core_lint.sio by run_sc_lint_tests.sh.
fn main() -> i32 with IO, Mut, Panic, Div {
    let n = scl_run_tests()
    if n > 0 {
        println("SC_CORE_LINT_TESTS_OK")
        return 0
    }
    println("SC_CORE_LINT_TESTS_FAIL")
    1
}
