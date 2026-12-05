// N-19 witness W2: F# twin for the scaling row (units of measure are Kennedy's
// mechanism: erased, measure-parametric). Run: dotnet fsi n19_twin.fsx
// Prints the same W2 line as tests/oracles/n19/n19_witness.sio.
// The compile-time half lives in n19_units_refuse.fsx (must NOT compile).

[<Measure>] type mg
[<Measure>] type dL
[<Measure>] type umol
[<Measure>] type L

// Creatinine bridge: 10 dL/L * 1000 umol/mmol / 113.12 mg/mmol = 88.4, carrying the molar mass.
let creatBridge : float<umol * dL / (mg * L)> = 88.4<umol * dL / (mg * L)>

let toAmount (s: float<mg / dL>) : float<umol / L> = s * creatBridge
let toMass (s: float<umol / L>) : float<mg / dL> = s / creatBridge

let minstdNext (x: int64) = (x * 48271L) % 2147483647L

let band (x: float) =
    if x >= 50.0 then 0L elif x >= 30.0 then 1L elif x >= 15.0 then 2L else 3L

let bits (d: float) = System.BitConverter.DoubleToInt64Bits d

let w2 (n: int64) (seed: int64) =
    let mutable x = seed
    let mutable eq = 0L
    let mutable flips = 0L
    let mutable ck1 = 0L
    let mutable ck2 = 0L
    for _ in 1L .. n do
        x <- minstdNext x
        let age = 18L + x % 73L
        x <- minstdNext x
        let w = 40.0 + 110.0 * (float x / 2147483647.0)
        x <- minstdNext x
        let scr = (0.4 + 7.6 * (float x / 2147483647.0)) * 1.0<mg / dL>
        let num = (140.0 - float age) * w
        // Path 1: SCr in mg/dL. Path 2: through umol/L and back, with the typed bridge.
        let c1 = num / (72.0 * float scr)
        let su = toAmount scr
        let c2 = num / (72.0 * float (toMass su))
        if c1 = c2 then eq <- eq + 1L
        if band c1 <> band c2 then flips <- flips + 1L
        ck1 <- (ck1 + bits c1 % 1000003L) % 1000000007L
        ck2 <- (ck2 + bits c2 % 1000003L) % 1000000007L
    printfn "W2 n=%d eq=%d flips=%d ck1=%d ck2=%d" n eq flips ck1 ck2

w2 1000000L 20261202L
