// N-19 P2.3, F# half: this file must NOT compile (error FS0001, unit mismatch).
// A mass concentration (mg/dL) cannot be added to an amount concentration (umol/L);
// the only way across is the typed creatinine bridge in n19_twin.fsx.
[<Measure>] type mg
[<Measure>] type dL
[<Measure>] type umol
[<Measure>] type L

let a = 1.0<mg / dL>
let b = 88.4<umol / L>
let bad = a + b
printfn "%f" (float bad)
