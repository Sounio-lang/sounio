# stdlib/random

Random number generators, distributions and sampling. Everything is deterministic: the same seed gives the same draws.

```sounio
use random::distributions::{dst_pcg64_new, normal_new, normal_sample}
use random::pcg64_core::{PcgState}

fn mean_of(n: i64, rng: PcgState) -> (PcgState, f64) with Mut, Div {
    let dist = normal_new(5.0, 2.0)
    var g = rng
    var sum = 0.0
    var i: i64 = 0
    while i < n {
        let draw = normal_sample(dist, g)
        g = draw.0
        sum = sum + draw.1
        i = i + 1
    }
    return (g, sum / (n as f64))
}

fn main() -> i32 with IO, Mut, Div {
    let result = mean_of(10000, dst_pcg64_new(42))
    print_f64(result.1)
    print("\n")
    return 0
}
```

There is no hidden state. A function takes the generator and returns it, advanced, together with the value; pass the returned generator to the next call. Reusing the old one repeats the same draw.

## Modules

| Module | Contents |
|---|---|
| `random::distributions` | `dst_pcg64_new(seed)`; samplers for Uniform, Normal, LogNormal, Exponential, Gamma, Beta, Poisson and Bernoulli; mean and variance functions for all of them but Bernoulli |
| `random::sampling` | `smp_pcg64_new(seed)`; random index or element, weighted index, shuffle, bootstrap resample, PK populations with inter-individual variability, residual error models |
| `random::rng` | PCG64 (`pcg64_*`), xoshiro256++ (`xoshiro256_*`), SplitMix64 (`splitmix64_*`) and xorshift128+ (`rng_*`) |
| `random::pcg64_core` | `PcgState`, the PCG64 generator that the first three modules share, and the in-place steps `pcg_step_into` and `pcg_next_f64_into` |
| `random::xoshiro`, `random::mrg32k3a`, `random::park_miller` | further generators, each with its own state type |

`dst_pcg64_new(42)` and `smp_pcg64_new(42)` are the same stream: PCG64 with the default increment. `pcg64_new(42)` in `random::rng` is another one, because it derives the increment from the seed too. Any of the three can feed any function that takes a `PcgState`.

## Good to know

- Write imports as `random::distributions`, not `stdlib::random::distributions`. A program that uses both spellings loads the file twice.
- Pass generators around as `PcgState`. `Pcg64`, `DstPcg64` and `SmpPcg64` are earlier names of it that do not work in the signatures of your own functions.
- In a hot loop, `pcg_next_f64_into(&!g)` advances the generator in place. It gives the same stream as `dst_pcg64_next_f64` and took less than half the time for 10 million draws.
- `smp_shuffle_f64` and `shuffle_i64` reorder the array they are given. `rng_shuffle` returns a reordered copy.
- `poisson_sample` rounds a normal draw from rate 30 up. For exact counts use `poisson_count_draw` in `stats::checked_count_sampling`.
- Constructors do not check their parameters: a shape or rate that is not positive gives infinite, NaN or meaningless draws, not an error.
- `lean_single`, the older compiler engine, does not compile `random::sampling`.

Runnable examples are in [`examples/random/`](../../examples/random/).
