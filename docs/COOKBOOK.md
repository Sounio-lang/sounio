<!-- docs:meta
topic_id: repo.docs.cookbook
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.cookbook
-->

# Sounio Cookbook

Task-oriented recipes at commit `faa353fb53626fba3c6ee585a7a82ea5dd52f205`. Every recipe below is backed by a complete, compilable `.sio` file in [`docs/snippets/guide/`](snippets/guide/). For diagnostic codes, see [Compiler Diagnostics Reference](reference/diagnostics.md).

---

## Hello World

Source: [`docs/snippets/guide/hello.sio`](snippets/guide/hello.sio)

```sio
fn main() -> i32 with IO {
    println("Hello, Sounio")
    return 0
}
```

---

## Bindings and Exclusive References

Source: [`docs/snippets/guide/variables_and_refs.sio`](snippets/guide/variables_and_refs.sio)

```sio
fn increment(x: &!i32) with Mut {
    *x = *x + 1
}

fn read_ref(x: &i32) -> i32 {
    *x
}

fn main() -> i32 with IO, Mut {
    let base: i32 = 10
    var count: i32 = base + 1
    increment(&!count)
    println(read_ref(&count))
    return 0
}
```

---

## Fixed Arrays and `for-in` Loops

Source: [`docs/snippets/guide/control_flow_and_arrays.sio`](snippets/guide/control_flow_and_arrays.sio)

```sio
fn fill(arr: &![i64; 4]) with Mut, Panic {
    (*arr)[0] = 10
    (*arr)[1] = 20
    (*arr)[2] = 30
    (*arr)[3] = 40
}

fn main() -> i32 with IO, Mut, Panic {
    var buf: [i64; 4] = [0; 4]
    fill(&!buf)
    var sum: i64 = 0
    for i in 0..4 {
        sum = sum + buf[i as usize]
    }
    print("sum=")
    println(sum)
    return 0
}
```

---

## Structs, Methods, and Payload Enums

Source: [`docs/snippets/guide/structs_and_enums.sio`](snippets/guide/structs_and_enums.sio)

```sio
enum Shape {
    Rect { w: i64, h: i64 },
    Empty,
}

struct Point {
    x: i64,
    y: i64,
}

impl Point {
    fn sum(self: &Point) -> i64 {
        self.x + self.y
    }
}

fn area(s: Shape) -> i64 {
    match s {
        Shape::Rect { w, h } => w * h,
        Shape::Empty => 0,
    }
}

fn main() -> i32 with IO {
    let p = Point { x: 1, y: 2 }
    let _ = p.sum()
    let r = Shape::Rect { w: 3, h: 4 }
    print("area=")
    println(area(r))
    return 0
}
```

---

## Pure Functions, Effects, and Tuple Error Codes

Source: [`docs/snippets/guide/effects_basic.sio`](snippets/guide/effects_basic.sio)

```sio
fn pure_add(a: i64, b: i64) -> i64 {
    a + b
}

fn safe_div(a: i64, b: i64) -> (i64, i32) with Div, Panic {
    if b == 0 {
        (0, 1)
    } else {
        (a / b, 0)
    }
}

fn main() -> i32 with IO, Div, Panic {
    let sum = pure_add(15, 5)
    let (q, err) = safe_div(sum, 4)
    if err != 0 {
        return 1
    }
    print("q=")
    println(q)
    return 0
}
```

---

## Effect Handlers

Source: [`docs/snippets/guide/effect_handlers_basic.sio`](snippets/guide/effect_handlers_basic.sio)

```sio
effect Ask {
    fn get(n: i64) -> i64
}

fn main() -> i64 with IO, Mut, Panic, Div, Alloc {
    let r = handle<Ask> {
        let a = perform Ask.get(1)
        let b = perform Ask.get(2)
        a + b
    } with {
        on get(n) -> resume(n * 10)
        return(x) -> x
    }
    println(r)
    return 0
}
```

---

## Generics and Named Function References

Source: [`docs/snippets/guide/generics_and_fn_refs.sio`](snippets/guide/generics_and_fn_refs.sio)

```sio
fn first<T, U>(a: T, b: U) -> T {
    a
}

fn double(x: i64) -> i64 {
    x * 2
}

fn apply(f: fn(i64) -> i64, x: i64) -> i64 {
    f(x)
}

fn main() -> i32 with IO {
    let x = first::<i64, i64>(21, 99)
    let r = apply(double, x)
    println(r)
    return 0
}
```

---

## Linear Resources

Source: [`docs/snippets/guide/linear_resource.sio`](snippets/guide/linear_resource.sio)

```sio
linear struct Token {
    id: i64,
}

fn consume(t: Token) -> i64 {
    t.id
}

fn main() -> i32 with IO {
    let t = Token { id: 7 }
    let id = consume(t)
    print("token=")
    println(id)
    return 0
}
```

---

## Knowledge Values: Aleatory (`A`), Knightian (`K`), and Proved-Zero Release

Sources:
- [`docs/snippets/guide/knowledge_aleatory_and_bounds.sio`](snippets/guide/knowledge_aleatory_and_bounds.sio)
- [`docs/snippets/guide/knight_identity_quantity_release.sio`](snippets/guide/knight_identity_quantity_release.sio)
- [`docs/snippets/guide/knight_identity_occurrence_zd.sio`](snippets/guide/knight_identity_occurrence_zd.sio)

```sio
fn require_precise(v: Knowledge[f64, ε < 0.5]) -> f64 with Epistemic {
    v.value
}

fn main() -> i32 with IO, Epistemic {
    let q1 = knight("lod_A", 0.0, 0.5, identity: quantity)
    let q2 = knight("lod_A", 0.0, 0.5, identity: quantity)

    // Same-identity cancellation (Zc) releases the E314 precise-requirement refusal.
    let v1 = require_precise(q1 - q1)
    let v2 = require_precise(q1 - q2)

    // Exact decimal rational cancellation: 1/10 + 2/10 - 3/10 = 0 (Zc),
    // so the affine interval width r3.iv.1 - r3.iv.0 is 0.0 even though IEEE binary64
    // evaluation of 0.1*x + 0.2*x - 0.3*x is non-zero.
    let r3 = 0.1 * q1 + 0.2 * q1 - 0.3 * q1
    let _ = require_precise(r3)

    if v1 != 0.0 || v2 != 0.0 || (r3.iv.1 - r3.iv.0) != 0.0 {
        return 1
    }
    println("RELEASE_OK")
    return 0
}
```

---

## Combining Sources with `meet`, `contest`, and `retract`

Source: [`docs/snippets/guide/knowledge_meet_contest.sio`](snippets/guide/knowledge_meet_contest.sio)

```sio
fn main() -> i32 with IO, Mut, Div, Panic, Epistemic {
    let k0 = measure(10.0, uncertainty: 0.3)
    let k1 = measure(10.4, uncertainty: 0.4)
    let m = meet(k0.value, k1.value)
    let _ = variance_of(m)
    let _ = en_of(k0.value, k1.value)

    let c0 = measure(1.0, uncertainty: 0.1)
    let c1 = measure(1.3, uncertainty: 0.1)
    let c2 = measure(0.8, uncertainty: 0.1)
    let x = c0.value
    let y = c1.value
    let z = c2.value
    let c = contest(x, y, z)
    let c_clean = retract(c, y, because: "reference standard out of calibration")
    let _ = meet(c_clean)
    println("MEET_OK")
    return 0
}
```

---

## Stdlib `epistemic::knowledge` and `units::lib`

Sources:
- [`docs/snippets/guide/stdlib_epistemic_api.sio`](snippets/guide/stdlib_epistemic_api.sio)
- [`docs/snippets/guide/units_quantity_runtime.sio`](snippets/guide/units_quantity_runtime.sio)

```sio
use epistemic::knowledge::{
    Epistemic, ep_measured, ep_add, ep_mul, ep_div, ep_merge, ep_val, ep_std, ep_is_credible
}

fn main() -> i32 with IO, Mut, Div, Panic {
    let dose = ep_measured(500.0, 2.5)
    let volume = ep_measured(50.0, 0.2)
    let conc = ep_div(&dose, &volume)
    let sum = ep_add(&dose, &dose)
    let prod = ep_mul(&dose, &volume)
    let fused = ep_merge(&dose, &dose)
    let _ = ep_val(&conc)
    let _ = ep_std(&sum)
    let _ = ep_val(&prod)
    if ep_is_credible(&fused, 800) {
        println("EP_OK")
        return 0
    }
    return 1
}
```
