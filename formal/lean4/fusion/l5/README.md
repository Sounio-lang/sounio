# A runtime half-width for ADR-034 fusion

The quantity to store is an absolute error in the units of `cv.value`. Compute it
alongside each successful fusion. Keep it separate from measurement uncertainty,
source covariance and confidence. No magnitude from ADR-034 §8 is an input to
this calculation.

## Contract and reference

Let m be the actual finite binary64 mean. Let M be the real mean of the same
written estimator on the same input bit patterns. A successful certificate gives

    |m − M| ≤ rounding_abs

Interpret every input field and every decimal literal (including the switch,
Jacobi tolerance and null threshold) as the exact real represented by its
binary64 bits. Replace arithmetic, division and square root by real operations
and evaluate comparisons on their **real operands**. Preserve the tree, ID
alignment, pivot order, stopping rules, tie protocol and joint flattening.
A finite Jacobi computation is the reference for joint fusion. It can differ
from an ideal GLS solve even in real arithmetic.

* For a single call on stored operands, the inputs include total_u, sensitivities,
  source units, observation weights and residual_u2. In particular V = total_u².
  Recompute C from real products of the input fields as below. Passing the
  rounded matrix to the certificate as exact would miss errors in the weights.
* For a tree from original binary64 leaves, carry an interval for each real
  metadata field consumed downstream as well as the value radius. Use the
  exact child metadata expressions in the parent. The stored child means
  are used as point values for the local comparison. The section on nesting
  proves how the two errors combine. A call with only stored metadata and
  no metadata enclosures has **only the single-call guarantee**.
* The theorem concerns the numerical mean where the floating and exact
  operations both produce a value. It does not certify that the API must
  succeed or that a computed uncertainty model is statistically valid.

Only release a certificate on status 0 and with a defined real result. Check
real acceptance separately. Require valid operands, complete identities, unique
nonzero source IDs per reading, nonnegative residuals, consistent common readings,
matching pedigree and legal capacities. Replay the existing domain and status
guards with enclosures. For example require upper(s*s) ≤ lower(u*v*guard)
with guard the binary64 literal 1.000000000000004, or establish the inequality
algebraically. A valid exact Gram matrix with the specified diagonal implies
the correlation guard by Cauchy–Schwarz. Do not assume that property solely
from the rounded check. For joint and correction validate the zero row rule,
at most one zero variance, equilibrated entry limits, convergence and eigenvalue
floor −4.0e−15. Check the correction's common set, independence and validation
solve even though that solve supplies no coefficients. Exact equality of
immutable IDs/readings may use identical origin. Overlapping numerical intervals
alone do not prove equality. If rejection is possible and unresolved, report
**NOT ESTABLISHED**. If real execution refuses there is no reference value.
An interval for the arithmetic alone is conditional on those external checks.

## Binary64 interval operations

Use RNE, gradual underflow, correctly rounded square root and separate operations
(no FMA, reassociation, excess precision, FTZ or DAZ). `nextUp` and `nextDown`
are adjacent binary64 values in real order. They can use sign-aware integer
bit steps, with either zero mapping to ±2⁻¹⁰⁷⁴ in the requested direction.
Reject NaN, infinity, overflow or a needed nonfinite neighbour, including in
the bound calculation. Never saturate the width or substitute zero on failure.

For each real endpoint expression z, compute fl(z) once, then step down for D
and up for U. Each step encloses z since RNE is at least as close as either
neighbour (`bracket`). For exact zero return [0,0]. Detect it from opposite
addends, a zero factor or a zero radicand. A rounded zero alone is insufficient.
For nonzero results rounded to zero, retain the signed side, [0,minSubnormal]
or [−minSubnormal,0]. This clipping keeps D and U monotone at zero. Thus a
minimum of four downward products equals D of their real minimum, likewise
for the upper maximum. Exact negation reverses endpoints.

```text
point(x) = [x,x]
A+B = [D(A.lo+B.lo), U(A.hi+B.hi)]
-A  = [-A.hi,-A.lo]
A-B = A+(-B)
A*B = [min D(i*j), max U(i*j)] over the four endpoint pairs
inv(B) = [D(1/B.hi), U(1/B.lo)]       require B.lo > 0
A/B = A*inv(B)
root(A) = [D(sqrt(A.lo)), U(sqrt(A.hi))]   require A.lo >= 0
LE(A,B,t,f) =
    if A.hi <= B.lo then t()
    else if B.hi < A.lo then f()
    else hull(t(),f())                  both must succeed
EQ(A,B,t,f) = LE(A,B, fn => LE(B,A,t,f), f)
abs(A) = LE(0,A, fn => A, fn => -A)
finish(m,I) = max(U(m-I.lo), U(I.hi-m))
```

Here and below promote constants to points. Use lazy arms. A hull takes the
smaller lower and larger upper endpoint. For strict comparisons swap arms
and operands. Implement min and max by LE. Compare intervals of the **exact**
expressions independently of the branch the floating implementation took.
The final two outward subtractions cover the distances on either side, including
when m lies outside the interval. They charge the actual weight, multiply,
addition and solver errors together. There is no need to divide by the true
error or to assume relative accuracy near cancellation.

`Rounding.lean` proves the arithmetic by induction on the expression tree.
`domain` excludes invalid selected operations including exhausted Jacobi fuel.
`enclosure` proves inclusion, `certificate` proves the final absolute inequality.
The path theorems instantiate this interpreter on explicit estimator expressions.
`Outward` abstracts endpoint rounding with the two inequalities just derived.
`Root` specifies the nonnegative square root by its square. These are parameters,
with no new kernel axioms. The total real functions can be extended arbitrarily
with exact values outside the finite range since the implementation returns
no certificate there. IEEE instruction semantics, source-to-expression
translation, status handling and metadata layout are implementation obligations.
There is no proof of the Sounio compiler or a bit-level IEEE implementation here.

## Sequential node

All arithmetic in these blocks uses the interval operations above, including
the sums. Start sums at zero. Align the union of IDs, zero padding missing
entries. A source with literal sensitivity 1 can use its unit directly
(`amp_real`). Only the exact shadow computation uses these simplifications.

```text
A(x,i) = sens(x,i)*unit(x,i)
V(x) = total_u(x)*total_u(x)
C(x,y) = sum_sources A(x,i)*A(y,i)
       + sum_obs weight(x,j)*weight(y,j)*residual_u2(j)
vx,vy,c = V(x),V(y),C(x,y)
scale = max(vx,vy)
u,v,s = vx/scale,vy/scale,c/scale
d = u+v-2*s
direct() = EQ(vx,c, fn => 1, fn => (v-s)/d)

tie():
    e[j] = weight(x,j)-weight(y,j)
    T = sum_obs e[j]*e[j]
    return EQ(T,0, fn => 1/2, fn => sum_obs(-weight(y,j)*e[j])/T)

difference():
    sd = root(scale)
    t[i] = (A(y,i)-A(x,i))/sd
    r[j] = root(residual_u2(j))/sd
    g[j] = (weight(y,j)-weight(x,j))*r[j]
    H = sum_sources t[i]*t[i] + sum_obs g[j]*g[j]
    N = sum_sources (A(y,i)/sd)*t[i] + sum_obs (weight(y,j)*r[j])*g[j]
    return EQ(H,0,tie,fn => N/H)

w = LE(d,1.0e-7,difference,direct)
I = w*x.value + (1-w)*y.value
a = finish(m,I)
```

In particular, if d straddles the switch, both formulas contribute. The
stored total can already contain a rounded square root, so the two real
formulas need not coincide. If an interval contains zero and a possible
nonzero divisor, the quotient arm fails unless further reasoning separates
the cases. A proven zero selects the tie or half-weight arm exactly. This
also handles the direct endpoint shortcut and floating underflow into a tie.

## Overlap correction

Dispatch non-partial overlaps back to the sequential certificate. After the
validation checks above, use the common operand z as a third input.

```text
vx,vy,vc = V(x),V(y),V(z)
require vc.lo > 0
regular():
    s = min(vc,min(vx,vy))
    i,j,k = s/vx,s/vy,s/vc
    h = i+j-k
    require h.lo > 0
    return (i/h)*x.value + (j/h)*y.value + (-(k/h))*z.value
I = EQ(vx,0,fn => x.value,fn => EQ(vy,0,fn => y.value,regular))
a = finish(m,I)
```

Keep the negative common coefficient for the estimator. Its magnitude multiplies
the common child's radius even if the same readings also enter the other children.

## Joint node

Use the retained axes, including a sequential or corrected child as one axis.
Evaluate each possible exact pivot continuation lazily. Preserve correlations
between the pivot indices by branching on the entire remaining computation.
A bounded implementation can refuse on the first uncertain pivot or after
a work budget. Never silently drop a possible branch.

```text
S[i,i] = V(axis[i])
S[i,j] = S[j,i] = C(axis[i],axis[j]) for j < i
small = min root(S[i,i]) among positive diagonals
scale[i] = EQ(S[i,i],0,fn => small,fn => root(S[i,i]))
M[i,j] = S[i,j]/scale[i]/scale[j] off diagonal
M[i,i] = EQ(S[i,i],0,fn => 0,fn => 1)
Q = identity
repeat:
    p,r,largest = 0,1,0
    for i<j in row-major order:
        h = abs(M[i,j])
        LE(h,largest, keep current pivot, take (i,j,h)) and continue scan
    LE(largest,2.3e-16, project, rotate then repeat)
rotate:
    require fewer than 128 previous rotations
    o = M[p,r]
    d = M[r,r]-M[p,p]
    tau = LE(0,o,fn => d/(2*o),fn => (-d)/(2*(-o)))
    t = LE(0,tau,fn => 1,fn => -1)/(abs(tau)+root(1+tau*tau))
    c = 1/root(1+t*t)
    s = t*c
    M[p,p],M[r,r] = M[p,p]-t*o,M[r,r]+t*o
    M[p,r],M[r,p] = 0,0
    for other rows of M and all rows of Q:
        replace column pair (a,b) simultaneously by (c*a-s*b,s*a+c*b)
        mirror changed M entries into their symmetric positions
project:
    e[i] = M[i,i]
    f[j] = small/scale[j]
    P[i] = sum_j Q[j,i]*f[j]
    H = sum_i LE(e[i],0,fn => P[i]*P[i],fn => 0)
    b[i] = LE(H,1.0e-28,
              fn => LE(e[i],0,fn => 0,fn => P[i]/e[i]),
              fn => LE(e[i],0,fn => P[i],fn => 0))
    total = sum_i b[i]*P[i]
    w[j] = (sum_i b[i]*Q[j,i]*f[j])/total
    return sum_j w[j]*axis[j].value
a = finish(m,hull of all possible returned intervals)
```

The positive initial diagonal is exactly one by `diagonal`. This removes a
spurious sign ambiguity at the first rotation. Pivot ties keep the earlier
index. At rotation 128 test for stopping once more. The exact solver may
make a different number of rotations or choose another eigenspace from the
floating solver. This bound covers the resulting discrepancy whenever all
feasible arms certify. **NOT ESTABLISHED** for an unresolved eigenvalue
crossing zero with a possible positive reciprocal, uncertain positive
normalizer, unresolved domain check or exhausted computation budget.
There is no universal finite certificate for status 0 established here.

## Nested calls and readout

At each node let W be its real coefficients formed from the children's exact
metadata. Let m_i and M_i denote stored and real child means. The local
interval I encloses sum W_i m_i. Therefore

    m − sum W_i M_i = (m − sum W_i m_i) + sum W_i (m_i − M_i)

Use interval coefficients from the same calculation, hulling across arms.
For the sequential second coefficient use 1−w, for endpoints use point zero
and one. `gain_bound`, `accumulate` and `nested` give the following rule.

```text
rounding_abs = finish(m,I)
for each participating child i:
    G = max(-W[i].lo,W[i].hi)
    rounding_abs = U(rounding_abs + U(G*child[i].rounding_abs))
on read only:
    u_B = U(rounding_abs * U(1/D(sqrt(3))))
```

Start leaf radii at zero. Use retained axis radii on joint flattening, without
also charging the discarded intermediate mean. No root-sum-of-squares or
independence argument is valid for the deterministic radius. A symmetric
rectangular Type B model gives a/√3 on read (`read_bound` rounds it upward).
That distribution is a reporting choice. This proof supplies no evidence
of uniform random roundoff. Keep u_B out of subsequent fusion weights.

Carry metadata enclosures on the same pedigree and retained axes. A convenient
real representation uses signed amplitudes and observation coefficients.

```text
weight_out[j] = sum_i W[i]*weight(i,j)
amplitude_out[k] = sum_i W[i]*A(i,k)
residual_out = sum_j weight_out[j]*weight_out[j]*residual_u2(j)
total_out = root(residual_out + sum_k amplitude_out[k]*amplitude_out[k])
```

These real identities follow by expanding `put_observation`, the shared-unit
conversion in `try_combine_correlated` and `set_fused_value`. Use nonnegative
units and the actual surviving source identities. Do not erase a possible
nonzero real amplitude when the floating contribution vanishes. If a source
drop, common reading, capacity or ID decision cannot be reconciled, refuse
the tree certificate. The scalar nested theorem assumes correct enclosures
for the metadata. A bare radius cannot control weight changes caused by
rounding the metadata.

## Cost and falsification

Each interval add costs two additions and two neighbour steps. Each product
costs four multiplications, up to eight steps and six comparisons. A division
adds two reciprocals and two steps to that product. A root uses two square
roots and two steps. Add two subtractions, two steps and one comparison for
the local width and one upward multiply/add per child for accumulation.
Each live interval needs two f64 endpoints and a failure flag can be shared.

With cached amplitudes, sequential work is linear in source and observation
slots. Correction needs three squares, six divisions, three products and
four additions/subtractions in the regular mean plus validation. For n axes,
J source and observation slots together, and R rotations, one resolved
joint trace takes O(n²J + Rn² + n²) interval operations and O(n²+nJ) scratch.
The validation-only correction needs the same scan and rotation work at n=3.
Share expressions and matrix states. Eager expansion of the Lean syntax is
impractical. Exploring ambiguous continuations can be exponential. A fixed
work cap with explicit failure is safe.

Compile `cases.cpp` with C++23, `-O2`, `-ffp-contract=off`, and `-fno-fast-math`,
leaving assertions enabled, then run the resulting executable. These are
arithmetic fixtures and rational oracles, without status or compiler validation.
The 2×2 joint
oracle uses positive spectra and either a diagonal or one exact rotation of
a unit-diagonal matrix. Only in those fixtures is GLS used as the reference.
Try the following changes to falsify the implementation.

* With source amplitudes 1 and 1+3·2⁻⁵² and means 1 and 3, the exact error is
  1/3. A width smaller than that fails. Also try 1 and 1.00000003.
* With 1 and `0x1.0014bb198bb45p+0`, require floating direct and real difference.
  Verify the rational mean lies inside the claimed interval.
* Exercise vx=c, two distinct IDs with identical source amplitude, a duplicate
  residual ID and a zero marginal in correction. Check both tie denominators.
* For unit marginals and c=1−2⁻³⁶ the joint width must cover 2 for means 1,3.
  With c=1−2⁻⁵² the interval reciprocal must refuse. Check overflow and a
  nonzero product rounding to zero separately.
* The signed nested fixture fails if the two child widths are merely added.
  A thousand seeded rational checks also exercise signed products and division.

For Lean verification use the sibling `joint` Lake environment with its pinned
manifest on Slurm. Stage `tar cf "$R/project.tar" Rounding.lean cases.cpp
RECEIPT.md -C ../joint lean-toolchain lakefile.toml lake-manifest.json` from
this directory with R set to the shared receipt directory. Run
`sbatch verify.sbatch` using the staged l5-joint dependency archives. The job
compiles the C++ fixture with assertions enabled and compares its table with
the table in RECEIPT.md. See the receipt for measured results.
