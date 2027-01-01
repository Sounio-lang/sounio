/-
Machine-checked Gromov 4-point delta-hyperbolicity definitions and theorems
supporting the Cross-Lingual 4-Language Human Semantic Network Verdict
(`demos/cross_lingual_hyperbolic_verdict/`).

All proofs are axiom-free (zero `sorry`, zero custom axioms).
-/

namespace Sounio.GromovHyperbolicity

/-- Maximum of three integers. -/
def max3 (a b c : Int) : Int :=
  max a (max b c)

/-- Middle (second largest) of three integers. -/
def mid3 (a b c : Int) : Int :=
  a + b + c - max3 a b c - min a (min b c)

/-- Exact doubled Gromov 4-point hyperbolicity defect `2 * delta(x, y, z, w)`:
    `max(s1, s2, s3) - mid(s1, s2, s3)` where `s1 = d(x,y)+d(z,w)`,
    `s2 = d(x,z)+d(y,w)`, `s3 = d(x,w)+d(y,z)`. -/
def gromovTwoDelta (dxy dzw dxz dyw dxw dyz : Int) : Int :=
  let s1 := dxy + dzw
  let s2 := dxz + dyw
  let s3 := dxw + dyz
  max3 s1 s2 s3 - mid3 s1 s2 s3

/-- All 12 triangle inequalities on a 4-point distance quadruple. -/
def metricQuadValid (dxy dzw dxz dyw dxw dyz : Int) : Bool :=
  0 < dxy && 0 < dzw && 0 < dxz && 0 < dyw && 0 < dxw && 0 < dyz &&
  dxy ≤ dxz + dyz && dxz ≤ dxy + dyz && dyz ≤ dxy + dxz &&
  dxy ≤ dxw + dyw && dxw ≤ dxy + dyw && dyw ≤ dxy + dxw &&
  dxz ≤ dxw + dzw && dxw ≤ dxz + dzw && dzw ≤ dxz + dxw &&
  dyz ≤ dyw + dzw && dyw ≤ dyz + dzw && dzw ≤ dyz + dyw

/-- Doubled Gromov 4-point defect is always non-negative. -/
theorem gromovTwoDelta_nonneg (dxy dzw dxz dyw dxw dyz : Int) :
    0 ≤ gromovTwoDelta dxy dzw dxz dyw dxw dyz := by
  simp only [gromovTwoDelta, mid3, max3]
  omega

/-- Swapping `x` and `y` leaves `2 * delta` unchanged. -/
theorem gromovTwoDelta_swap_xy (dxy dzw dxz dyw dxw dyz : Int) :
    gromovTwoDelta dxy dzw dxz dyw dxw dyz =
    gromovTwoDelta dxy dzw dyz dxw dyw dxz := by
  simp only [gromovTwoDelta, mid3, max3]
  omega

/-- Cyclically permuting the three pairing sums leaves `2 * delta` unchanged. -/
theorem gromovTwoDelta_perm_sums (dxy dzw dxz dyw dxw dyz : Int) :
    gromovTwoDelta dxy dzw dxz dyw dxw dyz =
    gromovTwoDelta dxz dyw dxw dyz dxy dzw := by
  simp only [gromovTwoDelta, mid3, max3]
  omega

/-- Exactness on additive tree metrics: for any 4-leaf split tree with
    non-negative leaf legs `la, lb, lc, ld` and internal bridge `lint`,
    `2 * delta = 0` identically. -/
theorem gromovTwoDelta_tree_metric_zero
    (la lb lc ld lint : Int) (hl : 0 ≤ lint) :
    gromovTwoDelta (la + lb) (lc + ld)
                   (la + lint + lc) (lb + lint + ld)
                   (la + lint + ld) (lb + lint + lc) = 0 := by
  simp only [gromovTwoDelta, mid3, max3]
  omega

/-- Star-tree specialization (`lint = 0`): `2 * delta = 0`. -/
theorem gromovTwoDelta_star_zero (la lb lc ld : Int) :
    gromovTwoDelta (la + lb) (lc + ld)
                   (la + lc) (lb + ld)
                   (la + ld) (lb + lc) = 0 := by
  simp only [gromovTwoDelta, mid3, max3]
  omega

/-- Triangle-inequality bound: whenever `s1 = d(x,y) + d(z,w)` is not strictly
    the unique maximum, `2 * delta <= 2 * d(x,y)`. -/
theorem gromovTwoDelta_triangle_upper_bound
    (dxy dzw dxz dyw dxw dyz : Int)
    (_hd : 0 ≤ dxy)
    (h1 : dxz ≤ dxy + dyz)
    (h2 : dxw ≤ dxy + dyw)
    (h3 : dyz ≤ dxy + dxz)
    (h4 : dyw ≤ dxy + dxw)
    (hnotmax : dxy + dzw ≤ max (dxz + dyw) (dxw + dyz)) :
    gromovTwoDelta dxy dzw dxz dyw dxw dyz ≤ 2 * dxy := by
  simp only [gromovTwoDelta, mid3, max3]
  omega

/-- Zero-axiom kernel certificate for the real held-out Mandarin Chinese
    (`data/processed/chinese_edges_FINAL.csv`, Study 1212) witness quadruple:
    `(农民, 老师, 歌手, 味道)` with BFS shortest-path distances
    `d_xy=5, d_zw=5, d_xz=7, d_yw=3, d_xw=8, d_yz=8`, `2*delta=6`, `diam=15`. -/
theorem mandarin_semantic_quad_verified :
    metricQuadValid 5 5 7 3 8 8 = true ∧
    gromovTwoDelta 5 5 7 3 8 8 = 6 ∧
    2 * gromovTwoDelta 5 5 7 3 8 8 ≤ 15 ∧
    5 ≤ 15 ∧ 7 ≤ 15 ∧ 3 ≤ 15 ∧ 8 ≤ 15 := by
  decide

/-- Zero-axiom kernel certificate for the real held-out Dutch
    (`data/processed/dutch_edges_thresholded_recon.csv`, Study 1212) witness quadruple:
    `(probleem, stout, voorzichtig, interessant)` with BFS shortest-path distances
    `d_xy=5, d_zw=6, d_xz=6, d_yw=5, d_xw=8, d_yz=8`, `2*delta=5`, `diam=12`. -/
theorem dutch_semantic_quad_verified :
    metricQuadValid 5 6 6 5 8 8 = true ∧
    gromovTwoDelta 5 6 6 5 8 8 = 5 ∧
    2 * gromovTwoDelta 5 6 6 5 8 8 ≤ 12 ∧
    5 ≤ 12 ∧ 6 ≤ 12 ∧ 8 ≤ 12 := by
  decide

end Sounio.GromovHyperbolicity
