# Asymptotic Tensor Spectral Geometry (`symrs.tcs.spectral_geom`)

Load this reference when certifying Strassen asymptotic-spectrum tensor bounds, Euclidean intrinsic volumes $V_1$, CAT(0) metric inequalities, or Lean 4 spectral-geometry certificates (`from symrs.tcs import spectral_geom as sg`). Query exact overloads with `python -m symrs.api list symrs.tcs.spectral_geom` and `python -m symrs.api show <symbol>`.

## 1. Mathematical Model & Normalization

- A `WeightedHypergraphTensor` on $k$ sites ($0, \dots, k-1$; `2 <= k <= 12`, default limit `8`) represents $T_W = \bigotimes_{S} \Delta_S(2)^{W(S)}$ with nonnegative rational weights $W(S)$ (`|S| >= 2`: pairs are wires $E_{ab}(2)$, larger subsets are shared diagonals $\Delta_S(2)$).
- The normalized mean width / first intrinsic volume $W(S) = V_1(\operatorname{conv}(x(S)))$ is normalized so a unit segment $[0, 1]$ has $V_1 = 1$:
  - **`d = 1`**: $V_1 = \max x - \min x$ (exact rational; `optimize_1d_exact` finds the global 1D maximum over exact 0–1 cuts).
  - **`d = 2`**: $V_1 = \frac{1}{2}\operatorname{Perimeter}(\operatorname{conv}(x(S)))$ (algebraic: exact rational hull + `Expr` + certified `RealBall` via `intrinsic_volume_2d`).
  - **`d = 3`**: $V_1 = \sum_{e} \|e\|_2 \cdot \frac{\arccos(\hat{n}_1 \cdot \hat{n}_2)}{2\pi}$ (transcendental: exact rational 3D hull topology + outward-rounded `RealBall` via `intrinsic_volume_3d`; unit square embedded in 3D gives `2`, unit cube encloses `3`).
  - **`d >= 4`**: unsupported for general exact $V_1$ (`ValueError`).
- **Crofton / 1D-cut boundary**: Because Euclidean $V_1$ averages 1D projected widths, no Euclidean placement in any dimension beats the exact 1D max cut for a single nonnegative-weight hypergraph ratio $\sum W(S) V_1(S) / V_1(J)$. Use `d = 2, 3` placements to certify *relative* comparisons ($H(T; x)$ vs. $H(U; x)$), and use calibrated non-Euclidean primitives (`evaluate_calibrated_tripod`, giving exact `Fraction(9, 4)` on `triangle()`) to surpass the Euclidean triangle lock of `2`.

## 2. Explicit Axiom Profiles & String Tags

Every certificate records its exact `AxiomProfile`; bounds apply only under the stated premises.

| Preset constructor | Included axioms | Typical use |
| :--- | :--- | :--- |
| `AxiomProfile.base_spectral()` | `non_negativity`, `normalization`, `subset_monotonicity`, `wire_triangle_inequality`, `subadditivity` (intersecting submodularity + Strassen–Behrend $2\delta_3 \le \text{perim}$) | Unconditional spectral-point baseline |
| `AxiomProfile.euclidean_triangle()` | `BaseSpectral` + `euclidean_triangle_perimeter` ($2\delta_3 = \text{perim}$) | Locks $K_3$ (`triangle()`) at exact LP bound `2` |
| `AxiomProfile.cat0_metric()` | `BaseSpectral` + `cat0_ptolemy` + `cat0_quad` (Berg–Nikolaev) | 4- and 5-point CAT(0) metric inequalities |
| `AxiomProfile.euclidean_chart(d)` | `BaseSpectral` (+ `euclidean_triangle_perimeter` for $d \ge 2$) + `euclidean_gram_psd_{d}d` | Finite-dimensional Euclidean Gram PSD & rank $\le d$ |
| `AxiomProfile.calibrated_tripod()` | `BaseSpectral` + `calibrated_tripod` ($d_{ij}/\delta_J = 3/4$ on 3 sites) | Reproduces exact `9/4` on `triangle()` |

- Custom profiles (`AxiomProfile.custom(name, tags)`, `.with_axiom(tag)`, `.without_axiom(tag)`) require exact lowercase snake_case tags (`'cat0_quad'`, `'cat0_ptolemy'`, `'flattening_cut_bound'`, `'euclidean_gram_psd_2d'`, etc.); CamelCase strings raise `ValueError`.

## 3. Canonical Variable Names & Prover Selection Ladder

- **Variable names in metric polynomials**: Always write pair variables in sorted zero-based order `d_i_j` with **`i < j`** (e.g. `d_0_4`, never `d_4_0`). Higher-order subset variables use sorted `delta_i_j_k_...`.
- **Choose the fastest exact prover for your claim** (never throw a 10-variable quadratic inequality directly at CAD):
  1. **Linear inequality in $\delta_S$** → `prove_linear_bound_lp(target, upper_bound, profile)`: exact rational simplex returning a replayable `DualLpCertificate` (Farkas multipliers, `.verify()`, `.to_json()`, `.export_lean4(name)`).
  2. **Homogeneous degree-2 CAT(0) inequality in $d_{ij}^2$ ($k \le 8$)** → `prove_quadratic_cat0_inequality_sos(site_count, poly, profile)`: solves in milliseconds and returns a `NonlinearMetricCertificate` whose `.to_proof_certificate()` replays independently in `symrs.verify.verify_certificate` and exports to Mathlib4.
  3. **General Ptolemy / mixed nonlinear metric inequality ($k \le 5$)** → `prove_metric_inequality_smt(site_count, poly, profile, normalize_edge=(0, 1), backend='nlsat')` (runs the quadratic SOS pre-pass automatically, then `'nlsat'` or `'cad'`; returns `proved`, `counterexample`, or `unknown`).
  4. **Loose LP diagnosis** → `prove_linear_or_separate_cegar(target, upper_bound, profile)`: inspects the LP optimal face and reports exact rational `cat0_quad` / `cat0_ptolemy` deficits on the extremal witness.

## 4. Verified End-to-End Workflows

### Primal Certification (`d = 1, 2, 3`, Tripod & Rectangular Exponent)

```python
from fractions import Fraction
from itertools import product
from symrs.tcs import spectral_geom as sg

tri = sg.WeightedHypergraphTensor.triangle()
line = sg.optimize_1d_exact(tri)
plane = sg.certify_euclidean_placement(tri, 2, [[0, 0], [1, 0], [0, 1]])
tripod = sg.evaluate_calibrated_tripod(tri)
assert line.verify() and line.exact_ratio == 2
assert plane.verify() and plane.exact_ratio == 2
assert tripod.verify() and tripod.exact_ratio == Fraction(9, 4)

cube_v1, facets, edges = sg.intrinsic_volume_3d(list(product((0, 1), repeat=3)))
assert 3 in cube_v1 and (facets, edges) == (6, 12)
assert sg.rectangular_mm_exponent(1, 1, 1) == Fraction(9, 4)
assert sg.rectangular_mm_exponent(1, 1, Fraction(1, 2)) == 2
```

### Dual Proofs (Farkas LP, 5-Point CAT(0) SOS, CEGAR & Lean 4 Export)

```python
from fractions import Fraction
from itertools import combinations
from symrs import verify
from symrs.tcs import spectral_geom as sg

# 1. Exact Farkas LP proof locking K_3 at 2 under EuclideanTriangle
tri = sg.WeightedHypergraphTensor.triangle()
lp_out = sg.prove_linear_bound_lp(tri.to_linear_expr(), 2, sg.AxiomProfile.euclidean_triangle())
assert lp_out.kind == "proved" and lp_out.certificate is not None and lp_out.certificate.verify()
assert "linarith only" in lp_out.certificate.export_lean4("euclid_k3_bound")

# 2. 5-point CAT(0) pentagon SOS proof (verified independently via symrs.verify)
pentagon = (
    "3*(d_0_1^2 + d_1_2^2 + d_2_3^2 + d_3_4^2 + d_0_4^2)"
    " - (d_0_2^2 + d_1_3^2 + d_2_4^2 + d_0_3^2 + d_1_4^2)"
)
sos = sg.prove_quadratic_cat0_inequality_sos(5, pentagon, sg.AxiomProfile.cat0_metric())
assert sos is not None and sos.verify()
proof = sos.to_proof_certificate()
assert proof is not None and verify.verify_certificate(proof).kind == "positivstellensatz_sos"
assert verify.export_lean4(proof).startswith("import Mathlib")

# 3. CEGAR separation exposing exact CAT(0) deficits on an LP extremal witness
diags = {(0, 2), (1, 3)}
terms = [(e, 2 if e in diags else -1) for e in combinations(range(4), 2)] + [((0, 1, 2, 3), 1)]
cegar = sg.prove_linear_or_separate_cegar(sg.LinearSpectralExpr(4, terms), 2, sg.AxiomProfile.cat0_metric())
assert cegar.kind == "separated" and cegar.witness is not None
assert {tag: d for tag, _, d in cegar.witness.violated_nonlinear_axioms} == {
    "cat0_quad": Fraction(1),
    "cat0_ptolemy": Fraction(1, 2),
}
```
