# Theoretical Computer Science

Use `symrs.tcs` to compute exact invariants for Boolean functions, prove that polynomial constraints are inconsistent, or analyze an algorithm or graph. Where an operation returns a certificate, replay it separately to check the claim without relying on floating-point tolerances.

## Quick Start

Find the minimum degree needed to approximate two-bit OR uniformly to error at most $1/5$. The solver returns both a polynomial that meets the tolerance and a signed Hamming-layer witness that rules out degree one.

```python
from fractions import Fraction
from symrs.tcs import TcsLimits, boolean

f = boolean.SymmetricFunction.from_truth_table(boolean.BooleanFunction.disjunction(2))
epsilon = Fraction(1, 5)
proof = f.approximate_degree(epsilon, limits=TcsLimits(max_states=16))
assert proof.degree == 2
assert [proof.polynomial.evaluate(w) for w in range(3)] == [0, 1, 1]
assert f.verify_approximant(proof.polynomial, epsilon)
assert proof.lower_degree_witness is not None
assert f.verify_dual_polynomial(1, epsilon, proof.lower_degree_witness)
```

$$
p(w) = \frac{w(3-w)}{2}, \quad w \in \{0, 1, 2\}, \qquad
\widetilde{\deg}_{1/5}(\operatorname{OR}_2) = 2.
$$

![Walsh spectrum of three-bit OR, triangle chromatic polynomial, and tensor spectral LP optima by axiom profile](../assets/figures/tcs.svg){ .domain-figure }

*From left: squared Walsh coefficients by degree, exact coloring counts on the triangle’s chromatic polynomial, and exact LP optima for the unit-weight tensor triangle under three axiom profiles.*

## Core Workflows

### Count proper colorings from the Tutte polynomial

Build a triangle from three undirected unit-weight edges. The Tutte and chromatic polynomials use the edge multiset, not the numerical conductances.

```python
from symrs import E
from symrs.tcs import spectral_graph

graph = spectral_graph.WeightedGraph.from_edges([(0, 1, 1), (1, 2, 1), (2, 0, 1)])
assert graph.tutte_polynomial().to_expr() == E("x^2 + x + y")
assert graph.chromatic_polynomial().to_expr() == E("q^3 - 3*q^2 + 2*q")
```

$$
\chi_{K_3}(q) = q(q-1)(q-2), \qquad \chi_{K_3}(3) = 6.
$$

### Replay a polynomial refutation

The constraints $x^2-2=0$ and $x-1=0$ cannot hold together. Search for cofactors of a Nullstellensatz certificate and replay the resulting identity with a degree bound of two. A search at degree one finds no certificate; that does not make the equations satisfiable.

```python
from symrs import polynomial
from symrs.tcs import proof_complexity

variables = ["x"]
axioms = [polynomial("x^2 - 2", variables), polynomial("x - 1", variables)]
certificate = proof_complexity.search_nullstellensatz(variables, axioms, 2)
assert certificate is not None
assert certificate.verify(variables, axioms, 2)
assert proof_complexity.search_nullstellensatz(variables, axioms, 1) is None
```

$$
-(x^2-2)+(x+1)(x-1)=1.
$$

A search result remembers the ordered axioms as well as the cofactors, so it
can be replayed independently and exported without repeating the search:

```python
from symrs import verify

proof = certificate.to_proof_certificate()
assert proof is not None
audit = verify.verify_certificate(proof)
assert audit.statistics == {"generators": 2}
assert certificate.export_lean4() == verify.export_lean4(proof)
coq = certificate.export_coq()
isabelle = certificate.export_isabelle()
```

A `NullstellensatzCertificate` constructed directly from cofactors is not bound
to any axioms. It can still be checked with `verify(variables, axioms, max_degree)`,
but `to_proof_certificate()` returns `None` and export raises `ValueError`.
See [Program Verification](verification.md#recover-and-export-an-exact-sos-proof)
for the independent verifier and export requirements.

### Certify an online competitive ratio

For discrete ski rental with a buy cost of three days of rent, the optimum against an oblivious adversary is $27/19$. The exact linear program provides a primal adversarial distribution and a matching dual bound.

```python
from fractions import Fraction
from symrs.tcs import algorithms

model = algorithms.randomized_ski_rental(3)
proof = algorithms.certify_competitive_ratio(model)
assert proof.objective_value == Fraction(27, 19)
assert proof.boundedness.objective_upper_bound == proof.objective_value
assert model.verify_optimality(proof)
```

### Certify asymptotic tensor spectral bounds

The unit-weight triangle represents the square matrix-multiplication tensor $\langle 2,2,2\rangle$. A line placement certifies $2$, and the calibrated unit-arm tripod gives $9/4$ under its explicit non-Euclidean premise. The Euclidean triangle identity also gives an exact LP upper bound of $2$; these bounds apply to their stated profiles, not to an unrestricted tensor exponent.

```python
from fractions import Fraction
from symrs import verify
from symrs.tcs import spectral_geom as sg

triangle = sg.WeightedHypergraphTensor.triangle()
line = sg.optimize_1d_exact(triangle)
assert line.verify() and line.exact_ratio == 2
tripod = sg.evaluate_calibrated_tripod(triangle)
assert tripod.verify() and tripod.exact_ratio == Fraction(9, 4)

outcome = sg.prove_linear_bound_lp(
    triangle.to_linear_expr(), 2, sg.AxiomProfile.euclidean_triangle()
)
farkas = outcome.certificate
assert farkas is not None and farkas.verify() and farkas.tight_lp_bound == 2
lean4 = farkas.export_lean4("euclidean_triangle_bound")
assert "theorem euclidean_triangle_bound" in lean4

# In C_5, multiply the sum of squared sides by 3 and subtract the squared diagonals.
pentagon = (
    "3*(d_0_1^2 + d_1_2^2 + d_2_3^2 + d_3_4^2 + d_0_4^2)"
    " - (d_0_2^2 + d_1_3^2 + d_2_4^2 + d_0_3^2 + d_1_4^2)"
)
sos = sg.prove_quadratic_cat0_inequality_sos(5, pentagon, sg.AxiomProfile.cat0_metric())
assert sos is not None and sos.verify()
proof = sos.to_proof_certificate()
assert proof is not None and verify.verify_certificate(proof).kind == "positivstellensatz_sos"
assert verify.export_lean4(proof).startswith("import Mathlib")
```

Both exports state their premises explicitly. For the pentagon, the SOS proof checks the five-point inequality under the CAT(0) quadrilateral axioms:

$$
3\sum_{i=0}^{4} d_{i,i+1}^{\,2} - \sum_{i=0}^{4} d_{i,i+2}^{\,2} \ge 0 \qquad \text{(indices modulo 5)}.
$$

Metric targets use `d_i_j` with `i < j`. Use `prove_metric_inequality_smt` to look for an exact counterexample when the SOS proof does not succeed; an `unknown` result does not settle the inequality.

#### Spectral-geometry conventions & prover ladder

| Layer / Profile | Scope & exact semantics |
| :--- | :--- |
| **Dimensional stratification** | $V_1$ is normalized so $V_1([0, 1]) = 1$: `d = 1` solves exact global 0–1 cuts (`optimize_1d_exact`); `d = 2` computes exact rational convex hulls with symbolic `Expr` + `RealBall` half-perimeter; `d = 3` computes exact rational hull topology with outward-rounded `RealBall` dihedral angles $\sum_e \|e\|_2 \arccos(\hat{n}_1 \cdot \hat{n}_2) / (2\pi)$; `d >= 4` is rejected. By Crofton averaging, nonnegative Euclidean hypergraph ratios never exceed the 1D max cut, so surpassing `2` on $\langle 2, 2, 2 \rangle$ requires non-Euclidean calibrated primitives (`evaluate_calibrated_tripod`). |
| **Axiom profiles** | Every certificate records an explicit `AxiomProfile`: `base_spectral()` (monotone, triangle, intersecting submodularity, Strassen–Behrend $2\delta_3 \le \text{perimeter}$), `euclidean_triangle()` ($2\delta_3 = \text{perimeter}$), `cat0_metric()` (Ptolemy + Berg–Nikolaev), `euclidean_chart(d)` (Gram PSD + rank $\le d$), and `calibrated_tripod()` ($d_{ij}/\delta_J = 3/4$ on 3 sites). Custom profiles accept exact lowercase snake_case tags (e.g. `cat0_quad`, `cat0_ptolemy`). |
| **Prover ladder** | Use `prove_linear_bound_lp` for exact Farkas bounds over $\delta_S$, `prove_quadratic_cat0_inequality_sos` for fast degree-2 CAT(0) cones ($k \le 8$, producing an independently replayable `symrs.verify.ProofCertificate`), `prove_metric_inequality_smt` (`nlsat` / `cad`) for general low-site metric inequalities or counterexamples, and `prove_linear_or_separate_cegar` to diagnose exact CAT(0) violations on LP extremal witnesses. |

## Module Map & Reference

| Python namespace | Rust source | Highlights |
| :--- | :--- | :--- |
| `symrs.tcs.boolean` | [`boolean`](../../crates/cs/tcs/src/boolean/mod.rs) | Walsh spectra, influences and noise stability; sensitivity, block sensitivity and minimum certificates; Hamming-layer symmetrization and minimax approximants with dual witnesses. |
| `symrs.tcs.algebraic_complexity` | [`algebraic_complexity`](../../crates/cs/tcs/src/algebraic_complexity/mod.rs) | Partial-derivative and shifted-partial matrices; Jacobian rank over the characteristic-zero function field; binary catalecticants and Waring rank over the algebraic closure of $\mathbb{Q}$; Brent identities for Strassen’s seven-term algorithm and its tensor square. |
| `symrs.tcs.proof_complexity` | [`proof_complexity`](../../crates/cs/tcs/src/proof_complexity/mod.rs) | Bounded-degree Nullstellensatz search and independent proof export; replay of polynomial calculus, resolution and cutting planes; sum-of-squares pseudo-expectations, moment matrices and positivity certificates. |
| `symrs.tcs.algorithms` | [`algorithms`](../../crates/cs/tcs/src/algorithms/mod.rs) | Master and Akra–Bazzi recurrence analysis, factor-revealing LPs for competitive and approximation ratios, symbolic Chernoff bounds, local-lemma witnesses and exact Shearer tests. |
| `symrs.tcs.spectral_graph` | [`spectral_graph`](../../crates/cs/tcs/src/spectral_graph/mod.rs) | Weighted multigraph Laplacians, Kirchhoff spanning-tree cofactors, resistance and commute times, Ihara zeta, Ramanujan tests, Tutte and derived counting polynomials. |
| `symrs.tcs.spectral_geom` | [`spectral_geom`](../../crates/cs/tcs/src/spectral_geom/mod.rs) | Intrinsic volumes, Euclidean and calibrated placements, exact LP Farkas bounds, CAT(0) SOS and SMT proofs, and CEGAR separation. |

### Exact values, conventions, and limits

- Cube tables and Fourier coefficients are indexed by numeric bit masks, with
  coordinate zero in the least significant bit. Boolean Fourier operations and
  their full-cube dual tests use `False → +1`, `True → −1`; symmetric approximate
  degree uses `False → 0`, `True → 1`. A rational table supplies its own encoding.
- Exact rational inputs accept Python integers and `fractions.Fraction`; rational
  results use `Fraction`. Symbolic operations use SymRS expressions, polynomials,
  and matrices. A Waring rank over the algebraic closure need not be a rational
  rank; verifying Brent identities proves an upper bound, not a rank lower bound.
- Electrical computations use nonnegative rational conductances. Ihara zeta uses
  unit weights, and the Ramanujan test also requires a connected regular graph.
  Graph counting polynomials use the underlying edge multiset, regardless of
  conductances.
- The finite harmonic matching LP certifies its model, not an all-instances
  guarantee for RANKING.
- `TcsLimits` bounds explicit states, dense matrix entries, and algorithm-specific
  work; LP solvers also accept separate arithmetic budgets via
  `algorithms.LinearProgramLimits`. An exhausted budget raises `ValueError` and
  does not establish a negative answer. Likewise, a bounded search finding no
  refutation does not establish satisfiability. Wrong Python argument types raise
  `TypeError`.

See the [Python facade](../../python/symrs/tcs.py), [type signatures](../../python/symrs/_tcs_stubs.pyi), and [native bindings](../../crates/python/src/domains/cs/tcs/mod.rs) for the exposed API. The [crate guide](https://github.com/juliandzzz/symrs/blob/main/crates/cs/tcs/README.md) covers Rust usage; the [Python tests](../../python/tests/test_tcs.py) check exact results and boundary cases.

[Documentation Index](../index.md)
