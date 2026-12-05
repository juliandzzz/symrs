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

![Walsh spectral weight by degree for three-bit OR and the triangle chromatic polynomial](../assets/figures/tcs.svg){ .domain-figure }

*The Walsh panel sums squared coefficients at each degree using the sign encoding of three-bit OR. The polynomial panel shows the triangle’s chromatic polynomial as a curve, with integer arguments marking actual color counts.*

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

## Module Map & Reference

| Python namespace | Rust source | Highlights |
| :--- | :--- | :--- |
| `symrs.tcs.boolean` | [`boolean`](../../crates/cs/tcs/src/boolean/mod.rs) | Walsh spectra, influences and noise stability; sensitivity, block sensitivity and minimum certificates; Hamming-layer symmetrization and minimax approximants with dual witnesses. |
| `symrs.tcs.algebraic_complexity` | [`algebraic_complexity`](../../crates/cs/tcs/src/algebraic_complexity/mod.rs) | Partial-derivative and shifted-partial matrices; Jacobian rank over the characteristic-zero function field; binary catalecticants and Waring rank over the algebraic closure of $\mathbb{Q}$; Brent identities for Strassen’s seven-term algorithm and its tensor square. |
| `symrs.tcs.proof_complexity` | [`proof_complexity`](../../crates/cs/tcs/src/proof_complexity/mod.rs) | Bounded-degree Nullstellensatz search; replay of polynomial calculus, resolution and cutting planes; sum-of-squares pseudo-expectations, moment matrices and positivity certificates. |
| `symrs.tcs.algorithms` | [`algorithms`](../../crates/cs/tcs/src/algorithms/mod.rs) | Master and Akra–Bazzi recurrence analysis, factor-revealing LPs for competitive and approximation ratios, symbolic Chernoff bounds, local-lemma witnesses and exact Shearer tests. |
| `symrs.tcs.spectral_graph` | [`spectral_graph`](../../crates/cs/tcs/src/spectral_graph/mod.rs) | Weighted multigraph Laplacians, Kirchhoff spanning-tree cofactors, resistance and commute times, Ihara zeta, Ramanujan tests, Tutte and derived counting polynomials. |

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
