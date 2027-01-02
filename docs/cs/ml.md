# Symbolic Machine Learning

Use `symrs.ml` to check a convergence bound, evaluate a small decision model, or derive an identity without rounding away the parameters. It provides exact tools for optimization, random matrix theory, causal inference, reinforcement learning, and the mathematical foundations of neural networks. These are tools for analyzing models and algorithms, not for training or serving networks.

## Quick Start

Suppose you can take only one gradient step on a convex objective with $L$-Lipschitz gradient and know that your starting point is within distance $R$ of a minimizer. Ask for the best constant step size and replay its Performance Estimation Problem (PEP) certificate using exact rationals.

```python
from fractions import Fraction
from symrs.ml import optim

L, radius_squared = Fraction(5, 2), 1
step, problem, certificate = optim.PepSdp.optimal_one_step_gradient_objective(L, radius_squared)
assert step == Fraction(3, 5)
assert certificate.bound() == Fraction(5, 16)
assert problem.verify_upper_bound(certificate)
```

$$
x_1 = x_0 - h \nabla f(x_0), \qquad
h_{\star} = \frac{3}{2L}, \qquad
f(x_1) - f(x_{\star}) \le \frac{L R^2}{8} \quad
\text{when } \|x_0 - x_{\star}\| \le R.
$$

![Marchenko–Pastur spectra, exact optimization envelopes, and the expected retained update after independent Haar projections](../assets/figures/ml.svg){ .domain-figure }

*Left: Marchenko–Pastur spectra. Center: certified worst-case objective gaps, not observed losses. Right: the exact expected multiplier for an update sandwiched between two independent Haar complement projectors.*

`PepSdp` builds the exact Gram-matrix formulation and checks supplied certificates; it is not a general-purpose SDP solver. The one-step answer is a worst-case guarantee for the stated objective class, not a claim that the same step is optimal for every particular loss.

## Core Workflows

### Differentiate a matrix function without fixing its dimensions

Declare symbolic extents and matrix assumptions before forming the expression. `**` is a matrix power; `.power(...)` remains the entrywise operation. The gradient here does not require eigenvectors or concrete entries.

```python
from fractions import Fraction
import symrs as sr
from symrs.ml import matrix_calc as mc

m, n = sr.dims("m n")
x = sr.MatrixSymbol("X", m, n)
a = sr.MatrixSymbol("A", m, m, spd=True)
s = x @ x.T + a**2
b = mc.BlockMatrix([[x, a]])
assert (b @ b.T).equivalent(s)
f = (s**Fraction(1, 2)).trace()
assert f.gradient(x).equivalent(s**Fraction(-1, 2) @ x)
assert mc.prove_loewner(s**Fraction(-1, 2), a**-1) is not None
identity = sr.MatrixExpr.identity(m)
assert mc.prove_loewner((x @ x.T + identity)**Fraction(-1, 2), identity) is not None
```

$$
\nabla_X \operatorname{tr}\big((XX^{\mathsf T}+A^2)^{1/2}\big)=(XX^{\mathsf T}+A^2)^{-1/2}X,\qquad
(XX^{\mathsf T}+A^2)^{-1/2}\preceq A^{-1}\quad (A\succ0).
$$

Use `Z.relation(...)` or `MatrixRelation(left, right)` to supply equalities; `==` remains structural equality. `simplify(relations)` expands block-matrix sums, transposes, scalar multiples, products, and small powers as well as rational terms, then reduces them by a typed two-sided noncommutative Gröbner basis. Traces are canonical under cyclic permutation and transpose. `equivalent` reports only identities it proves on the common domain; `False` is not a counterexample. An orthonormal symbol has orthonormal columns, and `projector=True` declares a symmetric idempotent.

For directional derivatives use `sr.D(f, x, direction)`. The square-root derivative is represented by a Sylvester solve. General noninteger powers remain formal when exact concrete evaluation is unavailable. `symrs.ml.spectral_calculus` takes an exact compact real SVD to apply divided differences to a singular-value map, rejects hard-clipping kinks, and represents two-sided linear maps and their Frobenius adjoints.

### Certify an inequality or obtain a small exact counterexample

- `prove_psd`, `prove_loewner`, and `prove_operator_order` return certificates for supported rules. `verify_spectral_bound` checks a scalar polynomial profile over a singular-value interval or the signed spectrum of a symmetric dilation using exact CAD. `verify_singular_perturbation_bound` reduces signed singular-value gaps to the Weyl box (operator norm) or Mirsky ball (Frobenius norm). These are reductions with stated hypotheses, not a decision procedure for arbitrary matrix inequalities.
- `TraceSosCertificate.recognize` recognizes a sum of trace squares; `from_gram` factors a supplied rational Gram matrix. `verify` checks the resulting dimension-free trace identity.
- `find_matrix_witness` takes concrete-size polynomial `Matrix` templates and constraints such as rank, principal minors, and exact operator-norm comparisons. It independently verifies returned rational entries. `None` means real infeasibility was proved; an unknown result or nonrational sample raises rather than asserting infeasibility.

### Average a matrix update over Haar frames

`orthogonal_frame_moment` and `unitary_frame_moment` compute exact second and fourth moments. For independent Haar frames, use `haar_projector_sandwich_coefficient` and `haar_skew_sylvester_coefficient` to get scalar multipliers. If the two frames are the same real Haar frame $U$, the expected maps act separately on multiples of the identity, trace-free symmetric matrices, and skew-symmetric matrices. The three `haar_symmetric_*_eigenvalues` helpers return exact `Expr` values in that order:

```python
import symrs as sr
from symrs.ml import matrix_calc as mc

assert mc.haar_symmetric_projector_sandwich_eigenvalues(4, 2) == (
    sr.Q(1, 2), sr.Q(5, 18), sr.Q(1, 6),
)
assert mc.haar_symmetric_projector_cross_eigenvalues(4, 2, [3, 5]) == (
    0, sr.Q(16, 135), sr.Q(8, 45),
)
assert mc.haar_symmetric_skew_sylvester_eigenvalues(4, [3, 5]) == (0, 0, sr.Q(1, 24))
assert mc.haar_skew_sylvester_coefficient(4, 4, [3, 5], symmetric=True) == sr.Q(1, 24)
```

For $P=I_m-UU^{\mathsf T}$ and $W=\sum_i u_i u_i^{\mathsf T}/\lambda_i$, the sandwich averages $PGP$ and the cross term averages $PGW+WGP$. The cross term sums only over the supplied strictly positive $\lambda_i$; an omitted column has zero weight in $W$ but still contributes to $P$. The skew-Sylvester term averages $U\Omega U^{\mathsf T}$, where $H=U^{\mathsf T} G U$ and $\Omega_{ij}=(H_{ij}-H_{ji})/(\lambda_i+\lambda_j)$ off the diagonal. These are averages conditional on the input $G$ and any supplied spectrum, so the frame must still be Haar under that conditioning. The coupled helpers require integer $m\ge2$ and $0\le r\le m$; unresolved bounds become domain conditions. The `symmetric=True` shortcut returns only the skew eigenvalue and requires equal dimensions.

For a coupled unitary Haar frame $U \in U(m, r)$ (replacing transposes by adjoints $U^{\dagger}$ and $\Omega_{ij} = (H_{ij} - H_{ji}^{*})/(\lambda_i + \lambda_j)$ for $H = U^{\dagger} G U$), the three `haar_hermitian_*_eigenvalues` helpers return the exact 2-tuple $(\lambda_{\mathrm{tr}}, \lambda_{\mathfrak{sl}})$ on $\mathbb{C} I_m \oplus \mathfrak{sl}_m(\mathbb{C})$ (with the skew-Sylvester map acting on skew-Hermitian $G^{\dagger} = -G$ inside $i\mathbb{R} I_m \oplus \mathfrak{su}(m)$):

```python
assert mc.haar_hermitian_projector_sandwich_eigenvalues(4, 2) == (
    sr.Q(1, 2), sr.Q(7, 30),
)
assert mc.haar_hermitian_projector_cross_eigenvalues(4, 2, [3, 5]) == (
    0, sr.Q(32, 225),
)
assert mc.haar_hermitian_skew_sylvester_eigenvalues(4, [3, 5]) == (0, sr.Q(1, 30))
```

`gaussian_stein_integrand` computes the divergence side of Gaussian integration by parts **under the expectation**, not a pointwise identity.

### Check a covariance spectral law

For sample covariance $X X^{\top}/n$ with standard Gaussian entries and $p/n \to \gamma$, construct the Marchenko–Pastur law and verify a transform value outside its support. Here $G(z)$ uses the convention $\int (z - \lambda)^{-1}\,d\mu(\lambda)$.

```python
from fractions import Fraction
from symrs.ml import rmt

law = rmt.SpectralLaw.marchenko_pastur(Fraction(1, 2))
assert law.stieltjes_residual(Fraction(21, 5), Fraction(1, 3)).is_zero()
```

$$
u = z G(z) - 1, \qquad u - G(z)(1 + \gamma u) = 0, \qquad
\lambda_{\pm} = (1 \pm \sqrt{\gamma})^2.
$$

The residual checks the algebraic equation but does not choose a root. The physical branch has $z G(z) \to 1$ at infinity. For $\gamma > 1$ the law also has an atom of mass $1 - 1/\gamma$ at zero, outside its continuous density.

### Evaluate and improve a finite policy

A process starts in a waiting state. Waiting earns $1$ and leaves the state unchanged; switching earns $2$ and enters a state that earns $3$ on each subsequent step. Discount rewards by $1/2$. Each `Action` takes a reward followed by its transition probabilities in state order.

```python
from fractions import Fraction
from symrs.ml import rl

mdp = rl.FiniteMdp(
    [[rl.Action(1, [1, 0]), rl.Action(2, [0, 1])], [rl.Action(3, [0, 1])]],
    Fraction(1, 2),
)
random_policy = [[Fraction(1, 2), Fraction(1, 2)], [1]]
assert mdp.evaluate(random_policy).values() == [4, 6]
actions, optimal = mdp.optimize()
assert actions == [1, 0]
assert optimal.values() == [5, 6]
```

### Adjust for a measured confounder

In a binary model, $Z$ affects both treatment $X$ and outcome $Y$. Encode that assumption as directed edges and pass a joint law in variable order `(z, x, y)`, with `y` varying fastest. Identification returns an estimand to evaluate against the observational probabilities.

```python
from fractions import Fraction
from symrs.ml import causal

graph = causal.Admg(["y", "x", "z"], [("z", "x"), ("z", "y"), ("x", "y")])
masses = [Fraction(n, 200) for n in (36, 4, 3, 7, 21, 9, 12, 108)]
law = causal.ObservationalLaw([("z", 2), ("x", 2), ("y", 2)], masses)
identified = causal.identify(graph, ["y"], ["x"])
assert isinstance(identified, causal.Estimand)
assert identified.evaluate(law, [("y", 1), ("x", 1)]) == Fraction(17, 20)
```

$$
P(Y=1 \mid \operatorname{do}(X=1))
= \sum_z P(Y=1 \mid X=1, Z=z) P(Z=z) = \frac{17}{20}.
$$

The graph is an input assumption, not inferred from the probability table. A nonidentified query can return a hedge rather than an estimand.

## Module Map & Reference

| Python namespace | Rust Source | Highlights |
| :--- | :--- | :--- |
| `symrs.ml.matrix_calc` | `crates/cs/ml/src/matrix_calc/` | Typed noncommutative relations, trace normal forms, matrix/tensor AD, Loewner and trace-SOS certificates, exact spectral and rational witness queries, Haar moments, and transformer operators |
| `symrs.ml.spectral_calculus` | `crates/cs/ml/src/matrix_calc/spectral_calculus/` | Singular spectral derivatives, hard clipping, and composable Frobenius-adjoint linear superoperators |
| `symrs.ml.scaling` | `crates/cs/ml/src/scaling/` | Yang–Hu $\mu$P $(a, b, c)$ linear exponent solver, recursive infinite-width NNGP/NTK kernels (linear, ReLU, erf, residual, attention), FlashAttention tiled-vs-dense equivalence checker, and TP/SP/PP symbolic FLOPs/memory/AllReduce roofline equations |
| `symrs.ml.rmt` | `crates/cs/ml/src/rmt/` | Non-crossing partition lattice $NC(n)$, exact Möbius inversion between moments & free cumulants, Voiculescu $R$/$S$-transform power series, free additive/multiplicative convolutions, Stieltjes equations (Wigner, Marchenko–Pastur, free Poisson, Ginibre products), and Gaussian/Stein high-dimensional ridge & random-feature risk |
| `symrs.ml.optim` | `crates/cs/ml/src/optim/` | Performance Estimation Problem (PEP) Gram/slack formulations & dual SOS/Lyapunov verification for GD, NAG, Heavy-Ball, Mirror Descent, Proximal GD, and Local-SGD; tight optimal step sizes; and backward-error modified ODEs/SDEs (via `symrs-sde`) with $+h\|\nabla f\|^2/4$ flatness penalty |
| `symrs.ml.rl` | `crates/cs/ml/src/rl/` | Exact rational/rational-function finite MDP Bellman solvers (value, $Q$, advantage, occupancy), Performance Difference Lemma, policy-gradient / GAE($\lambda$) / Retrace($\lambda$) / IS unbiasedness & optimal baselines, Bradley–Terry & $f$-divergence RLHF/DPO/IPO/KTO/GRPO closed-form optima, finite-action HJB & entropy-regularized LQR, and bandit KL/Pinsker/Lai–Robbins bounds |
| `symrs.ml.causal` | `crates/cs/ml/src/causal/` | DAG/ADMG d-separation & m-separation, complete Shpitser–Pearl ID algorithm returning symbolic estimands or rooted C-forest hedges, polynomial SCM counterfactuals, and finite-support Gâteaux Efficient Influence Functions (EIF) & Neyman orthogonality (ATE/AIPW/DML) |
| `symrs.ml.generative` | `crates/cs/ml/src/generative/` | VP/VE/EDM/Rectified Flow diffusion & stochastic interpolant marginal kernels, SNR, Tweedie's formula, reverse SDE & Probability Flow ODE (`symrs-sde`), score/ELBO weighting equivalences, SPD Gaussian Bures–Wasserstein distance & Monge map, finite Sinkhorn/Schrödinger bridge certificates, and ULA bias / MALA detailed balance |
| `symrs.ml.info_geom` | `crates/cs/ml/src/info_geom/` | Exponential families, dual Bregman divergences, Fisher–Rao metric & natural gradients (`symrs-stats`/`symrs-diffgeom`), exact $f$-divergences & proper scoring rules, exact/bounded RDP & Gaussian DP ($f$-DP) composition/subsampling, 2-player matrix Nash/correlated equilibria, VCG/Myerson auctions, and replicator / entropic OMD Lyapunov analysis |
| `symrs.ml.equivariance` | `crates/cs/ml/src/equivariance/` | $SO(3)$ Clebsch–Gordan / Wigner $3j/6j$ recoupling (`symrs-quantum`), $S_n$ permutation-equivariant Maron orbit bases (Bell/Stirling dimensions), spectral GNN filters & oversmoothing witnesses, and interval/Lipschitz/polytope ReLU robustness certificates (`symrs-verify`) |

See the [Python facade](../../python/symrs/ml.py), [type signatures](../../python/symrs/_ml_stubs.pyi), and [native bindings](../../crates/python/src/domains/cs/ml/mod.rs) for the exposed API. The [crate guide](https://github.com/juliandzzz/symrs/blob/main/crates/cs/ml/README.md) covers Rust usage; the [Python tests](../../python/tests/test_ml.py) check exact results and boundary cases.

[Documentation Index](../index.md)
