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

![Marchenko–Pastur spectral densities at several aspect ratios beside convergence bounds for gradient descent and Nesterov acceleration](../assets/figures/ml.svg){ .domain-figure }

*The Marchenko–Pastur support widens as the feature-to-sample ratio increases. The optimization panel compares certified worst-case objective-gap bounds across iterations, not observed loss curves.*

`PepSdp` builds the exact Gram-matrix formulation and checks supplied certificates; it is not a general-purpose SDP solver. The one-step answer is a worst-case guarantee for the stated objective class, not a claim that the same step is optimal for every particular loss.

## Core Workflows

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
| `symrs.ml.matrix_calc` | `crates/cs/ml/src/matrix_calc/` | Dimension-free shape-checked matrix DAGs and arbitrary-rank tensor contractions, exact forward/reverse AD (including Kronecker adjoints), softmax/RMSNorm/LayerNorm/Attention/LoRA derivatives, categorical Fisher & K-FAC blocks, and RoPE inner-product identities |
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
