# symrs-ml

Exact mathematics for machine learning theory. Derive a matrix gradient before choosing a width, identify an intervention from a graph, or check a convergence certificate with rational arithmetic. The crate returns mathematical objects—expressions, probability kernels, matrices, or witnesses—not floating-point fits or trained models.

## Differentiate, then choose the dimension

For a rectangular matrix, the gradient of `tr(XᵀX)` is `2X`. Here neither dimension is known when the pullback is constructed.

```rust
use std::num::NonZeroUsize;
use symrs_ml::{Expr, SymbolicExprMatrix, matrix_calc::*};

let x = MatrixVar::new("X", Shape::new(Dimension::named("m"), Dimension::named("n")));
let input = MatrixExpr::variable(x.clone());
let loss = input.transpose().matmul(&input)?.trace()?;
let gradient = loss.gradient(&x)?;

let mut env = MatrixBindings::default();
env.define_dimension("m", NonZeroUsize::new(1).unwrap());
env.define_dimension("n", NonZeroUsize::new(2).unwrap());
env.bind(x, SymbolicExprMatrix::from_rows(vec![vec![3.into(), (-2).into()]])?)?;
let result = env.evaluate(&gradient)?;
assert_eq!(result.entry(0, 0)?, Expr::integer(6));
assert_eq!(result.entry(0, 1)?, Expr::integer(-4));
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Two other exact calculations

The centered unit semicircle has only its second free cumulant nonzero. Its fourth moment counts the two noncrossing pairings, not all three pairings.

```rust
use symrs_ml::{Expr, rmt::Moments};

let cumulants = [0, 1, 0, 0].map(Expr::integer);
let semicircle = Moments::from_free_cumulants(&cumulants);
assert_eq!(semicircle.coefficients(), &[0, 1, 0, 2].map(Expr::integer));
assert_eq!(semicircle.free_cumulants(), cumulants);
```

A common cause opens an observational path. Conditioning on that common cause blocks the path; conditioning on a collider, by contrast, can open a path.

```rust
use symrs_ml::causal::Admg;

let fork = Admg::new(&["Z", "X", "Y"], &[("Z", "X"), ("Z", "Y")], &[])?;
assert!(!fork.d_separated(&["X"], &["Y"], &[])?);
assert!(fork.d_separated(&["X"], &["Y"], &["Z"])?);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Domain guide

| Module | What to use it for |
| --- | --- |
| `matrix_calc` | `MatrixExpr` builds shape-checked matrix products, transposes, traces, inverses, log determinants, Hadamard/Kronecker products, and row-normalization layers. `TensorExpr` contracts or permutes arbitrary axes without constructing Jacobians. Use `frechet` for a pushforward, `pullback` for a vector–Jacobian product, and `gradient` for scalar output. Attention, LoRA, Gauss–Newton, categorical Fisher, K-FAC, and relative-angle RoPE are built on these conventions. |
| `scaling` | Classify and solve Yang–Hu width exponents for the specified fixed-depth MLP, propagate NNGP/NTK pairs through linear, ReLU, erf, residual, or attention layers, check tiled online attention against a dense polynomial identity, and model tensor/sequence/pipeline-parallel work, memory traffic, and communication. The roofline is a schedule model, not a latency measurement. |
| `rmt` | Enumerate the noncrossing refinement lattice; convert moment and free-cumulant prefixes; compute R/S transforms and both free convolutions. `spectral` constructs Stieltjes polynomial residuals; `risk` supplies ridge bias–variance decompositions, Gaussian Stein coefficients, and explicitly delimited random-feature limits. |
| `optim` | `PepSdp` builds exact Gram and interpolation inequalities and checks dual upper bounds. The method-specific constructors expose descent decompositions, sharp GD steps, quadratic heavy-ball spectral tuning, and local-SGD moment recursions. `backward` constructs the modified dynamics and leading implicit regularizer. |
| `rl` | Solve rational-function Bellman systems under explicit stochastic hypotheses, or evaluate and optimize rational finite discounted policies, compute occupancies, advantages and policy-gradient identities, and construct REINFORCE, GAE, Retrace and importance-sampling returns. `preference` distinguishes the reward-optimal policy from the losses and gradients used to fit it. `continuous` handles entropy-regularized HJB/LQR; `bandit` computes information-theoretic bounds. |
| `causal` | Build DAGs or ADMGs, test d-/m-separation, and run joint interventional ID. The result is a scoped observational sum/product/ratio estimand or a pair of hedge forests. Use `scm` for polynomial counterfactuals and paths, and `eif` for finite-support pathwise influence and nuisance derivatives. |
| `generative` | Construct VP/VE/EDM kernels, stochastic interpolants, reverse SDEs and probability-flow ODEs; compare denoising, implicit and sliced score objectives. `gaussian_transport` derives Gaussian Monge maps and Bures costs from SPD covariances or checks supplied witnesses. `entropic_transport` checks finite bridge scalings and dual optimality; `langevin` analyzes ULA and MALA. |
| `info_geom` | Derive finite exponential-family duality, Fisher metrics and natural gradients; compute support-aware finite divergences and proper scores. `privacy` distinguishes assumed guarantees, directional Rényi calculations, and composition bounds. `games` finds finite Nash witnesses and correlated equilibria, and studies truthful transfers and replicator and entropic online mirror-descent dynamics. |
| `equivariance` | Construct exact SO(3) coupled bases and Sₙ permutation orbit bases, including finite-label dimension corrections. Compute graph polynomial filters and verify oversmoothing bounds. Bound ReLU outputs on boxes or verify a rational polytope query with formal certificates/counterexamples. |

## How to read an exact result

- A formal series prefix has unknown higher coefficients. A polynomial Stieltjes residual is not a root-selection oracle. A bound based on an ensemble assumption is not a result about an arbitrary dataset.
- In learned infinite-head attention, softmax moments need not be elementary. The returned Gaussian functional includes the exact integrand and joint covariance, including Q/K score derivatives. It is not softmax evaluated at the mean score.
- Matrix differentiation is on the common differentiability domain (e.g. positive determinant for real `logdet`, nonzero preactivations for a ReLU derivative). A K-FAC factorization is an approximation to a general Fisher block, not an unconditional identity.
- Positivity, overlap, regularity, independence and normalization requirements are given on the domain-specific constructors. Algorithms that cannot produce a witness within their supported algebraic or resource domain report an error or an inconclusive outcome rather than substituting a numerical guess.

Run `cargo test -p symrs-ml --all-targets` and `cargo test -p symrs-ml --doc` from the workspace. For development conventions, see [AGENTS.md](../../../AGENTS.md).
