# Probability

Use `symrs.stats` to describe uncertain quantities with exact univariate and multivariate laws. Update a prior when data arrive, take moments, compare laws, or infer a posterior in a finite discrete factor graph without sampling.

## Quick Start

Start with a beta prior for a coin’s unknown success probability. After seven successes and three failures, the update adds seven to the first shape parameter and three to the second.

```pycon
>>> from symrs import E
>>> from symrs.stats import Distribution, beta_binomial
>>> prior = Distribution.beta(2, 2)
>>> posterior = beta_binomial(2, 2, successes=7, trials=10)
>>> assert prior.mean() == E("1/2")
>>> assert posterior.mean() == E("9/14") and posterior.variance() == E("3/196")
>>> assert posterior.pdf("1/2") == E("6435/4096")
```

$$
p\mid\mathrm{data}\sim\operatorname{Beta}(9,5),\qquad
f(p\mid\mathrm{data})=6435p^8(1-p)^4\quad(0\le p\le1),\qquad
\mathbb E[p\mid\mathrm{data}]=\frac9{14},\qquad
\operatorname{Var}(p\mid\mathrm{data})=\frac{3}{196}.
$$

![A beta prior and its posterior after a binomial observation, alongside normal, gamma, and exponential densities](../assets/figures/probability.svg){ .domain-figure }

## Core Workflows

### Evaluate a probability on its support

Use `pmf` for a discrete law and `pdf` for a continuous density. For four fair coin tosses, a fractional count has zero mass. A change of variable scales the uniform density by the derivative of the inverse and shifts its support to the supplied image interval.

```pycon
>>> from fractions import Fraction
>>> from symrs import E
>>> from symrs.stats import Distribution, PiecewiseValue
>>> count = Distribution.binomial(4, "1/2")
>>> assert count.pmf(2) == E("3/8") and count.pmf("3/2") == E(0)
>>> density = Distribution.uniform(0, 1).transformed_pdf("y", "y/2", lower=0, upper=2)
>>> assert isinstance(density, PiecewiseValue)
>>> assert density.default.as_rational() == Fraction(1, 2)
>>> assert all(value.as_rational() == 0 for value, *_ in density.branches)
>>> assert [operator for _, operator, *_ in density.branches] == ["nonpositive", "nonnegative"]
```

$$
\Pr(X=2)=\frac38,\qquad \Pr(X=3/2)=0,\qquad
f_Y(y)=\begin{cases}\tfrac12,&0<y<2,\\0,&\text{otherwise},\end{cases}
\quad Y=2U,\quad U\sim\operatorname{Uniform}(0,1).
$$

### Update a rate or a normal mean

For a Poisson rate, supply the sum of the counts and the number of independent unit-exposure observations. For a normal mean with known observation variance, supply the samples themselves; their precision adds to the prior precision.

```pycon
>>> from symrs import E
>>> from symrs.stats import gamma_poisson, normal_inverse_gamma, normal_normal
>>> rate = gamma_poisson(2, 1, total=6, observations=3)
>>> assert rate.mean() == E(2) and rate.variance() == E("1/2")
>>> location = normal_normal(0, 1, 1, [2, 4])
>>> assert location.mean() == E(2) and location.variance() == E("1/3")
>>> joint = normal_inverse_gamma(0, 1, 2, 1, [2])
>>> assert joint.mean() == E(1) and joint.variance_mean() == E("4/3")
```

$$
\lambda\mid\mathrm{counts}\sim\operatorname{Gamma}(8,\text{rate }4),\qquad
\mu\mid(2,4)\sim\mathcal N(2,1/3),\qquad
\mathbb E[\mu\mid 2]=1,\quad \mathbb E[\sigma^2\mid 2]=\frac43
\quad\text{for the joint prior}.
$$

### Measure uncertainty and compare laws

Entropy measures uncertainty within one law. KL divergence takes the first law as the one being measured and the second as the reference; Fisher information describes how much one observation tells you about the parameters.

```pycon
>>> from symrs import E
>>> from symrs.stats import Distribution, entropy, fisher_information, kl_divergence
>>> fair = Distribution.bernoulli("1/2")
>>> assert entropy(fair) == -E("log(1/2)")
>>> normal = Distribution.normal(0, 1)
>>> assert kl_divergence(Distribution.normal(1, 1), normal) == E("1/2")
>>> assert fisher_information(normal) == [[E(1), E(0)], [E(0), E("1/2")]]
```

$$
H(\operatorname{Bernoulli}(1/2))=\ln 2,\qquad
D_{\mathrm{KL}}(\mathcal N(1,1)\,\Vert\,\mathcal N(0,1))=\frac12,\qquad
\mathcal I_{(\mu,\sigma^2)}(0,1)=\begin{pmatrix}1&0\\0&1/2\end{pmatrix}.
$$

### Work with a multivariate law

Start with `MultivariateNormal(mean, covariance)`. Use `marginal(indices)` to keep coordinates in the requested order, `condition(observed, values)` to fix some coordinates and keep the others in their original order, or `affine_pushforward(linear, offset)` to change coordinates. For counts, `Dirichlet.observe_counts` adds the observations to the concentration vector. For vector-valued observations with an unknown mean and covariance, update a `NormalInverseWishart` with `observe(samples)`.

### Condition a finite factor graph

`Factor` stores a dense table over ordered `(variable_id, cardinality)` pairs. States are zero-based and the last axis varies fastest. `FactorGraph.eliminate` restricts the evidence, sums out hidden variables in the supplied order, and returns a normalized posterior and a partition sum. Here the two signal states have prior weights 3 and 1; the observed report has likelihood weights 1 and 4, respectively.

```pycon
>>> from symrs import E
>>> from symrs.stats import Factor, FactorGraph
>>> prior = Factor([(0, 2)], [3, 1])
>>> report = Factor([(0, 2), (1, 2)], [2, 1, 1, 4])
>>> posterior, partition = FactorGraph([prior, report]).eliminate([0], [(1, 1)], [])
>>> assert posterior.scope == [(0, 2)]
>>> assert posterior.values == [E("3/7"), E("4/7")] and partition == E(7)
```

### Describe an algebraic probability model

For a $2\times 2$ contingency table, the four rows of the design below record the two row totals and the two column totals. The toric ideal encodes the polynomial relations of this design. Its Markov move changes four counts while preserving both margins; use either sign of the move when the resulting counts stay nonnegative.

```pycon
>>> from symrs.stats import (conditional_independence_ideal, markov_basis,
...                          maximum_likelihood_degree, toric_ideal)
>>> design = [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]]
>>> cells = ["p00", "p01", "p10", "p11"]
>>> ideal = toric_ideal(design, cells)
>>> assert ideal.contains("p00*p11 - p01*p10")
>>> assert markov_basis(design, cells) == [[1, -1, -1, 1]]
>>> ci = conditional_independence_ideal([2, 2], cells, [([0], [1], [])])
>>> assert ci.equals(ideal) and maximum_likelihood_degree(ci) == 1
```

Each independence statement is `(left_axes, right_axes, given_axes)` with zero-based axes; an empty conditioning block means marginal independence. List cells with the last axis varying fastest. Unlisted axes are summed out before forming the minors. The ideal alone does not impose normalization or positivity.

### Check whether latent parameters are determined by observables

Two named moments can determine a pair of parameters only up to exchange. The map below has full generic Jacobian rank, so its fiber is finite, but its degree is two rather than one.

$$
(a,b)\longmapsto\left(\frac{a+b}{2},\frac{a^2+b^2}{2}\right),
\qquad \operatorname{rank}J=2,\quad \dim F=0,\quad \deg F=2.
$$

```pycon
>>> from symrs.stats import latent_identifiability
>>> result = latent_identifiability(
...     ["a", "b"], [("mean", "(a+b)/2"), ("pair", "(a^2+b^2)/2")]
... )
>>> assert (result.jacobian_rank, result.fiber_dimension, result.degree) == (2, 0, 2)
```

A generic degree of one means global identifiability over the complex numbers. A positive-dimensional fiber has `degree=None`. For rational observables the map is considered where the normalized denominators are nonzero. This calculation neither tests identifiability at a particular observation nor incorporates real inequalities or parameter bounds.

## API at a Glance

| `symrs.stats` entry point | Use it to… |
| --- | --- |
| `Distribution.normal(mean, variance)`, `log_normal(log_mean, log_variance)`, `exponential(rate)`, `gamma(shape, rate)`, `beta(alpha, beta)` | Construct continuous laws. |
| `Distribution.uniform(lower, upper)`, `chi_squared(degrees_of_freedom)`, `cauchy(location, scale)` | Construct other continuous laws. |
| `Distribution.poisson(rate)`, `geometric(p)`, `binomial(trials, p)`, `bernoulli(p)` | Construct discrete laws. |
| `Distribution.pdf`, `.pmf`, `.cdf`, `.transformed_pdf`; `PiecewiseValue` | Evaluate a law, or inspect branches when the support condition is symbolic. |
| `Distribution.mean`, `.variance`, `.skewness`, `.kurtosis`, `.mgf`, `.cf`, `.independent_sum` | Get a moment or transform, or combine a supported pair of independent laws. |
| `beta_binomial`, `gamma_poisson`, `normal_normal`, `normal_inverse_gamma` | Compute conjugate posteriors; `NormalInverseGamma` also provides marginal moments and a predictive law. |
| `entropy`, `shannon_entropy`, `kl_divergence`, `fisher_information` | Compute exact information measures, including entropy of an explicit probability vector. |
| `MultivariateNormal(mean, covariance)` | Inspect `mean` and `covariance`, evaluate `log_pdf(x)`, `entropy()`, or `kl_divergence(reference)`, and construct marginals, conditionals, or affine images. |
| `Dirichlet(concentration)` | Compute `mean()`, `variance()`, `covariance()`, or `entropy()` and update with `observe_counts(counts)`. |
| `Wishart(degrees_of_freedom, scale)`, `NormalInverseWishart(location, kappa, degrees_of_freedom, scale)` | Compute Wishart `mean()`, componentwise `variance()`, and `log_normalizer()`; update the normal–inverse-Wishart prior with `observe(samples)`. |
| `Factor(scope, values)`, `FactorGraph(factors)` | Call `eliminate(query, evidence, order)` to return `(posterior, partition)`; inspect the posterior’s `scope` and `values`. |
| `toric_ideal(design, variables)`, `markov_basis(design, variables)` | Build the kernel ideal of a Laurent monomial map or compute moves that connect its nonnegative integer fibers. |
| `conditional_independence_ideal(shape, cells, statements)` | Generate the ideal of a conjunction of categorical independence statements. |
| `latent_identifiability(parameters, observables)` | Inspect `jacobian_rank`, `fiber_dimension`, and `degree` of the generic complex fiber. |
| `maximum_likelihood_degree(model)` | Count generic complex multinomial likelihood critical points on a `PolynomialIdeal`. |

## Guarantees, Internals & Verification

??? info "Mathematical contracts"

    - Gamma takes **rate**, not scale; log-normal parameters describe the natural logarithm. The geometric law counts trials through the first success, so its support starts at 1. PDFs and PMFs are support-aware, CDFs are right-continuous, and symbolic parameters retain unresolved domain conditions.
    - `transformed_pdf` requires a caller-supplied differentiable inverse on the correct open image interval and returns zero outside it. SymRS does not certify the inverse.
    - Moments are returned where defined: Cauchy has no ordinary mean or variance, and a point mass has no standardized skewness or kurtosis. The real MGF $\mathbb E[e^{tX}]$ carries convergence restrictions; Cauchy and log-normal have no MGF on a neighborhood of zero. The characteristic function $\mathbb E[e^{itX}]$ takes real $t$ and can remain symbolic, as for the log-normal integral.
    - Conjugate updates assume independent observations under the stated likelihood. Normal–normal fixes the observation variance; normal–inverse-gamma updates both location and variance. The latter uses **scale** for the inverse-gamma prior.
    - Beta shapes and Dirichlet concentrations must be positive. `Distribution::beta` and `Dirichlet::new` reject contradictory symbolic inputs such as $(a,-a)$, whose total is zero. In Rust, `BetaPrior::predictive_binomial(0, 0)` returns unit mass with both prior positivity conditions intact.
    - **Univariate information:** entropy and directed KL use natural logs. Beyond identical-law comparisons, univariate KL supports same-family normal, exponential, gamma, Bernoulli, and Poisson pairs, and may give positive infinity on a support mismatch. Per-observation Fisher information supports normal `(mean, variance)`, gamma `(shape, rate)`, exponential `(rate)`, and Poisson `(rate)` away from rate zero.
    - **Multivariate laws:** covariances and scales must be real symmetric positive definite in the exact rational-function fragment; unresolved positivity is carried as a domain condition. A Gaussian affine map must have full row rank, so singular images are not ordinary densities supported by this API. Gaussian conditioning requires a nonempty proper subset of distinct coordinates. Wishart and normal–inverse-Wishart require degrees of freedom greater than $d-1$ in dimension $d$. For normal–inverse-Wishart, `location` is a prior parameter, not a claim that a moment exists.
    - **Factor graphs:** query and evidence must be disjoint; the order must list every hidden variable exactly once. Tables must have consistent cardinalities and nonnegative real weights. A provably zero evidence partition rejects the request; otherwise the posterior retains a nonzero-partition condition when needed. The partition is an evidence probability only for a normalized input graph. Intermediate dense table size grows with the product of cardinalities in the eliminated bucket.
    - **Algebraic statistics:** Markov bases use a reduced Gröbner basis and need not be minimal. The likelihood degree uses the normalized, reduced model and counts only critical points on its smooth locus for generic data, not for a specified sample. Coordinates identically zero on the whole model impose no likelihood term; the remaining coordinates must be nonzero at counted points. The bindings use the native algebraic statistics resource limits.

??? info "Rust entry points and limits"

    [`symrs-stats`](../../crates/math/stats/Cargo.toml) owns the implementation; see the [Python module](../../python/symrs/stats.py), [type signatures](../../python/symrs/_domain_stubs.pyi#L9572), and [native bindings](../../crates/python/src/math/stats/mod.rs). Exact scalar inputs can use rational strings such as `"1/3"`.

    | Rust entry point | Key operations |
    | --- | --- |
    | [`symrs_stats::Distribution`](../../crates/math/stats/src/lib.rs) | The same twelve constructors, `pdf`, `cdf`, `pmf`, `pmf_at`, `transformed_pdf`, `mean`, `variance`, `skewness`, `kurtosis`, `excess_kurtosis`, `mgf`, `cf`, `cgf`, `independent_sum`, `entropy`, `kl_divergence`, `fisher_information`. |
    | [`bayes::BetaPrior`](../../crates/math/stats/src/bayes.rs) | `new(alpha, beta)`, `observe_binomial(successes, trials)`, `observe_bernoulli(success)`, `distribution`, `predictive_bernoulli`, `predictive_binomial(successes, trials)`. |
    | `bayes::GammaPrior` | `new(shape, rate)`, `observe_poisson(total, observations)`, `distribution`, `predictive_pmf(count)`. |
    | `bayes::NormalKnownVariance` | `new(mean, variance, observation_variance)`, `observe(&samples)`, `distribution`, `predictive`. |
    | `bayes::NormalInverseGamma` | `new(location, kappa, shape, scale)`, `observe(&samples)`, `mean`, `variance`, `variance_mean`, `variance_variance`, `predictive_pdf`, `predictive_mean`, `predictive_variance`. |
    | [`info::shannon_entropy`](../../crates/math/stats/src/info.rs) | Entropy of an exact finite probability vector. |
    | [`multivariate`](../../crates/math/stats/src/multivariate.rs) · `MultivariateNormal`, `Dirichlet`, `Wishart`, `NormalInverseWishart` | Rust uses `::new` for the same laws and accepts `SymbolicExprMatrix` for covariance, scale, and linear maps. |
    | [`graphical`](../../crates/math/stats/src/graphical.rs) · `Factor`, `FactorGraph` | `Factor::new(scope, values)`, `FactorGraph::new(factors)`, `eliminate(&query, &evidence, &order)`; errors use `FactorError`. |
    | [`algebraic`](../../crates/math/stats/src/algebraic/mod.rs) | Toric and conditional-independence ideals, Markov bases, rational-model identifiability, and likelihood degree. See the [extension type signatures](../../python/symrs/_stats_sde_ext_stubs.pyi). |

    Explicit count operations are capped at 4,096. Inspect `ProbabilityError` on Rust `Result` values rather than treating an error as a zero probability. Python maps native domain errors to `ValueError`; argument conversion can fail separately.

??? info "Tests, demo, and benchmarks"

    - `cargo test -p symrs-stats` includes the [probability unit suite](../../crates/math/stats/src/lib.rs).
    - `.venv/bin/python -B -m pytest -p no:cacheprovider python/tests/test_stats.py -q` runs the [Python regressions](../../python/tests/test_stats.py). The [engineering demo](../../demos/engineering_bio_verify.py#L58) shows a conjugate update and Fisher information.
    - The [multivariate](../../crates/math/stats/src/multivariate.rs), [factor graph](../../crates/math/stats/src/graphical.rs), and [Python domain](../../python/tests/test_dom_geom_stats.py) regressions cover coordinate order, conjugate updates, and exact normalization.
    - See the [benchmark and audit notes](../BENCHMARKS.md). This crate has no dedicated Cargo benchmark; the [workspace SymPy comparison](../../scripts/bench_sympy_vs_symrs.py) times generic symbolic-matrix operations, not this API.

[Documentation Index](../index.md)
