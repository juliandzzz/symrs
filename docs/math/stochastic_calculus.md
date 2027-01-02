# Stochastic Calculus

An equation driven by Brownian noise describes how a random state evolves over time. Use `symrs.sde` to change calculus conventions, derive equations for observables and densities, or follow moments without sampling. When you need a numerical expectation, compile a symbolic step for seeded simulation or emit a standalone kernel.

## Quick Start

Model an Ornstein–Uhlenbeck process: the drift pulls the state toward 2 while a Brownian driver pushes it around. Ask how the mean and second raw moment evolve.

```pycon
>>> from symrs import E
>>> from symrs.sde import SdeSystem
>>> process = SdeSystem(["x"], "t", ["8/5*(2-x)"], [["11/20"]])
>>> moments = process.moment_ode_system(2)
>>> mean, mean_rate = moments.equation([1])
>>> second, second_rate = moments.equation([2])
>>> assert mean_rate == E("16/5") - E("8/5") * mean
>>> assert second_rate == E("121/400") + E("32/5") * mean - E("16/5") * second
```

$$
\frac{d}{dt}\mathbb E[X_t]=\frac{16}{5}-\frac85\mathbb E[X_t],\qquad
\frac{d}{dt}\mathbb E[X_t^2]=\frac{121}{400}+\frac{32}{5}\mathbb E[X_t]-\frac{16}{5}\mathbb E[X_t^2].
$$

![Ornstein–Uhlenbeck sample paths, exact mean, and a one-standard-deviation envelope](../assets/figures/stochastic_calculus.svg){ .domain-figure }

The plotted paths start at $X_0=1/5$. The shaded band spans one standard deviation on either side of the exact mean.

## Core Workflows

### Change conventions and differentiate an observable

With state-dependent noise, the same process has different drift terms in Stratonovich and Itô form. Convert to Itô and use Itô’s lemma to obtain the drift and noise coefficients for the squared state.

```pycon
>>> from symrs import E
>>> from symrs.sde import SdeSystem
>>> stratonovich = SdeSystem.scalar("x", "t", "-x", "2*x", convention="stratonovich")
>>> ito = stratonovich.in_convention("ito")
>>> assert ito.drift == [E("x")]
>>> assert ito.in_convention("stratonovich").drift == stratonovich.drift
>>> drift, noise = ito.ito_lemma("x**2")
>>> assert drift == E("6*x**2") and noise == [E("4*x**2")]
>>> assert ito.infinitesimal_generator("x**2") == drift
```

$$
dX_t=-X_t\,dt+2X_t\circ dW_t=X_t\,dt+2X_t\,dW_t,\qquad
d(X_t^2)=6X_t^2\,dt+4X_t^2\,dW_t.
$$

### Write the forward equation for the density

For the process in the quick start, Fokker–Planck turns drift and diffusion into a PDE for the density $p(x,t)$. `symbolic_equation` returns the two sides.

```pycon
>>> from symrs import E
>>> from symrs.sde import SdeSystem
>>> process = SdeSystem.scalar("x", "t", "8/5*(2-x)", "11/20")
>>> assert process.covariance() == [[E("121/400")]]
>>> density_time, density_rate = process.fokker_planck().symbolic_equation("p")
```

$$
\partial_t p=-\partial_x\!\left[\frac85(2-x)p\right]+\frac{121}{800}\partial_x^2p.
$$

### Add discounting with Feynman–Kac

Use a risk-neutral stock price with drift $rS$ and noise coefficient $\sigma S$. With discount rate $r$, the backward equation for the value $V(S,t)$ is the Black–Scholes PDE before any terminal or boundary conditions are imposed.

```pycon
>>> from symrs import E
>>> from symrs.sde import SdeSystem
>>> stock = SdeSystem.scalar("S", "t", "r*S", "sigma*S")
>>> assert stock.backward_equation().symbolic_equation("V") == (
...     stock.feynman_kac(0).symbolic_equation("V")
... )
>>> lhs, rhs = stock.feynman_kac("r").symbolic_equation("V")
>>> assert rhs == E(0)
```

$$
\partial_t V+rS\,\partial_S V+\tfrac12\sigma^2 S^2\,\partial_S^2 V-rV=0.
$$

### Follow the variance

`MomentSystem` can also express the rate of change of a coordinate variance. For the process in the quick start, the rates vanish at mean 2 and variance $121/1280$. The stationary law is Gaussian.

```pycon
>>> from symrs import E
>>> from symrs.sde import SdeSystem
>>> process = SdeSystem.scalar("x", "t", "8/5*(2-x)", "11/20")
>>> variance, variance_rate = process.moment_ode_system(2).variance_equation(0)
>>> assert variance_rate.expand() == E("121/400") - E("16/5") * variance
```

$$
\frac{d}{dt}\operatorname{Var}(X_t)=\frac{121}{400}-\frac{16}{5}\operatorname{Var}(X_t),\qquad
p_{\infty}(x)=\frac{1}{\sqrt{121\pi/640}}\exp\!\left(-\frac{640}{121}(x-2)^2\right).
$$

### Differentiate a diffusion or form a sensitivity weight

`malliavin_variation(system)` converts to Itô and returns the noise-time jump and coefficient Jacobians of the variational equation. `bel_delta_weight` takes the actual initial-state flow Jacobian and a direction and returns the integrand of an Itô integral, not the integral itself. For scalar geometric Brownian motion, `gbm_vega_weight` instead returns an explicit terminal weight for a volatility sensitivity.

### Compile a step and estimate a discounted payoff

Construct a `SymbolicStep` with a fresh time-step symbol and one fresh increment symbol per Brownian driver. Choose a terminal payoff and compile a `FeynmanKacKernel` with parameters in their intended runtime order. Unlike `SdeSystem.feynman_kac(discount_rate)`, which constructs a PDE, the kernel estimates a discounted terminal expectation by fixed-step Monte Carlo. An optional `TerminalWeight` can use initial state, elapsed duration, total Brownian increments, terminal state and time, and parameters.

### Lift a polygonal path to its rough signature

Each straight segment contributes a truncated tensor exponential. Their ordered product satisfies
Chen’s identity, and shuffle identities check individual pairs of words exactly. Words use zero-based
coordinate numbers; `terms()` includes the empty word with coefficient one. No time coordinate is
added implicitly.

```python
from fractions import Fraction
from symrs.sde import PathSignature

first = PathSignature([(0, 0), (1, 0)], order=2)
second = PathSignature([(1, 0), (1, 1)], order=2)
corner = PathSignature([(0, 0), (1, 0), (1, 1)], order=2)
assert corner.verify_chen(first, second)
assert corner.verify_shuffle([0], [1])
assert corner.levy_area(0, 1) == Fraction(1, 2)
assert corner.log_signature()[(1, 0)] == -Fraction(1, 2)
```

The area convention is $A_{ij}=(S_{ij}-S_{ji})/2$, the signed area closed by the endpoint chord.

### Subtract a divergent SPDE tree

Use spatial dimension 1 for KPZ and 2 or 3 for $\Phi^4_2$ or $\Phi^4_3$. The model grades
space-time white noise by $|\Xi|=-(2+d)/2-\kappa$ with positive $\kappa$. Heat integration
adds two minus the parabolic derivative order. Supply the bare expectations of connected
symbols as `(tree, value)` pairs; omitted values are zero. The BPHZ character is evaluated
on forests multiplicatively.

```python
from fractions import Fraction
from symrs.sde import RegularityStructure, RegularityTree

phi4_2 = RegularityStructure(2, "1/10")
x = RegularityTree.noise().integrate()
x2 = RegularityTree.product([x, x])
assert phi4_2.homogeneity(x2) == -Fraction(1, 5)
assert phi4_2.bphz_counterterm(x2, [(x2, 2)]) == -2
```

This is the finite zero-Taylor algebra of supplied trees, not a renormalizer for a full SPDE
model or a computation of its analytic expectations.

## API at a Glance

| `symrs.sde` entry point | Use it to… |
| --- | --- |
| `SdeSystem(states, time, drift, diffusion, *, convention="ito")`, `SdeSystem.scalar(state, time, drift, diffusion, *, convention="ito")` | Build an Itô or Stratonovich diffusion. |
| `SdeSystem.in_convention`, `.drift`, `.covariance()` | Convert the drift convention and inspect the drift or diffusion covariance. |
| `SdeSystem.ito_lemma`, `.infinitesimal_generator` | Get the Itô drift and Brownian coefficients, or apply the spatial generator. |
| `SdeSystem.backward_equation()`, `.fokker_planck()`, `.feynman_kac(discount_rate)`; `SdePde.symbolic_equation(field_name)` | Derive the two sides of a symbolic PDE. |
| `SdeSystem.moment_ode_system`; `MomentSystem.equation`, `.variance_equation` | Derive a closed set of moment ODEs; query a raw moment by exponent tuple or a variance by coordinate. |
| `malliavin_variation(system)` | Inspect `MalliavinVariation.jump`, `.drift_jacobian`, and `.diffusion_jacobians`, or call `.scalar_affine_derivative(elapsed, brownian_increment, state_at_noise_time, noise_time)`. |
| `bel_delta_weight(system, initial_state_jacobian, direction, horizon)`, `gbm_vega_weight(volatility, horizon, brownian_increment)` | Return a `BelDeltaWeight` with an `integrand` column, or return the scalar GBM Vega expression. |
| `SymbolicStep(system, scheme, dt, increments)`, `SdeScheme` | Derive simultaneous next-state `expressions`; choose `EulerMaruyama`, `Milstein`, `StratonovichHeun`, or `WeakTaylor2`. |
| `TerminalPayoff.expression(expression)`, `.positive_part(expression)`, `.indicator_positive(expression)`; `TerminalWeight(expression, initial, elapsed, brownian)` | Choose a scalar payoff, its positive part, or the indicator of strict positivity; optionally bind a terminal multiplier. |
| `FeynmanKacKernel(step, parameters, discount_rate, payoff, *, weight=None)` | With `run(initial, parameters, time, steps, paths, seed)`, return `(discounted_mean, weighted_mean_or_none)` for `time=(start, end)`; `emit_rust()` and `emit_c99()` return standalone source. |
| `PathSignature(points, order)` | Inspect sparse tensor and log-signature coefficients, verify Chen and shuffle identities, or compute Lévy area. |
| `RegularityTree`, `RegularityStructure(space_dimension, kappa)` | Build parabolic symbols, grade them, and apply zero-Taylor BPHZ counterterms to a finite expectation table. |

## Guarantees, Internals & Verification

??? info "Mathematical contracts"

    - In $dX=b\,dt+\sigma\,dW$, rows of $\sigma$ follow state order and each column has one independent standard Brownian driver. Starting from a Stratonovich drift, add $\tfrac12\sum_{j,k}\sigma_{jk}\partial_j\sigma_{ik}$ to component $i$ to obtain the Itô drift. Conversion leaves $\sigma$ unchanged.
    - With $D=\sigma\sigma^{\mathsf T}$ and Itô drift $b$, the spatial generator is $Lf=b\cdot\nabla f+\tfrac12\sum_{i,j}D_{ij}\partial_i\partial_j f$. Itô’s lemma adds $\partial_t f$ and returns the noise coefficients $\nabla f\,\sigma$.
    - Fokker–Planck gives $\partial_t p=L^*p=-\sum_i\partial_i(b_ip)+\tfrac12\sum_{i,j}\partial_i\partial_j(D_{ij}p)$. Feynman–Kac gives $\partial_t u+Lu-cu=0$ for discount rate $c$. These are symbolic equations, not PDE solvers.
    - Dynkin moment equations require polynomial drift and covariance in the state variables and closure on the requested raw-moment basis. They assume the moments and the hypotheses of Dynkin’s formula; they do not supply a closure approximation.
    - **Malliavin and BEL:** the affine closed form requires one state, one Brownian driver, and state-independent slopes $\partial_x b$ and $\partial_x\sigma$. The drift slope may vary with time if its integral over the interval can be certified finite. The diffusion slope must be time-independent. Unsupported cases return `None`. The BEL integrand requires a positive horizon, a coordinate-independent direction and horizon, and full row rank diffusion. Identically singular covariance is rejected; symbolic nonsingularity remains conditional. The caller supplies the actual flow Jacobian and must justify differentiability, pathwise rank, and integrability. Neither routine certifies those assumptions. The GBM Vega weight is not a general parameter sensitivity and assumes a payoff with no explicit volatility dependence.
    - **Discretization and simulation:** Milstein rejects noncommuting diffusion fields or brackets it cannot reduce to zero; it does not simulate Lévy areas. `WeakTaylor2` requires one Brownian driver. Kernels require supported real expressions and guards (e.g. unknown predicate types are rejected), positive step and path counts, an increasing time interval, and finite inputs. Rates are integrated by trapezoidal quadrature; no boundary clipping is implicit. The output is a binary64 sample mean, not an exact expectation or a proof that a supplied weight gives the desired sensitivity.

??? info "Rust entry points and limits"

    [`symrs-sde`](../../crates/math/sde/Cargo.toml) owns the implementation; see the [Python module](../../python/symrs/sde.py), [diffusion type signatures](../../python/symrs/_domain_stubs.pyi#L10033), [rough-path type signatures](../../python/symrs/_stats_sde_ext_stubs.pyi), and [native bindings](../../crates/python/src/math/sde/mod.rs). Exact scalar inputs can use rational strings such as `"1/3"`.

    | Rust entry point | Key operations |
    | --- | --- |
    | [`symrs_sde::SdeSystem`](../../crates/math/sde/src/lib.rs) | `new(states, time, convention, drift, diffusion)` or `scalar(state, time, convention, drift, diffusion)`; `drift`, `in_convention`, `covariance`, `ito_lemma`, `infinitesimal_generator`, `backward_equation`, `fokker_planck`, `feynman_kac`, `moment_odes`. |
    | `SdeConvention`, `ItoDifferential` | Select `Ito` or `Stratonovich`; inspect the Itô differential with `drift` and `brownian_coefficients`. |
    | `SdePde`, `MomentSystem` | Get `symbolic_equation(field_name)` or `residual(&field)` for an explicit candidate field; query `equation(&powers)`, `variance_equation(coordinate)`, and `process_domain`. |
    | `symrs_sde` free functions | `ito_lemma`, `infinitesimal_generator`, `backward_equation`, `fokker_planck`, and `feynman_kac` also accept the system explicitly. |
    | [`malliavin`](../../crates/math/sde/src/malliavin.rs) | The same three free functions and symbolic return types; `scalar_affine_derivative` can return `Option<Piecewise>`. |
    | [`codegen`](../../crates/math/sde/src/codegen/mod.rs) | `SymbolicStep::new`, `FeynmanKacKernel::new`, `run`, `emit_rust`, `emit_c99`; Rust uses a time range for `run` and variants for `TerminalPayoff`. |
    | [`rough_paths`](../../crates/math/sde/src/rough_paths/mod.rs) | Exact word signatures and zero-Taylor regularity structures, using default Hopf degree, term, and step budgets in Python. |

    Systems allow up to 16 states and 16 noise drivers. Moment construction caps total order at 32 and the basis at 256 entries. Rust reports fallible results as `SdeError`, `MomentError`, `MalliavinError`, or `CodegenError`; Python maps native domain errors to `ValueError` and argument conversion can fail separately.

??? info "Tests, demo, and benchmarks"

    - `cargo test -p symrs-sde` includes the [SDE unit suite](../../crates/math/sde/src/tests.rs), with mixed Itô terms and the Black–Scholes PDE.
    - `.venv/bin/python -B -m pytest -p no:cacheprovider python/tests/test_sde.py -q` runs the [Python regressions](../../python/tests/test_sde.py). The [engineering demo](../../demos/engineering_bio_verify.py#L60) uses Itô’s lemma and Feynman–Kac.
    - The [Malliavin/BEL](../../crates/math/sde/src/malliavin.rs), [kernel](../../crates/math/sde/tests/feynman_kac_codegen.rs), and [Python domain](../../python/tests/test_dom_geom_stats.py) regressions cover guarded weights, step restrictions, and compiled simulation.
    - See the [benchmark and audit notes](../BENCHMARKS.md). This crate has no dedicated Cargo benchmark; the [workspace SymPy comparison](../../scripts/bench_sympy_vs_symrs.py) times generic symbolic-matrix operations, not this API.

[Documentation Index](../index.md)
