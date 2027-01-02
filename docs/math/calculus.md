# Calculus

Use SymRS to find derivatives, local approximations, limits, and integrals without rounding exact quantities. Start with `integrate` when you need an antiderivative, or with `series` when a polynomial near a point is easier to work with than the original function.

## Quick Start

Find an antiderivative of a polynomial times a decaying exponential. SymRS returns one antiderivative, without an arbitrary constant; expanding its derivative recovers the original integrand.

```pycon
>>> import symrs as sr
>>> x = sr.Symbol("x")
>>> f = x**2 * sr.exp(-x)
>>> F = sr.integrate(f, x)
>>> sr.diff(F, x).expand() == f
True
>>> F
```

$$
F(x)=-(x^2+2x+2)e^{-x}
$$

Pass the bounds to `integrate` so SymRS checks the whole shaded interval before evaluating the endpoints.

```pycon
>>> sr.integrate(f, (x, 0, 3)).simplify()
```

$$
\int_0^3 x^2 e^{-x}\,dx = F(3)-F(0) = 2-17e^{-3}
$$

![The integrand and antiderivative with shaded area, beside sine and four Taylor polynomials](../assets/figures/calculus_integration.svg){ .domain-figure }

*The left panel shows the area you can compute by subtracting antiderivative values, while the right shows how successive Taylor polynomials follow sine near zero.*

## Core Workflows

### Compute an exact definite integral

A local primitive need not hold across a pole. For instance, the integral of $1/x$ from $-1$ to $1$ diverges even though the endpoint values of $\log|x|$ agree. Pass both bounds to check the interval. Use `sr.Q` for exact fractions and `sr.oo` or `-sr.oo` for infinite endpoints.

```pycon
>>> import symrs as sr
>>> x = sr.Symbol("x")
>>> sr.integrate(x**2, (x, 0, 2)) == sr.Q(8, 3)
True
>>> sr.integrate(sr.exp(-x), (x, 0, sr.oo))
Expr(1)
```

$$
\int_0^2 x^2\,dx = \frac{8}{3}
$$

### Approximate a function near a point

At zero, increasing the Taylor order preserves more of the exact sine coefficients. The returned polynomial does not include a certified bound on the approximation error.

```pycon
>>> import symrs as sr
>>> x = sr.Symbol("x")
>>> [sr.series(sr.sin(x), x, point=0, order=n) for n in (1, 3, 5, 7)]
```

$$
\begin{aligned}
T_1(x)&=x,\\
T_3(x)&=x-\frac{x^3}{6},\\
T_5(x)&=x-\frac{x^3}{6}+\frac{x^5}{120},\\
T_7(x)&=x-\frac{x^3}{6}+\frac{x^5}{120}-\frac{x^7}{5040}.
\end{aligned}
$$

At zero, `series` also handles supported fractional powers of a vanishing base. For example, `sr.series((sr.sqrt(1 + x) - 1)**sr.Q(3, 2), x, 0, 5)` retains the terms of degrees $3/2$, $5/2$, $7/2$, and $9/2$ on the valid real side.

### Read local behavior from a singular expression

A removable hole does not prevent a limit from existing. At a pole, a residue answers a different question: it gives the coefficient of the reciprocal term in the local Laurent expansion.

```pycon
>>> import symrs as sr
>>> from symrs.calculus import residue
>>> x = sr.Symbol("x")
>>> sr.limit((sr.exp(x) - 1) / x, x, 0), residue(sr.exp(x) / x**2, x, 0)
>>> residue(1 / x, x, sr.oo)
-1
```

$$
\lim_{x\to 0}\frac{e^x-1}{x}=1,\qquad
\operatorname{Res}_{x=0}\frac{e^x}{x^2}=1
$$

### Choose a substitution or integrate by parts

For $u=x^2$, the factor $2x$ supplies the derivative of $u$. Give `substitute_integral` a fresh symbol for $u$; the result is a certified primitive in $x$.

```pycon
>>> import symrs as sr
>>> x, u = sr.symbols("x u")
>>> f = 2*x * sr.cos(x**2)
>>> sr.substitute_integral(f, x, x**2, u) == sr.sin(x**2)
True
```

For $\int x e^x\,dx$, choose $u=x$ and pass $dv/dx=e^x$ as the second argument.

```pycon
>>> F = sr.integrate_by_parts(x, sr.exp(x), x)
>>> sr.diff(F, x).equals(x * sr.exp(x))
True
```

### Distinguish an elementary obstruction from a missing answer

`risch` decides elementary integrability for supported expressions in logarithm and exponential towers. For the Gaussian, replay the certificate that no elementary primitive exists.

```pycon
>>> import symrs as sr
>>> x = sr.S("x")
>>> f = sr.exp(-x**2)
>>> decision = sr.risch(f, x)
>>> decision.status
'non_elementary'
>>> decision.certificate is not None and decision.certificate.verify()
True
```

With `special=True`, `risch` also looks for special-function primitives. Here it finds the same expression as `integrate`:

$$
F(x) = \frac{\sqrt{\pi}}{2}\operatorname{erf}(x).
$$

```pycon
>>> result = sr.risch(f, x, special=True)
>>> result.status, result.antiderivative == sr.integrate(f, x)
('special', True)
>>> [r.status for r in sr.batch_integrate([x, f, sr.E("f(x)")], x)]
['elementary', 'special', 'unsupported']
```

`unsupported` means the method could not decide. Inspect `.unsupported_reason`; neither an unsupported input nor an exhausted work limit proves non-elementarity.

## API at a Glance

| Python entry point | Use it to… |
| --- | --- |
| `symrs.diff`, `symrs.series`, `symrs.limit` | Differentiate, expand near a point, or find a limit. |
| `symrs.calculus.multivariate_taylor`, `symrs.calculus.AsymptoticSeries` | Expand in several variables or work with Laurent terms and a cutoff. |
| `symrs.integrate` | Find a primitive or evaluate a supported integral with bounds. |
| `symrs.risch`, `symrs.batch_integrate` | Request an elementary decision, allow special functions, or inspect a batch in input order. |
| `symrs.integrate_by_parts`, `symrs.substitute_integral` | Choose the factors or change of variable yourself. |
| `symrs.calculus.residue` | Extract residues at finite points or at infinity. |
| `symrs.calculus.fourier_transform`, `symrs.calculus.mellin_transform`, `symrs.calculus.laplace_transform` | Change to a transform domain; inverse functions are also available. |

## Guarantees, Internals & Verification

### Mathematical Model & Guarantees

??? info "Derivatives, local series, and limits"

    - `differentiate` computes a formal derivative on the expression DAG, memoizing shared subexpressions. It preserves source `DomainCondition`s and emits new requirements where the derivative needs them. For example, real `arcsin` is defined on `[-1, 1]`, but its derivative requires an argument in `(-1, 1)`. A retained predicate is not a proof that it holds. An unsupported head or arity is an error.
    - `taylor_series(f, x, n)` is exact in $\mathbb{Q}[x]/(x^{n+1})$. At zero it supports rational arithmetic with integer powers, `exp`, `sin`, and `cos` of arguments with zero constant term, and `log` of arguments with constant term one. Negative powers need a nonzero constant term. Order is capped at 512, absolute power at 4,096. This formal result does not certify convergence or a numerical remainder bound. `rational_taylor_series_at_point` specializes to rational expressions at a rational center and requires the source to be defined there.
    - `laurent_series(f, x, n)` extracts rational coefficients through exponent $n$, with tail $O(x^{n+1})$ on some two-sided punctured neighborhood. Exact leading terms certify supported nonzero and positive guards. Internal Taylor precision increases on demand up to `min(512, n + 256)`; input order is at most 256, expression size and intermediate nonzero terms at most 4,096. An unresolved leading coefficient, unproved guard, or essential or logarithmic singularity is an error, not a guessed expansion.
    - `multivariate_taylor` uses centered monomials of **total degree** at most $n$, returning an exact polynomial and remainder order $n+1$. Centers must be independent of all expansion variables, and the domain must be certified at the center. The implementation bounds order and variable count at 32 and also bounds term count, expression size, and powers.
    - `math::AsymptoticSeries` is a formal sparse Laurent polynomial over $\mathbb{Q}$, optionally with a `BigO` cutoff: exponents below it are known (omissions are zero); coefficients at or above it are unknown. Arithmetic propagates the first unknown exponent. `from_expr` uses the certified Laurent engine for coefficients but discards its domain information. `remove_o` discards the tail; it does not prove that the original series terminates.
    - `limit_at` certifies real approaches to a rational point or signed infinity. It shifts a finite point or uses the reciprocal coordinate at infinity, checks source guards on the requested side(s), and compares local series. The bounded Gruntz-style fallback compares selected exponential, power, and logarithmic scales, not arbitrary nested growth classes. Certificates record the target, coordinate change, and evidence. Finite values, signed infinities, proven divergence, no approach, unknown, unsupported input, and exhausted budgets are distinct. Default Taylor and node limits are 512 and 8,192.

??? info "Residues and transforms"

    - `residue` extracts the coefficient of $(z-z_0)^{-1}$ from a certified germ. Supported centers are unguarded Gaussian rationals or rational multiples of `Pi`; supported forms include rational arithmetic and selected elementary and Gamma heads. Uncertified branches and unsupported singularities are rejected. At infinity, compute the residue at zero of $-f(1/u)/u^2$, not of $f(1/u)$ alone.
    - Fourier transforms use ordinary frequency: forward kernel $e^{-2\pi ikx}$, inverse kernel $e^{2\pi ikx}$ with no prefactor. The bounded rule set includes distributional identities such as $\delta(ax+b)=\delta(x+b/a)/|a|$ for real $a\ne0$. Parameter-only guards are retained; source-variable guards must hold on the integration domain. Polynomial degrees and distributional derivative orders are bounded by 16.
    - Mellin transforms use $\int_0^\infty x^{s-1}f(x)\,dx$ and return an **open** strip for $\Re(s)$. Strip endpoints may be unbounded, and convergence in a trigonometric strip need not be absolute. For sums, the common certified strip may be smaller than the true strip after cancellation. An explicit inverse strip fixes the contour relative to the poles, so it can change the answer.
    - The extended Laplace transform is one-sided: a unit impulse at the origin has unit mass and one strictly before it contributes zero. The transform supports affine impulses and positively oriented Heaviside delays; `Heaviside(0)` itself is $1/2$. Forward transforms retain convergence conditions where required. The inverse accepts rational functions over $\mathbb{Q}$ with at most a constant polynomial part and an optional nonnegative rational delay. Linear and quadratic poles give elementary terms; higher-degree irreducible factors, including repeated poles, give exact `RootSum` terms whose dummy ranges over distinct complex roots of the factor. A constant part gives an impulse, and the result is defined for nonnegative time.

??? info "Definite versus indefinite integration"

    - A certified primitive establishes $F'(x)=f(x)$ locally on the common domain of the integrand and primitive. It does not certify continuity across a branch boundary. Inspect `Expr.conditions` before using a local formula.
    - `integrate_interval` checks the real interval and retains parameter guards. Supported improper integrals require convergence at each infinite endpoint separately. SymRS does not take a Cauchy principal value.
    - For strictly increasing rational bounds, `definite_integral` returns a finite value with its certificate or distinguishes divergence, unsupported input, and exhausted resources.

### Module Map & Reference

#### Python API

??? info "Detailed Python signatures and result types"

    Import module operations from [`symrs.calculus`](../../python/symrs/calculus.py) or use the corresponding `Expr` methods as listed below.

    ###### Classes

    | Class | Constructors | Properties & Methods |
    | --- | --- | --- |
    | `Expr` | `Expr(value)`; see [core expression constructors](symbolic_core.md#api-at-a-glance). | `.diff(x)`, `.diff(x, 2)`, `.diff(x, y)`, `.diff(x, 2, y, 1)`, `.limit(variable, target)`, `.series(variable, order)` or `.series(variable, point, order)`, `.integrate(variable)`, `.integrate_with_steps(variable)`. Use the module functions below for signed `oo` targets or definite integrals. |
    | `AsymptoticSeries` | `AsymptoticSeries(var, terms, remainder=None)`, `AsymptoticSeries.from_expr(expr, var, order)` | `.to_expr()`, `.remove_o()`; `+`, `-`, `*`, `/` combine formal series. `terms` is an iterable of `(exponent, coefficient)` pairs. |
    | `RischResult` | Returned by `risch` or as an entry of `batch_integrate`. | `.status`: `elementary` or `special` gives `.antiderivative`; `non_elementary` gives `.certificate`; `unsupported` gives `.unsupported_reason`. Unused fields are `None`. |
    | `NonElementaryCertificate` | Available on a proved negative decision. | `.reason`, `.integrand`, `.variable`, `.generator`; `.verify()` replays the obstruction. |
    | `StepOverview` | Returned as the middle item of `expr.integrate_with_steps(variable)` → `(primitive, overview, steps)`; not directly constructed. | `.title`, `.summary`, `.steps`; supports `len(overview)`. |
    | `GosperCertificate` | Returned by a successful `gosper_sum(...)`. | `.antidifference`, `.multiplier`, `.polynomial_degree_bound`, `.shift_quotient`, `.variable`; `.verify()`. |
    | `CreativeTelescopingCertificate` | Returned by `creative_telescoping_geometric(...)`. | `.first_valid_index`, `.geometric_ratio`, `.gosper_certificate`, `.polynomial_antidifference`, `.recurrence_coefficients`; `.verify()`, `.verify_at(n)`. |

    ###### Module Functions

    | Function | Purpose |
    | --- | --- |
    | `diff(expr, var, *rest, order=None)` | Differentiate in sequence, e.g. `diff(f, x, 2, y)`. For a single variable, `order=` accepts a positive integer. |
    | `series(expr, var, point=0, order=6)` | Return the Taylor polynomial at an exact rational center, or a supported fractional-power expansion at zero. Retains degrees through `order`; does not certify the remainder. |
    | `multivariate_taylor(expr, point, order)` | Expand at a sequence of `(var, center)` pairs; returns `(polynomial, remainder_order)`. |
    | `limit(expr, var, target)` | Take a two-sided real limit at a finite target or a limit at `oo` or `-oo`. Returns a `LimitResult` (`.value` for finite `Expr`, `.is_positive_infinity` / `.is_negative_infinity` for signed infinity); raises `ValueError` for a non-value outcome. |
    | `residue(expr, var, point)` | Use an exact finite point or `oo` for the residue at infinity. |
    | `dirac_delta(arg)`, `heaviside(arg)`, `fourier_transform(expr, x, k)`, `inverse_fourier_transform(expr, k, x)` | Build distributions and take Fourier transforms. |
    | `mellin_transform(expr, x, s)`, `inverse_mellin_transform(expr, s, x, *, strip=None)` | Mellin transform returns `(image, (lower, upper))` or `None`. Each bound can be `None`. |
    | `laplace_transform(expr, time, frequency)`, `inverse_laplace_transform(expr, frequency, time)` | Use the extended Laplace backend. |
    | `integrate(expr, var, lower=None, upper=None)` | Return a local primitive or pass `(var, lower, upper)` or separate bounds for a checked definite integral. Finite symbolic bounds retain domain conditions. Signed infinities and, for eligible trigonometric polynomials, rational multiples of `pi` are supported. |
    | `risch(expr, var, *, special=False, max_extensions=None, max_degree=None, max_rde_degree=None)` | Decide elementary integrability. Set `special=True` to also try special functions. Both modes honor optional work limits. |
    | `batch_integrate(expressions, var)` | Return a list of `RischResult` objects in input order, as with `risch(expr, var, special=True)`. |
    | `integrate_by_parts(u, dv, var)`, `substitute_integral(integrand, var, u_expr, u_sym)` | Return a certified primitive in `var` after the requested step. |
    | `summation(expr, limits)`, `gosper_sum(ratio_or_term, k, *, term=False)`, `creative_telescoping_geometric(...)` | Sum exact terms or obtain a summation certificate. See the [Holonomic Functions guide](holonomic.md) for certificate-producing summation. |

    Transform functions return `None` for unsupported forms; invalid input types raise.

#### Rust API

??? info "Rust types and entry points"

    ##### Types & Methods

    | Type | Constructors | Key Methods |
    | --- | --- | --- |
    | [`ExprExt`](../../crates/symrs/src/expr_ext.rs) | Implemented for `Expr`; import `symrs::prelude::ExprExt`. | `.diff(variable)`, `.limit(variable, target)`, `.series(variable, point, order)`, `.integrate(variable)`. The variable accepts a name such as `"x"`. `.integrate` returns the guarded local expression. |
    | [`TaylorSeries`](../../crates/symrs/src/math/analysis/series.rs) | Returned by `expr.series(...)` or `taylor_series(...)`. | `.center()`, `.order()`, `.coefficients()`, `.coefficient(degree)`, `.domain_conditions()`, `.to_expr()`. |
    | [`LaurentSeries`](../../crates/symrs/src/math/analysis/laurent/mod.rs) | Returned by `laurent_series(...)`. | `.order()`, `.lowest_exponent()`, `.remainder_order()`, `.coefficients()`, `.coefficient(exponent)`, `.domain()`, `.domain_conditions()`, `.to_expr()`. |
    | [`AsymptoticSeries`](../../crates/symrs/src/math/analysis/multivariate_series.rs) | `AsymptoticSeries::new(...)` or `::from_expr(...)`. For a `LaurentSeries` with domain evidence, use `asymptotic_series(...)`. | `.variable()`, `.coefficient(exponent)`, `.remainder()`, `.add(...)`, `.sub(...)`, `.mul(...)`, `.div(...)`, `.pow(...)`, `.compose(...)`, `.differentiate()`, `.integrate()`, `.truncate(...)`, `.remove_o()`, `.to_expr()`. |
    | `BigO` | `BigO::new(order)` | `.order()`. |
    | `MultivariateTaylorSeries` | Returned by `multivariate_taylor(...)`. | `.point()`, `.remainder_order()`, `.to_expr()`. |
    | [`LimitTarget`](../../crates/symrs/src/math/analysis/limits/mod.rs) | `LimitTarget::AtRational { point, direction }`, `::PositiveInfinity`, `::NegativeInfinity` | Select a supported approach to the target. |
    | `LimitLimits` | `LimitLimits::default()` or a struct literal. | Bounds for `limit_at`. |
    | `GeneralLimitOutcome` | Returned by `expr.limit(...)` or `limit_at(...)`. | Match `Certified`, `NoApproach`, `Unknown`, `Unsupported`, or `ResourceLimit`. |
    | `CertifiedLimit` | Payload of `GeneralLimitOutcome::Certified`. | Fields `.value` and `.certificate`. |
    | `LimitValue` | Inspect `CertifiedLimit.value`. | Match `Finite`, `Infinite`, or `Divergent`. |
    | [`ConvergenceStrip`](../../crates/symrs/src/math/analysis/integral_transforms/mellin.rs) | `ConvergenceStrip::new(lower, upper)` or returned with the Mellin image. | `.lower_bound()`, `.upper_bound()`. |
    | [`DefiniteIntegralLimits`](../../crates/symrs/src/math/integration/definite/mod.rs) | `DefiniteIntegralLimits::default()` or a struct literal. | Bounds the checked definite integration and Laplace backends. |
    | `DefiniteIntegralOutcome` | Returned by `definite_integral(...)` or its limit-aware variant. | Match `Finite`, `Divergent`, `Unsupported`, or `ResourceLimit`. |
    | `FiniteDefiniteIntegral` | Payload of `DefiniteIntegralOutcome::Finite`. | `.value()`, `.certificate()`. |
    | `DefiniteIntegralCertificate` | Access via `.certificate()`. | `.antiderivative()`, `.lower()`, `.upper()`, `.method()`, `.validity_conditions()`. |
    | `LaplaceTransformOutcome` | Returned by the certificate-returning Laplace API. | Match the outcome before inspecting the expression and certificate. |
    | `LaplaceTransformValue` | Payload of a successful certified Laplace transform. | `.expression()`, `.certificate()`. |
    | [`cert::FormalPrimitive`](../../crates/symrs/src/math/integration/cert/proof.rs) | Returned by `cert::integrate_formal` on success. | `.expression()`, `.validity_conditions()`, `.certificate()`, `.verify()`. |
    | `cert::ObstructionWitness` | Error from `cert::integrate_formal`. | Only `NonElementary` asserts an elementary obstruction. |
    | [`risch::RischOutcome`](../../crates/symrs/src/math/integration/risch/mod.rs) | Returned by the Risch engine. | `Elementary`, `Special`, `ProvablyNonElementary`, or `Unsupported`. |

    ##### Free Functions

    | Function | Module & Purpose |
    | --- | --- |
    | `diff(&expr, variable)` | [`symrs::prelude`](../../crates/symrs/src/prelude.rs): same exact derivative as the fluent method. |
    | `taylor_series(...)`, `rational_taylor_series_at_point(...)`, `laurent_series(...)`, `asymptotic_series(...)` | [`symrs::math`](../../crates/symrs/src/math/mod.rs): exact local series with inspectable cutoffs and domain evidence. |
    | `puiseux_power_series(...)` | `symrs::math`: exact fractional-power expansion at zero on the certified real branch. |
    | `multivariate_taylor(...)` | `symrs::math::multivariate_series`: exact total-degree Taylor polynomial. |
    | `limit(...)`, `limit_at(&expr, &variable, target, limits)` | `symrs::math`: real limits, with explicit work bounds in `limit_at`. |
    | `residue(...)`, `residue_at_infinity(...)` | [`symrs::math::residue`](../../crates/symrs/src/math/analysis/residue.rs): exact residues. |
    | `dirac_delta(...)`, `heaviside(...)`, `fourier_transform(...)`, `inverse_fourier_transform(...)` | [`symrs::math::integral_transforms`](../../crates/symrs/src/math/analysis/integral_transforms/mod.rs): distributions and Fourier transforms. |
    | `mellin_transform(...)`, `mellin_transform_with_assumptions(...)`, `inverse_mellin_transform(...)`, `inverse_mellin_transform_with_strip(...)` | `symrs::math::integral_transforms`: Mellin transforms with support for convergence strips. |
    | `laplace_transform_extended(...)`, `inverse_laplace_transform_extended(...)` | `symrs::math::integral_transforms`: extended Laplace backend. |
    | `definite_integral(...)`, `definite_integral_with_limits(...)`, `laplace_transform_with_limits(...)`, `inverse_laplace_transform_with_limits(...)` | `symrs::math`: checked rational-bound definite integration and narrower certificate-returning Laplace transforms. |
    | `definite_integral_with_bounds(...)` | `symrs::math`: checked evaluation with symbolic or infinite bounds and parameter assumptions. |
    | `integrate_formal(&expr, &variable)`, `integrate_by_parts(...)`, `substitute_integral(...)` | [`symrs::math::cert`](../../crates/symrs/src/math/integration/cert/mod.rs): guarded local primitives with differential certificates. |
    | `integrate_interval(&expr, &variable, lower, upper)` | [`symrs::math`](../../crates/symrs/src/math/integration/definite/interval.rs): real interval evaluation with `DefiniteIntegralBound` endpoints. |

### Rust Usage

??? info "Rust examples"

    Use `ExprExt::integrate` for the expression or `integrate_formal` to keep its certificate.

    ```rust
    use symrs::prelude::*;
    use symrs::math::cert::integrate_formal;

    fn main() -> Result<(), Box<dyn std::error::Error>> {
        let x = Symbol::new("x");
        let x_expr = sym("x");
        let integrand = x_expr.pow_i64(2)?;
        assert_eq!(integrand.diff("x")?, 2 * &x_expr);
        assert_eq!(integrand.integrate("x")?.diff("x")?, integrand);
        let taylor = exp(&x_expr).series("x", int(0), 2)?;
        assert_eq!(taylor.to_expr(), int(1) + &x_expr + rat(1, 2)? * &integrand);
        let reciprocal = int(1).div(&x_expr)?;
        let outcome = reciprocal.limit("x", LimitTarget::PositiveInfinity)?;
        let GeneralLimitOutcome::Certified(answer) = outcome else {
            return Err(format!("expected a certified limit, got {outcome:?}").into());
        };
        assert_eq!(answer.value, LimitValue::Finite(int(0)));

        let primitive = integrate_formal(&integrand, &x)?;
        assert!(primitive.verify());
        assert_eq!(primitive.expression(), &integrand.integrate("x")?);
        Ok(())
    }
    ```

### Verification, Benchmarks & Demos

The [external oracle audits](../BENCHMARKS.md#part-iii-external-industrial-oracle-audits-soundness-verification) describe independent checks beyond the unit tests.

| Evidence | What it checks |
| --- | --- |
| [Differentiation tests](../../crates/symrs/src/math/analysis/calculus/tests/mod.rs), [Taylor tests](../../crates/symrs/src/math/analysis/series.rs), [Laurent tests](../../crates/symrs/src/math/analysis/laurent/mod.rs), [limit tests](../../crates/symrs/src/math/analysis/limits/tests/mod.rs), [definite tests](../../crates/symrs/src/math/integration/definite/mod.rs) | Domain propagation, exact coefficients, signed limits, finite interval certificates, and rejection cases. |
| [Rust transform and residue suite](../../crates/symrs/tests/integral_transforms_and_residues.rs), [Python transform and residue suite](../../python/tests/test_transforms_and_residues.py) | Transform pairs and normalization, contour selection, non-meromorphic rejection, multivariate total degree, and formal Big-O. |
| [Integration tests](../../python/tests/test_integration_and_simplification.py), [guided algebra tests](../../python/tests/test_guided_algebra.py) | Derivative checks, elementary obstructions, special functions, batch ordering, and guided integration. |
| [Interval tests](../../crates/symrs/src/math/integration/definite/interval.rs) | Real domains, endpoint guards, and trigonometric integrals with bounds involving $\pi$. |

From the repository root:

```sh
cargo test -p symrs --test integral_transforms_and_residues
.venv/bin/python -m pytest python/tests/test_transforms_and_residues.py python/tests/test_integration_and_simplification.py python/tests/test_guided_algebra.py
```

The [SymRS demo notebook](../../demos/symrs_demo.ipynb) shows a derivation and compares the two decisions for the Gaussian.

[Documentation Index](../index.md)