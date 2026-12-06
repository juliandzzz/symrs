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

Since the integrand is smooth on the shaded interval, subtract the endpoint values to get the area.

```pycon
>>> (F.subs({x: 3}) - F.subs({x: 0})).simplify()
```

$$
\int_0^3 x^2 e^{-x}\,dx = F(3)-F(0) = 2-17e^{-3}
$$

![The integrand and antiderivative with shaded area, beside sine and four Taylor polynomials](../assets/figures/calculus_integration.svg){ .domain-figure }

*The left panel shows the area you can compute by subtracting antiderivative values, while the right shows how successive Taylor polynomials follow sine near zero.*

## Core Workflows

### Compute an exact definite integral

Pass the variable and both bounds together for a checked definite integral. Supported symbolic bounds retain their domain conditions. For supported improper integrals, pass `sr.oo` or `-sr.oo`; the engine checks convergence at each infinite endpoint separately.

```pycon
>>> import symrs as sr
>>> x = sr.Symbol("x")
>>> sr.integrate(x**2, (x, 0, 2))
Expr(8/3)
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

At zero, `series` also handles supported fractional powers of a vanishing base. For example, `sr.series((sr.sqrt(1 + x) - 1)**sr.Rational(3, 2), x, 0, 5)` retains the terms of degrees $3/2$, $5/2$, $7/2$, and $9/2$ on the valid real side.

### Read local behavior from a singular expression

A removable hole does not prevent a limit from existing. At a pole, a residue answers a different question: it gives the coefficient of the reciprocal term in the local Laurent expansion.

```pycon
>>> import symrs as sr
>>> from symrs.calculus import residue
>>> x = sr.Symbol("x")
>>> sr.limit((sr.exp(x) - 1) / x, x, 0), residue(sr.exp(x) / x**2, x, 0)
```

$$
\lim_{x\to 0}\frac{e^x-1}{x}=1,\qquad
\operatorname{Res}_{x=0}\frac{e^x}{x^2}=1
$$

### Ask the integration rules for evidence

Request a symbolic check and a trace to see whether the rule engine certified its answer. The result object separates finding a primitive from verifying it; an unsolved result has no primitive.

```pycon
>>> import symrs as sr
>>> x = sr.Symbol("x")
>>> result = sr.integrate(1 / (1 + x**2), x, verify="symbolic", trace=True)
>>> result.solved, result.verified
(True, True)
>>> result.expr
```

$$
\arctan x
$$

### Decide elementary integrability in a log/exp tower

Use `integrate_risch` for supported rational expressions in logarithm and exponential towers. It returns an exact primitive, a replayable non-elementarity certificate, or `unsupported`. Unsupported inputs and exhausted work limits are not negative decisions.

```pycon
>>> import symrs as sr
>>> from symrs.calculus import integrate_risch
>>> x = sr.Symbol("x")
>>> result = integrate_risch(sr.exp(x), x)
>>> result.antiderivative is not None and sr.diff(result.antiderivative, x) == sr.exp(x)
True
>>> result = integrate_risch(sr.exp(-(x**2)), x)
>>> result.status
'non_elementary'
>>> result.certificate is not None and result.certificate.verify()
True
```

## API at a Glance

| Python entry point | Use it to… |
| --- | --- |
| `symrs.diff`, `symrs.series`, `symrs.limit` | Differentiate, expand near a point, or find a limit. |
| `symrs.calculus.multivariate_taylor`, `symrs.calculus.AsymptoticSeries` | Expand in several variables or work with Laurent terms and a cutoff. |
| `symrs.integrate`, `symrs.calculus.definite_integrate` | Find a primitive or evaluate a supported integral with bounds. |
| `symrs.calculus.integrate_risch(expression, variable, *, max_extensions=None, max_degree=None, max_rde_degree=None)` | Decide elementary integrability on the supported fragment, and replay negative certificates with `.verify()`. |
| `symrs.calculus.integrate_rules`, `symrs.calculus.integrate_rubi_ir`, `symrs.calculus.batch_integrate` | Run rule integration directly, in a batch, or with optional evidence. |
| `symrs.calculus.residue`, `symrs.calculus.residue_at_infinity` | Extract residues at finite points or at infinity. |
| `symrs.calculus.fourier_transform`, `symrs.calculus.mellin_transform`, `symrs.calculus.laplace_transform` | Change to a transform domain; inverse functions are also available. |

## Guarantees, Internals & Verification

### Mathematical Model & Guarantees

??? info "Derivatives, local series, and limits"

    - `differentiate` computes a formal derivative on the expression DAG, memoizing shared subexpressions. It preserves source `DomainCondition`s and emits new requirements where the derivative needs them. For example, real `arcsin` is defined on `[-1, 1]`, but its derivative requires an argument in `(-1, 1)`. A retained predicate is not a proof that it holds. An unsupported head or arity is an error.
    - `taylor_series(f, x, n)` is exact in $\mathbb{Q}[x]/(x^{n+1})$. At zero it supports rational arithmetic with integer powers, `exp`, `sin`, and `cos` of arguments with zero constant term, and `log` of arguments with constant term one. Negative powers need a nonzero constant term. Order is capped at 512, absolute power at 4,096. This formal result does not certify convergence or a numerical remainder bound. `rational_taylor_series_at_point` specializes to rational expressions at a rational center and requires the source to be defined there.
    - `laurent_series(f, x, n)` extracts rational coefficients through exponent $n$, with tail $O(x^{n+1})$ on some two-sided punctured neighborhood. Exact leading terms certify supported nonzero and positive guards. Internal Taylor precision increases on demand up to `min(512, n + 256)`; input order is at most 256, expression size and intermediate nonzero terms at most 4,096. An unresolved leading coefficient, unproved guard, or essential or logarithmic singularity is an error, not a guessed expansion.
    - `multivariate_taylor` uses centered monomials of **total degree** at most $n$, returning an exact polynomial and remainder order $n+1$. Centers must be independent of all expansion variables, and the domain must be certified at the center. The implementation bounds order and variable count at 32 and also bounds term count, expression size, and powers.
    - `math::multivariate_series::AsymptoticSeries` is a different type from the `math::AsymptoticSeries` alias for `LaurentSeries`. The former is a formal sparse Laurent polynomial over $\mathbb{Q}$, optionally with a `BigO` cutoff: exponents below it are known (omissions are zero); coefficients at or above it are unknown. Arithmetic propagates the first unknown exponent. `from_expr` uses the certified Laurent engine for coefficients but discards its domain information. `remove_o` discards the tail; it does not prove that the original series terminates.
    - `limit_at` certifies real approaches to a rational point or signed infinity. It shifts a finite point or uses the reciprocal coordinate at infinity, checks source guards on the requested side(s), and compares local series. The bounded Gruntz-style fallback compares selected exponential, power, and logarithmic scales, not arbitrary nested growth classes. Certificates record the target, coordinate change, and evidence. Finite values, signed infinities, proven divergence, no approach, unknown, unsupported input, and exhausted budgets are distinct. Default Taylor and node limits are 512 and 8,192.

??? info "Residues and transforms"

    - `residue` extracts the coefficient of $(z-z_0)^{-1}$ from a certified germ. Supported centers are unguarded Gaussian rationals or rational multiples of `Pi`; supported forms include rational arithmetic and selected elementary and Gamma heads. Uncertified branches and unsupported singularities are rejected. At infinity, compute the residue at zero of $-f(1/u)/u^2$, not of $f(1/u)$ alone.
    - Fourier transforms use ordinary frequency: forward kernel $e^{-2\pi ikx}$, inverse kernel $e^{2\pi ikx}$ with no prefactor. The bounded rule set includes distributional identities such as $\delta(ax+b)=\delta(x+b/a)/|a|$ for real $a\ne0$. Parameter-only guards are retained; source-variable guards must hold on the integration domain. Polynomial degrees and distributional derivative orders are bounded by 16.
    - Mellin transforms use $\int_0^\infty x^{s-1}f(x)\,dx$ and return an **open** strip for $\Re(s)$. Strip endpoints may be unbounded, and convergence in a trigonometric strip need not be absolute. For sums, the common certified strip may be smaller than the true strip after cancellation. An explicit inverse strip fixes the contour relative to the poles, so it can change the answer.
    - The extended Laplace transform is one-sided: a unit impulse at the origin has unit mass and one strictly before it contributes zero. The transform supports affine impulses and positively oriented Heaviside delays; `Heaviside(0)` itself is $1/2$. Forward transforms retain convergence conditions where required. The inverse accepts rational functions over $\mathbb{Q}$ with at most a constant polynomial part and an optional nonnegative rational delay. Linear and quadratic poles give elementary terms; higher-degree irreducible factors, including repeated poles, give exact `RootSum` terms whose dummy ranges over distinct complex roots of the factor. A constant part gives an impulse, and the result is defined for nonnegative time.

??? info "Definite versus indefinite integration"

    - `definite_integral` takes strictly increasing finite rational bounds and uses a checked rational or native symbolic reduction. A finite result includes the value and a certificate with the antiderivative, bounds, and validity conditions. The engine checks domain conditions on the interval and detects supported pole divergences; it does not compute Cauchy principal values or act as a general improper integrator. Unknown domains and exhausted budgets are distinct from divergence.

    - `definite_integral_with_bounds` evaluates supported symbolic and improper integrals under parameter assumptions. It retains parameter guards, checks each infinite endpoint separately, and does not compute principal values.
    - `symrs-integrate::integrate` uses the **345-rule indexed core** before falling back to the **7,426-rule MIT RUBI** (*Rule-based Integration*, Albert Rich's symbolic antiderivative rule collection) engine on a no-rule or cycle stop. The two stages share the work budget; a core work-limit stop is not a reason to run the fallback. `integrate_rubi_ir` skips the core. The offline compiler lowered 7,431 rules from 198 active sources, quarantined five upstream defects, and packed the rest in [`rubi_tables.bin`](../../crates/integrate/src/rubi_ir/generated/rubi_tables.bin). The Rust runtime decodes typed data into a decision tree; it does not parse Wolfram Language rule text. The rule count is not a completeness guarantee.
    - Rule integration uses unchecked real algebra. A primitive is local to intervals where the integrand and formula are defined; it does not discharge branch or domain conditions or supply a global integration constant. A partial result keeps unresolved `Integrate` placeholders. Depth, tree-node visits, accepted rules, and match work are bounded; exhaustion is reported separately from no-rule and cycle stops. Ordered batch calls switch to Rayon at the default threshold of 32 items.
    - `IntegrationTrace` records accepted rewrites in execution order, with rule IDs, specificity ranks, recursion depths, bindings, inputs, and outputs. `Symbolic` checks that $F'-f=0$ exactly under the integrator's conventions; `Numeric` compares finite differences at deterministic real samples; `Both` requests both, and `Off` collects neither. Checks are post-hoc and never drive rule selection. A numerical pass is not a symbolic proof, and a failure to prove the symbolic identity is not a counterexample.

### Module & API Reference

#### Python API

??? info "Detailed Python signatures and result types"

    Import module operations from [`symrs.calculus`](../../python/symrs/calculus.py) or use the corresponding `Expr` methods as listed below.

    ###### Classes

    | Class | Constructors | Properties & Methods |
    | --- | --- | --- |
    | `Expr` | `Expr(value)`; see [core expression constructors](../math/symbolic_core.md#python-api). | `.diff(variable)`, `.derivative(variable, order=1)`, `.limit(variable, target)`, `.series(variable, order)` or `.series(variable, point, order)`, `.integrate(variable)`, `.integrate_native(variable)`, `.integrate_rational(variable)`, `.integrate_with_steps(variable)`. For the signed `oo` targets and the RUBI fallback, use the module functions below. |
    | `AsymptoticSeries` | `AsymptoticSeries(var, terms, remainder=None)`, `AsymptoticSeries.from_expr(expr, var, order)` | `.to_expr()`, `.remove_o()`; `+`, `-`, `*`, `/` combine formal series. `terms` is an iterable of `(exponent, coefficient)` pairs. |
    | `RuleIntegrateResult` | Returned by the rule entry points and by indefinite `integrate` with `verify` or `trace` enabled; not directly constructed. | `.expr`, `.outcome`, `.solved`, `.stop`, `.trace`, `.verified`, `.verification_summary`. `.expr` is `None` for an unsolved result, `.trace` is `None` if disabled, and `.verified` is `None` if no verification was requested. Trace records have `rule`, `rank`, `input`, and `output` keys. |
    | `StepOverview` | Returned as the middle item of `expr.integrate_with_steps(variable)` → `(primitive, overview, steps)`; not directly constructed. | `.title`, `.summary`, `.steps`; supports `len(overview)`. |
    | `GosperCertificate` | Returned by a successful `gosper_sum(...)`. | `.antidifference`, `.multiplier`, `.polynomial_degree_bound`, `.shift_quotient`, `.variable`; `.verify()`. |
    | `CreativeTelescopingCertificate` | Returned by `creative_telescoping_geometric(...)`. | `.first_valid_index`, `.geometric_ratio`, `.gosper_certificate`, `.polynomial_antidifference`, `.recurrence_coefficients`; `.verify()`, `.verify_at(n)`. |

    ###### Module Functions

    | Function | Purpose |
    | --- | --- |
    | `diff(expr, var, order=1)` | Differentiate; the order must be a positive integer. |
    | `series(expr, var, point=0, order=6)` | Return the Taylor polynomial at an exact rational center, or a supported fractional-power expansion at zero. Retains degrees through `order`; does not certify the remainder. |
    | `multivariate_taylor(expr, point, order)` | Expand at a sequence of `(var, center)` pairs; returns `(polynomial, remainder_order)`. |
    | `limit(expr, var, target)` | Take a two-sided real limit at a finite target or a limit at `oo` or `-oo`. Returns an exact expression or a signed floating infinity; raises `ValueError` for a non-value outcome. |
    | `residue(expr, var, point)`, `residue_at_infinity(expr, var)` | Compute exact residues on the supported complex domains. |
    | `dirac_delta(arg)`, `heaviside(arg)`, `fourier_transform(expr, x, k)`, `inverse_fourier_transform(expr, k, x)` | Build distributions and take Fourier transforms. |
    | `mellin_transform(expr, x, s)`, `inverse_mellin_transform(expr, s, x, *, strip=None)` | Mellin transform returns `(image, (lower, upper))` or `None`. Each bound can be `None`. |
    | `laplace_transform(expr, time, frequency)`, `inverse_laplace_transform(expr, frequency, time)` | Use the extended Laplace backend. |
    | `integrate(expr, var, lower=None, upper=None, *, verify=None, trace=False)` | Indefinite by default; try native integration, then the rule path with RUBI fallback. Supplying `verify` or `trace=True` instead selects the rule path and returns `RuleIntegrateResult`. For an exact definite integral pass `(var, lower, upper)` as the second argument or pass both bounds separately. |
    | `definite_integrate(expr, var, lower, upper)` | Checked integration with supported finite symbolic or signed infinite bounds. Finite-bound domain conditions are preserved. Rational multiples of `pi` are supported for eligible trigonometric polynomials. |
    | `integrate_rules(expr, var, ...)`, `batch_integrate(expressions, var, ...)` | Run the indexed core with RUBI fallback and optionally trace or verify. Batch results preserve input order. |
    | `integrate_rubi_ir(expr, var, ...)`, `batch_integrate_rubi_ir(expressions, var, ...)`, `rubi_ir_rule_count()` | Call the static RUBI engine directly, or query the active rule count. |
    | `summation(expr, limits)`, `gosper_sum(ratio_or_term, k, *, term=False)`, `creative_telescoping_geometric(...)` | Sum exact terms or obtain a summation certificate. See the [Holonomic Functions guide](holonomic.md) for certificate-producing summation. |

    Transform functions return `None` for unsupported forms; invalid input types raise. The four explicit rule entry points accept keyword-only `verify=None` (or `"none"`, `"symbolic"`, `"numeric"`, `"both"`), `trace=False`, `max_depth=64`, `max_nodes=65536`, and `max_steps=1024`.

#### Rust API

??? info "Rust types and entry points"

    ##### Types & Methods

    | Type | Constructors | Key Methods |
    | --- | --- | --- |
    | [`ExprExt`](../../crates/symrs/src/expr_ext.rs) | Implemented for `Expr`; import `symrs::prelude::ExprExt`. | `.diff(variable)`, `.limit(variable, target)`, `.series(variable, point, order)`, `.integrate(variable)`. The variable accepts a name such as `"x"`. `.integrate` is the guarded native route, not RUBI. |
    | [`TaylorSeries`](../../crates/symrs/src/math/analysis/series.rs) | Returned by `expr.series(...)` or `taylor_series(...)`. | `.center()`, `.order()`, `.coefficients()`, `.coefficient(degree)`, `.domain_conditions()`, `.to_expr()`. |
    | [`LaurentSeries`](../../crates/symrs/src/math/analysis/laurent/mod.rs) | Returned by `laurent_series(...)`. | `.order()`, `.lowest_exponent()`, `.remainder_order()`, `.coefficients()`, `.coefficient(exponent)`, `.domain()`, `.domain_conditions()`, `.to_expr()`. |
    | [`AsymptoticSeries`](../../crates/symrs/src/math/analysis/multivariate_series.rs) | `AsymptoticSeries::new(...)`, `::from_expr(...)`, or use the `asymptotic_series` function. | `.variable()`, `.coefficient(exponent)`, `.remainder()`, `.add(...)`, `.sub(...)`, `.mul(...)`, `.div(...)`, `.pow(...)`, `.compose(...)`, `.differentiate()`, `.integrate()`, `.truncate(...)`, `.remove_o()`, `.to_expr()`. |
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
    | [`IntegrateOptions`](../../crates/integrate/src/engine.rs) | `IntegrateOptions::default()` | `.with_limits(limits)`, `.with_verification(mode)`, `.with_trace(enabled)`, `.with_parallel_threshold(count)`. |
    | `IntegrateLimits` | `IntegrateLimits::new(max_depth, max_nodes, max_steps)` | `.with_match_states(max_match_states)` sets the pattern matching budget. |
    | `IntegrateResult` | Returned by either rule engine. | `.outcome()`, `.stop()`, `.trace()`, `.verification()`. |
    | `IntegrateOutcome` | Access via `result.outcome()`. | Match `Solved(primitive)`, `Partial(expression)`, or `Unsolved`. |
    | `IntegrateStop` | Access via `result.stop()`. | Inspect why integration stopped, such as a work limit or a cycle. |
    | [`IntegrationTrace`](../../crates/integrate/src/trace.rs) | Available via `result.trace()` when enabled. | `.steps()`, `.len()`. |
    | `IntegrationStep` | Entries of `trace.steps()`. | `.rule_id()`, `.priority()`, `.depth()`, `.bindings()`, `.input()`, `.output()`. |
    | [`VerificationMode`](../../crates/integrate/src/verification/mod.rs) | `Off`, `Symbolic`, `Numeric`, `Both` | Select which post-hoc verification checks to request. |
    | `VerificationReport` | Available via `result.verification()` when requested. | `.symbolic_certified()`, `.numeric()`, `.is_verified()`. |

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
    | `integrate(&expr, &variable, &options)`, `integrate_batch(items, &options)`, `integrate_rubi_ir(...)`, `integrate_rubi_ir_batch(...)`, `rubi_ir_rule_count()` | [`symrs_integrate`](../../crates/integrate/src/lib.rs): core with RUBI fallback, direct RUBI, or active rule count. |
    | `verify(...)` | `symrs_integrate`: check a proposed antiderivative with the requested verification mode. |

### Rust Usage

??? info "Rust examples"

    Use `ExprExt` for the native fluent verbs. To select the distinct core-plus-RUBI
    engine, call `symrs_integrate::integrate` and inspect the evidence rather than
    treating completion as certification.

    ```rust
    use symrs::prelude::*;
    use symrs_integrate::{
        IntegrateLimits, IntegrateOptions, IntegrateOutcome, VerificationMode, integrate,
    };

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

        let options = IntegrateOptions::default()
            .with_limits(IntegrateLimits::new(32, 16_384, 128))
            .with_verification(VerificationMode::Symbolic)
            .with_trace(true);
        let result = integrate(&integrand, &x, &options)?;
        match result.outcome() {
            IntegrateOutcome::Solved(primitive) => {
                let exact = result.verification().and_then(|report| report.symbolic_certified());
                println!("{primitive}; symbolic certificate: {exact:?}");
            }
            IntegrateOutcome::Partial(partial) => eprintln!("{partial}; stopped: {:?}", result.stop()),
            IntegrateOutcome::Unsolved => eprintln!("unsolved: {:?}", result.stop()),
        }
        Ok(())
    }
    ```

### Verification, Benchmarks & Demos

The [external oracle audits](../BENCHMARKS.md#part-iii-external-industrial-oracle-audits-soundness-verification) describe independent checks beyond the unit tests.

| Evidence | What it checks |
| --- | --- |
| [Differentiation tests](../../crates/symrs/src/math/analysis/calculus/tests/mod.rs), [Taylor tests](../../crates/symrs/src/math/analysis/series.rs), [Laurent tests](../../crates/symrs/src/math/analysis/laurent/mod.rs), [limit tests](../../crates/symrs/src/math/analysis/limits/tests/mod.rs), [definite tests](../../crates/symrs/src/math/integration/definite/mod.rs) | Domain propagation, exact coefficients, signed limits, finite interval certificates, and rejection cases. |
| [Rust transform and residue suite](../../crates/symrs/tests/integral_transforms_and_residues.rs), [Python transform and residue suite](../../python/tests/test_transforms_and_residues.py) | Transform pairs and normalization, contour selection, non-meromorphic rejection, multivariate total degree, and formal Big-O. |
| [RUBI compiler](../../crates/integrate/tools/rubi_full_compile.py), [generated manifest](../../crates/integrate/src/rubi_ir/generated/sources.tsv), [MIT license](../../crates/integrate/tools/RUBI-LICENSE) | Offline rule lowering, per-source counts, and quarantined rules. |
| [RUBI corpus audit](../../crates/integrate/tests/rubi_full_corpus.rs), [pinned witness data](../../crates/integrate/tests/rubi_full_corpus_cases.tsv) | Exercises all nine source chapters, compares one and four Rayon threads, checks that the original core does not solve the witnesses, and uses derivative evidence or independent quadrature where applicable. Sampling and quadrature are numerical checks. |
| [Symbolic differentiation oracle](../../crates/symrs/src/math/analysis/calculus/tests/rational_oracle.rs), [Python integration and simplification suite](../../python/tests/test_integration_and_simplification.py) | Rational derivative checks and independent SymPy comparison of returned primitives; batch order, verification modes, and limit behavior. |
| [Throughput bench](../../benches/throughput.rs), [dispatch bench](../../benches/rubi_dispatch.rs), [SymPy comparison](../../scripts/bench_sympy_vs_symrs.py) | Integration throughput and indexed dispatch; the Python benchmark compares Taylor and batch integration against SymPy. |

From the repository root:

```sh
cargo test -p symrs --test integral_transforms_and_residues
cargo test -p symrs-integrate --test rubi_full_corpus
cargo bench -p symrs-benches --bench throughput
cargo bench -p symrs-benches --bench rubi_dispatch
.venv/bin/python -m pytest python/tests/test_transforms_and_residues.py python/tests/test_integration_and_simplification.py
```

The runnable [SymRS demo notebook](../../demos/symrs_demo.ipynb) contains the calculus walkthrough
(traced rule integration, Taylor series, limits, and `RootSum` inversion); it is not a standalone Python script.

[Documentation Index](../index.md)