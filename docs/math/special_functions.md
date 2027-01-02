# Special Functions

Use SymRS to build exact expressions for functions such as Gamma, Bessel, and Legendre, or evaluate supported functions numerically when you need values for a plot or simulation. Trigonometric simplifiers help remove familiar identities without turning exact expressions into approximations.

## Quick Start

Construct the first five Legendre polynomials from their degrees. The results are exact polynomials, ready to use as basis functions or sample for a plot.

```pycon
>>> from symrs import Symbol
>>> from symrs.special import legendre_p
>>> x = Symbol("x", real=True)
>>> [legendre_p(n, x) for n in range(5)]
```

$$
\begin{aligned}
P_0(x)&=1, & P_1(x)&=x, \\
P_2(x)&=\frac{3x^2-1}{2}, & P_3(x)&=\frac{5x^3-3x}{2}, \\
P_4(x)&=\frac{35x^4-30x^2+3}{8}.
\end{aligned}
$$

![First five Legendre polynomials and first three ordinary Bessel J functions](../assets/figures/special_functions.svg){ .domain-figure }

*The left panel plots the polynomials above on their orthogonality interval; the right shows three Bessel functions sampled as in the next workflow.*

## Core Workflows

### Keep a Bessel function symbolic, then sample it

Construct a named Bessel function when you want to keep its order and argument exact. To sample it for a plot, give the numerical API the function name, order, and a sequence of real points; results stay in input order.

```pycon
>>> from symrs import Symbol
>>> from symrs.special import besselj, eval_special_batch
>>> x = Symbol("x", real=True)
>>> besselj(1, x)
```

$$
J_1(x)
$$

```pycon
>>> values = eval_special_batch("besselj", [0.0, 2.0, 4.0], order=1)
>>> [round(value, 6) for value in values]
[0.0, 0.576725, -0.066043]
```

### Compose an exact beta value

There is no separate beta constructor. For these positive integer arguments, use the ratio of three exact Gamma values.

```pycon
>>> from symrs.special import gamma
>>> gamma(2) * gamma(3) / gamma(5)
```

$$
B(2,3) = \frac{\Gamma(2)\Gamma(3)}{\Gamma(5)} = \frac{1}{12}
$$

### Reduce a constructible angle to radicals

Pass an exact multiple of $\pi$ to `simplify`. For constructible angles such as $\pi/17$, SymRS uses real Gauss periods for the odd part of the denominator and half-angle identities for powers of two. The quadrant fixes the sign at each step. Evaluate numerically only after the exact reduction.

```pycon
>>> import symrs as sr
>>> value = sr.simplify(sr.cos(sr.pi / 17))
>>> "cos(" not in str(value) and value.as_rational() is None
True
>>> round(float(value), 10)
0.9829730997
```

### Collapse a trigonometric identity

Use a real symbol when the rewrite is meant for real arguments. This example removes a trigonometric factor equal to one, leaving the original polynomial.

```pycon
>>> from symrs import Symbol, cos, sin
>>> from symrs.special import legendre_p
>>> from symrs.simplification import trigsimp
>>> x = Symbol("x", real=True)
>>> trigsimp((sin(x)**2 + cos(x)**2) * legendre_p(2, x))
```

$$
\frac{3x^2-1}{2}
$$

### Check an ordered batch of Lambert W values

The default is the principal real branch of Lambert W; use `order=-1` for the lower real branch. Check either branch by substituting the result into $we^w=x$ and allowing ordinary floating-point error.

```pycon
>>> from math import exp, isclose
>>> from symrs.special import eval_special_batch
>>> points = [2.0, -0.25, 0.0, 0.5]
>>> values = eval_special_batch("product_log", points)
>>> all(isclose(w * exp(w), x, rel_tol=1e-13, abs_tol=1e-15)
...     for x, w in zip(points, values, strict=True))
True
```

### Evaluate a symbolic logarithmic integral

`lambdify` evaluates a supported special-function expression directly, without rewriting it or importing SymPy. The default NumPy backend accepts broadcast arrays; use `modules="math"` for a scalar callable without NumPy.

```pycon
>>> from math import isclose
>>> from symrs import Symbol, lambdify, log_integral
>>> x = Symbol("x")
>>> li = lambdify(x, log_integral(x), modules="math")
>>> isclose(li(2.0), 1.0451637801174928, rel_tol=1e-14)
True
```

For finite $x>0$, the binary64 evaluator uses $\operatorname{li}(x)=\operatorname{Ei}(\log x)$, with a pole at $x=1$. The same kernel is available as `eval_special("log_integral", x)`, also spelled `"logintegral"` or `"li"`.

## API at a Glance

| Python entry point | Use it to… |
| --- | --- |
| `symrs.sin`, `symrs.cos`, `symrs.pi` | Build exact trigonometric expressions. |
| `symrs.special.legendre_p`, `symrs.special.chebyshev_t`, `symrs.special.hermite_h`, `symrs.special.laguerre_l` | Build exact polynomials from standard orthogonal families. |
| `symrs.special.gamma`, `symrs.special.erf`, `symrs.special.zeta`, `symrs.special.product_log` | Build named function expressions or reduce supported exact values. |
| `symrs.special.besselj`, `symrs.special.elliptic_k` | Construct Bessel and elliptic functions. |
| `symrs.special.eval_special`, `symrs.special.eval_special_batch` | Evaluate supported functions on one or many real inputs. |
| `symrs.simplification.trigsimp`, `symrs.simplification.gammasimp` | Simplify selected trigonometric or Gamma expressions. |

## Guarantees, Internals & Verification

### Mathematical Model & Guarantees

??? info "Exact values and domain conditions"

    An exact expression need not be a reduced number: it can contain a named function application. A `DomainCondition` records a requirement, not proof that the argument satisfies it. Some checked constructors reject known violations; other constructors only build a symbolic head. None of the real-domain contracts below promises general complex continuation.

    - **Elementary functions.** Exact simplification recognizes selected rational multiples of π for sine, cosine, and tangent. An unsupported angle need not reduce, and a tangent at a known pole does not become a finite value. Python’s `sqrt(value)` constructs a checked rational power with exponent `1/2`; Rust’s prelude `sqrt` constructs an unevaluated head. Use Rust’s `Expr::pow_rational` for the checked real power; see [radical semantics](../semantics/RADICAL_SEMANTICS.md).
    - **Gamma, beta, and polygamma.** Real Rust `gamma` gives `(n − 1)!` at integers `1 ≤ n ≤ 512` and rejects nonpositive integer poles. The unified normalizer (and Python `gamma`) also reduces half-integers up to 512 recurrence steps from `1/2`. Symbolic `log_gamma` records `x > 0`; upper incomplete Gamma records `z > 0` for `Γ(a, z)`. For positive `a` and `b`, compose `B(a, b) = Γ(a)Γ(b)/Γ(a + b)` when all three Gamma calls are within their supported bounds; there is no dedicated beta constructor in this API. Exact positive-order `polygamma` requires a positive real argument; Python delegates order zero to `digamma`, which rejects nonpositive integer poles but accepts negative nonintegers.
    - **Zeta and polylog.** Integer Riemann zeta reduces orders `−128` through `0`, rejects order `1` and orders below `−128`, and leaves orders above `1` named. Hurwitz zeta carries `a > 0` and `s ≠ 1`. Integer polylog at orders `−128` through `0` gives rational expressions with `x ≠ 1`; positive integer orders in the exact real interface require `|x| < 1`. The exact order-expression interface rejects inexact inputs; for noninteger or symbolic orders, it uses the open power-series region `|x| < 1` rather than prescribing a branch outside it.
    - **Error and Fresnel functions.** `erf(0)` reduces to zero; symbolic `erf` arguments carry a real-domain condition. The real numerical Fresnel kernels integrate `sin(πt²/2)` and `cos(πt²/2)`, respectively, from zero to the argument.
    - **Lambert W (`ProductLog`).** The principal real branch solves `w exp(w) = x` with `w ≥ −1`. Symbolic construction reduces zero and recognized exact forms of `−1/e`, rejects explicit complex and inexact inputs, and records the real-domain requirement for symbolic arguments. For ordinary exact rationals it accepts `x ≥ −1/3`, rejects `x ≤ −1/2`, and can report an undecided domain between those bounds. A nonzero integer branch in Python builds a named application without validating its domain. The real numerical API evaluates branches zero and minus one.
    - **Bessel and hypergeometric functions.** The exact Bessel `J`, `Y`, `I`, and `K` constructors accept integer orders of magnitude at most 1,024; `Y` and `K` require positive real arguments, while `J` and `I` accept real arguments of either sign. Generalized `pFq` accepts at most 16 parameters per list and supports `p ≤ q` for real `x`, or `p = q + 1` for `|x| < 1`, excluding nonpositive integer lower parameters. The constructors have a 4,096-expression-node bound. The Gauss `2F1` and Appell `F1` helpers use the open interval `(-1, 1)` in each real series argument and exclude nonpositive integer `c`.
    - **Elliptic integrals.** Native Rust symbolic `elliptic_f/e/pi` take the **modulus** `k`; their conservative real domain is `|k| < 1`, also requiring `n < 1` for `Π`. Python’s wrappers take the **parameter** `m = k²`. The complete symbolic `K` and `E` use amplitude `π/2` and real `sqrt(m)`, with `0 ≤ m < 1`. Incomplete Python `F` and `Π` construct parameter-form heads; construction alone does not check the sufficient real conditions `m < 1` and, for `Π`, `n < 1`.
    - **Orthogonal polynomials & Wigner-$d$.** Legendre, Chebyshev `T` and `U`, Hermite `H` (physicists’) and `He` (probabilists’), ordinary and associated Laguerre, Gegenbauer `C`, Jacobi `P`, and Wigner small-$d$ matrices use exact recurrences through degree 256. Associated Laguerre, Gegenbauer, and Jacobi accept exact symbolic parameter expressions. The Rust Legendre inner product integrates on `[-1, 1]`, yielding zero for distinct degrees and `2/(2n + 1)` for equal degrees `n`.

??? info "Numeric evaluation and identity passes"

    - **Binary64 evaluation.** The [real kernels](../../crates/symrs/src/math/numeric/special_eval/mod.rs) return floating-point values, not interval certificates or a universal error bound. Numerical zeta accepts finite real inputs except for the pole at `1`; numerical polylog supports only `Li₂` at finite `x ≤ 1`. Numerical `lgamma` means `log|Γ(x)|`, unlike symbolic `LogGamma` on the positive real axis. Complete numerical elliptic `K` and `E` accept negative parameters `m`; both reject `m > 1`. At `m = 1`, `K` has a pole and `E` equals `1`.
    - **Compact rewriting.** `trigsimp` considers a fixed set of circular and hyperbolic identities and can leave the expression unchanged if none improves its cost. It is not a unique normal form and does not force expansions.
    - **Goal-directed rewriting.** Rust’s `trig_identity_with_limits` applies one of four real identity families bottom-up. It preserves source conditions and adds pole guards for tangent and cotangent where needed; it does not infer that arguments are real. Its defaults bound each expression (including guard-value nodes) to 4,096 distinct nodes and the pass to 256 local rewrites. Exceeding a limit returns an error rather than a partial result.

### Module & API Reference

#### Python API

??? info "Detailed Python signatures and result types"

    ###### Classes

    [`symrs.special`](../../python/symrs/special.py) exports functions, not domain-specific classes. Symbolic functions return `Expr` from [`symrs.core`](../../python/symrs/core.py); numerical evaluators return floats.

    | Class | Constructors | Properties & Methods |
    | :--- | :--- | :--- |
    | `Expr` | `Expr(value)` | `.simplify(assumptions=None, *, full=False)` applies exact simplification; `.conditions` lists retained conditions; `.as_rational()` returns a `fractions.Fraction` or `None`. |
    | `Symbol` | `Symbol(name, real=True)` for a real variable | Inherits `Expr` methods and properties; `.name` identifies the symbol. |

    ###### Module Functions

    Unless noted, functions are in `symrs.special` and return `Expr`. Native constructors report domain and resource errors as `ValueError` where checked. For full typing, see the [extension stub](../../python/symrs/_symrs.pyi). The constant `symrs.core.pi` is already an `Expr`, not a function.

    | Function | Purpose |
    | :--- | :--- |
    | `sin(value)`, `cos(value)`, `tan(value)`, `exp(value)`, `log(value)`, `sqrt(value)` | Construct elementary expressions. `log` is the natural logarithm; `sqrt` uses the real principal square root. |
    | `asin(value)`, `acos(value)`, `atan(value)`, `sinh(value)`, `cosh(value)`, `tanh(value)` | Construct inverse circular and hyperbolic expressions. |
    | `acot(z)`, `acsc(z)`, `asec(z)`, `acoth(z)`, `acsch(z)`, `asech(z)` | Construct the other inverse circular and inverse hyperbolic heads. |
    | `symrs.core.abs(argument)`, `symrs.core.rational(numerator, denominator)` | Construct an absolute value or an exact rational constant. |
    | `gamma(argument)`, `log_gamma(z)`, `upper_gamma(a, z)`, `digamma(argument)`, `polygamma(order, argument)` | Construct Gamma and related values. The polygamma order is a signed 32-bit integer at the binding boundary. |
    | `zeta(order)`, `hurwitz_zeta(s, a)`, `polylog(order, argument)` | Construct Riemann zeta at a signed 32-bit integer order, Hurwitz zeta, or polylogarithm at an exact order expression. |
    | `erf(argument)`, `erfc(argument)`, `fresnel_s(z)`, `fresnel_c(z)` | Construct error and Fresnel functions. Numerical `erfi` is available via `eval_special`; it has no dedicated Python symbolic wrapper. |
    | `product_log(z, branch=None)` | Construct Lambert W. `None` selects the principal branch. |
    | `exp_integral_e(n, z)`, `exp_integral_ei(z)`, `sin_integral(z)`, `cos_integral(z)`, `sinh_integral(z)`, `cosh_integral(z)`, `log_integral(z)` | Construct the exponential, trigonometric, hyperbolic, and logarithmic integrals. |
    | `besselj(order, argument)`, `bessely(order, argument)`, `besseli(order, argument)`, `besselk(order, argument)` | Construct integer-order ordinary and modified Bessel functions. |
    | `elliptic_k(m)`, `elliptic_e(m)`, `elliptic_f(phi, m)`, `elliptic_pi(n, phi, m)` | Construct complete or incomplete elliptic integrals in the parameter convention. |
    | `hyper(upper, lower, argument)`, `appell_f1(a, b1, b2, c, x, y)` | Construct generalized hypergeometric and Appell expressions. `hyper` accepts iterables for its two parameter lists. |
    | `legendre_p(degree, argument)`, `gegenbauer_c(degree, lam, argument)`, `jacobi_p(degree, alpha, beta, argument)`, `wigner_d(twice_j, twice_m_prime, twice_m, beta)`, `chebyshev_t(degree, argument)`, `chebyshev_u(degree, argument)`, `hermite_h(degree, argument)`, `hermite_he(degree, argument)`, `laguerre_l(degree, argument)`, `associated_laguerre(degree, alpha, argument)` | Construct exact expressions at nonnegative integer degrees (up to 256; doubled integer spins for `wigner_d`). |
    | `eval_special(name, x, order=None)` | Evaluate one point as `float`. Supply `order` for `polygamma` and `exp_integral_e`, or `order=2` for `polylog`. Bessel orders default to zero. |
    | `eval_special_batch(name, points, order=None)` | Evaluate a sequence as `list[float]` in input order. The kernel runs without the GIL; a point failure raises `ValueError` with the first failing index. |
    | `symrs.simplification.trigsimp(expression)`, `symrs.simplification.gammasimp(expr)` | Seek a compact trig/hyperbolic form or simplify selected Gamma values and identities, respectively. |

#### Rust API

??? info "Rust types and entry points"

    ##### Types & Methods

    `Expr` and `ExprExt` are available in [`symrs::prelude`](../../crates/symrs/src/prelude.rs). The domain-specific types below are re-exported by [`symrs::math`](../../crates/symrs/src/math/mod.rs).

    | Type | Constructors | Key Methods |
    | :--- | :--- | :--- |
    | `Expr` | `Expr::integer(value)`, `Expr::symbol(name)`, `Expr::pow_rational(base, exponent)` | `.domain_conditions()` returns the requirements; `.as_rational()` inspects the exact rational value, if any. |
    | `ExprExt` | Trait implemented by `Expr`; import it to use the methods | `.simplify() -> Result<Expr, ElementarySimplifyError>` applies bounded exact rewrites; `.simplify_full() -> Expr` uses cost-guided simplification. |
    | `SpecialFunctionRequest` | `Gamma(argument)`, `Erf(argument)`, `Zeta(order)`, `Polylog { order, argument }` variants | Selects the exact constructor for `normalize_special_function`. |
    | `SpecialFunction` | Variants such as `SpecialFunction::Gamma`, `SpecialFunction::BesselJ(order)`, `SpecialFunction::Dilog` | `.evaluate(x) -> Result<f64, SpecialEvalError>` evaluates one finite real point. |
    | `SpecialEvalError` | Returned by binary64 evaluators | Distinguishes `Domain`, `Pole`, `Overflow`, and `NoConvergence`. |
    | `TrigIdentityGoal` | `PythagoreanReduction`, `AdditionExpansion`, `DoubleAngleExpansion`, `PowerReduction` variants | Selects the rewrite family. |
    | `TrigIdentityLimits` | `TrigIdentityLimits::default()` or struct literal | Fields: `max_expression_nodes` and `max_rewrites`. |
    | `TrigIdentityResult` | Returned by `trig_identity` and `trig_identity_with_limits` | Fields: `expression`, `rewrites`, and `added_domain_conditions`. |
    | `TrigIdentityError` | Returned by an unsuccessful goal-directed pass | Match `ResourceLimit { resource, limit }` to distinguish a node or rewrite limit from other failures. |

    ##### Free Functions

    Import the following functions from `symrs::math` unless otherwise indicated.

    | Function | Module & Purpose |
    | :--- | :--- |
    | `sin(argument)`, `cos(argument)`, `tan(argument)`, `exp(argument)`, `ln(argument)`, `sqrt(argument)`, `abs(argument)`, `pi()` | [`symrs::prelude`](../../crates/symrs/src/prelude.rs). The unary functions accept `impl Borrow<Expr>` and build unevaluated expressions. `pi()` returns the exact circle constant. |
    | `gamma(&argument)`, `digamma(&argument)`, `log_gamma(argument)`, `upper_incomplete_gamma(shape, argument)` | [Gamma](../../crates/symrs/src/math/special/gamma.rs): exact real Gamma and related heads. |
    | `normalize_special_function(request)`, `gamma_reflection_rhs(&argument)`, `gamma_duplication_rhs(&argument)` | [Unified normalizer](../../crates/symrs/src/math/special/unified.rs): exact special values and guarded Gamma formulas. |
    | `polygamma(order, argument)`, `zeta(order)`, `hurwitz_zeta(order, shift)`, `polylog(order, argument)`, `polylog_with_order(order, argument)` | [Polygamma](../../crates/symrs/src/math/special/polygamma.rs), [zeta](../../crates/symrs/src/math/special/zeta.rs), and [polylog](../../crates/symrs/src/math/special/polylog.rs): `i32` orders for `polygamma`, `zeta`, and `polylog`; expression orders for `hurwitz_zeta` and `polylog_with_order`. |
    | `erf(argument)`, `erfc(argument)`, `erfi(argument)`, `fresnel_s(argument)`, `fresnel_c(argument)`, `product_log(argument)` | [Error function](../../crates/symrs/src/math/special/erf.rs) and [special integrals](../../crates/symrs/src/math/special/integrals.rs): exact expressions, including principal real Lambert W. |
    | `exp_integral_e(order, argument)`, `exp_integral_ei(argument)`, `sin_integral(argument)`, `cos_integral(argument)`, `sinh_integral(argument)`, `cosh_integral(argument)`, `log_integral(argument)` | [Special integrals](../../crates/symrs/src/math/special/integrals.rs) and [logarithmic integral](../../crates/symrs/src/math/special/log_integral.rs): exact integral heads. |
    | `bessel_j(order, argument)`, `bessel_i(order, argument)`, `bessel_y(order, argument)`, `bessel_k(order, argument)` | [Bessel functions](../../crates/symrs/src/math/special/bessel_hypergeometric.rs): integer-order constructors and matching `_derivative` and `_recurrence_rhs` helpers with the same argument types `(i32, Expr)`. |
    | `hypergeometric_pfq(upper, lower, argument)`, `hypergeometric_pfq_derivative(upper, lower, argument)` | [Generalized hypergeometric functions](../../crates/symrs/src/math/special/bessel_hypergeometric.rs): both take `(&[Expr], &[Expr], Expr)`. The derivative is with respect to the series argument. |
    | `elliptic_f(&[phi, k])`, `elliptic_e(&[phi, k])`, `elliptic_pi(&[n, phi, k])`, `hypergeometric_2f1(&[a, b, c, x])`, `appell_f1(&[a, b1, b2, c, x, y])` | [Elliptic, Gauss, and Appell](../../crates/symrs/src/math/special/elliptic.rs): each takes an expression slice; the elliptic calls use modulus `k`. |
    | `legendre_polynomial(degree, variable)`, `gegenbauer_c(degree, lam, argument)`, `jacobi_p(degree, alpha, beta, argument)`, `wigner_d(twice_j, twice_m_prime, twice_m, beta)`, `chebyshev_t_polynomial(degree, variable)`, `chebyshev_u_polynomial(degree, variable)`, `hermite_h_polynomial(degree, variable)`, `hermite_he_polynomial(degree, variable)`, `laguerre_l_polynomial(degree, variable)`, `associated_laguerre_polynomial(degree, alpha, variable)`, `legendre_inner_product(left_degree, right_degree)` | [Orthogonal polynomials](../../crates/symrs/src/math/special/orthogonal_polynomials.rs) and [Wigner-$d$](../../crates/symrs/src/math/special/wigner.rs): exact recurrences through degree 256 with symbolic parameter support. |
    | `eval_special_batch_f64(function, points)`, `eval_product_log_f64(x)`, `eval_elliptic_k_f64(m)`, `eval_elliptic_e_f64(m)` | [Binary64 kernels](../../crates/symrs/src/math/numeric/special_eval/mod.rs): the batch takes `(SpecialFunction, &[f64])` and retains one `Result<f64, SpecialEvalError>` per input; the other calls evaluate single points. |
    | `trigsimp(&expression)`, `trig_identity(&expression, goal)`, `trig_identity_with_limits(&expression, goal, limits)` | [Trig identity engine](../../crates/symrs/src/math/simplify/trig_identity.rs): compact or goal-directed rewriting. |

### Rust Usage

??? info "Rust examples"

    The prelude’s unary constructors take either an owned or a borrowed expression. Import `ExprExt` to use the fallible exact `.simplify()` method.

    ```rust
    use symrs::prelude::{ExprExt, abs, cos, exp, int, ln, pi, sin, sqrt, sym, tan};

    fn main() -> Result<(), Box<dyn std::error::Error>> {
        let angle = pi();
        assert_eq!(sin(&angle).simplify()?, int(0));
        assert_eq!(cos(&angle).simplify()?, int(-1));
        assert_eq!(tan(angle).simplify()?, int(0));
        assert_eq!(ln(int(1)).simplify()?, int(0));
        assert_eq!(exp(int(0)).simplify()?, int(1));

        let x = sym("x");
        let expression = sqrt(abs(&x));
        println!("{expression}");
        Ok(())
    }
    ```

    For symbolic arguments, a goal-directed identity can change the expression’s shape without enlarging its domain. This reduction of `1 + tan²(x)` retains the excluded cosine zeros:

    ```rust
    use symrs::{DomainCondition, Expr};
    use symrs::math::{TrigIdentityGoal, TrigIdentityLimits, trig_identity_with_limits};
    use symrs::prelude::{cos, tan};

    fn main() -> Result<(), Box<dyn std::error::Error>> {
        let x = Expr::symbol("x"); // Interpreted over the reals.
        let source = Expr::add([Expr::integer(1), Expr::pow(tan(&x), 2)?]);
        let limits = TrigIdentityLimits {
            max_expression_nodes: 128,
            max_rewrites: 8,
        };
        let result =
            trig_identity_with_limits(&source, TrigIdentityGoal::PythagoreanReduction, limits)?;
        let cosine = cos(&x);
        assert_eq!(result.expression, Expr::pow(cosine.clone(), -2)?);
        assert!(
            result
                .expression
                .domain_conditions()
                .contains(&DomainCondition::NonZero(cosine))
        );
        Ok(())
    }
    ```

### Verification & Further Reading

- **Exact values, guards, and errors:** the Rust [`special` integration-test target](../../crates/symrs/tests/special/main.rs) includes [constructor and calculus checks](../../crates/symrs/tests/special/layer.rs), [orthogonal-polynomial identities](../../crates/symrs/tests/special/orthogonal.rs), and [RUBI-head and elliptic-convention regressions](../../crates/symrs/tests/special/rubi_heads.rs). Run with `cargo test -p symrs --test special`.
- **Trig:** the [ergonomic API tests](../../crates/symrs/tests/ergonomic_api.rs) cover exact angles; the [trig unit tests](../../crates/symrs/src/math/simplify/trig_identity.rs) check pole preservation and transactional limits.
- **Independent references:** Rust [Gamma/zeta/elliptic](../../crates/symrs/tests/special/core.rs), [Bessel](../../crates/symrs/tests/special/bessel.rs), and [special-integral](../../crates/symrs/tests/special/integrals.rs) tests compare sampled binary64 results against stored mpmath values. Python [symbolic parity](../../python/tests/test_special.py), [derivative and branch parity](../../python/tests/test_special_rubi_heads.py), and [numerics and polynomial tests](../../python/tests/test_special_numerics_and_vegas.py) compare selected cases with SymPy.

[Documentation Index](../index.md)