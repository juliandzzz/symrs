# Polynomials

Use exact arithmetic when you need to factor a polynomial, cancel a common factor, or know that an interval really contains a root. The same tools cover fraction arithmetic, parameterized polynomials, and integer problems such as combining congruences.

## Quick Start

Factor a quintic over the rationals. The linear factors give exact rational zeros; the irreducible quadratic contributes two irrational zeros.

```pycon
>>> import symrs as sr
>>> x = sr.S("x")
>>> p = sr.E("x^5 + 3*x^4 - 3*x^3 - 9*x^2 + 2*x + 6")
>>> p.factor()
```

$$
(x^2-2)(x-1)(x+1)(x+3)
$$

`real_roots` returns the roots in order, with certified rational bounds. Converting them to `float` is useful for a preview, but the floating-point values are not the certificate.

```pycon
>>> roots = sr.real_roots(p, x)
>>> [round(float(root), 6) for root in roots]
[-3.0, -1.414214, -1.0, 1.0, 1.414214]
```

![Quintic crossing the axis at three rational zeros and two isolated irrational zeros](../assets/figures/algebra_polynomials.svg){ .domain-figure }

The three linear factors locate rational zeros exactly, while rational intervals isolate the two irrational zeros near $-1.414$ and $1.414$.

## Core Workflows

### Read a certified root interval

Use the rational endpoints to retain the guarantee that an interval contains just one root. The endpoints below come from the second and fifth entries in the root list above.

```pycon
>>> roots[1].interval, roots[4].interval
```

$$
\left(-\frac{5489}{2048},-\frac{11}{8}\right),\qquad
\left(\frac{153109}{131072},\frac{55}{32}\right)
$$

### Find and cancel a common factor

`Polynomial.gcd` returns a monic common divisor. A rational-polynomial conversion cancels that divisor too, but the field value may no longer encode the original restriction at a canceled denominator.

```pycon
>>> from symrs.algebra import polynomial
>>> numerator = polynomial(x**2 - 1, [x])
>>> denominator = polynomial(x - 1, [x])
>>> numerator.gcd(denominator).to_expr(), numerator.div_exact(denominator).to_expr()
```

$$
\underbrace{x-1}_{\text{GCD}},\qquad \underbrace{x+1}_{\text{exact quotient}}
$$

```pycon
>>> fraction = (x**2 - 1) / (x - 1)
>>> reduced = fraction.to_rational_polynomial([x]).to_expr()
>>> bool(fraction.conditions), bool(reduced.conditions)
(True, False)
```

### Parse many rational functions

Use `RationalPolynomial.parse_batch` (or `sr.batch_parse_rational_polynomial`) when the inputs share a variable order. It reads both iterables once, then releases the GIL to parse and reduce each expression. Large batches run in parallel. Results stay in input order; an invalid expression raises `ValueError` with its zero-based index instead of returning partial results.

```pycon
>>> texts = ["(x^2-1)/(x-1)", "1/x"]
>>> a, b = sr.RationalPolynomial.parse_batch(texts, [x])
>>> a.to_expr() == x + 1, b.denominator.to_expr() == x
(True, True)
```

### Choose a coefficient field

$x^2-2$ is irreducible over $\mathbb Q$. Adjoining $\sqrt{2}$ lets SymRS express both linear factors exactly rather than approximating their coefficients.

```pycon
>>> from symrs.algebra import AlgebraicExtension, factor
>>> extension = AlgebraicExtension.sqrt(2)
>>> factor(x**2 - 2, extension=extension)
```

$$
(x-\sqrt{2})(x+\sqrt{2})
$$

### Eliminate a variable or combine integer congruences

A resultant removes the selected variable while retaining other symbols as parameters. For example, $x^2-y$ and $x-1$ have a common root exactly when this resultant vanishes.

```pycon
>>> y = sr.S("y")
>>> sr.resultant(x**2 - y, x - 1, x)
```

$$
1-y
$$

For $n$ nonzero homogeneous forms of positive degree in $n$ ordered coordinates, `macaulay_resultant` tests for a common projective root over the algebraic closure, including roots at infinity. Only the listed coordinates count towards the degree of a form. Other symbols are polynomial parameters over $\mathbb{Q}$. A plane cubic is singular exactly when the resultant of its three partial derivatives vanishes.

```pycon
>>> z = sr.S("z")
>>> v = sr.S("v")
>>> sr.macaulay_resultant([x**3, y**3, v*z**3], [x, y, z]) == v**9
True
>>> f = x**3 + y**3 + z**3 - 3*x*y*z
>>> sr.macaulay_resultant([f.diff(v) for v in (x, y, z)], [x, y, z]) == 0
True
```

For integers, the generalized Chinese remainder theorem can combine congruences even when the moduli share a factor, provided the remainders are compatible. The result gives the canonical residue and the combined modulus.

```pycon
>>> from symrs.ntheory import crt
>>> crt([(2, 6), (8, 10)])
(8, 30)
```

<a id="python-api"></a>

## API at a Glance

| Python entry point | Use it to… |
| --- | --- |
| `symrs.algebra.polynomial`, `symrs.Expr.to_polynomial` | Convert an exact expression into a polynomial over the rationals. |
| `symrs.algebra.Polynomial.gcd`, `.div_exact`, `.factor` | Find common factors, divide exactly, or factor in the chosen ring. |
| `symrs.algebra.RationalPolynomial`, `symrs.Expr.to_rational_polynomial` | Work with normalized fractions of polynomials. |
| `symrs.algebra.expand`, `.collect`, `.apart`, `.together`, `.cancel` | Switch between useful forms of an exact expression. |
| `symrs.algebra.AlgebraicExtension`, `symrs.algebra.factor` | Adjoin exact algebraic coefficients and factor over the enlarged field. |
| `symrs.real_roots`, `symrs.resultant`, `symrs.discriminant` | Isolate real roots or eliminate a variable symbolically. |
| `symrs.macaulay_resultant(polys, vars)` | Eliminate the ordered projective coordinates, keeping polynomial parameters. |
| `symrs.algebra.Matrix` | Compute exact matrix decompositions; see the [Linear Algebra guide](linear_algebra.md#guarantees-internals-verification). |
| `symrs.ntheory.is_prime`, `.factor_int`, `.crt` | Test primality, factor integers, or combine congruences. |

## Guarantees, Internals & Verification

[`symrs-algebra`](../../crates/algebra/src/lib.rs) owns polynomial, rational-function, and integer arithmetic. Python partitions delegate to [`symrs`](../../crates/symrs/src/math/structures/combinatorics/mod.rs).

??? info "Mathematical contracts and limits"

    **Polynomial rings.** `Polynomial` is sparse over $\mathbb{Q}$: exact `BigRational` coefficients, nonnegative `u32` exponents, no stored zero terms, and lexicographically sorted symbols. Its ambient ring participates in Rust equality: equal coefficients and monomials need not compare equal if the variable lists differ. Addition and multiplication unite the input rings. Conversion from `Expr` rejects domain conditions, functions, and non-polynomial powers rather than silently dropping them; arithmetic can fail on exponent overflow.

    `CompactPoly` is sparse over $\mathbb{Z}$, with packed monomials and integer coefficients that can outgrow machine words. `from_polynomial(&p)` returns `(d*p, d)`, where `d` is the positive least common denominator. `to_polynomial()` embeds the integer polynomial back into $\mathbb{Q}[x]$; it does not divide by `d`. Keep the scale when converting nonintegral coefficients.

    **Fraction field versus definedness.** `RationalFunction` normalizes exactly to a coprime numerator and nonzero lex-monic denominator, with `0/1` for zero. Python `RationalPolynomial` wraps this field value and keeps a separate declared variable list. The algebraic conversion and cancellation can remove a hole: `(x - 1)/(x - 1)` represents one in the field. Conversion back to an expression can add a nonzero guard for the *reduced* denominator but cannot restore a discarded guard. For a strict Rust expression use `RationalFunction::simplify_expr_preserving_domain`, which merges the original conditions into the result.

    **Modular arithmetic and reconstruction.** `Zp64` validates a `u64` prime and operates on canonical residues `0 <= r < p`; normalize unchecked inputs. A `PrimePool` preserves caller order and rejects composites and duplicates. `large_primes` generates primes strictly between $2^{62}$ and $2^{63}$; this is a generator policy, not the range of `Zp64`.

    - CRT lifting via `crt_bigint` requires positive, pairwise coprime moduli. Wang reconstruction with modulus `M` returns a reduced `n/d` with `d > 0`, `n ≡ residue*d (mod M)`, `2*n² < M` and `2*d² < M`, or `None`. A successful bounded reconstruction from too few primes can differ from the intended rational.
    - Newton–EEA reconstructs a **univariate rational function over one finite field**, not a rational number over $\mathbb{Q}$. Supply at least `numerator_degree + denominator_degree + 1` distinct samples and a distinct verification sample, all canonical. Success returns reduced ascending coefficient vectors and a monic denominator. Poles at supplied points, an inconsistent holdout, or the absence of a bounded candidate give `None`. The holdout does not certify a lift to $\mathbb{Q}$.
    - `CompactPoly::gcd_zp64` (and `gcd_zp64_with_limits` with configurable `GcdLimits`) selects adaptively between GCD-side and cofactor-side modular interpolation (Brown / ragged row-streamed Zippel + CRT), certifies the primitive candidate with a degree-preserving modular upper bound and exact integer division, restores integer and monomial content, and returns `PolynomialError::ResourceLimit` if configured workspace or prime budgets are exhausted (only explicit caller-provided prime pools via `gcd_zp64_with_primes` fall back to exact primitive PRS). The nonzero integer GCD has a positive graded-lex leading coefficient, not necessarily coefficient one. Python `Polynomial.gcd` scales its result to be monic over $\mathbb{Q}$.
    - When no coprimality shortcut certifies the inputs, rational-function normalization clears denominators from each input, computes their integer GCD with `CompactPoly::gcd_zp64`, and scales that result to be lex-monic over $\mathbb{Q}$.

    **Factorization over $\mathbb{Q}$.** The univariate kernel uses square-free decomposition, finite-field splitting, Hensel lifting and certified van Hoeij recombination (Zassenhaus for at most four factors); `Complete` contains the exact unit, monic irreducibles and multiplicities, after exact reconstruction. Zero, unsupported input (more than one active variable), and exhausted resources have distinct outcomes. `FactorizationLimits::default()` is unbounded (allocation and cancellation checks still apply), with optional opt-in caps via `FactorizationLimits::unbounded().with_*` for degree, coefficient bits, prime trials, lift-modulus bits, recombination subsets, and factorization nodes.

    The general multivariate kernel extracts content, square-free decomposes, and applies recursive Wang/EEZ multivariate Hensel lifting with leading-coefficient pre-determination and sparse shifted `Zp64` Taylor lifting (retaining a small Kronecker fast path only for tiny images of encoded degree $\le 32$), certifying every factor by exact division and product reconstruction in the original ring. `Complete` certifies irreducibility as well as an exact product. `MultivariateFactorizationLimits::default()` caps input at 1,048,576 terms, 65,536 stored variable slots, 1,048,576 coefficient bits, 256 evaluation points per component (`max_evaluation_points`), 1,073,741,824 sparse lift work units (`max_lift_work`), a univariate/Taylor degree bound of 65,536 (`max_image_degree`), and 16,777,216 recombination subsets, with unbounded per-image univariate limits by default. Exhaustion returns an explicit resource-exhausted outcome rather than an uncertified partial split.

    **Algebraic coefficients.** `AlgebraicExtension` represents $\mathbb{Q}(\alpha)=\mathbb{Q}[t]/(m)$ and verifies the monic minimal polynomial is irreducible. A caller-supplied nonrational generator label must actually denote the intended root; use `from_root` with a certified `AlgebraicRoot` for an indexed real embedding. Trager factorization of `ExtPoly` shifts a square-free component to obtain a square-free rational norm, factors that norm over $\mathbb{Q}$, recovers factors by extension-field GCD and verifies reconstruction. The norm-degree budget of 64 applies to each nonlinear square-free component (`component degree × field degree`); zero and resource exhaustion are errors on this route.

    The expression route can merge supplied fields into a compositum and handles bounded multivariate input by exact recombination. It recognizes generator expressions structurally. Its parser and sparse arithmetic limit the expression to 16 variables and 1,024 terms, with depth, coefficient and total-work limits as well. It rejects guarded/nonpolynomial input and reports resource exhaustion, not a partial factorization. The distinct Rust `AlgebraicNumberField` type requires a monic integer defining polynomial of degree 2–24 (256-bit coefficients) with an irreducible reduction at a candidate prime up to 997; it is not the Trager field type.

    **Parameters and integers.** `ParametricPolynomial` treats other variables as rational-function coefficients and supports exact arithmetic, GCD and square-free factorization. Its irreducible factorization entry point only accepts rational coefficients. `resultant` and `discriminant` retain other symbols as polynomial parameters; the resultant is computed at the generic degree, so specializing at a degree drop can differ from recomputing after substitution. Default elimination limits are a Sylvester dimension of 128, 8,192 terms per input, and a 131,072-term bound for intermediate operations.

    **Projective elimination.** [`parametric_macaulay_resultant`](../../crates/algebra/src/curves/projective/resultant.rs) computes the determinant quotient in the parameter ring, after clearing rational denominators separately for each form. If the extraneous minor vanishes identically, a diagonal shift gives a polynomial quotient whose value at zero is the desired resultant. The rational-only Rust entry point `macaulay_resultant` still returns a `BigRational`.

    Integer primality is deterministic for nonnegative inputs fitting `u64`; beyond that, Baillie–PSW returning `true` means probable prime, including when the test is used to stop integer factorization. Integer `crt` handles compatible non-coprime positive moduli, returning the canonical residue and least common multiple; it is a different API from coprime CRT lifting.

??? info "Full Python reference"

    Algebra types and functions are exported by [`symrs.algebra`](../../python/symrs/algebra.py); the integer functions below are in [`symrs.ntheory`](../../python/symrs/ntheory.py).

    **Classes**

    | Class | Constructors | Properties & Methods |
    | --- | --- | --- |
    | [`Polynomial`](../../crates/python/src/algebra/poly.rs) | No direct constructor; use `polynomial(expression, vars=None)` or `expr.to_polynomial(vars=None)`. | `.variables`, `.term_count`; `.degree(variable)`, `.diff(variable, order=1)`, `.gcd(other)`, `.div_exact(other)`, `.factor(extension=None)`, `.to_expr()`. Degree is `0` for an unused declared variable in a nonzero polynomial and `None` for zero or a variable outside the ring. |
    | [`RationalPolynomial`](../../crates/python/src/algebra/poly.rs) | `RationalPolynomial(numerator, denominator)`, `RationalPolynomial.parse(text, vars)`, `RationalPolynomial.parse_batch(texts, vars)`; or `expr.to_rational_polynomial(vars=None)`. | `.numerator`, `.denominator`, `.variables`; `.cancel()` returns the already normalized field value; `.to_expr()`. Supports exact arithmetic and integer powers. |
    | [`Matrix`](../../crates/python/src/algebra/matrix.rs) | `Matrix(rows)`, `Matrix.identity(size)`, `.diag(*values)`, `.zeros(rows, cols=None)`, `.from_sympy(source)` | `.rows`, `.cols`, `.shape`, `.T`; `.row(index)`, `.col(index)`, `.transpose()`, `.to_list()`, `.to_sympy()`, `.determinant()`, `.inverse()`, `.adjugate()`, `.trace()`, `.rank()`, `.nullspace()`, `.charpoly(variable)`, `.eigenvalues(var=None)`, `.solve(rhs)`, `.rref()`, `.lu()`, `.qr()`, `.cholesky()`, `.smith_normal_form()`, `.jordan_form()`, `.exp(param=None)`. See [Linear Algebra guide](linear_algebra.md#guarantees-internals-verification). |
    | [`AlgebraicExtension`](../../crates/python/src/algebra/extension.rs) | `AlgebraicExtension(min_poly, generator)`, `AlgebraicExtension.from_root(root)`, `AlgebraicExtension.sqrt(radicand)` | `.degree`, `.generator`, `.minimal_polynomial` (ascending coefficient order). `.sqrt(...)` requires a positive rational nonsquare. |
    | `AlgebraicRoot` | `AlgebraicRoot(min_poly, index)`; also `expr.root(index, variable=None)`. | `.index`, `.interval`, `.minimal_polynomial`; `.approx(digits=30)`, `.evaluate(bindings, decimal_digit_precision=None)`, `.to_expr()`. |
    | `CoordSystem` | `CoordSystem.Cartesian`, `.Cylindrical`, `.Spherical` | These values select the coordinate convention for the vector calculus functions. |
    | `Expr` | `Expr(value)`; see [core expression constructors](../math/symbolic_core.md#python-api). | `.expand()`, `.factor(variable=None, extension=None)`, `.collect(variable)`, `.apart(variable)`, `.together()`, `.cancel()`, `.gcd(other)`, `.to_polynomial(vars=None)`, `.to_rational_polynomial(vars=None)`, `.root(index, variable=None)`. |

    **Module Functions**

    | Function | Purpose |
    | --- | --- |
    | `polynomial(expression, vars=None)` | Convert an expression or string to `Polynomial`; omit `vars` to infer the ring. |
    | `expand(expr)`, `factor(expr, var=None, *, extension=None, modulus=None)` | Expand or factor over the rationals or a field generated by one extension or an iterable of extensions. A selected factorization variable excludes other free symbols. |
    | `collect(expr, var)`, `together(expr)`, `cancel(expr)`, `apart(expr, var, *, extension=None)`, `gcd(a, b)` | Group by powers, combine or cancel rational terms, compute partial fractions, or take the monic GCD. For `apart`, pass one symbol or name, or an iterable like `[x, "y"]` to decompose in order. Extensions require one variable. Rational transforms need not preserve every source guard. |
    | `groebner(polynomials, vars=None, order="lex")` | Return a reduced basis as `list[Expr]`. Generators may be strings; order is `"lex"` or `"grevlex"`. `vars` gives precedence from first to last (default: canonical name order). |
    | `gradient(expr, coords, system=CoordSystem.Cartesian)`, `divergence(field, coords, system=CoordSystem.Cartesian)`, `curl(field, coords, system=CoordSystem.Cartesian)`, `laplacian(expr, coords, system=CoordSystem.Cartesian)` | Apply the three-dimensional vector calculus operators in the selected coordinate system. |
    | `jacobian(exprs, vars)`, `hessian(expr, vars)`, `wronskian(exprs, var)` | Construct exact derivative matrices. |
    | `is_prime(n)`, `next_prime(n)`, `prev_prime(n)`, `sieve_primes(limit)`, `prime_pi(limit)` | Primality, strict prime neighbors, inclusive sieve and prime count. `prev_prime` can return `None`; sieve and count take `u64` limits. |
    | `factor_int(n)`, `factor_int_batch(values)`, `divisors(n)`, `totient(n)`, `mobius(n)` | Integer factorization and arithmetic functions. `factor_int(0)` gives `{0: 1}`; totient and Möbius require positive input. |
    | `crt(congruences)`, `mod_inverse(value, modulus)`, `sqrt_mod(value, modulus)`, `primitive_root(modulus)`, `discrete_log(target, base, modulus)` | Solve supported modular problems; `None` distinguishes no solution from a numeric answer. |
    | `continued_fraction(value)`, `diophantine_linear(a, b, c)`, `diophantine_pell(d)` | Expand an exact rational or solve supported integer equations. |
    | `symrs.resultant(left, right, variable)`, `symrs.discriminant(value, variable)` | Eliminate a variable; return an exact expression or raise on rejected input or work limits. |
    | `partition_number(n, *, max_n=None)`, `integer_partitions(n, *, max_n=None, max_partitions=None)` | Count or enumerate partitions. Both limits are optional and inclusive; enumeration checks the count before allocating the output. |

### Rust API

??? info "Rust types and operations"

    **Types & Methods**

    | Type | Constructors | Key Methods |
    | --- | --- | --- |
    | [`Polynomial`](../../crates/algebra/src/polynomial/mod.rs) | `Polynomial::from_expr(&expr)`, `::zero()`, `::one()` | `.terms()`, `.variables()`, `.term_count()`, `.add(&rhs)`, `.mul(&rhs)`, `.evaluate(values)`, `.to_expr()`. |
    | [`CompactPoly`](../../crates/algebra/src/polynomial/compact/mod.rs) | `CompactPoly::from_polynomial(&p)` returns `(scaled, scale)`. | `.to_polynomial()`, `.mul(&rhs)`, `.div_exact(&rhs)`, `.gcd_zp64_with_primes(&rhs, &pool)`. Integer `.div_exact(...)` returns `Ok(None)` when there is no exact quotient. |
    | [`RationalFunction`](../../crates/algebra/src/rational/rational_function/mod.rs) | `RationalFunction::new(numerator, denominator)`, `::from_expr_algebraic(&expr)`, `::from_polynomial(poly)` | `.numerator()`, `.denominator()`, `.evaluate(&values)`, `.to_expr()`; associated `::simplify_expr_preserving_domain(&expr)` keeps the source guards. |
    | [`UniPolynomial`](../../crates/algebra/src/rational/univariate.rs) | `UniPolynomial::from_coefficients(coefficients)`, `::from_polynomial(...)` with a selected variable and maximum degree. | `.degree()`, `.div_rem(&rhs)`, `.exact_quotient(&rhs)`, `.gcd(&rhs)`, `.derivative()`, `.to_polynomial(...)`. |
    | [`ExprExt`](../../crates/symrs/src/expr_ext.rs) | Extension trait for `Expr`; import `symrs::prelude::ExprExt`. | `.factor()` factors over $\mathbb{Q}$ with default budgets, returning an error for an incomplete factorization. |
    | [`FactorizationLimits`](../../crates/algebra/src/factorization/mod.rs) | `FactorizationLimits::default()` or a struct literal. | Set work bounds, such as `.max_degree`. |
    | `FactorizationOutcome` | Returned by univariate factorization. | Match `Complete`, `Zero`, `Unsupported`, or `ResourceExhausted`. |
    | `PolynomialFactorization` | Payload of `FactorizationOutcome::Complete`. | `.unit()`, `.factors()`. |
    | `PolynomialFactor` | Entry of `.factors()`. | `.polynomial()`, `.multiplicity()`. |
    | [`Zp64`](../../crates/algebra/src/modular/zp64.rs) | `Zp64::new(prime)` | `.characteristic()`, `.normalize(value)`, `.add(a, b)`, `.mul(a, b)`, `.inv(value)` (zero returns `None`), `.batch_inv(values)`. |
    | `PrimePool` | `PrimePool::new(primes)` | `.fields()`; the supplied order is preserved. |
    | [`PrimeField`](../../crates/algebra/src/modular/finite_field.rs) | `PrimeField::new(characteristic)` | `.characteristic()`, `.normalize(value)`, `.multiply(a, b)`, `.inverse(value)`. |
    | `FiniteFieldPolynomial` | `FiniteFieldPolynomial::from_coefficients(...)`, `::from_integer_coefficients(...)` | `.coefficients()`, `.degree()`, `.gcd(&rhs)`, `.derivative()`, `.factor_squarefree_monic()`. |
    | [`AlgebraicExtension`](../../crates/algebra/src/extension/field.rs) | `AlgebraicExtension::new(min_poly, generator_expr)`, `::from_root(&root)` | `.degree()`, `.minimal_polynomial()`, `.generator_expr()`, `.generator()`, `.from_coefficients(...)`. |
    | [`AlgebraicRoot`](../../crates/algebra/src/extension/root.rs) | `AlgebraicRoot::new(min_poly, index)` | `.minimal_polynomial()`, `.index()`, `.interval()`, `.refine(decimal_digits)`, `.to_expr()`. |
    | `AlgExtElem` | Obtain from an `AlgebraicExtension`, e.g. `.generator()` or `.from_coefficients(...)`. | `.field()`, `.coefficient(index)`, `.add(&rhs)`, `.mul(&rhs)`, `.inverse()`, `.to_expr()`. |
    | [`AlgebraicNumberField`](../../crates/algebra/src/fields/algebraic_number_field.rs) | `AlgebraicNumberField::new(...)` | `.degree()`, `.defining_polynomial()`, `.generator()`, `.verify_irreducibility_certificate()`. |
    | `AlgebraicNumber` | Obtain from the field, e.g. `.generator()` or `.from_coefficients(...)`. | `.norm()`, `.trace()`, `.inverse_with_certificate()`. |
    | [`ParametricPolynomial`](../../crates/algebra/src/parametric/parametric_polynomial.rs) | `ParametricPolynomial::from_expr(&expr, &variable)` | `.content()`, `.gcd(&rhs)`, `.square_free_factorization()`, `.to_expr()`. |
    | [`CoordSystem`](../../crates/symrs/src/math/analysis/vector_calculus.rs) | `CoordSystem::Cartesian`, `::Cylindrical`, `::Spherical` | `.gradient(&scalar, &coords)`, `.divergence(&field, &coords)`, `.curl(&field, &coords)`, `.laplacian(&scalar, &coords)`, `.directional_derivative(&scalar, &direction, &coords)`. |
    | `SymbolicExprMatrix` | `SymbolicExprMatrix::from_rows(rows)` or a derivative-matrix function. | `.rref()`, `.lu_decomposition()` and other [Linear Algebra guide](linear_algebra.md#guarantees-internals-verification). |

    **Free Functions**

    | Function | Module & Purpose |
    | --- | --- |
    | `crt_bigint(...)`, `reconstruct_rational(...)`, `reconstruct_univariate_rational_zp64(...)` | [`symrs_algebra` reconstruction](../../crates/algebra/src/modular/reconstruction.rs): recover integer, rational, or rational-function values. |
    | `factor_univariate_polynomial_with_limits(&p, limits)`, `factor_multivariate_polynomial_with_limits(&p, limits)` | [`symrs_algebra`](../../crates/algebra/src/factorization/mod.rs) and [`symrs_algebra::multivariate_factorization`](../../crates/algebra/src/factorization/multivariate_factorization/mod.rs): inspect typed completeness outcomes. |
    | `factor_over_extension(&p)`, `factor_expr_over_extension(&expr, &extensions)` | [`symrs_algebra`](../../crates/algebra/src/extension/polynomial.rs): Trager factorization over an extension. |
    | `resultant_with_limits(...)`, `discriminant_with_limits(...)` | [`symrs_algebra` elimination](../../crates/algebra/src/parametric/elimination.rs): explicit `EliminationLimits` for exact elimination. |
    | `is_prime(...)`, `factor_int(...)`, `factor_int_batch(...)`, `crt(...)`, `mod_inverse(...)`, `sqrt_mod(...)`, `diophantine_pell(...)` | [`symrs_algebra::ntheory`](../../crates/algebra/src/ntheory/mod.rs): exact integer arithmetic; batch factorization preserves input order. |
    | `jacobian(...)`, `hessian(...)`, `wronskian(...)` | [`symrs::math`](../../crates/symrs/src/math/mod.rs): construct derivative matrices. |

??? info "Rust examples"

    Use the `ExprExt` trait when you want the factored expression rather than a factorization report.

    ```rust
    use symrs::prelude::{ExprExt, sym};

    fn main() -> Result<(), Box<dyn std::error::Error>> {
        let x = sym("x");
        let f = x.pow_i64(2)? - 1;
        assert_eq!(f.factor()?, (&x - 1) * (&x + 1));
        Ok(())
    }
    ```

    Use the bounded [univariate factorizer](../../crates/algebra/src/factorization/mod.rs) when callers need to distinguish a complete factorization from an unsupported or exhausted computation.

    ```rust
    use symrs_algebra::{
        Expr, FactorizationError, FactorizationLimits, FactorizationOutcome, Polynomial,
        factor_univariate_polynomial_with_limits,
    };

    fn main() -> Result<(), Box<dyn std::error::Error>> {
        let x = Expr::symbol("x");
        let input = Polynomial::from_expr(&(x.pow_i64(2)? - 1))?;
        report_factors(&input)?;
        Ok(())
    }

    pub fn report_factors(input: &Polynomial) -> Result<(), FactorizationError> {
        let limits = FactorizationLimits {
            max_degree: 32,
            ..Default::default()
        };
        match factor_univariate_polynomial_with_limits(input, limits)? {
            FactorizationOutcome::Complete(result) => {
                println!("unit: {}", result.unit());
                for factor in result.factors() {
                    println!(
                        "({})^{}",
                        factor.polynomial().to_expr(),
                        factor.multiplicity()
                    );
                }
            }
            FactorizationOutcome::Zero => println!("zero has no finite factorization"),
            FactorizationOutcome::Unsupported(reason) => eprintln!("unsupported: {reason}"),
            FactorizationOutcome::ResourceExhausted(bound) => eprintln!("work limit: {bound:?}"),
        }
        Ok(())
    }
    ```

### Tests, benchmarks, and demos

- **Exact arithmetic and guards:** [polynomial tests](../../crates/algebra/src/polynomial/tests.rs) cover sparse/packed agreement and rejected domains; [compact kernel tests](../../crates/algebra/tests/compact_poly.rs) cover integer arithmetic and GCD. [Rational normalization tests](../../crates/algebra/src/rational/rational_function/tests/arithmetic.rs) and [guard regressions](../../crates/algebra/src/rational/rational_function/tests/conversion.rs) separate equality in the field from definedness at cancelled poles. [Python rational polynomial tests](../../python/tests/test_rational_polynomial.py) exercise the facade.
- **Certification and failure cases:** [small-prime adversarial tests](../../crates/algebra/tests/small_prime_adversarial.rs) exercise unlucky images, CRT/Wang stopping conditions and Newton–EEA holdout rejection; [rational GCD tests](../../crates/algebra/src/rational/rational_function/tests/reconstruction.rs) exercise exact normalization with common factors and coprime inputs. See the [factorization integration tests](../../crates/algebra/tests/factor_groebner.rs), [general multivariate tests](../../crates/algebra/src/factorization/multivariate_factorization/mod.rs), and [extension kernel tests](../../crates/algebra/src/extension/mod.rs) for reconstruction, multiplicities and failure cases.
- **External comparisons and integer regressions:** [Python extension tests](../../python/tests/test_extensions_and_higher_ode.py) compare selected algebraic factors with SymPy; the [SymPy benchmark script](../../scripts/bench_sympy_vs_symrs.py) checks symbolic equality for polynomial GCD and univariate and multivariate factorization before timing, not irreducibility or each modular image. [Rust integer tests](../../crates/algebra/tests/ntheory.rs) cover pseudoprimes and congruence edge cases; [Python number-theory tests](../../python/tests/test_ntheory_and_logic.py) cover wide integers, elimination and partition limits.
- **Cargo benches:** [compact arithmetic and GCD](../../benches/compact_poly.rs) (`cargo bench -p symrs-benches --bench compact_poly`) reports standalone median wall-clock timings for dense and sparse multiplication, sparse exact division, and a four-variable GCD. Other targets cover [factorization and Gröbner workloads](../../benches/factor_groebner.rs) and [sparse modular linear solves](../../benches/sparse_modular.rs).
- **Runnable demo:** the [SymRS notebook](../../demos/symrs_demo.ipynb) expands and factors a polynomial in two variables, then shows exact partial fractions.
- **Real roots:** [Python root-isolation tests](../../python/tests/test_real_roots.py) compare exact real roots and multiplicities with SymPy. The [external oracle audits](../BENCHMARKS.md#part-iii-external-industrial-oracle-audits-soundness-verification) include GCD and factorization comparisons against FLINT.

[Documentation Index](../index.md)