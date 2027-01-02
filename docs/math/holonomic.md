# Holonomic Functions

A holonomic function can be described by a linear differential equation with polynomial coefficients and enough initial data to fix its series. Its coefficients satisfy a polynomial recurrence, letting you compute exact terms, combine series, and study how the coefficients grow.

## Quick Start

The Catalan generating function counts structures such as balanced parenthesis strings. Turn its generating function into a recurrence and ask for the first six coefficients, starting at index zero.

```pycon
>>> from symrs.holonomic import HolonomicFunction
>>> catalan = HolonomicFunction.catalan_ogf().to_recurrence()
>>> catalan.terms(6) == [1, 1, 2, 5, 14, 42]
True
```

$$
C(x)=\frac{1-\sqrt{1-4x}}{2x}=1+x+2x^2+5x^3+14x^4+42x^5+\cdots.
$$

![Exact Catalan coefficients and their leading asymptotic on a logarithmic scale](../assets/figures/holonomic.svg){ .domain-figure }

The leading asymptotic follows the growth of the exact coefficients. It is not a finite-index error bound.

## Core Workflows

### Convert a recurrence into a generating function

Give `PRecursiveSequence` the polynomial coefficients in forward-shift order, followed by its initial terms. Here the coefficients are constant; the conversion preserves the exact Fibonacci sequence.

```pycon
>>> from symrs.holonomic import PRecursiveSequence
>>> fibonacci = PRecursiveSequence([-1, -1, 1], [0, 1])
>>> fibonacci.to_holonomic().terms(7) == [0, 1, 1, 2, 3, 5, 8]
True
```

$$
-F_n-F_{n+1}+F_{n+2}=0,\qquad F_0=0,\quad F_1=1,\qquad \sum_{n\geq 0}F_n x^n=\frac{x}{1-x-x^2}.
$$

### Keep the diagonal of a bivariate series

A diagonal keeps terms where the two variables have the same exponent. In this example the coefficient of degree $n$ counts the ways to choose $n$ objects from $2n$.

```pycon
>>> from symrs.holonomic import diagonal
>>> central = diagonal("1 / (1 - x - y)")
>>> central.terms(6) == [1, 2, 6, 20, 70, 252]
True
```

$$
[x^n y^n]\frac{1}{1-x-y}=\binom{2n}{n}.
$$

For a rational function in more variables, give all the variables in order. With `certificate=True`, the result includes a telescoping identity and the diagonal series. The last variable becomes the series parameter.

```pycon
>>> from symrs.holonomic import diagonal
>>> cert = diagonal("1/(1-x-y-z)", ["x", "y", "z"], certificate=True)
>>> cert.verify() and cert.function.terms(4) == [1, 6, 90, 1680]
True
```

### Certify the leading coefficient growth

Use `rational_asymptotic` for a dominant pole and `square_root_asymptotic` for a dominant square-root singularity. Both return the singularity, the exponent of $n$, and the amplitude; the Catalan result also carries a factor of $1/\sqrt{\pi}$.

```pycon
>>> from fractions import Fraction
>>> from symrs.holonomic import rational_asymptotic, square_root_asymptotic
>>> fib = rational_asymptotic("x / (1 - x - x^2)")
>>> cat = square_root_asymptotic(1, -1, "1 - 4*x", "2*x")
>>> fib.exponent == 0 and not fib.has_inverse_sqrt_pi
True
>>> cat.exponent == Fraction(-3, 2) and cat.has_inverse_sqrt_pi
True
```

$$
F_n\sim\frac{\varphi^n}{\sqrt{5}},\quad \varphi=\frac{1+\sqrt{5}}2,
\qquad C_n\sim\frac{4^n}{\sqrt{\pi}\,n^{3/2}}.
$$

### Compute q-products and certify telescoping

Pass the base as a symbol and substitute a value afterward if needed. For a sum whose terms have a rational forward-shift quotient, `q_gosper` tests for a rational antidifference. `q_zeilberger` can also find a linear combination of shifts in a second index that telescopes. A summand independent of that second index needs only a single shift coefficient here.

```pycon
>>> from fractions import Fraction
>>> from symrs.holonomic import q_gosper, q_pochhammer, q_zeilberger
>>> product = q_pochhammer(2, "q", 3)
>>> product.subs({"q": 3}) == -85
True
>>> gosper = q_gosper("q*(1 + K)")
>>> gosper is not None and gosper.verify()
True
>>> gosper.multiplier.subs({"K": 2}).as_rational() == Fraction(1, 2)
True
>>> telescoper = q_zeilberger(1, "q*(1 + K)")
>>> telescoper.verify() and telescoper.coefficients == [1]
True
```

$$
(2;q)_3=-(1-2q)(1-2q^2),\qquad
q(1+K)\,M(qK)-M(K)=1,\quad M(K)=\frac1K.
$$

### Verify a multivariate Ore telescoper

Build annihilators in a ring over rational functions. In this example the generators are the forward shifts of $n$ and $k$, and the two inputs annihilate $\binom{n}{k}^2$ where the shift ratios are defined. Eliminate the $k$ shift and verify the resulting operator identity against the exact left Gröbner basis.

```pycon
>>> from symrs.holonomic import OreAlgebra
>>> ring = OreAlgebra(["n", "k"], [("shift", "n"), ("shift", "k")])
>>> sn, sk = ring.generator(0), ring.generator(1)
>>> basis = ring.groebner_basis([
...     sn - ring.scalar("(n+1)^2/(n-k+1)^2"),
...     sk - ring.scalar("(n-k)^2/(k+1)^2"),
... ])
>>> cert = basis.creative_telescoping([1], max_order=1)
>>> cert is not None and cert.verify(basis)
True
```

The certificate proves an operator identity modulo the input ideal. A definite sum or integral still needs vanishing boundary terms or an explicit boundary correction. `None` means no telescoper was found within the requested search.

### Apply an operator with algebraic coefficients

Algebraic constants commute with the differential generator; its action on the variable still satisfies $D_u u=uD_u+1$. The scalar $\sqrt{3}$ is reduced by its defining polynomial, not treated as an additional variable.

```pycon
>>> from symrs import S, sqrt
>>> u = S("u")
>>> differential = OreAlgebra([u], [("differential", u)])
>>> D = differential.generator(0)
>>> operator = differential.scalar(sqrt(3)) * D
>>> (operator * operator).apply(u**2) == 6
True
```

## API at a Glance

| [`symrs.holonomic`](../../python/symrs/holonomic.py) entry point | Use it to… |
| --- | --- |
| `HolonomicFunction` | Start with `exp()`, `sin()`, `cos()`, `catalan_ogf()`, or `fibonacci_ogf()`; get exact `.terms(count)` or convert with `.to_recurrence()`. |
| `PRecursiveSequence(coefficients, initial, *, variable=None)` | Define a recurrence; inspect `.shift_coefficients(variable=None)`, generate `.terms(count)`, or convert with `.to_holonomic()`. The default symbol is `n`. |
| `diagonal(f, x="x", y="y", *, radicand=None)` | Extract a bivariate rational diagonal, optionally multiplying by `sqrt(radicand)` first. |
| `diagonal(f, variables, *, certificate=False)` | Extract a multivariate rational diagonal or return a `MultivariateDiagonalCertificate` with `.function` and `.verify()`. |
| `rational_asymptotic(f, variable="x")`, `square_root_asymptotic(a, b, c, d, variable="x")` | Certify the leading growth of coefficients from a pole or a square root. |
| `q_pochhammer(a, q, n)`, `q_factorial(n, q="q")`, `q_binomial(n, k, q="q")` | Compute a finite q-product, a product of q-integers, or a Gaussian binomial. |
| `q_gosper(ratio, q="q", k="K")`, `q_zeilberger(n_ratio, k_ratio, q="q", n="N", k="K")` | Certify a rational q-antidifference or a telescoper and its discrete flux. |
| `OreAlgebra`, `OrePolynomial` | Construct exact Ore operators with differential, shift, Euler, or q-shift actions. |
| `OreGroebnerBasis`, `OreTelescoper` | Compute exact normal forms, inspect quotient dimension and rank, and verify a creative-telescoping certificate. |

## Guarantees, Internals & Verification

??? info "Formal series and exact coefficient operations"

    A `HolonomicFunction` stores a polynomial-coefficient differential annihilator and local Taylor data. `PRecursiveSequence` stores a recurrence $\sum_jp_j(n)a_{n+j}=0$ and its initial prefix. Conversion uses ordinary generating functions: `.terms(count)` returns exact `Fraction` values, which are Taylor coefficients at zero for the function, not raw derivatives.

    Function operations include `.add(other)` (`+`), `.mul(other)` (`*`), `.differentiate()`, `.integrate(value_at_center=None)` (default value zero), and `.hadamard(other)`. Binary germ operations require a common center. A Cauchy product convolves coefficients (`*` for functions or `.cauchy_product(other)` for sequences); a Hadamard product multiplies them termwise. Both types expose `.hadamard(other)`.

    `diagonal` accepts rational functions regular at the origin. With `radicand=Q`, it extracts the diagonal of $f\sqrt{Q}$ for a bivariate rational $Q$ regular at the origin with $Q(0,0)=1$. The square root has constant term one. Only rational diagonals support `certificate=True`.

??? info "What the certificates establish"

    - **Asymptotic growth.** `CoefficientAsymptotic` describes a leading term $c\rho^{-n}n^\alpha$ using `.singularity`, `.exponent`, `.algebraic_factor`, and `.has_inverse_sqrt_pi`. The two `IsolatedReal` values expose `.defining_polynomial` and `.interval` with exact `Fraction` endpoints. Rational transfer needs a uniquely dominant positive pole; multiplicity $m$ gives $\alpha=m-1$. Square-root transfer applies to $(a+b\sqrt c)/d$ on the branch equal to 1 for the radical at the origin. It requires a simple dominant positive zero of the radicand, a nonzero radical coefficient there, and no competing denominator zero after allowing a removable singularity at the origin. Its algebraic amplitude is multiplied by $1/\sqrt{\pi}$. If dominance cannot be certified, no numerical estimate is substituted.
    - **q-telescoping.** With $K=q^k$, a forward shift sends $K$ to $qK$. A `QGosperCertificate` exposes `.multiplier` and `.verify()` for the identity $R(K)M(qK)-M(K)=1$, where $R$ is the forward shift quotient. `q_gosper` returns `None` for certified absence of a rational antidifference, not for invalid inputs or work limits. `q_zeilberger` additionally uses $N=q^n$, requires compatible forward shift quotients, and searches up to order four by default. `QZeilbergerCertificate` exposes `.coefficients` in ascending forward shift order, `.multiplier` for the flux in $k$, and `.verify()`. For a definite sum, account for the boundary flux before dropping it. A rational identity does not justify evaluating at poles.

??? info "Rust entry points and regression coverage"

    - The [summation module](../../crates/symrs/src/math/summation/mod.rs) in [`symrs::math`](../../crates/symrs/src/math/mod.rs) owns [`holonomic`](../../crates/symrs/src/math/summation/holonomic/mod.rs), [`DifferentialOreOperator`](../../crates/symrs/src/math/summation/ore.rs), and [`q_hypergeom`](../../crates/symrs/src/math/summation/q_hypergeom/mod.rs). The Ore operator obeys $Dx=xD+1$ and is not exposed directly in Python. `HolonomicFunction::new` takes initial Taylor coefficients at zero; `::at_regular_point` takes derivatives at an ordinary point. Rust also supports composition with a rational germ regular at zero whose value there matches the outer center. `HolonomicLimits` bounds terms, degree, matrix entries, and coefficient bits; defaults include 512 terms and degree 64.
    - See the [native Python signatures](../../python/symrs/_domain_stubs.pyi), [Python exact-series and q-identity suite](../../python/tests/test_holonomic_q.py), and the Rust [Ore commutation and action tests](../../crates/symrs/src/math/summation/ore.rs), [holonomic closure tests](../../crates/symrs/src/math/summation/holonomic/mod.rs), and [q-certificate tests](../../crates/symrs/src/math/summation/q_hypergeom/mod.rs). Run the Rust tests with `cargo test -p symrs --lib -- math::summation::`.
    - The [algebra demo](../../demos/algebra_geometry_crypto.py) shows exact diagonals, Catalan coefficients and asymptotics, Gaussian binomials, and q-Gosper. The [benchmark inventory](../BENCHMARKS.md) lists no dedicated benchmark for these APIs.
