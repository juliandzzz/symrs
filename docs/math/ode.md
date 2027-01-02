# Ordinary Differential Equations

An ordinary differential equation links a function of one variable to its derivatives, as when a spring’s acceleration depends on its position and velocity. SymRS can find exact solutions for supported scalar equations and systems, or build local series when a closed form is not needed.

## Quick Start

A critically damped spring with unit natural frequency starts at position 1 with zero velocity. Pass `dsolve` the equation, the applied function `y(t)`, and both initial values.

```pycon
>>> import symrs as sr
>>> from symrs.ode import dsolve
>>> t, y = sr.S("t", "y")
>>> position = y(t)
>>> velocity = sr.diff(position, t)
>>> equation = sr.Eq(sr.diff(position, t, 2) + 2 * velocity + position, 0)
>>> solution = dsolve(equation, position, ics={y(0): 1, velocity.subs({t: 0}): 0})
>>> solution.verify()
True
>>> (solution.expr - (1 + t) * sr.exp(-t)).expand().is_zero()
True
```

$$
y''+2y'+y=0,\qquad y(0)=1,\quad y'(0)=0,\qquad y(t)=(1+t)e^{-t}.
$$

![Displacement of a spring with underdamping, critical damping, and overdamping](../assets/figures/ode.svg){ .domain-figure }

The curves solve $y''+2\zeta y'+y=0$ with the same initial values for $\zeta=0.25, 1, 2$.

## Core Workflows

### Solve a scalar equation or find a local series

For constant coefficients, pass them from the undifferentiated term up to the highest derivative. The solver separates the forced response from the solutions of the homogeneous equation.

```pycon
>>> from symrs import Symbol
>>> from symrs.ode import dsolve
>>> x = Symbol("x")
>>> result = dsolve([0, 0, 0, 1], 6, "y", x)
>>> result.particular_solution == x**3 and result.homogeneous_basis == [1, x, x**2]
True
```

$$
y'''=6,\qquad y(x)=x^3+C_1+C_2x+C_3x^2.
$$

For a homogeneous second-order equation with variable coefficients, ask for a truncated basis about a rational center. Both basis functions below solve the equation to the retained series order, not exactly as polynomials.

```pycon
>>> from symrs import Symbol
>>> from symrs.ode import ode_series
>>> x = Symbol("x")
>>> local = ode_series([-x, 0, 1], x, x0=0, order=4)
>>> [f.expand() for f in local.basis] == [1 + x**3 / 6, x + x**4 / 12]
True
```

$$
y''-xy=0,\qquad y_1(x)=1+\frac{x^3}{6}+O(x^6),\qquad y_2(x)=x+\frac{x^4}{12}+O(x^7).
$$

### Classify a rational second-order equation or use a Lie symmetry

`kovacic` classifies $y''+ay'+by=0$ when $a$ and $b$ are rational functions of $x$ with rational coefficients. It returns a certificate for a local Liouvillian solution by quadrature, or establishes that no Liouvillian solution exists. For the Airy equation above, the local series still exists even though Kovacic reports no Liouvillian solution.

```pycon
>>> from symrs.ode import kovacic
>>> witness = kovacic(2, 0, "x").solution
>>> witness.case, witness.verify()
(1, True)
>>> kovacic(0, "-x", "x").is_liouvillian
False
```

For a solved first-order equation $y'=\omega(x,y)$, a transverse Lie point symmetry can give a local first integral: set its primitive equal to a constant. For $y'=1+(y-x)^2$, the simultaneous translation of $x$ and $y$ gives $H=x+1/(y-x)$ away from $y=x$.

```pycon
>>> from symrs import S
>>> from symrs.ode import lie_solve
>>> x, y = S("x", "y")
>>> integral = lie_solve(1 + (y - x)**2, x, y, degree=0)
>>> (integral.primitive - x - 1 / (y - x)).cancel().is_zero()
True
```

In Rust, [Prelle–Singer](../../crates/symrs/src/math/diffeq/lie_ode/prelle_singer/mod.rs) searches for a local first integral of a rational first-order equation via Darboux polynomials. `solve_first_order_auto` tries affine point symmetries before calling `prelle_singer`. The default search is open-ended; `PrelleSingerLimits::unbounded().with_max_degree(d)` bounds `prelle_singer` by degree. `None` means the search found no certificate within that bound. A certified closed one-form need not have an explicit primitive.

### Solve a coupled linear system

Pass the matrix and initial values in the same component order. This example starts at $(1,0)$ and moves around the unit circle.

```pycon
>>> import symrs as sr
>>> from symrs.ode import dsolve_system
>>> t = sr.Symbol("t")
>>> system = dsolve_system([[0, -1], [1, 0]], t, 0, [1, 0])
>>> system.verify() and system.exprs == [sr.cos(t), sr.sin(t)]
True
```

$$
Y'=\begin{pmatrix}0&-1\\1&0\end{pmatrix}Y,\qquad Y(t)=\begin{pmatrix}\cos t\\\sin t\end{pmatrix}.
$$

### Reduce a pole of a rational system

For $Y'=A(x)Y$, `moser_reduce` minimizes the Poincaré rank and irregular leading rank. Here the fifth-order pole stays, but Moser super-reduction lowers the third-order pole in another column to a simple pole.

```pycon
>>> from symrs import S, ode
>>> x = S("x")
>>> A = [[x**-5, 0, 0], [0, 0, x**-3], [0, 0, 0]]
>>> ode.moser_reduce(A, x).steps
0
>>> result = ode.super_reduce(A, x)
>>> result.reduced[1][2].equals(1 / x) and result.verify(A, x)
True
```

The gauge $Y=TZ$ gives $Z'=BZ$. `verify` checks that $T$ is invertible and $AT-T'=TB$ in the original variable. Both routines default to zero; pass `"infinity"` as the third argument to reduce at infinity.

### Replace derivatives with forward shifts

A recurrence relates values at successive integer indices. In `rsolve` the coefficients go from the current term to the furthest forward shift; the initial indices need not be consecutive.

```pycon
>>> from symrs.solvers import rsolve
>>> fib = rsolve([-1, -1, 1], 0, "n", initial_conditions={0: 0, 2: 1})
>>> [fib.value_at(n) for n in range(7)] == [0, 1, 1, 2, 3, 5, 8]
True
```

$$
F_{n+2}=F_{n+1}+F_n,\qquad (F_0,\ldots,F_6)=(0,1,1,2,3,5,8).
$$

For a first-order recurrence with rational-function coefficients, pass the next and current coefficients separately to `rsolve`. In this example the forcing stays as a finite exact sum because Gosper telescoping finds no rational antidifference.

```pycon
>>> from fractions import Fraction
>>> from symrs import Symbol
>>> from symrs.solvers import rsolve
>>> n = Symbol("n")
>>> harmonic = rsolve(1, -1, 1 / (n + 1), n, a0=0)
>>> harmonic.uses_gosper, harmonic.value_at(3).as_rational() == Fraction(11, 6)
(False, True)
```

$$
a_{n+1}-a_n=\frac1{n+1},\qquad a_n=\sum_{j=1}^n \frac1j,\qquad a_3=\frac{11}{6}.
$$

### For equations without derivatives, choose rows or a set

Use `solve` for finite solution rows and `solveset` for real intervals or periodic families. [`Eq(lhs, rhs)`](../../python/symrs/formula.py) keeps both sides explicit; a bare expression means it equals zero.

```pycon
>>> import symrs as sr
>>> from symrs.solvers import solve, solveset
>>> x = sr.Symbol("x")
>>> rows = solve(sr.Eq(x**2, 2), x)
>>> [row[x] for row in rows] == [-sr.sqrt(2), sr.sqrt(2)]
True
>>> zeros = solveset(sr.Eq(sr.sin(x), 0), x)
>>> zeros.contains(sr.pi)
True
```

$$
x^2=2:\quad x\in\{-\sqrt2,\sqrt2\},\qquad \sin x=0:\quad x\in\{k\pi:k\in\mathbb{Z}\}.
$$

### Certify complex polynomial roots in the torus

Use `polyhedral_homotopy` for a square system of rational polynomials whose simple roots of interest have nonzero coordinates. A successful call returns pairwise disjoint boxes attaining the exact mixed-volume bound. Each coordinate is a `ComplexBall` in the variable order you supply. It does not certify roots on coordinate hyperplanes and does not return partial lists.

```pycon
>>> import symrs as sr
>>> from symrs.solvers import polyhedral_homotopy
>>> x = sr.Symbol("x")
>>> roots = polyhedral_homotopy([x**2 + 1], [x])
>>> len(roots)
2
>>> any(box.coordinates[0].contains(0, 1) for box in roots)
True
```

### Analyze nonlinear differential systems

Use `rifsimp` to see where a differential system splits. Dividing by $y'$ in the differentiated equation for $(y')^2=4y$ would lose the equilibrium $y=0$. The Janet/Thomas tree keeps both branches.

```pycon
>>> from symrs import ode
>>> ring = ode.DifferentialRing(["x"], ["y"])
>>> y, slope = (ring.coordinate("y", [n]) for n in (0, 1))
>>> tree = ode.rifsimp(ring, [slope**2 - 4*y])
>>> sorted(c.chain.reduce(y) == 0 for c in tree.components)
[False, True]
```

For repeated radical membership tests, `rosenfeld_groebner` caches the saturated bases. The third argument lists expressions required to be nonzero. Here $y(y-1)=0$ and $y\ne0$ force $y=1$.

```pycon
>>> ideal = ode.rosenfeld_groebner(ring, [y*(y - 1)], [y])
>>> ideal.contains(y - 1), ideal.normal_forms(y - 1)
(True, [Expr(0)])
```

For exterior differential systems, `cartan_test` checks a supplied integral flag and independence coordinates. A deficient or unsupported test does not certify involutivity.

```pycon
>>> from symrs.ode import ExteriorDifferentialSystem
>>> system = ExteriorDifferentialSystem.cauchy_riemann()
>>> flag = [[1, 0, 2, 3], [0, 1, -3, 2]]
>>> report = system.cartan_test([0, 0, 0, 0], flag, [0, 1])
>>> report.verdict, report.characters
('ordinary', [0, 2, 0])
```

### Certify a polynomial initial-value problem

Give `certify_polynomial_ivp` the coefficients of $y' = \sum_j a_j(t)y^j$. Each row of `rhs` lists a polynomial $a_j$ in increasing powers of physical time. The candidate uses increasing first-kind Chebyshev modes on normalized time $[-1,1]$. A successful proof bounds the weighted coefficient error and gives a `RealBall` at each time in the interval.

```pycon
>>> from fractions import Fraction as Q
>>> from symrs.numerics import RealBall, certify_polynomial_ivp
>>> # y' = 8t - 1, y(0) = 1; exact solution y = 1 - t + 4t².
>>> cert = certify_polynomial_ivp([[-1, 8]], 1, (0, Q(1, 4)), [Q(31, 32), 0, Q(1, 32)], Q(1, 100), weight=RealBall(2))
>>> cert.evaluate(Q(3, 16)).contains(1 - Q(3, 16) + 4 * Q(3, 16)**2)
True
>>> cert.proof.polynomial_at_radius.upper < 0
True
```

A failed sufficient inequality raises `ValueError`; it does not rule out an IVP solution.

`RealBall` stores exact rational endpoints. Its `precision` is the number of fractional bits for outward arithmetic, not a claim about interval width. For custom Banach fixed-point arguments, `certify_radii_polynomial` checks supplied uniform bounds; it does not establish those bounds from samples.

## API at a Glance

| [`symrs.ode`](../../python/symrs/ode.py) / [`symrs.solvers`](../../python/symrs/solvers.py) / [`symrs.numerics`](../../python/symrs/numerics.py) entry point | Use it to… |
| --- | --- |
| `dsolve(eq, func, *, ics=None, constant=None)` | Solve a supported ODE for an applied function; `constant` is first-order only. |
| `dsolve(x, y, deriv_coeff, remainder, constant="C1", ic=None)` | Give a first-order equation using the dependent symbol `y`. |
| `dsolve(x, a, b, c, *, kind="constant", forcing=None, ...)` | Solve a second-order equation with optional named `constants` or exact `point`, `value`, and `derivative` data. |
| `dsolve(coeffs, forcing, func, var)` | Get a particular solution, a homogeneous basis, and integration constants. |
| `ode_series(ode_coeffs, var, x0, order)` | Get a truncated Taylor or Frobenius basis and its base exponents. |
| `kovacic(a, b, x)` | Classify a normalized homogeneous second-order ODE over $\mathbb{Q}(x)$ and obtain its Riccati certificate when Liouvillian. |
| `first_order_point_symmetries(omega, x, y, degree=2, denominator=None)`, `second_order_point_symmetries(rhs, x, y, p, degree=2, denominator=None)` | Search a bounded space of point generators for $y'=\omega$ or $y''=\mathrm{rhs}$ with $p=y'$. |
| `lie_solve(omega, x, y, degree=2, denominator=None)`, `first_integral_from_symmetry(omega, x, y, xi, eta)` | Search for a transverse generator or verify a supplied one, then build a local first integral. |
| `reduce_second_order_lie(rhs, x, y, p, xi, eta, coordinates=None)` | Use a verified point generator to reduce a solved second-order equation to first order. |
| `dsolve_system(matrix, x, point, values)` | Solve a rational constant-matrix initial value problem and check its residuals. |
| `moser_reduce(matrix, variable, point=None)`, `super_reduce(matrix, variable, point=None)` | Reduce a rational system at a singular point and verify the gauge. |
| `rsolve(coeffs, forcing, var, initial_conditions=None)` | Solve a constant-coefficient recurrence with optional pairs of indices and values. |
| `rsolve(p_next, p_curr, rhs, var, a0=None)` | Solve a first-order recurrence with rational-function coefficients; omit `a0` for a fresh constant. |
| `solve(equations, vars=None, *, domain=None, values=False)`, `solveset(equation_or_inequality, var)` | Return solution rows, flat univariate roots (`values=True`), or a real symbolic set. |
| `polyhedral_homotopy(equations, variables, *, max_paths=None, precision_bits=None)` | Certify simple torus roots as disjoint boxes with exact `ComplexBall` coordinates. |
| `DifferentialRing`, `characteristic_set`, `decompose` | Construct jet polynomials, reduce them with a differential chain, and inspect regular and singular components. |
| `rifsimp`, `rosenfeld_groebner` | Inspect a disjoint case tree or test radical membership under nonzero conditions. |
| `PolynomialForm`, `ExteriorDifferentialSystem`, `PolarSpace`, `CartanReport` | Construct a polynomial EDS and inspect its polar spaces and Cartan test. |
| `symrs.numerics.certify_polynomial_ivp(rhs, initial, time_span, candidate, radius, *, weight)` | Certify an analytic solution and obtain exact rational enclosures from `.evaluate(t)` and `.tail_upper_from(mode)`. |
| `symrs.numerics.certify_radii_polynomial`, `symrs.numerics.certify_finite_fixed_point` | Check supplied fixed-point bounds or certify a unique zero of a square real polynomial system. |
| `symrs.numerics.RealBall`, `symrs.numerics.evaluate_ball(expression, bindings=None, *, precision=128)` | Enclose exact real values, or evaluate an expression over closed interval bindings. |

## Guarantees, Internals & Verification

??? info "Supported equations, exact data, and result contracts"

    - **First order.** The coefficient form `dsolve(x, y, deriv_coeff, remainder, constant="C1", ic=None)` solves $a y'+R(x,y)=0$ with placeholder `y` and optional `(point, value)` data. Supported families are normalized constant-coefficient linear equations and homogeneous Euler equations with integer exponent. The equation-first form requires linear dependence on the applied function and rejects existing source domain conditions. `OdeSolution` reports `.expr`, `.residual`, `.singular_points`, `.domain_conditions`, and `.initial_condition`; `.verify()` rechecks the equation residual.
    - **Second order.** Coefficient solvers take exact rational `a, b, c` for $ay''+by'+cy$ (`kind="constant"`) or $ax^2y''+bxy'+cy$ (`kind="cauchy_euler"`, on $x>0$). Supported forcing is polynomial, exponential, or harmonic in the constant case, and powers in the Euler case. For the direct IVP solver, pass `point`, `value`, and `derivative` as exact rationals. `SecondOrderOdeSolution.verify()` checks `.residual` and any `.initial_residuals` (value, then derivative); `.residuals` lists them in that order after the equation residual. Keep the attached `.domain_conditions`. Equation-first `dsolve` also accepts `ics` for supported first- and second-order equations. At second order, supply a value and derivative at one point or values at two distinct rational points.
    - **Kovacic.** Call `kovacic` directly; `dsolve` does not dispatch to it. `KovacicResult.is_liouvillian` is false with `.solution is None` only after a negative classification, not after invalid input (such as a coefficient depending on a parameter other than $x$) or a computation failure. `KovacicSolution.case` is 1 (rational Riccati, possibly with algebraic constants), 2 (quadratic), or 3 (finite group, with `.symmetric_power` 4, 6, or 12). `.riccati_polynomial()` lists coefficients in ascending powers of $w$, a root solving $w'+w^2=a'/2+a^2/4-b$; `.verify()` rechecks the exact certificate. The witness represents $y=\exp\!\left(\int(w+g)\,dx\right)$, with $g=-a/2$ from `.gauge_logarithmic_derivative` and the input `.domain_conditions`; it is not an explicit fundamental basis.
    - **Lie search and reduction.** The point-symmetry searches require rational right-hand sides, with at most two generic parameters. They test polynomial numerators of total degree at most three in $(x,y)$, optionally over a shared, caller-supplied nonzero polynomial denominator (not a function of $p$). A basis is specific to the ansatz and generic parameter values, not a classification of all symmetries. The search rejects transcendental right-hand sides and is bounded by input size and rational degree.
    - **Lie results.** For $y'=\omega$, the first integral is local where $Q=\eta-\xi\omega\ne0$ and the input expressions are defined. `LieFirstIntegral.quadrature` retains the certified closed one-form through `.variables` and `.coefficients` even when native integration cannot express it (`.primitive is None`, with `.primitive_error`). For second order, only nonzero constant translations get an automatic chart. Otherwise supply `CanonicalCoordinates(variables, forward, inverse)` for $(r,s)$ with $V(r)=0$ and $V(s)=1$. `LieReduction` gives `.coordinates`, `.velocity` ($v=ds/dr$), `.right_hand_side` for $dv/dr$, and `.domain_conditions`, not the integrated solution or its reconstruction. The reduction is local where the chart Jacobian and $dr/dx$ are nonzero.
    - **Higher order and Frobenius.** For the constant-coefficient solver, use rational coefficients in ascending derivative order. Supported forcing is a sum of rational polynomials times exponentials and at most one sine or cosine per term, with rational affine arguments. `NthOrderOdeSolution` exposes `.expr`, `.particular_solution`, `.homogeneous_basis`, and `.integration_constants`. The local series solver instead takes three univariate rational-function coefficients `[p0, p1, p2]` and returns `.basis` and `.base_exponents` at an ordinary or regular singular point. `order` counts retained coefficients per base exponent; resonance can introduce logarithms. Fractional, oscillatory, and logarithmic modes use $x-x_0>0$.
    - **Systems.** `LinearOdeSystemSolution` gives `.exprs` in matrix row order, `.residuals`, and `.verify()`; the solver checks the equation and exact rational initial values. Supported blocks include size two, permutably triangular blocks, and certain coupled blocks of size up to six with rational or simple quadratic resolvent poles.
    - **Recurrences.** Both results expose `.expr` and exact `.value_at(index)`. Linear recurrences also expose `.arbitrary_constants` and accept initial conditions as a dictionary or an iterable of `(index, value)` pairs. First-order rational recurrences solve $p_{\rm next}(n)a_{n+1}+p_{\rm curr}(n)a_n=\mathrm{rhs}(n)$ using exact products and, where needed, a finite forcing sum. `.uses_gosper` indicates whether Gosper telescoping eliminated that sum. First-order `value_at` checks singular steps and rejects negative indices.

??? info "Algebraic and transcendental result boundaries"

    By default `solve` returns dictionaries keyed by unknown. For a single equation in one variable, `values=True` returns the roots directly. In linear elimination, undeclared symbols are parameters; free unknowns remain in right-hand sides and are omitted from row keys. Inconsistency returns `[]`, whereas a generic row such as $x=1/a$ does not classify behavior at $a=0$. Rust’s [parametric case splitter](../../crates/symrs/src/math/reasoning/solve_set/mod.rs) distinguishes finite, empty, parametric, positive-dimensional, unsupported, and resource-limited outcomes. It respects source-domain guards and assumptions; default bounds include 32 equations, four symbols, and degree 12.

    The real transcendental fallback in `solve` is for one equation in one unknown: it returns finite rows or `[]`, and raises `ValueError` for an infinite set. `solveset` preserves integer-parametrized families, guards and exact real intervals. It supports the two applicable real Lambert W branches (`ProductLog`), merged at $-1/e$, and requires a positive base for variable-exponent powers. Polynomial substitutions in the transcendental solver are limited to degree four. Unsupported forms and unresolved parameter cases raise errors, not empty sets. `.contains(value)` is tri-state (`None` means undecidable); `.as_dict()` describes the set using tags such as `finite`, `interval`, `image`, and `union`. For rational inequalities, reduced poles and source holes recorded by nonzero guards are excluded; other source guard kinds are unsupported.

??? info "Rust entry points and regression coverage"

    - [`symrs::math::diffeq::dsolve`](../../crates/symrs/src/math/diffeq/dsolve.rs) takes a zero-form equation, a dependent symbol, and an independent symbol. Match `DsolveSolution::{FirstOrder, SecondOrder, NthOrder}` for solver-specific results, or call `.expression()` on any variant. `dsolve_with_ics` accepts exact `(key, value)` pairs for initial or boundary data.
    - [`symrs::math`](../../crates/symrs/src/math/mod.rs) re-exports the [scalar and system solvers](../../crates/symrs/src/math/diffeq/mod.rs). The first-order `OdeSolveOutcome` distinguishes `Solved`, `Unsupported`, and `ResourceLimit`; `verify_first_order_ode_solution` checks a candidate residual. `SecondOrderOde` takes `SecondOrderOdeKind` and a list of `SecondOrderForcing` terms; use `solve_second_order_ode_ivp` to include initial conditions. `higher_order_ode` exposes `solve_nth_order_constant_ode` and `solve_ode_power_series`. The [summation module](../../crates/symrs/src/math/summation/mod.rs) owns `recurrence_solver::{rsolve_linear_constant, rsolve_first_order_rational}`. See the [native Python signatures](../../python/symrs/_symrs.pyi).
    - Rust exposes [Kovacic](../../crates/symrs/src/math/diffeq/kovacic/mod.rs) and [Lie ODE](../../crates/symrs/src/math/diffeq/lie_ode/mod.rs) through `symrs::math::diffeq`. Rust callers match `KovacicOutcome::{Liouvillian, NonLiouvillian}` separately from `KovacicError` and select `LieAnsatz::{Polynomial, Rational}`; the [Kovacic](../../crates/python/src/solvers/ode_pde/kovacic.rs) and [Lie ODE](../../crates/python/src/solvers/ode_pde/lie.rs) bindings expose the Python result objects and degree/denominator arguments instead.
    - [`symrs::math::diffeq`](../../crates/symrs/src/math/diffeq/mod.rs) also exposes the unified equation-form Rust facade `dsolve` / `dsolve_with_ics` (`DsolveSolution`), plus regulator-free rational [`PfaffianConnection`](../../crates/symrs/src/math/diffeq/linear_ode_system/pfaffian.rs) (`curvature`, `gauge_transform`, `pullback`) and [`CyclicVectorOperator`](../../crates/symrs/src/math/diffeq/linear_ode_system/cyclic_vector.rs) matrix-to-scalar Picard–Fuchs projection.
    - `cargo test -p symrs --test solving` runs the [Rust solving target](../../crates/symrs/tests/solving/main.rs): [scalar ODEs](../../crates/symrs/tests/solving/ode_scalar.rs), [ODE systems](../../crates/symrs/tests/solving/ode_system.rs), and [higher-order residuals, Frobenius, recurrences, and transcendental sets](../../crates/symrs/tests/solving/transcendental_ode_rsolve.rs). The [Rust case-split tests](../../crates/symrs/src/math/reasoning/solve_set/mod.rs) check parameter degeneracy and guard propagation.
    - Python checks cover the [equation-first facade](../../python/tests/test_api_equation_first_de.py), [first-order ODEs](../../python/tests/test_ode_pde.py), [second-order and systems](../../python/tests/test_extensions_and_higher_ode.py), and [higher-order ODEs and recurrences](../../python/tests/test_transcendental_ode_rsolve.py). See also [real roots](../../python/tests/test_real_roots.py), [generic parameter rows](../../python/tests/test_parametric_solve.py), [solution sets and canceled holes](../../python/tests/test_api_expr_and_solveset.py), and [rational inequalities](../../python/tests/test_sympy_parity_bridges.py). The [overview notebook](../../demos/symrs_demo.ipynb) includes first-order and transcendental examples. The [benchmark inventory](../BENCHMARKS.md) lists no dedicated benchmark for these solver APIs.
    - The dedicated [Rust Kovacic](../../crates/symrs/src/math/diffeq/kovacic/mod.rs), [Rust Lie ODE](../../crates/symrs/src/math/diffeq/lie_ode/mod.rs), and [Python ODE/PDE](../../python/tests/test_dom_ode_pde.py) tests cover Riccati certificates, negative classification, first-integral quadratures, and verified charts.
