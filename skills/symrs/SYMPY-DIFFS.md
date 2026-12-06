# SymPy to `symrs` Mapping & Behavioral Differences

Consult this reference when porting SymPy code or hitting unexpected type, signature, or simplification differences. For exact overloads of any symbol, run `python -m symrs.api show <name>`.

## High-Impact Behavioral Traps

| Trap | SymPy | `symrs` |
| :--- | :--- | :--- |
| Numeric evaluation | `N(expr, 30)` / `expr.evalf(30)` | `expr.to_float(30)` (returns `Float`/`ComplexFloat`); `N(0.25)` coerces a Python `float` to exact `Expr(1/4)` |
| Rational literals | `Rational(1, 2)` or `S(1)/2` | `Q(1, 2)` or `Fraction(1, 2)` (`0.5 * x` and `E(0.5)` raise `TypeError`) |
| Mathematical equality | `simplify(a - b) == 0` | `a.equals(b)` or `simplify(a - b, full=True).is_zero()` (`==` is structural) |
| Applied functions & ODEs | `f = Function('f'); dsolve(Eq(f(x).diff(x), f(x)), f(x))` | Every `Symbol` is callable: `f = S('f'); dsolve(Eq(diff(f(x), x), f(x)), f(x), ics={f(0): 1})` |
| Rule integration result | `integrate(e, x)` returns `Expr` | Plain `integrate(e, x)` returns `Expr`; `verify=...`/`trace=True`/`integrate_rubi_ir`/`batch_integrate` return `RuleIntegrateResult` (`.solved`, `.verified`, `.expr`, `.trace`) |
| Solve return shape | `solve(eq, x)` returns `list` | `solve(eq, x, domain=Reals)` returns `SolveResult` (`list[dict[Symbol, Expr]]`); pass `dict=False` for a flat value list |
| Domain guards | Silently drops `x != 0` | `x / x` keeps `x != 0` in `expr.conditions` unless discharged by assumptions |
| Euler's number | `sympy.E` | `exp(1)` (`E` is the expression parser; `parse_mathematica('E')` also works) |
| Pattern guards vs. formulas | — | `<`, `<=`, `>`, `>=` build `Relational` formulas; pattern matching uses `x_.req_gt(0)`, `x_.req_type(AtomType.Num)`, `x_.req(fn)` |

## Verb & Module Mapping

| Task | SymPy | `symrs` |
| :--- | :--- | :--- |
| Symbols | `symbols('x y', positive=True)` | `symbols('x y', positive=True)` or `S('x y', positive=True)`; predefined names in `symrs.abc` |
| Parse string / Mathematica | `sympify('x**2')`, `parse_mathematica(s)` | `E('x^2')` / `parse_expr(...)`, `parse_mathematica(s)`, `expr.to_mathematica()` |
| Expand / Factor / Cancel | `expand`, `factor`, `cancel`, `together` | Same names (and `.expand()`, `.factor()`); `factor(e, extension=[...])` factors rational num/den too |
| Partial fractions | `apart(e, x)` | `apart(e, x)`, `apart_multivariate(e, [x, y])` |
| Simplify suite | `simplify`, `trigsimp`, `radsimp`, `powdenest`, `logcombine`, `sqrtdenest` | Same names; pass `full=True` to `simplify(e, full=True)` (or `simplify_full(e)`) for deep cost-guided simplification |
| CSE & `nsimplify` | `cse(exprs)`, `nsimplify(val)` | `cse(exprs)`, `nsimplify(val, tol=..., constants=...)` |
| Polynomials & Gröbner | `Poly(e, x)`, `groebner(..., order='grevlex')` | `polynomial(e, vars)`, `Polynomial`, `RationalPolynomial`, `groebner(polys, vars=..., order='lex'|'grevlex')`, `symrs.commutative.PolynomialIdeal` |
| Series, limits, residues | `diff`, `series`, `limit`, `residue` | Same names (`limit(e, x, oo)`), plus `multivariate_taylor`, `AsymptoticSeries`, `residue_at_infinity` |
| Definite integration | `integrate(e, (x, a, b))` | `integrate(e, (x, a, b))` or `integrate(e, x, a, b)` (also `definite_integrate`) |
| Integral transforms | `laplace_transform`, `inverse_laplace_transform`, `fourier_transform`, `mellin_transform` | Same names (`symrs.calculus`); irreducible poles of degree ≥ 3 return exact `RootSum` |
| Summation & recurrences | `summation`, `gosper_sum`, `rsolve` | `summation`, `gosper_sum`, `rsolve_linear`, `rsolve_first_order`, `symrs.holonomic.creative_telescoping` |
| Transcendental / real solve | `solveset`, `real_roots`, `nsolve` | `solveset(eq, x)` → `SymbolicSet`; `real_roots`, `radical_roots`, `solve_real_system`, `nsolve` |
| ODE / PDE | `dsolve`, `pdsolve` | `dsolve(Eq(...), y(x), ics=...)`, `solve_nth_order_ode`, `solve_linear_ode_system`, `pdsolve(Eq(...), u(x, t), ...)` |
| Concrete / symbolic matrices | `Matrix([[...]])`, `MatrixSymbol` | Concrete: `M([[...]])` / `Matrix`; dimension-free: `dims('m n')`, `MatrixSymbol`, `BlockMatrix`, `symrs.ml.matrix_calc` |
| Special functions | `LambertW`, `expint`, `uppergamma`, `loggamma`, `zeta(s, a)` | `lambertw`/`product_log`, `exp_integral_e`, `upper_gamma`, `log_gamma`, `hurwitz_zeta`, `elliptic_f`/`elliptic_pi` (parameter $m$), `polylog`, `appell_f1`, `besselj` |
| SymPy & external interop | — | `from_sympy`, `to_sympy`; `symrs.interop` (`to_smtlib2`, `to_lean4`, `to_coq`, `to_isabelle`, `to_latex`, `to_mathml`) |

## Assumptions & Batch Rule

- Combine reusable assumptions via `a = Assumptions(); a.positive(x); e.simplify(assumptions=a)` or declare them on `symbols('x', positive=True, real=True)`.
- For > 16 expressions, replace Python loops with `batch_diff`, `batch_expand`, `batch_factor`, `batch_simplify`, `batch_integrate`, `batch_integrate_rubi_ir`, or `factor_int_batch`.
