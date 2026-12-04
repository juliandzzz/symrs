# SymPy to `symrs` API Mapping & Subtle Differences

## Quick Side-by-Side Table

| Task | SymPy | `symrs` |
| :--- | :--- | :--- |
| Symbols | `x, y = symbols('x y', positive=True)` | `x, y = symbols('x y', positive=True)` or `S('x', 'y', positive=True)` |
| Parse string | `sympify('x**2 + 1/y')` | `E('x^2 + 1/y')` or `parse_expr(...)` |
| Mathematica I/O | `parse_mathematica(...)` | `parse_mathematica(s)`, `expr.to_mathematica()` |
| Expand / Factor | `expand(e)`, `factor(e)` | `expand(e)`, `factor(e, extension=[...])` (or `.expand()`/`.factor()`) |
| Simplify suite | `simplify`, `trigsimp`, `radsimp`, `combsimp`, `gammasimp`, `powdenest`, `logcombine`, `sqrtdenest` | `simplify(e, full=...)`, `simplify_full`, `trigsimp`, `radsimp`, `combsimp`, `gammasimp`, `powdenest`, `logcombine`, `sqrtdenest` |
| CSE & `nsimplify` | `cse(exprs)`, `nsimplify(val)` | `cse(exprs)`, `nsimplify(val, tol=..., constants=...)` |
| Partial fractions | `apart(e, x)`, `together(e)`, `cancel(e)` | `apart(e, x)`, `apart_multivariate(e, [x, y])`, `together(e)`, `cancel(e)` |
| Polynomial / Rational | `Poly(e, x)`, `gcd(a, b)` | `Polynomial`, `polynomial(e, vars)`, `RationalPolynomial`, `gcd(a, b)` |
| Gröbner & elimination | `groebner(..., order='grevlex')`, `resultant`, `discriminant` | `groebner(polys, vars=..., order='lex'|'grevlex')`, `PolynomialIdeal`, `resultant`, `discriminant` |
| Derivative & series | `diff(e, x)`, `series(e, x, 0, 6)` | `diff(e, x, order=1)`, `series(e, x, 0, 6)`, `multivariate_taylor(...)`, `AsymptoticSeries` |
| Limits & residues | `limit(e, x, oo)`, `residue(e, z, z0)` | `limit(e, x, oo)` (also `'oo'`), `residue(e, z, z0)`, `residue_at_infinity(e, z)` |
| Indefinite integral | `integrate(e, x)` | `integrate(e, x)` (or `integrate(e, x, verify='both', trace=True)` / `integrate_rubi_ir(e, x)`) |
| Definite integral | `integrate(e, (x, a, b))` | `integrate(e, (x, a, b))` or `integrate(e, x, a, b)` (or `definite_integrate`) |
| Integral transforms | `laplace_transform`, `inverse_laplace_transform`, `fourier_transform`, `mellin_transform` | Same names in `symrs` / `symrs.calculus` (+ `dirac_delta`, `heaviside`) |
| Summation & `rsolve` | `summation`, `gosper_sum`, `rsolve` | `summation`, `gosper_sum`, `creative_telescoping_geometric`, `rsolve_linear`, `rsolve_first_order` |
| Equations & formulas | `Eq(lhs, rhs)`, `x > 0`, `x <= 1` | `Eq`, `Ne`, `<`, `<=`, `>`, `>=`, `exists`, `forall` with `&`/`|`/`~` -> `.decide()`/`.solve()` or direct `symrs.verify` |
| Algebraic / real solve | `solve(eqs, vars)`, `real_roots(p)` | `solve(eqs, vars, domain=Reals)` (accepts `Eq`), `real_roots`, `radical_roots`, `solve_real_system`, `nsolve` |
| Transcendental solve | `solveset(eq, x, S.Reals)` | `solveset(eq, x)` / `solve_transcendental(eq, x)` (returns `SymbolicSet`) |
| ODE / PDE | `dsolve`, `pdsolve` | `dsolve(Eq(y.diff(x), ...), y, x)` (accepts `Eq`), `solve_nth_order_ode`, `solve_ode_power_series`, `solve_linear_ode_system`, `pdsolve` |
| Inequalities & LP | `reduce_rational_inequalities` | `solve_rational_inequality`, `solve_linear_program` |
| Matrix ops | `M.rref()`, `M.inv()`, `M.LUdecomposition()`, `M.QRdecomposition()`, `M.cholesky()`, `M.jordan_form()`, `M.exp()` | `M.rref()`, `M.inv()`, `M.lu()`, `M.qr()`, `M.cholesky()`, `M.smith_normal_form()`, `M.jordan_form()`, `M.exp()` |
| Vector calculus | `gradient`, `divergence`, `curl`, `laplacian`, `jacobian`, `hessian`, `wronskian` | Same names in `symrs` with `CoordSystem.Cartesian / Cylindrical / Spherical` |
| Number theory | `sympy.ntheory.*` | `symrs.ntheory` (also top-level: `is_prime`, `factor_int`, `factor_int_batch`, `crt`, `sqrt_mod`, `discrete_log`, `diophantine_pell`, ...) |
| Logic / SAT | `sympy.logic.*` | `symrs.logic`: `BoolExpr`, `satisfiable`, `all_models`, `is_tautology`, `simplify_logic`, `sop_form`, `pos_form` |
| Special functions | `LambertW`, `expint`, `uppergamma`, `loggamma`, `zeta(s, a)`, `elliptic_f`, `polylog`, `besselj`, ... | `product_log`/`lambertw`, `exp_integral_e`, `upper_gamma`, `log_gamma`, `hurwitz_zeta`, `elliptic_f`/`elliptic_pi` (parameter $m$), `appell_f1`, `polylog`, `besselj`, ... |
| SymPy bridge | — | `from_sympy(expr)`, `to_sympy(expr)` |

## Key Behavioral Differences

- **Mathematical constants**: `pi`, `oo`, `I`, `nan`, `zoo` are exported directly from top-level `symrs` (use `exp(1)` for Euler's number); Mathematica constants `Pi`, `E`, `I` parse cleanly via `parse_mathematica(...)`.
- **Assumptions & domain guards**: Pass assumptions via `S('x', positive=True)` or an explicit `Assumptions` object (`a = Assumptions(); a.positive(x); e.simplify(assumptions=a)`); inspect active guards with `expr.conditions`.
- **Real vs complex domain**: `solve(..., domain=Reals)` filters to real solutions; algebraic roots with no elementary radical form return certified `RealRoot` / `AlgebraicRoot` objects.
- **Inverse Laplace high-degree poles**: Irreducible denominator factors of degree $\ge 3$ return exact `RootSum(Q(r), r, body)` instead of huge Cardano/Ferrari radicals.
- **Batch functions**: Whenever processing > 16 expressions, call `batch_diff`, `batch_expand`, `batch_factor`, `batch_simplify`, `batch_integrate`, `batch_integrate_rubi_ir`, or `factor_int_batch` directly.
