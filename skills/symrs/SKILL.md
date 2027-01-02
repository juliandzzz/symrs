---
name: symrs
description: Write or port exact symbolic math, calculus, certified integration, dimensional analysis, symbolic tensor AD, equation/ODE/PDE solving, dimension-free matrix calculus, compiled/certified numerics (`RealBall`), or scientific/CS/engineering/physics/bioscience models using `symrs`. Trigger whenever a task uses `symrs`, ports SymPy code to `symrs`, needs fast GIL-free symbolic/numeric batches in Python, or targets any `symrs.*` domain submodule.
---

# Using `symrs`

Follow this sequence whenever writing `symrs` code so signatures, scalar types, domain guards, and return shapes are right on the first run.

## 1. Look Up Exact Signatures Offline First

Query the zero-dependency offline index (`symrs.api`, parsed live from all 51 packaged submodules and nested protocol modules such as `symrs.ml.matrix_calc` and `symrs.tcs.spectral_geom`) before importing any non-core symbol:

```sh
python -m symrs.api modules                     # list all 51 submodules + guide paths
python -m symrs.api search "loewner order"      # ranked search across names, methods & docs
python -m symrs.api list ml                     # list classes/functions in a submodule
python -m symrs.api show RealBall               # exact overloads, attributes & methods
python -m symrs.api show symrs.ml.matrix_calc.prove_loewner --json
```

- In Python: `from symrs import api; api.search('radii_polynomial'); api.show('symrs.core.N')`.
- Without a local shell: read `https://juliandzzz.github.io/symrs/llms.txt` (or `reference/api-index.json`).
- Completion check: confirm every non-core symbol name, argument order, and return type against `symrs.api` before writing code.

## 2. Core Invariants (Where `symrs` Differs from SymPy)

1. **Exact scalars vs. numeric evaluation**: Build exact rationals with `Q(p, q)` or `Fraction(p, q)` (e.g. `(1 + x**2) ** Q(-1, 2)`); parse exact strings with `E('x^2 + 1/y')` (both `^` and `**` work). Raw Python `float` operands reject in symbolic arithmetic (`0.5 * x` and `E(0.5)` raise `TypeError`). `N(0.25)` is exact rational coercion (`Expr(1/4)`), **not** SymPy's numeric eval. Use `expr.evalf(digits=16)` to fold constants into an `Expr`, `expr.evalf(bindings, digits=None)` for numeric substitution, or `expr.eval_f64(environment)` for real binary64. For closed expressions use `Float(expr, 30)` / `ComplexFloat(expr, 30)` for high precision or `float(expr)` / `complex(expr)` for native numbers.
2. **Symbols & upfront assumptions**: Create a single symbol with `S('x', positive=True)` or separate names with `S('x', 'y')` (`S` never splits whitespace/commas; single arg always returns `Symbol`). Split whitespace/comma-separated names with `symbols('x y', positive=True)` (always returns `tuple[Symbol, ...]`). Use `Symbol('literal name')` for names literally containing spaces. Import predefined Latin/Greek symbols from `symrs.abc` so they never shadow top-level `E`, `I`, `Q`, `M`, `N`, `S`, `T`, `pi` (use `exp(1)` for Euler's number). Declare `positive=True` / `real=True` / `integer=True` at creation (or pass an `Assumptions` object) so branch-sensitive simplification, limits, and integrals discharge guards cleanly.
3. **Structural vs. mathematical equality**: `==` tests canonical structural equality. Test mathematical equivalence with `a.equals(b)` or `simplify(a - b, full=True).is_zero()`. Standard `Expr` arithmetic preserves domain guards (`expr.conditions`, e.g. `x != 0` from `x/x`); inspect them before calling `expr.without_conditions()`.
4. **Return-shape contracts**:
   - `integrate(e, x)` and `integrate(e, (x, a, b))` return `Expr` on success. Use `risch(e, x)` for elementary decisions or `risch(e, x, special=True)` to include special functions. Read `RischResult.status`: `elementary`/`special` provide `.antiderivative`, `non_elementary` provides `.certificate`, `unsupported` provides `.unsupported_reason` and proves nothing. Guide a local primitive with `integrate_by_parts(u, dv, x)` or `substitute_integral(e, x, u_expr, u_sym)`. Use `batch_integrate(exprs, x)` for ordered decisions.
   - `limit(e, x, target)` returns `LimitResult` (`.value -> Expr`, `.expr -> Expr | None`, `.is_finite`, `.is_positive_infinity`, `.is_negative_infinity`). `solve(eqs, vars, domain=Reals)` returns `SolveResult` (`list[dict[Expr, Expr | RealRoot]]`); use `solve(eq, x, domain=Reals, values=True)` for a flat list of univariate roots. `solveset(eq, x)` returns `SymbolicSet`. `dsolve(Eq(diff(y(x), x), ...), y(x), ics=...)` takes the applied function `y(x)` as its second argument.
   - Relations and quantifiers build formulas directly (`Eq(x**2, 2) & (x > 0)`, `exists(x, ...)`, `forall(x, ...)`); decide or eliminate via `.decide()`, `.eliminate_quantifiers()`, or `symrs.verify.smt_solve(...)`.
5. **Concrete vs. dimension-free matrices**: Use `M([[a, b], [c, d]])` (`Matrix`) for small fixed-size matrices; use `dims('m n')`, `MatrixSymbol`, `BlockMatrix`, and `symrs.ml.matrix_calc` (`@`, `** Fraction(p, q)`, `.equivalent(...)`, `prove_loewner`, `find_matrix_witness`) for dimension-free matrix algebra.
6. **Static checks and execution**: Use `symrs.units.DimensionEnv` for physical units; use `symrs.tensor_ir.DimExpr` and `TensorExpr` for symbolic axes and AD. Scope simplification facts with `assuming(x > 0)`, cooperative thread-local deadlines with `timeout(seconds)`, and notebook preview length with `init_printing(max_display_chars=...)`. For batches use `batch_diff`, `batch_expand`, `batch_factor`, `batch_simplify`, or `factor_int_batch`; compile numerical sweeps with `expr.compile(vars)` or `Evaluator(exprs, vars)`.

## 3. Minimal Verified Idiom

```python
from symrs import E, Eq, Float, Q, S, batch_integrate, exists, integrate, pi, risch, sin, solve, symbols

x, a = symbols("x a")
antideriv = integrate(x**2, x)
area = integrate(sin(x), (x, 0, pi))
checked = risch(E("x^2 * exp(x)"), x, special=True)
assert area == 2 and checked.status == "elementary" and checked.antiderivative is not None

xp = S("xp", positive=True)
roots = solve(Eq(xp**2, 2), xp)                              # [{xp: 2^(1/2)}] (xp > 0 filtered)
assert len(roots) == 1 and roots[0][xp].equals(E("sqrt(2)"))
assert exists(x, Eq(x**2, 2) & (x > 0)).decide().is_true
val = Float(pi + Q(1, 3), 30)                             # 30-digit Float
batch = batch_integrate([x**2, E("exp(2*x)*cos(x)")], x)
assert all(r.antiderivative is not None for r in batch)
```

## 4. Reference Routing

- Translating SymPy code or checking verb/return-shape differences → [SYMPY-DIFFS.md](SYMPY-DIFFS.md).
- Choosing a domain submodule across Math, Physics, CS/Verification/ML, Engineering, or Bioscience (plus non-obvious conventions per domain) → [DOMAINS.md](DOMAINS.md).
- Compiled evaluation (`CompiledExpr`, `Evaluator`, `NativeEvaluator`), Jet AD, `RealBall` / radii-polynomial proofs, `VEGAS+`, programmable `Symbol` hooks, pattern `Transformer`s, `symrs.distributed`, or `symrs.hep` → [HEP-AND-NUMERICS.md](HEP-AND-NUMERICS.md).
- Asymptotic tensor spectral geometry (`symrs.tcs.spectral_geom`: Euclidean $V_1$ in 1D/2D/3D, calibrated tripod `9/4`, Axiom Profiles, LP Farkas / CAT(0) SOS / SMT-NRA / CEGAR & Lean 4 export) → [SPECTRAL-GEOM.md](SPECTRAL-GEOM.md).
