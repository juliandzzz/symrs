---
name: symrs
description: Write or port exact symbolic math, calculus, RUBI integration, equation/ODE/PDE solving, dimension-free matrix calculus, compiled/certified numerics (`RealBall`), or scientific/CS/engineering/physics/bioscience models using `symrs`. Trigger whenever a task uses `symrs`, ports SymPy code to `symrs`, needs fast GIL-free symbolic/numeric batches in Python, or targets any `symrs.*` domain submodule.
---

# Using `symrs`

Follow this sequence whenever writing `symrs` code so signatures, scalar types, domain guards, and return shapes are right on the first run.

## 1. Look Up Exact Signatures Offline First

Query the zero-dependency offline index (`symrs.api`, parsed live from all 49 packaged submodules and nested protocol modules such as `symrs.ml.matrix_calc` and `symrs.tcs.spectral_geom`) before importing any non-core symbol:

```sh
python -m symrs.api modules                     # list all 49 submodules + guide paths
python -m symrs.api search "loewner order"      # ranked search across names, methods & docs
python -m symrs.api list ml                     # list classes/functions in a submodule
python -m symrs.api show RealBall               # exact overloads, attributes & methods
python -m symrs.api show symrs.ml.matrix_calc.prove_loewner --json
```

- In Python: `from symrs import api; api.search('radii_polynomial'); api.show('symrs.core.N')`.
- Without a local shell: read `https://juliandzzz.github.io/symrs/llms.txt` (or `reference/api-index.json`).
- Completion check: confirm every non-core symbol name, argument order, and return type against `symrs.api` before writing code.

## 2. Core Invariants (Where `symrs` Differs from SymPy)

1. **Exact scalars vs. numeric evaluation**: Build exact rationals with `Q(p, q)` or `Fraction(p, q)` (e.g. `(1 + x**2) ** Q(-1, 2)`); parse exact strings with `E('x^2 + 1/y')` (both `^` and `**` work). Raw Python `float` operands reject in symbolic arithmetic (`0.5 * x` and `E(0.5)` raise `TypeError`). `N(0.25)` is exact rational coercion (`Expr(1/4)`), **not** SymPy's numeric eval — evaluate numerically with `expr.to_float(decimal_digits=16)`, `expr.compile(vars)`, `Expr.evaluator_multiple(...)`, or `evaluate_ball(...)` (`RealBall`).
2. **Symbols & upfront assumptions**: Create symbols with `symbols('x y', positive=True)` or `S('x y', positive=True)` (both split whitespace/commas; use `Symbol('literal name')` for names containing spaces). Import predefined Latin/Greek symbols from `symrs.abc` so they never shadow top-level `E`, `I`, `Q`, `M`, `N`, `S`, `T`, `pi` (use `exp(1)` for Euler's number). Declare `positive=True` / `real=True` / `integer=True` at creation (or pass an `Assumptions` object) so branch-sensitive simplification, limits, and integrals discharge guards cleanly.
3. **Structural vs. mathematical equality**: `==` tests canonical structural equality. Test mathematical equivalence with `a.equals(b)` or `simplify(a - b, full=True).is_zero()`. Standard `Expr` arithmetic preserves domain guards (`expr.conditions`, e.g. `x != 0` from `x/x`); inspect them before calling `expr.without_conditions()`.
4. **Return-shape contracts**:
   - `integrate(e, x)` and `integrate(e, (x, a, b))` (or `integrate(e, x, a, b)`) return `Expr`. Passing `verify='symbolic'|'numeric'|'both'` or `trace=True` — or calling `integrate_rules`, `integrate_rubi_ir`, `batch_integrate` — returns `RuleIntegrateResult` (check `.solved` and `.verified`, then read `.expr`).
   - `solve(eqs, vars, domain=Reals)` returns `SolveResult` (`list[dict[Symbol, Expr]]`; pass `dict=False` for value lists). `solveset(eq, x)` returns `SymbolicSet`. `dsolve(Eq(diff(y(x), x), ...), y(x), ics=...)` takes the applied function `y(x)` as its second argument.
   - Relations and quantifiers build formulas directly (`Eq(x**2, 2) & (x > 0)`, `exists(x, ...)`, `forall(x, ...)`); decide or eliminate via `.decide()`, `.eliminate_quantifiers()`, or `symrs.verify.smt_solve(...)`.
5. **Concrete vs. dimension-free matrices**: Use `M([[a, b], [c, d]])` (`Matrix`) for small fixed-size matrices; use `dims('m n')`, `MatrixSymbol`, `BlockMatrix`, and `symrs.ml.matrix_calc` (`@`, `** Fraction(p, q)`, `.equivalent(...)`, `prove_loewner`, `find_matrix_witness`) for dimension-free matrix algebra.
6. **GIL-free batch & compiled paths**: For > 16 expressions call `batch_diff`, `batch_expand`, `batch_factor`, `batch_simplify`, `batch_integrate`, `batch_integrate_rubi_ir`, or `factor_int_batch`. For numerical sweeps compile once with `expr.compile(vars)` (`CompiledExpr`) or `Expr.evaluator_multiple(exprs, vars)` (`Evaluator`).

## 3. Minimal Verified Idiom

```python
from symrs import E, Eq, Q, batch_integrate, exists, integrate, pi, sin, solve, symbols

x, a = symbols("x a")
antideriv = integrate(E("1 / (x * (a + x)^2)"), x)
area = integrate(sin(x), (x, 0, pi))
checked = integrate(E("x^2 * exp(x)"), x, verify="both", trace=True)
assert area == 2 and checked.solved and checked.verified

xp = symbols("xp", positive=True)
roots = solve(Eq(xp**2, 2), xp)                              # [{xp: 2^(1/2)}] (xp > 0 filtered)
assert len(roots) == 1 and roots[0][xp].equals(E("sqrt(2)"))
assert exists(x, Eq(x**2, 2) & (x > 0)).decide().is_true
val = (pi + Q(1, 3)).to_float(30)                            # 30-digit Float
batch = batch_integrate([E("x^2*sin(x)"), E("exp(2*x)*cos(x)")], x, verify="both")
assert all(r.solved and r.verified for r in batch)
```

## 4. Reference Routing

- Translating SymPy code or checking verb/return-shape differences → [SYMPY-DIFFS.md](SYMPY-DIFFS.md).
- Choosing a domain submodule across Math, Physics, CS/Verification/ML, Engineering, or Bioscience (plus non-obvious conventions per domain) → [DOMAINS.md](DOMAINS.md).
- Compiled evaluation (`CompiledExpr`, `Evaluator`, `NativeEvaluator`), Jet AD, `RealBall` / radii-polynomial proofs, `VEGAS+`, programmable `Symbol` hooks, pattern `Transformer`s, `symrs.distributed`, or `symrs.hep` → [HEP-AND-NUMERICS.md](HEP-AND-NUMERICS.md).
- Asymptotic tensor spectral geometry (`symrs.tcs.spectral_geom`: Euclidean $V_1$ in 1D/2D/3D, calibrated tripod `9/4`, Axiom Profiles, LP Farkas / CAT(0) SOS / SMT-NRA / CEGAR & Lean 4 export) → [SPECTRAL-GEOM.md](SPECTRAL-GEOM.md).
