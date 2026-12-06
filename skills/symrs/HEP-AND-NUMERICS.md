# Programmable Hooks, Rewriting, Compiled/Certified Numerics & `symrs.hep`

Load this reference when building compiled evaluators, certified ball / radii-polynomial proofs, `VEGAS+` integrals, programmable symbols, pattern rewriters, `symrs.distributed` pipelines, or `symrs.hep` calculations.

## 1. Programmable `Symbol` Hooks & Structural Attributes

```python
from symrs import PrintMode, S

fa = S("fa", is_antisymmetric=True)
assert fa(2, 1) == -fa(1, 2)

dot = S("dot", is_linear=True, is_symmetric=True)
g = S(
    "g",
    derivative=lambda expr, idx: 2 * expr.function_args()[idx],
    print=lambda expr, mode: r"\mathcal{G}" if mode == PrintMode.Latex else None,
)
```

## 2. Wildcard `PatternRestriction` & `Transformer` Pipelines

Wildcards end with `_` (single), `__` (1+ sequence), or `___` (0+ sequence). Build restrictions with `.req_*` methods (not `<`/`>`, which create `Relational` formulas) and combine them with `&` / `|`:

```python
from symrs import AtomType, E, Replacement, S

x_, f = S("x_", "f")
cond = x_.req_type(AtomType.Num) & x_.req_gt(0)
assert E("f(3) + f(-1)").replace(f(x_), x_**2, cond).equals(E("9 + f(-1)"))

swapped = E("x + y").replace_multiple([Replacement(S("x"), S("y")), Replacement(S("y"), S("x"))])
matches = list(E("f(1) + f(2)").match(f(x_)))
```

## 3. Compiled Evaluation, Jet AD, AOT C99 & `VEGAS+`

Pick the right evaluator constructor (verify overloads via `python -m symrs.api show CompiledExpr` or `Evaluator`):

- **Single-expression compiled program (`CompiledExpr`)**: `prog = expr.compile([x, y])`
  - Point eval: `prog.eval_point([3.0, 0.0])` (positional) or `prog.eval_f64({'x': 3.0, 'y': 0.0})` (dict).
  - Batch eval: `prog.eval_rows(row_points)` (row-major) or `prog.eval_batch(col_arrays)` (column-major).
  - Streaming huge grids: `prog.eval_stream_rows(rows, chunk_size=None)` / `prog.eval_stream_columns(cols)` (inspect `prog.scratch_slots()`, `prog.recommended_stream_chunk_size()`).
  - Codegen: `prog.to_c('fn')` / `prog.to_rust('fn')`.
- **Multi-expression Horner+CSE / Jet AD / AOT C99 (`Evaluator`)**: `ev = Expr.evaluator_multiple([e1, e2], [x, y])` (or `e1.evaluator([x, y])`).
  - `ev.evaluate(points_2d)` returns a NumPy `ndarray` (row-major inputs); `ev.evaluate_with_prec(point, decimal_digits)` runs arbitrary precision.
  - `jet = ev.dualize([[0, 0], [1, 0], [0, 1]])` evaluates values + derivatives simultaneously; pass `input_count * len(multi_indices)` jet coefficients per point.
  - `native = ev.native_compile(opt_level=3, mode='real')` compiles C99 `-O3` to a `NativeEvaluator` (`NativeEvaluator(so_path, fn_name)` loads an existing `.so`).
- **NumPy lambdify, `VEGAS+`, and special batches**: `lambdify([x, y], expr)`, `NumericalIntegrator.continuous(dims)` (`.integrate(...)`, `.export_grid()`, `.merge(...)`), and `eval_special(name, *args)` / `eval_special_batch(...)`.

```python
from symrs import Expr, S, sin

x, y = S("x y")
prog = (x**2 + sin(y)).compile([x, y])
assert prog.eval_point([3.0, 0.0]) == 9.0
assert prog.eval_rows([[1.0, 0.0], [2.0, 0.0]]) == [1.0, 4.0]

ev = Expr.evaluator_multiple([x**2 + y, x * y], [x, y])
jet = ev.dualize([[0, 0], [1, 0], [0, 1]])
# x = 2 + 1*e1 + 0*e2, y = 3 + 0*e1 + 1*e2 -> [f1, df1/dx, df1/dy, f2, df2/dx, df2/dy]
assert jet.evaluate([[2.0, 1.0, 0.0, 3.0, 0.0, 1.0]]).tolist() == [[7.0, 4.0, 1.0, 6.0, 3.0, 2.0]]
```

## 4. Certified Ball Arithmetic & Radii-Polynomial Proofs

Use outward-rounded exact balls (`RealBall`, `ComplexBall`) instead of floating-point checks whenever you need a rigorous enclosure or computer-assisted fixed-point/IVP proof:

```python
from symrs import Q, RealBall, S, certify_finite_fixed_point, evaluate_ball, sqrt

x = S("x")
ball = evaluate_ball(sqrt(2), precision=128)
assert ball.lower**2 < 2 < ball.upper**2

cert = certify_finite_fixed_point([x**2 - 2], [x], [Q(141421356, 100000000)], Q(1, 1000000))
enclosure = cert.enclosures()[0]
assert enclosure.lower**2 < 2 < enclosure.upper**2
```

- Additional proof entrypoints (`python -m symrs.api list numerics`): `interval_newton_step`, `certify_radii_polynomial`, `certify_polynomial_ivp` (`ChebyshevIvpCertificate`), `ComplexBall`.

## 5. High-Energy Physics (`import symrs.hep as hep`)

Query exact signatures with `python -m symrs.api list hep` or `python -m symrs.api search "<term>"`.

- **Dirac, Kinematics & $SU(N_c)$ Color**: `hep.Momentum`, `hep.Kinematics`, `hep.dirac_trace([...])`, `hep.metric_tensor`, `hep.Tensor`; `hep.Color`, `hep.t_f`, `hep.c_f`, `hep.c_a`.
- **Graphs, Models & Tree Amplitudes**: `hep.FeynmanGraph` (`.from_dot(...)`, `.symanzik()`, `.to_ibp_family()`), `hep.Model` (`phi3`, `phi_3_4`, `qed`, `qcd`, `standard_model`), `hep.Process.generate_diagrams(...)`, `hep.tree_amplitude_squared(...)`, `hep.bphz_renormalize`.
- **Loop Reduction & Elliptic Periods**: `hep.TensorReducer` (Passarino–Veltman rank 1–4), `hep.IntegralFamily` (multiscale `Zp64` Rayon Laporta IBP), `hep.elliptic_picard_fuchs`.
- **Hyperlogarithms (`HyperInt`)**: `hep.HyperlogWord`, `hep.HyperlogExpr` (shuffle `*`, `.regularize()`, `.differentiate(v)`), `hep.find_linear_integration_order`, `hep.analyze_graph_linear_reducibility`, `hep.change_fibration_basis`, `hep.integrate_parametric_auto`, `hep.integrate_graph_period`, `hep.evaluate_hyperlog_points_parallel`.
- **Differential-Equation Flow (AMFlow / DiffExp)**: `hep.DifferentialEquationSystem`, `hep.IntegralEvaluator` (`.evaluate_log_frobenius(...)` with `hep.LogFrobeniusSeed`), `hep.MultiParameterDifferentialEquation` (`.verify_integrability()`, `.evaluate_path(...)`), `hep.MpIntegralEvaluator(..., precision_bits=192)`, `hep.BoundaryCache` (`.to_bytes()` / `.from_bytes()`).

## 6. `symrs.distributed` (MPI / TCP + Rayon)

- `import symrs.distributed as dist`: checksummed `SYMR` framing (`encode_frame` / `decode_frame`), codec batches (`encode_expr_batch`, `encode_f64_batch`, `encode_string_batch`), parallel batch helpers (`distributed_diff_batch`, `distributed_expand_batch`, `distributed_simplify_batch`, `distributed_factor_batch`, `distributed_eval_grid`), and `mpi_map_ordered(comm, items, worker_fn, ...)` for `mpi4py.MPI.COMM_WORLD`.
