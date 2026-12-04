# Programmable Hooks, Pattern Rewriting, Fast Numerics & `symrs.hep`

## 1. Programmable `Symbol` Hooks & Structural Attributes

```python
from symrs import S, E, PrintMode, set_namespace

fa = S('fa', is_antisymmetric=True)
assert fa(2, 1) == -fa(1, 2)

dot = S('dot', is_linear=True, is_symmetric=True)
g = S('g', derivative=lambda expr, idx: 2 * expr.function_args()[idx],
      print=lambda expr, mode: r'\mathcal{G}' if mode == PrintMode.Latex else None)
```

## 2. Wildcard `PatternRestriction` & `Transformer` Pipelines

Wildcard symbols end with `_` (single), `__` (1+ sequence), or `___` (0+ sequence). Chain restrictions with `&` / `|`:

```python
from symrs import S, E, AtomType, Replacement, Transformer, T

x_, y_, f = S('x_', 'y_', 'f')
cond = x_.req_type(AtomType.Num) & (x_ > 0)
E('f(3) + f(-1)').replace(f(x_), x_**2, cond)         # rewrites only f(3)

# Optional wildcard, multi-rule simultaneous replacement, match iteration
E('x + y').replace_multiple([Replacement(S('x'), S('y')), Replacement(S('y'), S('x'))])
for m in E('f(1) + f(2)').match(f(x_)): ...
```

## 3. Fast Compiled Evaluation, Jet AD, AOT C99 & VEGAS+

- **Horner + CSE Rayon evaluator**: `ev = Evaluator([e1, e2], [x, y])`; call `ev.evaluate_batch(points_2d)` (GIL-free Rayon for large batches).
- **Multivariate jet AD**: `ev.dualize(...)` computes exact higher-order derivatives alongside values.
- **AOT C99 native `.so`**: `NativeEvaluator([e1, e2], [x, y])` compiles optimized C99 `-O3` shared code for tens of thousands of points.
- **Adaptive Monte Carlo (`VEGAS+`)**: `NumericalIntegrator.continuous(dims)` with `integrate(...)` and grid export/import/merge.
- **Special-function numerics**: `eval_special(name, *args)` and GIL-free `eval_special_batch(...)`.

## 4. High-Energy Physics (`import symrs.hep as hep`)

- **Dirac & Kinematics**: `hep.Momentum`, `hep.Kinematics` (Mandelstam `s, t, u` + `flux`), `hep.dirac_trace([...])`, `hep.metric_tensor`, `hep.Tensor`.
- **Color $SU(N_c)$**: `hep.Color`, `hep.t_f`, `hep.c_f`, `hep.c_a`.
- **Graphs, Models & Tree Amplitudes**: `hep.FeynmanGraph` (`.from_dot(...)`, `.symanzik()`, `.to_ibp_family()`), `hep.Model` (`phi3`, `phi_3_4`, `qed`, `qcd`, `standard_model`), `hep.Process.generate_diagrams(...)`, `hep.tree_amplitude_squared(...)`.
- **Loop Reduction**: `hep.TensorReducer` (Passarino–Veltman rank 1–4) and `hep.IntegralFamily` (multiscale `Zp64` Rayon Laporta IBP).
- **Hyperlogarithms (`HyperInt`)**: `hep.HyperlogWord`, `hep.HyperlogExpr` (shuffle `*`, `.regularize()`, `.differentiate(v)`), `hep.integrate_zero_to_infinity`, `hep.integrate_parametric`, `hep.kite_period`, `hep.evaluate_hyperlog_points_parallel`.
- **Numerical Differential-Equation Flow (`AMFlow`/`DiffExp`)**: `hep.DifferentialEquationSystem`, `hep.AuxiliaryMassFlow`, `hep.BoundaryCache`, `hep.EvaluationOptions`, `hep.IntegralEvaluator` (ordered GIL-free Rayon transport over $\epsilon$-expanded `LaurentSeries`).
- **Symbolic IBP Recurrences & Reduction Cache**: `hep.IbpReductionCache` (`.reduce_with_cache(...)`, `.lookup(...)`, `.save(...)`/`.load(...)`), `hep.SymbolicIbpTemplate`, and cached DE assembly via `hep.DifferentialEquationSystem.from_family(..., cache=cache)` / `hep.MultiParameterDifferentialEquation.from_family(..., cache=cache)` (`.cache_stats`).
- **General Linear-Reducibility & Automated Graph Periods**: `hep.find_linear_integration_order(...)`, `hep.analyze_graph_linear_reducibility(...)`, `hep.change_fibration_basis(...)`, `hep.integrate_parametric_auto(...)`, and `hep.integrate_graph_period(...)`.
- **Resonant, Multi-Parameter & Multiprecision Flow**: `hep.LogFrobeniusSeed` + `evaluator.evaluate_log_frobenius(...)`, `hep.MultiParameterDifferentialEquation` (`.verify_integrability()`, `.pullback_segment(...)`, `.evaluate_path(...)`), `hep.ParameterPath`, `hep.MpIntegralEvaluator(..., precision_bits=192)` / `hep.MpBoundarySeed` / `hep.MpLaurentSeries`, and `hep.BoundaryCache.to_bytes()` / `.from_bytes()`.

## 5. Streaming Huge-Expression Evaluation & `symrs.distributed` (`mpi4py`)

- **Cache-aware streaming evaluation**: `prog = expr.compile([x, y])` exposes `prog.scratch_slots()`, `prog.recommended_stream_chunk_size()`, `prog.recommended_point_block_width()`, and GIL-free chunked `prog.eval_stream_rows(rows, chunk_size=None)` / `prog.eval_stream_columns(cols, chunk_size=None)`.
- **MPI / `mpi4py` binary-envelope helpers (`import symrs.distributed as dist`)**: `dist.encode_frame(kind, payload)` / `dist.decode_frame(frame, expected_kind=...)` (checksummed `SYMR` frames), `dist.encode_f64_batch` / `dist.decode_f64_batch`, `dist.encode_string_batch` / `dist.decode_string_batch`, and `dist.mpi_map_ordered(comm, items, worker_fn, ...)` compatible with `mpi4py.MPI.COMM_WORLD`.
