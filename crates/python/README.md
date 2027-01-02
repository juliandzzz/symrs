# `symrs` Python Bindings (`symrs-python`)

PyO3 + `maturin` `abi3` extension exposing the `SymRS` Rust workspace as the Python package `symrs`.

For project overview see [README.md](../../README.md); for workspace contributor rules see [AGENTS.md](../../AGENTS.md).

## Build & Verification

`crates/python` is intentionally excluded from the root Cargo workspace so `cargo test --workspace` never links `libpython`. `pyproject.toml` lives at the repository root:

```sh
# Build & install the release extension into the active environment
maturin develop --release

# Python lint, typecheck, and full test suite
ruff check python demos docs/scripts
ty check python/symrs
pytest python/tests -q

# Interactive auto-generated Python API Reference (Zensical + Griffe + llms.txt)
uv run --group docs python docs/scripts/gen_ref_pages.py
uv run --group docs zensical serve

# SymPy vs symrs & native AOT benchmarks
python scripts/bench_sympy_vs_symrs.py
python scripts/bench_native_evaluator.py
```

See [AGENTS.md](../../AGENTS.md) for the full Rust contributor clippy, format, and structural lint gates.

## Package Layout

Common types and functions are exported directly from top-level `symrs` and also organized into focused submodules:

- **Kernel & Analysis**: `symrs.core`, `symrs.simplification`, `symrs.algebra`, `symrs.calculus`, `symrs.solvers`, `symrs.special`, `symrs.ntheory`, `symrs.formula`, `symrs.sympy_bridge`
- **Mathematics**: `symrs.commutative`, `symrs.real_geometry`, `symrs.tensor`, `symrs.diffgeom`, `symrs.lie`, `symrs.clifford`, `symrs.holonomic`, `symrs.ode`, `symrs.pde`, `symrs.stats`, `symrs.sde`
- **Compute & HPC Backbones**: `symrs.numerics`, `symrs.sparse_ad`, `symrs.distributed`, `symrs.interop`
- **Physics**: `symrs.hep`, `symrs.quantum`, `symrs.string`, `symrs.condmat`, `symrs.gravity`, `symrs.qft`, `symrs.statmech`, `symrs.continuum`, `symrs.amo_optics`
- **CS, Logic & Verification**: `symrs.logic`, `symrs.verify`, `symrs.tcs`, `symrs.crypto`, `symrs.ml`
- **Engineering**: `symrs.mechanics`, `symrs.control`, `symrs.dsp`, `symrs.circuits`
- **Bioscience**: `symrs.crnt`, `symrs.bio`
- **Physics**: [`symrs.string`](../../docs/physics/string.md), [`symrs.condmat`](../../docs/physics/condmat.md), [`symrs.gravity`](../../docs/physics/gravity.md), [`symrs.qft`](../../docs/physics/qft.md), [`symrs.statmech`](../../docs/physics/statmech.md), [`symrs.continuum`](../../docs/physics/continuum.md), [`symrs.amo_optics`](../../docs/physics/amo_optics.md)

## Usage Examples

```python
from symrs import (
    Eq, cos, diff, exists, expand, factor, integrate, limit, pi, rational, sin, solve, symbols,
)
from symrs.sympy_bridge import from_sympy, to_sympy

x, y = symbols("x y")
assert expand((x + 1) ** 4) == x**4 + 4 * x**3 + 6 * x**2 + 4 * x + 1
assert factor(x**2 - 1) == (x - 1) * (x + 1)
assert diff(sin(x), x) == cos(x)
assert limit(sin(x) / x, x, 0) == 1
assert integrate(sin(x), (x, 0, pi)) == 2
assert integrate(x**2, (x, 0, 1)) == rational(1, 3)
assert solve(Eq(x**2, 4), x)
assert exists(x, Eq(x**2, 2) & (x > 0)).decide().is_true

compiled = (x**2 + sin(x)).compile([x])
value = compiled.eval_point([1.5])          # positional zero-dict eval
values = compiled.eval_batch([[0.5, 1.5]])  # columnar single-FFI batch eval
rows = compiled.eval_rows([(0.5,), (1.5,)]) # row-major batch eval
counts = compiled.op_counts()               # muls, adds, calls, instructions
c_code = compiled.to_c("eval_f")            # SSA C99 codegen
rs_code = compiled.to_rust("eval_f")        # SSA Rust codegen

import sympy
assert to_sympy(from_sympy(sympy.sin(sympy.Symbol("x")))) == sympy.sin(sympy.Symbol("x"))
```

`Expr.eval_f64` evaluates through the exact fixed-point kernel; `compile(...)`
runs global DAG CSE and greedy multivariate Horner factoring via
`symrs::math::optimize_for_evaluation_with_variables`, falling back cleanly to the
exact kernel evaluator for expressions with domain guards or unsupported heads.

### Rewrite pipelines and number fields

```python
from symrs import AlgebraicRoot, S, T, factor, sqrt

x = S("x")
pipeline = T().expand()
assert pipeline((x + 1)**2) == x**2 + 2*x + 1

factored = factor(x**2 - 2, extension=sqrt(2))
root = AlgebraicRoot([-2, 0, 0, 1], 0)  # ascending coefficients of t^3 - 2
cubic_factors = factor(x**3 - 2, extension=root)
```

`SymbolRegistry` declares function attributes used by `.canonicalize(registry)`.
Use `Expr.atom_type` and iteration to inspect the immediate AST,
`Expr.match_all()` for pattern search, and `Expr.replace_multiple()` to apply
rules simultaneously. `AlgebraicRoot.interval` uses exact `Fraction` bounds;
`approx(digits=...)` returns a high-precision `Float`.

### Number theory and Boolean logic

```python
from symrs.logic import BoolExpr, entails, satisfiable
from symrs.ntheory import factor_int_batch, next_prime

assert next_prime(100) == 101
assert factor_int_batch([12, 35]) == [{2: 2, 3: 1}, {5: 1, 7: 1}]

a, b = BoolExpr.var("a"), BoolExpr.var("b")
assert entails(a & b, a)
assert satisfiable(a & ~b) == {"a": True, "b": False}
```

Use `&`, `|`, `^`, and `~` to build formulas rather than Python's `and`, `or`,
and `not`. `eval` accepts partial assignments and returns `None` when the
truth value is unknown. `satisfiable` returns `None` for unsatisfiable formulas;
a satisfiable formula with no variables has the empty model `{}`. Set `limit`
when calling `all_models` on formulas that could have many models.

### Transforms, series, and solvers

The Fourier transform uses the kernel `exp(-2*pi*i*k*x)`. Laplace transforms
are one-sided, and Mellin transforms return `(image, (lower, upper))` with
`None` for an unbounded endpoint. The inverse Mellin transform accepts the
same pair as `strip`. An unsupported integral transform returns `None`.

`multivariate_taylor(expr, point, order)` takes `(symbol, center)` pairs and
returns `(polynomial, remainder_order)`. `AsymptoticSeries.from_expr` expands
at zero; arithmetic tracks the unknown tail until `remove_o()` drops it.

`solve_transcendental` returns a real `SymbolicSet`, with `as_dict()` for
inspecting finite, periodic, and other solution sets without flattening them.
Higher-order ODE and recurrence solvers expose exact expressions and related
basis or arbitrary-constant metadata on their result objects. Use `value_at(n)`
to evaluate a recurrence at an integer index.

### Matrix decompositions and vector calculus

For `A.lu()`, the third result gives the zero-based row indices of `A` in
the order reconstructed by `L @ U`. `A.smith_normal_form()` returns
`(U, S, V)` with `U @ A @ V == S`; `A.jordan_form()` returns `(P, J)` with
`A @ P == P @ J`. `A.exp(param=t)` computes the symbolic matrix exponential
of `t*A` when supported by the exact matrix engine.

Vector calculus functions in `symrs.algebra` use coordinates `(x, y, z)`,
`(r, theta, z)`, or `(r, theta, phi)` in Cartesian, cylindrical, or spherical
coordinates. Components use the local orthonormal basis; in spherical
coordinates `theta` is polar and `phi` is azimuthal.

### Adaptive Monte Carlo

```python
from symrs.numerics import NumericalIntegrator

vegas = NumericalIntegrator.continuous(1).with_seed(19)
result = vegas.integrate(lambda sample: sample.c[0]**2, n_iter=5, n_samples=4096)
print(result.avg, result.err)  # estimates the integral 1/3 and its uncertainty
snapshot = vegas.export_grid()
restored = NumericalIntegrator.import_grid(snapshot)
```

The callback returns an **unweighted** value. VEGAS applies `Sample.weight`
while accumulating its estimate; `add_training_samples()` also expects
unweighted values. Use `eval_special_batch()` for GIL-free evaluation of real
special functions on a batch of points.

### Batch evaluation and native compilation

```python
from symrs import E, S, Evaluator, NativeEvaluator

x, y = S("x", "y")
ev = Evaluator([E("x*x + y"), E("x*x*y")], [x, y])
ev.evaluate([[3.0, 1.0]])  # [[10.0, 9.0]]
native = ev.compile("kernel", "kernel.c", "kernel.so")  # requires a C99 compiler
loaded = NativeEvaluator.load("kernel.so", "kernel")  # also works in another process
```

Batch outputs have shape `(points, outputs)`. NumPy arrays are accepted and
returned when NumPy is installed; otherwise use nested lists.
`Evaluator.evaluate(points, mode="complex")` interprets complex binary64
inputs. Callback-free `Evaluator.evaluate` releases the GIL and uses Rayon
for 4,096 points or more, preserving point order and the serial result bits.
`CompiledExpr.eval_batch` and `eval_rows` also release the GIL.

Native C99 compilation supports `mode="complex"` but does not support Python
callbacks or jet arithmetic. Load only shared libraries you trust. Use
`native_compile()` for a kernel whose temporary files are cleaned up with the evaluator.

Use `expr.evalf(60)` to fold constants and retain free symbols, or
`expr.evalf(bindings, digits=60)` for a high-precision `ComplexFloat` result.
For a closed expression, use `Float(expr, 60)` or `ComplexFloat(expr, 60)`
for high precision and `float(expr)` or `complex(expr)` for native numbers.

`ev.get_instructions()` describes the shared IR;
`Evaluator.from_instructions(program)` reconstructs it. `ev.dualize(indices)`
accepts Taylor multi-indices in any order (including the zero index), with
coefficients packed by variable and normalized by the multi-index factorial.
Omitted input coefficients are zero; only the requested coefficients are returned.

### High-energy physics

```python
from symrs import S, hep

s, t, m2 = S("s", "t", "m2")
graph = hep.FeynmanGraph.planar_double_box(s, t)
polynomials = graph.symanzik()  # .u, .f, .parameters, .is_scaleless()
propagators = graph.route_propagators()

box = hep.IntegralFamily.massless_box(s, t)
kite = hep.IntegralFamily.massive_kite(s, m2)
reductions = box.reduce([(2, 1, 1, 1)], r_max=1, s_max=0,
                        specialization={"s": 2, "t": 3}, threads=2)
```

`FeynmanGraph` supports standard topologies and custom labeled half-edge graphs
via `from_edges`. The IBP constructor `IntegralFamily.massive_kite(s, m2)` uses
two massive propagators, unlike the all-equal-mass graph constructor. Direct
reduction (`modular=False`) preserves kinematics symbolically. Modular reduction
can reconstruct symbolic kinematics; pass `specialization` to fix selected
symbols to rational values, or set `threads` to limit the worker count.

Graphs can be imported from DOT and converted directly into IBP families.
Use `Model` and `Process.generate_diagrams()` for model-driven graph generation,
`tree_amplitude_squared()` for spin-summed tree amplitudes, and `TensorReducer`
for Passarino–Veltman reduction.

### String theory

Use the six namespaces in `symrs.string` independently. For example, compute the
quintic Hodge numbers and genus-zero Gopakumar–Vafa invariants:

```python
from symrs.string import geometry

quintic = geometry.LatticePolytope.quintic()
assert quintic.batyrev_hodge_numbers() == (1, 101)
assert geometry.PicardFuchs.quintic().gv_invariants(3) == [2875, 609250, 317206375]
```

Worldsheet OPEs and BRST checks are in `cft`; string form factors, multiple zeta
values and modular forms are in `amplitudes`; spinors and symbolic T-duality in
`sugra`; factorization certificates in `anomaly`; and conformal blocks and
Fefferman–Graham coefficients in `bootstrap`.
