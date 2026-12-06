# Compiled Evaluation

Use SymRS to evaluate a formula at many points without doing symbolic work for every point. Compile expressions for repeated evaluation, use the instruction evaluator when you need several outputs or derivatives, and choose high precision or numerical integration when ordinary floating-point evaluation is not enough.

## Quick Start

Import two formulas in Mathematica notation, then compile them together so the evaluator can share repeated work. These are the two formulas used in the native-code benchmark.

```pycon
>>> import symrs as sr
>>> x, y = sr.S("x", "y")
>>> f_plus = sr.parse_mathematica("Sin[x] Cos[y] + Exp[x y]")
>>> f_minus = sr.parse_mathematica("Sin[x] Cos[y] - Exp[x y]")
>>> f_plus, f_minus
```

$$
f_+(x,y)=\sin x\,\cos y+e^{xy},\qquad f_-(x,y)=\sin x\,\cos y-e^{xy}
$$

With a C compiler available, create a native kernel once and pass it a batch of points. Each result row contains the plus and minus values, in that order.

```pycon
>>> evaluator = sr.Expr.evaluator_multiple([f_plus, f_minus], [x, y])
>>> native = evaluator.native_compile(function_name="wave_pair")
>>> native.evaluate([[0.0, 0.0], [1.0, 0.0]]).round(6).tolist()
[[1.0, -1.0], [1.841471, -0.158529]]
```

![Native and interpreted timings on 20,000 points, and cache-blocked speedups for two kernels](../assets/figures/numerics_codegen.svg){ .domain-figure }

*The left panel times these two outputs without compilation; the right measures a separate Rust benchmark that processes several points together in cache-sized blocks.*

## Core Workflows

### Evaluate input in chunks

Feed a row iterator to a compiled expression in variable order. This example fixes the chunk size so you can see the boundaries; omitting it uses the program’s recommendation, and the Python API still returns all output chunks.

```pycon
>>> import symrs as sr
>>> x, y = sr.S("x", "y")
>>> f = sr.parse_mathematica("Sin[x] Cos[y] + Exp[x y]")
>>> compiled = f.compile([x, y])
>>> points = iter([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)])
>>> chunks = compiled.eval_stream_rows(points, chunk_size=2)
>>> [[round(value, 6) for value in chunk] for chunk in chunks]
[[1.0, 1.841471], [3.172931]]
```

### Get values, first derivatives, or extra precision

For first derivatives, `dualize` runs the same formula on triples of coefficients. Pack each variable’s value, its change in the first direction, and its change in the second direction; use the original evaluator, not the dualized one, for the high-precision value below.

```pycon
>>> from fractions import Fraction
>>> import symrs as sr
>>> x, y = sr.S("x", "y")
>>> formula = x**2 + x * y
>>> formula
```

$$
f(x,y)=x^2+xy
$$

```pycon
>>> evaluator = formula.evaluator([x, y])
>>> jet = evaluator.dualize([[0, 0], [1, 0], [0, 1]])
>>> jet.evaluate([[2.0, 1.0, 0.0, 3.0, 0.0, 1.0]]).tolist()
[[10.0, 7.0, 2.0]]
>>> [precise] = evaluator.evaluate_with_prec([Fraction(1, 3), Fraction(2, 3)], 50)
>>> precise.decimal(digits=12)
'0.333333333333'
```

### Estimate an integral numerically

Here VEGAS+ samples a Gaussian on the unit interval; the callback returns the integrand without a sampling weight. Compare the estimate with the analytic error-function value, treating the reported standard error as statistical rather than a certified bound.

```pycon
>>> from math import exp, pi, sqrt
>>> import symrs as sr
>>> from symrs.numerics import NumericalIntegrator
>>> grid = NumericalIntegrator.continuous(1, bins=32).with_seed(19)
>>> estimate = grid.integrate(
...     lambda sample: exp(-50.0 * (sample.c[0] - 0.5)**2),
...     n_iter=7, n_samples=18_000, damping=0.45,
... )
>>> width = sqrt(50.0)
>>> reference = sqrt(pi) * sr.eval_special("erf", width / 2.0) / width
>>> round(estimate.avg, 3), round(reference, 3)
(0.251, 0.251)
>>> abs(estimate.avg - reference) < 5 * estimate.err
True
```

## API at a Glance

| Python entry point | Use it to… |
| --- | --- |
| `symrs.Expr.compile` | Compile one expression for repeated floating-point evaluation, batches, or chunked input. |
| `symrs.Expr.evaluator`, `symrs.Expr.evaluator_multiple` | Build an instruction program for real or complex values, several outputs, derivatives, or high precision. |
| `symrs.numerics.Evaluator.native_compile`, `symrs.numerics.NativeEvaluator.load` | Compile a C99 kernel or load one you already built. |
| `symrs.numerics.NumericalIntegrator` | Sample an integral with VEGAS+ and estimate its statistical error. |
| `symrs.eval_special`, `symrs.eval_special_batch` | Evaluate a supported real special function at one or more points. |
| `symrs.parse_mathematica`, `symrs.to_mathematica`, `symrs.to_mathml` | Import supported Mathematica expressions or render expressions for interchange. |
| `symrs.sympy_bridge.from_sympy`, `symrs.sympy_bridge.to_sympy` | Convert supported expression structures to and from SymPy. |

## Guarantees, Internals & Verification

### Mathematical Model & Guarantees

??? info "Optimized binary64 evaluation"

    - `OptimizedProgram` lowers an expression DAG iteratively, interns common subexpressions (CSE), and keeps an inspectable SSA instruction sequence. Its bounded Horner search accepts a factoring only when it reduces estimated cost; large source graphs skip this search. The runtime kernel recycles scratch slots after their values are no longer live. Neither DAG traversal nor point evaluation requires recursive descent on the expression.
    - The Rust optimizer rejects domain conditions, unsupported expression forms, and constants outside its finite binary64 range. Limits are 1,048,576 instructions, 1,048,576 traversal depth, and 2,097,152 traversal visits. Python `Expr.compile` uses the general compiled evaluator when the fast path cannot lower the expression; inspect `uses_fallback` when performance or emission matters. The optimized kernel is not an exact domain checker. Horner factoring and reassociation can change rounding relative to the original expression.
    - The kernel uses point blocks of width `B = 16, 8, 4, or 1`: one instruction operates across independent points, using fixed arrays that the compiler can vectorize. Width selection budgets live scratch against half of L1 data cache; the default stream chunk recommendation budgets scratch, input, and output against half of L2 per worker. Cache detection uses Linux sysfs when available, otherwise 32 KiB L1d and 256 KiB L2. These are tuning heuristics, not promises of SIMD instructions or throughput. Execution preserves point order; parallel reductions of large single-point sums and products retain the serial fold order.
    - Rust streaming reuses an output buffer and passes borrowed chunks to a callback. Feed it successive input blocks to stream the input as well. Python streaming accepts iterables and buffers the input one block at a time, but returns all output chunks as lists. For columns, give one equally long iterable per variable; zero columns denote one constant point. For rows, follow the declared variable order.

??? info "Instruction programs, derivatives, and generated code"

    - Python `Evaluator` is distinct from `CompiledExpr`: it runs an inspectable instruction program for one or more expressions, with real or complex binary64 batches. `dualize` propagates truncated real multivariate Taylor jets. For an index set of width `k`, a point packs `k` coefficients for each input consecutively; outputs are grouped likewise, in the requested index order. With coordinate seeds, coefficient `α` equals the corresponding mixed derivative divided by `α!`, not the raw higher derivative.
    - Jet indices must be distinct, have equal dimension, and include the zero index. Total degree is at most 256; the downward closure may have at most 2,048 coefficients. Complex batch evaluation and native compilation reject dualized programs.
    - `Evaluator.native_compile` builds and loads a C99 `.so` using `CC` or `cc`; supported modes are `"real"` and `"complex"`, with optimization levels 0–3. `Evaluator.compile` takes explicit C and shared-library paths for reuse via `NativeEvaluator.load`. Native kernels do not support Python callbacks. Results have one row per point and one column per output (NumPy arrays when available, nested lists otherwise). Load only trusted shared libraries: this is native code in your process.
    - The Rust checked generators return source for the bounded direct real evaluator, not a `NativeEvaluator` kernel. Generated Rust returns `Result<f64, CodegenRuntimeError>`; generated C99 takes the inputs as `double` parameters in lexical symbol order, followed by `double *out`. On success it writes the result through `out` and returns `SYMRS_CODEGEN_OK` (`0`); on failure it leaves the output untouched. Generation rejects evaluator fallback, unrepresentable rational constants, unsupported exponents, and dynamic compound guards it cannot check exactly. For accepted negative integer power instructions it raises the reciprocal to the positive power, avoiding loss when the positive power overflows before inversion. This does not make an explicitly guarded expression eligible for code generation.
    - The optimized emitters (`emit_optimized_c`, `emit_optimized_rust`; Python `CompiledExpr.to_c` and `.to_rust`) instead emit scalar binary64 functions returning the result directly. They do not add the checked generator’s runtime guards or expose the shared-library batch ABI. The Python methods reject the fallback backend.
    - For a constant expression, the [checked C99 signature](../../crates/symrs/src/math/numeric/codegen.rs#L407-L421) is `int symrs_codegen_evaluate(double *out)`: there are no input parameters. The optimized C emitter instead uses `(void)` for a zero-argument function and returns the `double` directly.

??? info "Precision, integration, and interchange"

    - `HighPrecisionReal` stores an integer significand scaled by `2^-p`; `HighPrecisionComplex` pairs two such values at equal precision. Choose 256 fractional bits with `BinaryPrecision::new(256)` (allowed range: 2–4,096). Rational conversion and multiplication/division round to nearest, ties to even; addition/subtraction are exact at that scale subject to bounds. There are no NaNs or infinities. Operations can reject precision mismatch, invalid domains, or values exceeding the magnitude bounds. Python `evaluate_with_prec` takes decimal digits (1–1,000), not bits; binary64-only special functions do not gain accuracy from this setting.
    - Scalar `Expr.eval_f64` checks source conditions before approximating the result. It uses exact rational and real algebraic comparisons where possible and certified real-ball enclosures for supported transcendental guard operands. An enclosure that overlaps a decision threshold is not proof; a condition that cannot be decided fails closed. Use this checked scalar path for domain-sensitive evaluation rather than treating compilation or `lambdify` as a domain certificate.
    - `NumericalIntegrator` refines a separable importance map on the unit cube. With a continuous root, VEGAS+ also adapts sample allocation in transformed space; discrete roots select channels. Return **unweighted** integrand values: the driver applies sampling weights. When any iterations have positive variance, the combined estimate uses inverse-variance weighting of those iterations. `avg`, `err`, and `chi_sq_per_dof` summarize the run; `err` is an estimated standard error, not a certified bound. The driver rejects invalid run sizes, negative/nonfinite damping, and nonrepresentable weighted values.
    - `eval_special` and `eval_special_batch` evaluate real binary64 special functions including gamma, zeta, Bessel functions, error functions, and complete elliptic integrals (parameter `m`, not modulus `k`). Domains and poles are checked; overflow or nonconvergence can also fail. Rust batch results retain a `Result` at every position; Python raises at the first failing index.
    - Mathematica parsing and export cover a supported expression grammar, not Wolfram Language evaluation. This path handles contexts, exact decimal literals, implicit products, and the CAS’s explicit guards. LaTeX and Presentation MathML are output formats, not lossless serialization; MathML omits domain conditions. The SymPy bridge converts supported exact structures and preserves declared symbol assumptions on export, but does not encode other Rust domain conditions. Use native `serialize_expr`/`deserialize_expr` when the whole guarded expression must survive interchange.

### Module & API Reference

#### Python API

??? info "Detailed Python signatures and result types"

    Evaluator and VEGAS classes are re-exported by [`symrs.numerics`](../../python/symrs/numerics.py).
    `Expr`, `Float`, and `ComplexFloat` are available from `symrs`; `HighPrecisionReal` is a Rust type,
    not the name of the Python result from `.evaluate_with_prec()`.

    ###### Classes

    | Class | Constructors | Properties & Methods |
    | --- | --- | --- |
    | `Expr` | Constructed by the module factory `E(value)` | `.compile(variables)` builds a `CompiledExpr`; `.evaluator(variables, functions=None)` builds an `Evaluator`, as does the static `Expr.evaluator_multiple(expressions, variables, functions=None)`; `.to_mathematica()`, `.to_latex()`, `.to_mathml()`. |
    | `CompiledExpr` | Returned by `expr.compile(variables)` | `.eval_point(values)`, `.eval_f64(environment)` or `compiled(environment)`, `.eval_batch(columns)`, `.eval_rows(rows)`, `.eval_stream_columns(columns, *, chunk_size=None)`, `.eval_stream_rows(rows, *, chunk_size=None)`; `.variables`, `.instruction_count`, `.uses_fallback`, `.op_counts()`, `.scratch_slots()`, `.recommended_point_block_width()`, `.recommended_stream_chunk_size()`; `.to_c(fn_name)`, `.to_rust(fn_name)`. |
    | `Evaluator` | Returned by `expr.evaluator()` or `Expr.evaluator_multiple()`; `.from_instructions(program)` | `.evaluate(points, *, mode="real")`, `.evaluate_with_prec(values, decimal_digits)` or `evaluator(values, decimal_digits=16)`, `.dualize(multi_indices)`, `.get_instructions()`, `.compile(function_name, c_path, so_path, mode="real", opt_level=3)`, `.native_compile(opt_level=3, mode="real", function_name="symrs_native")`, `.optimize_native(opt_level=3, mode="real")`; `.variables`, `.input_count`, `.output_count`, `.temporary_count`, `.instruction_count`, `.instructions`, `.constants`, `.outputs`, `.sub_evaluators`. |
    | [`NativeEvaluator`](../../python/symrs/_native.py) | `NativeEvaluator(so_path, fn_name)`, `.load(so_path, fn_name)`; also returned by evaluator compilation | `.evaluate(points)` or `native(points)`; `.path`, `.function_name`, `.input_count`, `.output_count`, `.is_complex`. `CompiledRealEvaluator` and `CompiledComplexEvaluator` are aliases for this class. |
    | `FunctionDefinition` | `FunctionDefinition(symbol, params, body, inlining="auto")` | `.name`, `.params`, `.body`, `.inlining`; pass to `Expr.evaluator()` to supply custom symbolic functions. |
    | `InstructionProgram` | Returned by `Evaluator.get_instructions()` | `.constants`, `.input_count`, `.instructions`, `.output_count`, `.outputs`, `.sub_evaluators`, `.temporary_count`, `.variables`. |
    | `Instruction` | Returned in evaluator or program instructions | `.destination`, `.opcode`, `.operands`, `.value`. |
    | `SubEvaluator` | Returned in evaluator or program sub-evaluators | `.evaluator`, `.function`, `.tags`. |
    | `Float` | `Float(value, decimal_digits=None)`; also returned by high-precision evaluation | `.decimal(digits=24)`, `.as_rational()`, `.decimal_digits`, `.numerator`, `.denominator`, arithmetic, `float(value)`. |
    | `ComplexFloat` | `ComplexFloat(real, imag=None, decimal_digits=None)`; also returned by high-precision evaluation | `.real`, `.imag` (both `Float`), `.decimal_digits`, arithmetic, `abs(value)`, `complex(value)`. |
    | `NumericalIntegrator` | `.continuous(dims, bins=64)`, `.discrete(bins)` (count of unit channels or iterable of integrators), `.unit()`, `.import_grid(data)` | `.with_seed(seed)` returns a seeded copy; `.sample(n_samples, seed=None)`, `.add_training_samples(samples, values)`, `.update(damping=1.5)`, `.merge(other)`, `.export_grid()`, `.integrate(integrand, n_iter=8, n_samples=10000, damping=1.5)`. |
    | `Sample` | Returned by `.sample()` and passed to integration callbacks | `.c` (continuous coordinates), `.d` (channel indices), `.weight` (inverse importance density). |
    | `IterationEstimate` | Returned by `.add_training_samples()` | `.avg`, `.err`, `.evaluations`. |
    | `VegasResult` | Returned by `.integrate()` | `.avg`, `.err`, `.chi_sq`, `.chi_sq_per_dof`, `.evaluations`. |

    ###### Module Functions

    | Function | Purpose |
    | --- | --- |
    | `symrs.E(value)` | Construct or convert an expression. |
    | `symrs.eval_special(name, x, order=None)`, `symrs.eval_special_batch(name, points, order=None)` | Evaluate a real special function at one point or across a batch. |
    | `symrs.parse_mathematica(text)`, `symrs.to_mathematica(expr)`, `symrs.to_mathml(expr)` | Parse the supported Mathematica syntax or render an expression. |
    | `symrs.sympy_bridge.from_sympy(expr)`, `symrs.sympy_bridge.to_sympy(expr)` | Convert supported structures between SymPy and SymRS. |

#### Rust API

Rust implementations live in `symrs` ([numerics](../../crates/symrs/src/math/numeric/mod.rs) and [expression I/O](../../crates/symrs/src/io/mod.rs)) and `symrs-algebra` ([high precision](../../crates/algebra/src/high_precision.rs)). In Python, [`symrs.numerics`](../../python/symrs/numerics.py) exposes the evaluator, native shared-library loader, and integration classes, and [`symrs.sympy_bridge`](../../python/symrs/sympy_bridge.py) handles structural SymPy conversion.

??? info "Rust types and entry points"

    Import numeric types and functions from [`symrs::math`](../../crates/symrs/src/math/mod.rs)
    unless otherwise noted. The fixed-point types also come from
    [`symrs_algebra::high_precision`](../../crates/algebra/src/high_precision.rs).

    ##### Types & Methods

    | Type | Constructors | Key Methods |
    | --- | --- | --- |
    | [`ExprExt`](../../crates/symrs/src/expr_ext.rs) | Trait implemented on `symrs::Expr`; import `symrs::ExprExt` | `.compile(variables)` accepts `IntoIterator` of `IntoSymbol` values; each can be a `Symbol` or a name, owned or borrowed. |
    | [`OptimizedProgram`](../../crates/symrs/src/math/numeric/eval_optimize/program.rs) | Returned by `.compile(variables)` or the optimization functions | `.eval_point_f64(values)`, `.eval_batch_columns_f64(columns)`, `.eval_batch_rows_f64(rows, stride)`, `.eval_stream_columns_f64(columns, chunk_size, emit)`, `.eval_stream_rows_f64(rows, stride, chunk_size, emit)`; `.variables()`, `.instructions()`, `.instruction_count()`, `.op_counts()`, `.output_register()`, `.scratch_slots()`, `.recommended_stream_chunk_size()`, `.recommended_point_block_width()`. |
    | [`CompiledEvaluator`](../../crates/symrs/src/math/numeric/compiled_eval.rs) | `compile(&expression)` | `.evaluate_real(&bindings, precision)`, `.instruction_count()`, `.cse_reuse_count()`, `.uses_fallback()`, `.fallback_instruction_count()`. This is not the Python jet evaluator. |
    | `BinaryPrecision` | `new(bits)` | `.bits()` (fractional bit count). |
    | `HighPrecisionReal` | `from_rational(&value, precision)`, `from_integer(&value, precision)`, `from_f64(value, precision)`, `zero(precision)`, `one(precision)`, `pi(precision)` | `.precision()`, `.to_rational()`, `.to_f64()`, `.compare(&other)`, `.checked_add(&other)`, `.checked_sub(&other)`, `.checked_mul(&other)`, `.checked_div(&other)`. |
    | `HighPrecisionComplex` | `new(real, imaginary)`, `from_real(real)`, `zero(precision)`, `one(precision)` | `.real()`, `.imaginary()`, `.precision()`, `.checked_add(&other)`, `.checked_sub(&other)`, `.checked_mul(&other)`, `.checked_div(&other)`, `.checked_pow(exponent)`. |
    | [`NumericalIntegrator`](../../crates/symrs/src/math/numeric/vegas/integrator.rs) | `continuous(dims, bins)`, `discrete(channels)`, `unit()`, `import_grid(bytes)` | `.as_discrete()`, `.with_seed(seed)`, `.sample(n_samples, &mut rng)`, `.add_training_samples(samples, values)`, `.update(damping)`, `.merge(&other)`, `.export_grid()`, `.integrate(n_iter, n_samples_per_iter, damping, integrand)`, `.integrate_parallel(n_iter, n_samples_per_iter, damping, integrand)`. |
    | `Sample` | Returned by `.sample()` and passed to callbacks | Fields: `c`, `d`, `weight`. |
    | `VegasRng` | `new(seed)`, `fork(seed, worker)` | `.next_u64()`, `.next_f64()`; pass a mutable RNG for manual sampling. |
    | `IterationEstimate` | Returned by `.add_training_samples()` and held in `VegasResult.iterations` | Fields: `avg`, `err`, `evaluations`. |
    | `VegasResult` | Returned by `.integrate()` or `.integrate_parallel()` | Fields: `avg`, `err`, `chi_sq`, `chi_sq_per_dof`, `evaluations`, `iterations`. |
    | [`SpecialFunction`](../../crates/symrs/src/math/numeric/special_eval/mod.rs) | Enum variants such as `Erf`, `Gamma`, and `BesselJ(order)` | `.evaluate(x)` computes one finite-real value. |

    ##### Free Functions

    | Function | Module & Purpose |
    | --- | --- |
    | `compile(&expression, variables)` | `symrs`: free-function counterpart to `ExprExt::compile`. |
    | `optimize_for_evaluation(&expression)`, `optimize_for_evaluation_with_variables(&expression, variables)` | `symrs::math`: lower to an `OptimizedProgram` in lexical or explicitly supplied symbol order, respectively. |
    | `generate_c_source(&expression)`, `generate_rust_source(&expression)` | `symrs::math`: emit checked evaluator source. |
    | `emit_optimized_c(&program, function_name)`, `emit_optimized_rust(&program, function_name)` | `symrs::math`: emit scalar binary64 functions for an already optimized program. |
    | `eval_special_batch_f64(function, points)` | `symrs::math`: evaluate a `SpecialFunction` in input order; individual routines such as `eval_erf_f64(x)` also evaluate one point. |
    | `parse_mathematica(input)`, `to_mathematica(&expression)`, `to_mathml(&expression)` | `symrs::math`: parse or render symbolic expressions. |
    | `serialize_expr(&expression)`, `deserialize_expr(input)` | `symrs::math`: native interchange that preserves domain conditions. |

### Rust Usage

??? info "Rust examples"

    Import `ExprExt` and compile with the variables in the same order as the columns in each row. The stride is two because the rows contain `x` followed by `y`. Unlike Python’s `Expr.compile`, Rust’s method returns an error when the optimizer cannot lower the expression; it does not fall back to the general compiled evaluator.

    ```rust
    use symrs::math::parse_expr;
    use symrs::ExprExt;

    fn main() -> Result<(), Box<dyn std::error::Error>> {
        let f = parse_expr("x^3 + 3*x^2 + 2*x + y")?;
        let program = f.compile(["x", "y"])?;
        let slope = f.diff("x")?.compile(["x"])?;
        assert_eq!(slope.eval_point_f64(&[2.0])?, 26.0);
        let rows = [1.0, 0.0, 2.0, 1.0, 3.0, 2.0];
        let mut total = 0.0;
        program.eval_stream_rows_f64(&rows, 2, program.recommended_stream_chunk_size(), |chunk| {
            total += chunk.iter().sum::<f64>();
        })?;
        assert_eq!(total, 93.0);
        Ok(())
    }
    ```

### Verification, Benchmarks & Demos

The [evaluation benchmark report](../BENCHMARKS.md) gives the measured timings, workload sizes, and exclusions for both panels.

- **Optimized kernel:** [Rust evaluator tests](../../crates/symrs/src/math/numeric/eval_optimize/mod.rs) compare every point-block width with serial SSA and check bit parity across Rayon pools, deep DAGs, and million-point output-buffer reuse. [Python streaming tests](../../python/tests/test_compiled_streaming.py) exercise generators, chunking, row/column validation, and exact fallback.
- **Generation and precision:** [Rust codegen tests](../../crates/symrs/src/math/numeric/codegen.rs) check fixture equality, exact-guard rejection, and the subnormal counterexample motivating reciprocal-first powers. [Fixed-point tests](../../crates/algebra/src/high_precision.rs) check ties-to-even and higher-precision references. [Python evaluator tests](../../python/tests/test_advanced_evaluator.py) check jet semantics, mpmath comparisons, native/interpreted parity, and loading a compiled `.so` in another process.
- **Integration and I/O:** [Rust VEGAS tests](../../crates/symrs/tests/vegas_monte_carlo.rs) cover seeded streams and integration; [Rust Mathematica/MathML tests](../../crates/symrs/tests/expr_io_mathematica.rs) cover guarded round trips and XML escaping. The [Python special numerics and VEGAS suite](../../python/tests/test_special_numerics_and_vegas.py) compares function values against SymPy and samples a Gaussian with a known integral. See also [Python Mathematica I/O](../../python/tests/test_mathematica_io.py) and [SymPy parity](../../python/tests/test_sympy_parity_bridges.py).
- **Benchmarks:** `cargo bench -p symrs-benches --bench eval_streaming` runs the [Rust streaming benchmark](../../benches/eval_streaming.rs) against scalar point loops and materialized batches. `python scripts/bench_native_evaluator.py` runs the [native comparison](../../scripts/bench_native_evaluator.py) against Python math, SymPy lambdify, and the Rust instruction evaluator, excluding compilation time.
- **Demos:** [Contour evaluation](../../demos/hep_contour_eval.py) uses complex native batches, high precision, and VEGAS; run from the project root with `python demos/hep_contour_eval.py --points 256 --vegas-samples 2000` for a reduced workload. The [demo notebook](../../demos/symrs_demo.ipynb) includes Mathematica I/O and numerical integration.

For generated sparse Jacobian and Hessian kernels, see [Sparse AD](sparse_ad.md).
For generated stochastic simulation kernels, see [Stochastic Calculus](../math/stochastic_calculus.md).

[Documentation Index](../index.md)