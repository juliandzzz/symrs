# Compiled Evaluation

Use SymRS to evaluate a formula at many points without doing symbolic work for every point. Compile expressions for repeated evaluation, use the instruction evaluator when you need several outputs or derivatives, and choose high precision or numerical integration when ordinary floating-point evaluation is not enough.

## Quick Start

Import two formulas in Mathematica notation, then compile them together so the evaluator can share repeated work. These are the two formulas used in the native-code benchmark.

```pycon
>>> import symrs as sr
>>> x, y = sr.S("x", "y")
>>> f_plus = sr.interop.parse_mathematica("Sin[x] Cos[y] + Exp[x y]")
>>> f_minus = sr.interop.parse_mathematica("Sin[x] Cos[y] - Exp[x y]")
>>> f_plus, f_minus
```

$$
f_+(x,y)=\sin x\,\cos y+e^{xy},\qquad f_-(x,y)=\sin x\,\cos y-e^{xy}
$$

With a C compiler available, create a native kernel once and pass it a batch of points. Each result row contains the plus and minus values, in that order.

```pycon
>>> evaluator = sr.Evaluator([f_plus, f_minus], [x, y])
>>> native = evaluator.native_compile(function_name="wave_pair")
>>> native.evaluate([[0.0, 0.0], [1.0, 0.0]]).round(6).tolist()
[[1.0, -1.0], [1.841471, -0.158529]]
```

![Native and interpreted timings on 20,000 points, and cache-blocked speedups for two kernels](../assets/figures/numerics_codegen.svg){ .domain-figure }

*The left panel times these two outputs without compilation; the right measures a separate Rust benchmark that processes several points together in cache-sized blocks.*

## Core Workflows

### Evaluate a single expression

Use `evalf` without bindings to fold constants while retaining symbols. With a mapping, `evalf` evaluates the expression to a Python `float` or `complex` number by default. Supply `digits` or a multiprecision binding for a `ComplexFloat` result, even if the imaginary part is zero. For real binary64 evaluation with symbol bindings, use `eval_f64`.

```pycon
>>> import symrs as sr
>>> x = sr.S("x")
>>> (x + sr.pi).evalf(30).free_symbols() == [x]
True
>>> (x + 1).evalf({x: 2})
3.0
>>> (x + 1).evalf({x: 2}, digits=50).decimal_digits
50
```

For closed expressions use `float(expr)` or `complex(expr)` for native numbers. `Float(expr, 50)` and `ComplexFloat(expr, 50)` evaluate directly at high precision, without first converting to binary64.

### Evaluate input in chunks

Feed a row iterator to a compiled expression in variable order. This example fixes the chunk size so you can see the boundaries; omitting it uses the program’s recommendation, and the Python API still returns all output chunks.

```pycon
>>> import symrs as sr
>>> x, y = sr.S("x", "y")
>>> f = sr.interop.parse_mathematica("Sin[x] Cos[y] + Exp[x y]")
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

### Choose domain checks for native kernels

`Evaluator.compile` and `Evaluator.native_compile` accept `domain_checks` to control the conditions recorded on the source expression:

- `"strict"` (default) requires exact checks from the inputs. It rejects a denominator such as `x + y` at compile time.
- `"runtime"` evaluates compound guards in binary64 and raises `ValueError` at a failing point, including non-finite guard values. Rounding can change the decision near a pole or a branch cut. Unsupported predicates still fail at compile time.
- `"unchecked"` omits all source guards. Use it only when you can guarantee that every point lies in the original domain.

```pycon
>>> import symrs as sr
>>> ev = sr.E("1 / (x + y)").evaluator(["x", "y"])
>>> kernel = ev.native_compile(domain_checks="runtime")
>>> float(kernel.evaluate([[1.0, 2.0]])[0][0])
0.3333333333333333
```

For repeated in-domain batches, `ev.without_domain_checks()` returns a separate evaluator with checks removed from its program and sub-functions. This enables packed evaluation for supported straight-line programs and also skips guards on subsequent native compilation. The original `ev` keeps its checks.

### Enclose a polynomial at repeated probes

Pass a `Polynomial` directly to `evaluate_ball` instead of rebuilding its expression at every probe. Each call computes a variable power only once, even when several terms use it. The result encloses the polynomial over the whole input box, with endpoints rounded outward at the lowest precision among the request and the variables used.

```pycon
>>> from fractions import Fraction as Q
>>> import symrs as sr
>>> x, y = sr.S("x", "y")
>>> p = (x**2 * y + x / 3).to_polynomial([x, y])
>>> box = sr.RealBall.from_bounds(Q(-3, 5), Q(4, 7))
>>> images = [sr.evaluate_ball(p, {x: sr.RealBall(a), y: box}) for a in (0, 2)]
>>> 0 in images[0] and Q(-26, 15) in images[1]
True
```

### Enclose zeta values and combine exact scalars

`evaluate_ball` encloses the Riemann zeta function with outward rounding. Use `RealBall.zeta()`
for a noninteger argument or `ComplexBall.zeta()` for a complex rectangle. An enclosure
containing the pole at $s=1$ is an error. Integers and
`Fraction` values on either side of `+`, `-`, `*` and `/` enter as exact singletons at the
ball’s precision, including nondyadic fractions. Arithmetic between balls uses the higher
precision for outward rounding, without reducing either input’s uncertainty. Mixing a real
interval and a complex rectangle gives a rectangle. Division requires a denominator excluding zero.

```pycon
>>> from fractions import Fraction
>>> from symrs import ComplexBall, RealBall, evaluate_ball, zeta
>>> a = evaluate_ball(zeta(3), precision=132)
>>> a.width < Fraction(1, 2**124)
True
>>> RealBall(Fraction(3, 2)).zeta().lower > 2
True
>>> z = ComplexBall.from_exact(1, 2)
>>> (2 * z - Fraction(1, 3)).contains(Fraction(5, 3), 4)
True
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
| `symrs.Expr.evaluator`, `symrs.Evaluator` | Build an instruction program for real or complex values, several outputs, derivatives, or high precision. |
| `symrs.numerics.Evaluator.native_compile`, `symrs.numerics.NativeEvaluator.load` | Compile a C99 kernel or load one you already built. |
| `symrs.evaluate_ball`, `RealBall`, `ComplexBall` | Enclose expressions, zeta values and polynomials; combine intervals and rectangles with exact scalars. |
| `symrs.numerics.NumericalIntegrator` | Sample an integral with VEGAS+ and estimate its statistical error. |
| `symrs.eval_special`, `symrs.eval_special_batch` | Evaluate a supported real special function at one or more points. |
| `symrs.interop.parse_mathematica`, `symrs.interop.to_mathematica`, `symrs.interop.to_mathml` | Import supported Mathematica expressions or render expressions for interchange. |
| `symrs.sympy_bridge.from_sympy`, `symrs.sympy_bridge.to_sympy` | Convert supported expression structures to and from SymPy. |

## Guarantees, Internals & Verification

### Mathematical Model & Guarantees

??? info "Optimized binary64 evaluation"

    - `OptimizedProgram` lowers an expression DAG iteratively, applies bounded local occurrence-order Horner factoring and prefix/structural CSE, and keeps an inspectable SSA instruction sequence. The runtime kernel recycles scratch slots after their values are no longer live using register-pressure-aware scheduling. Neither DAG traversal nor point evaluation requires recursive descent on the expression.
    - Declare each variable once. Both `OptimizedProgram` and Python `Expr.compile` reject duplicate variables. Binary64 lowering rejects non-finite literals and nonzero rationals that round to `0.0`. Python can instead use the general compiled evaluator when fast lowering fails; check `uses_fallback` before emitting code. For tiny literals in supported rational expressions, the fallback evaluates the expression exactly before rounding the result.
    - The optimizer rejects domain conditions and unsupported expression forms. Limits are 1,048,576 instructions, 1,048,576 traversal depth, and 2,097,152 traversal visits. The optimized kernel is not an exact domain checker. Horner factoring and reassociation can change rounding relative to the original expression.
    - The kernel uses point blocks of width `B = 16, 8, 4, or 1`: one instruction operates across independent points, using fixed arrays that the compiler can vectorize. Width selection budgets live scratch against half of L1 data cache for compact programs and retains wide blocks (`B = 8` or `16`, capped at 1 MiB packed scratch per worker) for long instruction schedules; the default stream chunk recommendation budgets scratch, input, and output against half of L2 per worker while reserving at least a quarter of L2 for I/O when scratch spills. Cache detection uses Linux sysfs when available, otherwise 32 KiB L1d and 256 KiB L2. These are tuning heuristics, not promises of SIMD instructions or throughput. Execution preserves point order; parallel reductions of large single-point sums and products retain the serial fold order.
    - Rust streaming reuses an output buffer and passes borrowed chunks to a callback. Feed it successive input blocks to stream the input as well. Python streaming accepts iterables and buffers the input one block at a time, but returns all output chunks as lists. For columns, give one equally long iterable per variable; zero columns denote one constant point. For rows, follow the declared variable order.

??? info "Instruction programs, derivatives, and generated code"

    - Python `Evaluator` is distinct from `CompiledExpr`: it runs an inspectable instruction program for one or more expressions, with real or complex binary64 batches. `dualize` propagates truncated real multivariate Taylor jets. For an index set of width `k`, a point packs `k` coefficients for each input consecutively; outputs are grouped likewise, in the requested index order. With coordinate seeds, coefficient `α` equals the corresponding mixed derivative divided by `α!`, not the raw higher derivative.
    - Jet indices must be distinct, have equal dimension, and include the zero index. Total degree is at most 256; the downward closure may have at most 2,048 coefficients. Complex batch evaluation and native compilation reject dualized programs.
    - `Evaluator.native_compile` builds and loads a C99 `.so` using `CC` or `cc`; supported modes are `"real"` and `"complex"`, with optimization levels 0–3. `Evaluator.compile` takes explicit C and shared-library paths for reuse via `NativeEvaluator.load`. If the library lacks input/output counts, numeric mode, or parallel entry points, loading fails; recompile it with the current version. Native kernels do not support Python callbacks. Results have one row per point and one column per output (NumPy arrays when available, nested lists otherwise). Load only trusted shared libraries: this is native code in your process.
    - The Rust checked generators return source for the bounded direct real evaluator, not a `NativeEvaluator` kernel. Generated Rust returns `Result<f64, CodegenRuntimeError>`; generated C99 takes the inputs as `double` parameters in lexical symbol order, followed by `double *out`. Both checked kernels reject non-finite intermediate results, including overflow that a later operation could mask. On success the C99 kernel writes the result through `out` and returns `SYMRS_CODEGEN_OK` (`0`); on failure it leaves the output untouched. Generation rejects evaluator fallback, rational constants that overflow or round a nonzero value to zero, unsupported exponents, and dynamic compound guards it cannot check exactly. For accepted negative integer power instructions it raises the reciprocal to the positive power, avoiding loss when the positive power overflows before inversion. This does not make an explicitly guarded expression eligible for code generation.
    - The optimized emitters (`emit_optimized_c`, `emit_optimized_rust`; Python `CompiledExpr.to_c` and `.to_rust`) instead emit scalar binary64 functions returning the result directly. They do not add the checked generator’s runtime guards or expose the shared-library batch ABI. The Python methods reject the fallback backend.
    - For a constant expression, the [checked C99 signature](../../crates/symrs/src/math/numeric/codegen.rs#L407-L421) is `int symrs_codegen_evaluate(double *out)`: there are no input parameters. The optimized C emitter instead uses `(void)` for a zero-argument function and returns the `double` directly.

??? info "Precision, integration, and interchange"

    - `HighPrecisionReal` stores an integer significand scaled by `2^-p`; `HighPrecisionComplex` pairs two such values at equal precision. Choose 256 fractional bits with `BinaryPrecision::new(256)` (allowed range: 2–4,096). Rational conversion and multiplication/division round to nearest, ties to even; addition/subtraction are exact at that scale subject to bounds. There are no NaNs or infinities. Operations can reject precision mismatch, invalid domains, or values exceeding the magnitude bounds. Python `evaluate_with_prec` takes decimal digits (1–1,000), not bits; binary64-only special functions do not gain accuracy from this setting.
    - Scalar `Expr.eval_f64` checks source conditions before approximating the result. It uses exact rational and real algebraic comparisons where possible and certified real-ball enclosures for supported transcendental guard operands. An enclosure that overlaps a decision threshold is not proof; a condition that cannot be decided fails closed. Use this checked scalar path for domain-sensitive evaluation rather than treating compilation or `lambdify` as a domain certificate.
    - `NumericalIntegrator` refines a separable importance map on the unit cube. With a continuous root, VEGAS+ also adapts sample allocation in transformed space; discrete roots select channels. Return **unweighted** integrand values: the driver applies sampling weights.
    - VEGAS+ combines iteration means with deterministic weights: equal weights without adaptation, or $i^2$ for adaptive iteration $i$ starting at 1. This avoids bias from weighting by the observed sample variance. Zero-variance iterations contribute to `avg` and the between-iteration scatter. Only the `chi_sq_per_dof` consistency check uses inverse-variance weights and excludes zero-error iterations. `err` estimates the standard error; it is not a certified bound. The driver rejects invalid run sizes, negative or nonfinite damping, and unrepresentable weighted values.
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
    | `Expr` | Constructed by the module factory `E(value)` | `.evalf(digits=16)` folds constants; `.evalf(bindings, digits=None)` returns a number; `.eval_f64(environment)` evaluates in binary64; `.compile(variables)` builds a `CompiledExpr`; `.evaluator(variables, functions=None)` builds an `Evaluator` for a single output; `.to_mathematica()`, `.to_latex()`, `.to_mathml()`. |
    | `CompiledExpr` | Returned by `expr.compile(variables)` | `.eval_point(values)`, `.eval_f64(environment)` or `compiled(environment)`, `.eval_batch(columns)`, `.eval_rows(rows)`, `.eval_stream_columns(columns, *, chunk_size=None)`, `.eval_stream_rows(rows, *, chunk_size=None)`; `.variables`, `.instruction_count`, `.uses_fallback`, `.op_counts()`, `.scratch_slots()`, `.recommended_point_block_width()`, `.recommended_stream_chunk_size()`; `.to_c(fn_name)`, `.to_rust(fn_name)`. |
    | `Evaluator` | `Evaluator(expressions, variables, functions=None)` accepts one expression or an iterable; `.from_instructions(program)` | `.evaluate(points, *, mode="real")`, `.evaluate_with_prec(values, decimal_digits)` or `evaluator(values, decimal_digits=16)`, `.dualize(multi_indices)`, `.get_instructions()`, `.without_domain_checks()`, `.compile(function_name, c_path, so_path, mode="real", opt_level=3, domain_checks="strict")`, `.native_compile(opt_level=3, mode="real", function_name="symrs_native", domain_checks="strict")`; `.variables`, `.input_count`, `.output_count`, `.temporary_count`, `.instruction_count`, `.instructions`, `.constants`, `.outputs`, `.sub_evaluators`. |
    | [`NativeEvaluator`](../../python/symrs/_native.py) | `NativeEvaluator(so_path, fn_name)`, `.load(so_path, fn_name)`; also returned by evaluator compilation | `.evaluate(points)` or `native(points)`; `.path`, `.function_name`, `.input_count`, `.output_count`, `.is_complex`. |
    | `FunctionDefinition` | `FunctionDefinition(symbol, params, body, inlining="auto")` | `.name`, `.params`, `.body`, `.inlining`; pass to `Expr.evaluator()` to supply custom symbolic functions. |
    | `InstructionProgram` | Returned by `Evaluator.get_instructions()` | `.constants`, `.input_count`, `.instructions`, `.output_count`, `.outputs`, `.sub_evaluators`, `.temporary_count`, `.variables`. |
    | `Instruction` | Returned in evaluator or program instructions | `.destination`, `.opcode`, `.operands`, `.value`. |
    | `SubEvaluator` | Returned in evaluator or program sub-evaluators | `.evaluator`, `.function`, `.tags`. |
    | `Float` | `Float(value, decimal_digits=16)` accepts a closed real expression or a number | `.decimal(digits=24)`, `.as_rational()`, `.decimal_digits`, `.numerator`, `.denominator`, arithmetic, `float(value)`. |
    | `ComplexFloat` | `ComplexFloat(value, decimal_digits=16, *, imag=None)` accepts a closed expression or a number | `.real`, `.imag` (both `Float`), `.decimal_digits`, arithmetic, `abs(value)`, `complex(value)`. |
    | `NumericalIntegrator` | `.continuous(dims, bins=64)`, `.discrete(bins)` (count of unit channels or iterable of integrators), `.unit()`, `.import_grid(data)` | `.with_seed(seed)` returns a seeded copy; `.sample(n_samples, seed=None)`, `.add_training_samples(samples, values)`, `.update(damping=1.5)`, `.merge(other)`, `.export_grid()`, `.integrate(integrand, n_iter=8, n_samples=10000, damping=1.5)`. |
    | `Sample` | Returned by `.sample()` and passed to integration callbacks | `.c` (continuous coordinates), `.d` (channel indices), `.weight` (inverse importance density). |
    | `IterationEstimate` | Returned by `.add_training_samples()` | `.avg`, `.err`, `.evaluations`. |
    | `VegasResult` | Returned by `.integrate()` | `.avg`, `.err`, `.chi_sq`, `.chi_sq_per_dof`, `.evaluations`. |

    ###### Module Functions

    | Function | Purpose |
    | --- | --- |
    | `symrs.evaluate_ball(expression, bindings=None, *, precision=128)` | Return a `RealBall` for an expression or `Polynomial` with symbol-to-`RealBall` bindings. |
    | `symrs.E(value)` | Construct or convert an expression. |
    | `symrs.eval_special(name, x, order=None)`, `symrs.eval_special_batch(name, points, order=None)` | Evaluate a real special function at one point or across a batch. |
    | `symrs.interop.parse_mathematica(text)`, `symrs.interop.to_mathematica(expr)`, `symrs.interop.to_mathml(expr)` | Parse the supported Mathematica syntax or render an expression. |
    | `symrs.sympy_bridge.from_sympy(expr)`, `symrs.sympy_bridge.to_sympy(expr)` | Convert supported structures between SymPy and SymRS. |

#### Rust API

Rust implementations live in `symrs` ([numerics](../../crates/symrs/src/math/numeric/mod.rs) and [expression I/O](../../crates/symrs/src/io/mod.rs)) and `symrs-algebra` ([high precision](../../crates/algebra/src/high_precision/mod.rs)). In Python, [`symrs.numerics`](../../python/symrs/numerics.py) exposes the evaluator, native shared-library loader, and integration classes, and [`symrs.sympy_bridge`](../../python/symrs/sympy_bridge.py) handles structural SymPy conversion.

??? info "Rust types and entry points"

    Import numeric types and functions from [`symrs::math`](../../crates/symrs/src/math/mod.rs)
    unless otherwise noted. The fixed-point types also come from
    [`symrs_algebra::high_precision`](../../crates/algebra/src/high_precision/mod.rs).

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
    | `evaluate_polynomial(&polynomial, precision, &bindings, limits)` | [`symrs_algebra::ball`](../../crates/algebra/src/ball/evaluator/polynomial.rs): enclose a sparse polynomial using `BallEvalLimits` and cached powers on a shared binary grid. |
    | `compile(&expression, variables)` | `symrs`: free-function counterpart to `ExprExt::compile`. |
    | `optimize_for_evaluation(&expression)`, `optimize_for_evaluation_with_variables(&expression, variables)` | `symrs::math`: lower to an `OptimizedProgram` in lexical or explicitly supplied symbol order, respectively. |
    | `generate_c_source(&expression)`, `generate_rust_source(&expression)` | `symrs::math`: emit checked evaluator source. |
    | `emit(&program, name, mode)`, `emit_with_policy(&program, name, mode, policy)` | [`symrs::math::numeric::eval_engine::codegen`](../../crates/symrs/src/math/numeric/eval_engine/codegen.rs): generate C99 for `NativeMode::Real` or `NativeMode::Complex`. `emit` uses `DomainCheckPolicy::Strict`; `emit_with_policy` also accepts `Runtime` and `Unchecked`. |
    | `emit_optimized_c(&program, function_name)`, `emit_optimized_rust(&program, function_name)` | `symrs::math`: emit scalar binary64 functions for an already optimized program. |
    | `eval_special_batch_f64(function, points)` | `symrs::math`: evaluate a `SpecialFunction` in input order; individual routines such as `eval_erf_f64(x)` also evaluate one point. |
    | `parse_expr_with(input, ParseOptions::mathematica())`, `to_mathematica(&expression)`, `to_mathml(&expression)` | `symrs::math`: parse or render symbolic expressions. |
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
- **Generation and precision:** [Rust codegen tests](../../crates/symrs/src/math/numeric/codegen.rs) check fixture equality, exact-guard rejection, and the subnormal counterexample motivating reciprocal-first powers. [Fixed-point tests](../../crates/algebra/src/high_precision/mod.rs) check ties-to-even and higher-precision references. [Python evaluator tests](../../python/tests/test_advanced_evaluator.py) check jet semantics, mpmath comparisons, native/interpreted parity, and loading a compiled `.so` in another process.
- **Integration and I/O:** [Rust VEGAS tests](../../crates/symrs/tests/vegas_monte_carlo.rs) cover seeded streams and integration; [Rust Mathematica/MathML tests](../../crates/symrs/tests/expr_io_mathematica.rs) cover guarded round trips and XML escaping. The [Python special numerics and VEGAS suite](../../python/tests/test_special_numerics_and_vegas.py) compares function values against SymPy and samples a Gaussian with a known integral. See also [Python Mathematica I/O](../../python/tests/test_mathematica_io.py) and [SymPy parity](../../python/tests/test_sympy_parity_bridges.py).
- **Benchmarks:** `cargo bench -p symrs-benches --bench eval_streaming` runs the [Rust streaming benchmark](../../benches/eval_streaming.rs) against scalar point loops and materialized batches. `python scripts/bench_native_evaluator.py` runs the [native comparison](../../scripts/bench_native_evaluator.py) against Python math, SymPy lambdify, and the Rust instruction evaluator, excluding compilation time.
- **Demos:** [Contour evaluation](../../demos/hep_contour_eval.py) uses complex native batches, high precision, and VEGAS; run from the project root with `python demos/hep_contour_eval.py --points 256 --vegas-samples 2000` for a reduced workload. The [demo notebook](../../demos/symrs_demo.ipynb) includes Mathematica I/O and numerical integration.

For generated sparse Jacobian and Hessian kernels, see [Sparse AD](sparse_ad.md).
For generated stochastic simulation kernels, see [Stochastic Calculus](../math/stochastic_calculus.md).

[Documentation Index](../index.md)