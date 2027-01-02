# Sparse Automatic Differentiation

When each equation depends on only a few variables, most entries of its derivative matrix are zero. `symrs.sparse_ad` groups derivative directions that can be evaluated together and returns exact symbolic entries or standalone C99 and Rust evaluators. It also uses symbolic derivatives for local nonlinear optimization and fixed-step numerical integration.

## Quick Start

Differentiate the two outputs $xy$ and $yz$ with respect to $(x,y,z)$. Neither output depends on both $x$ and $z$, so those two columns can share a color and a directional seed. The compressed sparse row (CSR) pattern stores the start and end offsets for each row and the column index of each stored entry.

```pycon
>>> from symrs import E
>>> from symrs import sparse_ad as ad
>>> outputs, variables = ["x*y", "y*z"], ["x", "y", "z"]
>>> pattern = ad.jacobian_pattern(outputs, variables)
>>> pattern.shape, pattern.row_offsets, pattern.column_indices
((2, 3), [0, 2, 4], [0, 1, 1, 2])
>>> colors = ad.color_columns(pattern)
>>> assert colors[0] == colors[2] != colors[1]
>>> jacobian = ad.sparse_jacobian(outputs, variables)
>>> assert jacobian.values == [E("y"), E("x"), E("z"), E("y")]
```

$$
J=\begin{pmatrix}y&x&0\\0&z&y\end{pmatrix},\qquad
J\underbrace{\begin{pmatrix}1&0\\0&1\\1&0\end{pmatrix}}_{\text{two seed directions}}
=\begin{pmatrix}y&x\\y&z\end{pmatrix}.
$$

![Colored sparsity pattern and reduction in forward derivative passes for a tridiagonal Jacobian](../assets/figures/sparse_ad.svg){ .domain-figure }

*A tridiagonal Jacobian needs only three column colors as dimension grows. As in the example above, the pattern tells the decoder where each entry from the compressed columns belongs.*

## Core Workflows

### Recover a symmetric Hessian

For a scalar objective, use `sparse_hessian` to take second derivatives. Star coloring uses Hessian symmetry: an off-diagonal entry needs to be identifiable in the compressed data at only one of its two ends. Here $x$ and $z$ both interact with $y$ but do not interact with each other.

```pycon
>>> from symrs import E
>>> from symrs import sparse_ad as ad
>>> hessian = ad.sparse_hessian("x*y+y*z", ["x", "y", "z"])
>>> colors = ad.star_color_hessian(hessian.pattern)
>>> assert colors[0] == colors[2] != colors[1]
>>> assert hessian.pattern.row_offsets == [0, 1, 3, 4]
>>> assert hessian.pattern.column_indices == [1, 0, 2, 1]
>>> assert hessian.values == [E(1)] * 4
```

$$
\nabla^2(xy+yz)=\begin{pmatrix}0&1&0\\1&0&1\\0&1&0\end{pmatrix}.
$$

### Differentiate a constrained model

Minimize the quadratic cost $x^2+(y-x)^2$ subject to $x+y=3$ and $x\ge 1$. Supply the inequality as $1-x\le 0$. Assign multipliers to the equality and inequality to get a Karush–Kuhn–Tucker (KKT) residual, its Jacobian, and the Hessian of the Lagrangian in the decision variables alone.

```pycon
>>> from symrs import E
>>> from symrs import sparse_ad as ad
>>> problem = ad.NlpProblem(["x", "y"], "x**2+(y-x)**2", ["x+y-3"], ["1-x"])
>>> kkt = problem.kkt_system(["lam"], ["mu"])
>>> assert kkt.variables == ["x", "y", "lam", "mu"]
>>> assert [r.expand() for r in kkt.residuals] == [
...     E("4*x-2*y+lam-mu"), E("2*y-2*x+lam"), E("x+y-3"), E("mu-mu*x"),
... ]
>>> assert kkt.jacobian().pattern.shape == (4, 4)
>>> hessian = kkt.lagrangian_hessian()
>>> assert hessian.pattern.row_offsets == [0, 2, 4]
>>> assert hessian.values == [E(4), E(-2), E(-2), E(2)]
```

$$
r=\begin{pmatrix}
4x-2y+\lambda-\mu\\
2y-2x+\lambda\\
x+y-3\\
\mu(1-x)
\end{pmatrix},\qquad
\nabla^2_{x,y}L=\begin{pmatrix}4&-2\\-2&2\end{pmatrix}.
$$

This step constructs equations and derivatives; it does not solve them. When checking a candidate by hand, check primal feasibility and nonnegative inequality multipliers separately.

### Emit a standalone evaluator

For the output $a xy$, differentiate only in $x$ and $y$. The evaluator still needs the parameter $a$ because the stored derivatives depend on it. Pass every runtime input in the intended order, then choose compressed sparse row (CSR) or coordinate (COO) metadata; both preserve the same value order.

```pycon
>>> from symrs import E
>>> from symrs import sparse_ad as ad
>>> jacobian = ad.sparse_jacobian(["a*x*y"], ["x", "y"])
>>> assert jacobian.values == [E("a*y"), E("a*x")]
>>> inputs = ["x", "y", "a"]
>>> c99 = ad.generate_sparse_kernel(jacobian, inputs, "scaled_jac", storage="coo")
>>> rust = ad.generate_sparse_kernel(jacobian, inputs, "scaled_jac", language="rust")
>>> assert "symrs_sparse_scaled_jac_row_indices" in c99
>>> assert "int symrs_sparse_scaled_jac_batch(" in c99
>>> assert "pub mod symrs_sparse_scaled_jac" in rust and "pub fn batch(" in rust
```

$$
\bigl(\text{stored values}\bigr)=\bigl(a y,\;a x\bigr).
$$

### Differentiate overlapping stages

For the cost $p(x_0-x_1)^2+p(x_1-x_2)^2$, both stages contribute to the curvature at $x_1$. Bind each local variable to `(offset, stride)`: stage $k$ reads `offset + k * stride`. The first three slots are decisions; stride zero broadcasts the fixed parameter $p$.

```pycon
>>> from symrs import sparse_ad as ad
>>> stage = ad.StageMap(["x", "y", "p"], ["p*(x-y)**2"],
...                     [(0, 1), (1, 1), (3, 0)], stages=2, decisions=3)
>>> point = [1, 2, 4, 3]
>>> stage.compile().evaluate(point)
[3.0, 12.0]
>>> hessian = stage.hessian()
>>> plan = hessian.scatter_plan()
>>> plan.scatter(hessian.compile().evaluate(point))
[6.0, -6.0, -6.0, 12.0, -6.0, -6.0, 6.0]
```

The Scaly dual-IR design keeps the stage loop separate from scalar expressions. `StageMap` colors the local derivative once: `jacobian()` differentiates stacked outputs, while `hessian()` differentiates the sum of scalar costs. Only `scatter_plan()` builds the global CSR layout. Here it adds two contributions of 6 at the middle diagonal entry.

For values alone, `StageProgram.compile(variables, outputs, inputs, stages)` compiles one loop body. Its instruction count and scratch space stay fixed as the horizon grows. `evaluate` returns flat stage-major values; `emit_c` and `emit_rust` generate standalone source.

### Assemble a diffusion operator

On $[0,3]$, assemble $\int k v' u'\,dx$ with load $\int xv\,dx$, prescribed $u(0)=3$ and outward flux 1 at the right endpoint. In `WeakForm`, `0` denotes component zero and `(0, 0)` its derivative along axis zero.

```pycon
>>> from symrs import sparse_ad as ad
>>> mesh = ad.SimplexMesh([[0], [1], [3]], [[0, 1], [1, 2]])
>>> form = ad.WeakForm(1, [((0, 0), (0, 0), "k")], [(0, "x")])
>>> plan = ad.FemAssembly.compile(mesh, ["x"], form)
>>> plan.parameters
['k']
>>> system = plan.assemble([2], dirichlet=[(0, 3)], neumann=[([2], 0, 1)])
>>> system.pattern.row_offsets
[0, 1, 3, 5]
```

Reuse the plan for different coefficients in `plan.parameters` order. `LinearSystem.residual(state)` evaluates $Ju-b$ from the assembled CSR matrix and load vector. `SimplexMesh` accepts segments, triangles or tetrahedra; `order=2` adds one shared midpoint per edge.

### Solve a local nonlinear program

Pass an `NlpProblem` and an initial decision vector to `solve_nlp`. Express bounds as inequalities (for example, `1-x` for $x\ge 1$) and assign every non-decision symbol through `parameters`. The initial point can violate the constraints, but the model and its derivatives must evaluate there. Inspect both `solution.status` and `solution.residuals`; an unfinished iterate is not a solution certificate.

### Advance a compiled ODE by a fixed step

For a canonical Hamiltonian $H(q,p)=T(p)+V(q)$, compile the two terms with `SeparableHamiltonian.compile`. Use `step` or `integrate` with `method="stormer_verlet"` or `method="yoshida4"`, and use `energy(q, p)` to monitor energy drift, not to assume exact energy conservation. For a general first-order system, compile the right-hand side with `GaussLegendre4.compile`; supply `time_variable` if the right-hand side depends on time.

## API at a Glance

| `symrs.sparse_ad` entry point | Use it to… |
| --- | --- |
| `jacobian_pattern`, `SparsityPattern` | Infer or describe a structural pattern via shape, CSR row offsets, and column indices. |
| `color_columns`, `star_color_hessian` | Group Jacobian columns or Hessian vertices and return a color ID for each. |
| `sparse_jacobian`, `sparse_hessian`, `SparseMatrix` | Compute exact stored entries and inspect their pattern and values. |
| `NlpProblem(coordinates, objective, equalities, inequalities)`, `.kkt_system(equality_multipliers, inequality_multipliers)` | Assemble a symbolic `KktSystem` for optimality residuals and derivatives, including `constraint_jacobian()`. Constraint and multiplier lists default to empty. |
| `solve_nlp(problem, initial, *, parameters=None, options=None)`, `NlpOptions(*, tolerance=1e-8, max_iterations=200)` | Run the sparse primal–dual interior-point method and return an `NlpSolution` with final iterates, status, and `KktResiduals`. |
| `SeparableHamiltonian.compile(positions, momenta, kinetic, potential)` | Use `step(q, p, step, *, method="stormer_verlet")` or `integrate(q, p, step, steps, *, method="stormer_verlet")` to return the final `(q, p)`. |
| `GaussLegendre4.compile(state_variables, rhs, *, time_variable=None)` | Evaluate the RHS with `evaluate(time, state)` or take an implicit step with `step(time, state, step, *, absolute_tolerance=1e-12, relative_tolerance=1e-12, max_iterations=16)`. |
| `generate_sparse_kernel(matrix, coordinates, name, *, language="c99", storage="csr")`, `SparseMatrix.emit_kernel(variables, name, *, language="c99")` | Emit standalone C99 or Rust source; only the free function lets you choose COO instead of CSR. |
| `StageArray`, `StageMap`, `StageProgram` | Compile a local symbolic array over affine input windows. |
| `MappedDerivative`, `ScatterPlan` | Accumulate local derivatives into global CSR entries. |
| `SimplexMesh`, `WeakForm`, `FemAssembly`, `LinearSystem` | Assemble a Galerkin system with prescribed values and boundary fluxes. |
| `MpsLinearProgram`, `export_mps`, `parse_mps` | Exchange continuous linear minimization problems in MPS format. |
| `NlpProblem.compile_numeric`, `IpoptProblemAdapter`, `.scipy_jacobian_csr` | Compile derivative callbacks for `cyipopt` and expose a SciPy CSR Jacobian. |

See [Interoperability & External Solvers](interoperability.md#verification-and-optimization) for an MPS example and IPOPT callback conventions.

## Guarantees, Internals & Verification

??? info "Mathematical contracts and limitations"

    - **Sparse AD:** the Jacobian pattern is based on value dependence, not symbols present only in guards. Structural entries can simplify to zero. A column color shares one directional seed among columns that never collide in a row; Rust also exposes row compression. Star coloring of the symmetric Hessian pattern forbids bichromatic four-vertex paths, allowing an off-diagonal entry to be recovered directly at one endpoint and copied to its transpose. Both return exact expressions in CSR order.
    - **Karush–Kuhn–Tucker (KKT):** for minimizing $f(x)$ subject to $h(x)=0$, $g(x)\leq 0$, form $L=f+\lambda^\mathsf{T}h+\mu^\mathsf{T}g$ and residual $(\nabla_x L,h,\mu\odot g)$. The Jacobian uses unknown order $(x,\lambda,\mu)$; the Lagrangian Hessian uses only $x$. Check $g\leq 0$ and $\mu\geq 0$ separately; a zero residual does not establish feasibility or optimality.
    - **Numerical NLP:** uses binary64 with a sparse Newton system. `converged` means the infinity norms of stationarity, equality, slack equation, and complementarity residuals meet the requested tolerance. This neither proves a minimum nor certifies infeasibility if the solver stops early. Unsupported functions or domain predicates, missing parameter values, and nonfinite initial evaluation are errors, distinct from `iteration_limit`, `linear_solve_failed`, and `line_search_failed` statuses.
    - **Fixed-step integration:** Störmer–Verlet is second order; Yoshida’s fourth-order composition includes a negative substep. Both require the stated Hamiltonian separability and at most 1,024 canonical pairs. Gauss–Legendre uses a two-stage fourth-order method with a dense Newton solve (at most 256 states); it can fail on a singular Newton matrix or failure to meet the stage tolerance. Both integrators reject undeclared symbols and unsupported expressions or derivatives, including those with symbolic domain conditions. Substitute fixed parameter values before compiling.
    - **Trajectory transcription:** Rust `MultipleShooting` takes a supplied discrete transition per interval, anchors the initial state, and adds $x_{k+1}-F_k(x_k,u_k,p)=0$ as equality defects. It sums the stage and terminal costs, with primal ordering $(x_0,u_0,x_1,u_1,\dots)$. The resulting `NlpProblem` feeds the same KKT derivative pipeline; the builder does not integrate a continuous ODE.
    - **Emission:** standalone C99 and Rust evaluate in binary64, not exact arithmetic. CSR and COO metadata use the same value order. The emitter checks supported direct-denominator nonzero guards; it rejects unhandled symbolic guards (including compound or canceled denominators) rather than silently discarding them.

??? info "Rust APIs and resource limits"

    The [Python API](../../python/symrs/sparse_ad.py) accepts expression strings, `Expr`, integers, and rational `Fraction` values where scalars are required. Native algorithm errors are reported as `ValueError`. The Rust owner is [`symrs-sparse-ad`](../../crates/compute/sparse-ad/Cargo.toml), exposed by the [native Python bindings](../../crates/python/src/numerics/sparse_ad/mod.rs).

    Import types under `symrs_sparse_ad` from the indicated modules. Signatures are abbreviated; see the linked modules for types and error details.

    | Type | Constructors | Key Methods |
    | --- | --- | --- |
    | [`coloring`](../../crates/compute/sparse-ad/src/coloring.rs) · `SparsityPattern` | `SparsityPattern::from_csr(rows, cols, row_offsets, column_indices)` or from `jacobian_pattern` | `.rows()`, `.cols()`, `.row_offsets()`, `.column_indices()`, `.transpose()`, `.color_columns()`, `.star_color()`. |
    | `coloring::Coloring` | Returned by the coloring operations | `.colors()`, `.color_count()`. |
    | [`ad`](../../crates/compute/sparse-ad/src/ad/mod.rs) · `SparseMatrix` | From the sparse derivative functions or `KktSystem` derivative methods | `.pattern()`, `.values()`, `.emit_kernel(variables, name, language, storage)` → `SparseKernel`. |
    | [`kkt`](../../crates/compute/sparse-ad/src/kkt/mod.rs) · `NlpProblem` | `NlpProblem::new(variables, objective, equalities, inequalities)` or from `MultipleShooting::build` | `.variables()`, `.objective()`, `.equalities()`, `.inequalities()`, `.kkt(equality_multipliers, inequality_multipliers)`. |
    | `kkt::KktSystem` | From `NlpProblem::kkt` | `.variables()`, `.lagrangian()`, `.residual()`, `.inequalities()`, `.inequality_multipliers()`, `.jacobian()`, `.lagrangian_hessian()`. |
    | `kkt::ShootingStage` | `ShootingStage::new(controls, next_state, transition, cost)` | One supplied discrete transition and stage cost. |
    | `kkt::MultipleShooting` | `MultipleShooting::new(initial_state, initial_values, parameters)` | `.push_stage(stage)`, `.build(terminal_cost)` → `NlpProblem`. |
    | [`nlp`](../../crates/compute/sparse-ad/src/nlp/mod.rs) · `NlpOptions`, `NlpSolution`, `NlpStatus` | From `nlp::solve(problem, initial, parameters, options)` | Inspect `status` and the four unperturbed `KktResiduals` norms; `parameters` is a `BTreeMap<Symbol, f64>`. |
    | [`integrator`](../../crates/compute/sparse-ad/src/integrator/mod.rs) · `SeparableHamiltonian`, `GaussLegendre4` | `SeparableHamiltonian::compile(positions, momenta, kinetic, potential)`, `GaussLegendre4::compile(state_variables, time_variable, rhs)` | Rust passes `SymplecticMethod` first to the Hamiltonian `step`, or `NewtonOptions` last to the Gauss–Legendre `step`. Repeated Hamiltonian stepping via `integrate` is a Python convenience. |
    | [`stage`](../../crates/compute/sparse-ad/src/stage/mod.rs) · `StageMap` | `StageMap::new(variables, outputs, inputs, stages, decisions)` | `.compile()`, `.jacobian()`, `.hessian()`. |
    | [`assembly`](../../crates/compute/sparse-ad/src/assembly/mod.rs) · `FemAssembly` | `FemAssembly::compile` | `.kernel()`, `.parameters()`, `.assemble()`. |
    | [`kernel`](../../crates/compute/sparse-ad/src/kernel/mod.rs) · `SparseKernel` | From `SparseMatrix::emit_kernel` or `generate_sparse_kernel` | `.namespace()`, `.source()`. |
    | `kernel::KernelLanguage` | `C99`, `Rust` | Output language. |
    | `kernel::SparseStorage` | `Csr`, `Coo` | Output metadata format; both preserve CSR value order. |
    | [`sensitivity`](../../crates/compute/sparse-ad/src/sensitivity.rs) · `ForwardSensitivitySystem` | `ForwardSensitivitySystem::derive(rhs, states, parameters, sensitivities)` | Arbitrary-dimension tangent ODEs $S' = J_x S + J_\theta$ with `.emit_kernel(...)`. |
    | [`dae`](../../crates/compute/sparse-ad/src/dae/mod.rs) · `DaeSystem`, `IndexOneDae` | `DaeSystem::new(...)`, `pantelides_reduce(...)` | Structural Pantelides index reduction, BLT/tearing, and point-dependent index-1 charts (re-exported by `symrs-mechanics`). |
    | [`krylov`](../../crates/compute/sparse-ad/src/krylov.rs) · `conjugate_gradient`, `gmres` | Operate on `assembly::LinearSystem` | Floating-point CSR preconditioned CG (Jacobi) and restarted GMRES with residual and breakdown status. |

    | Function | Module & Purpose |
    | --- | --- |
    | `color_columns(pattern)` | `coloring` · Equivalent to `pattern.color_columns()`. |
    | `color_rows(pattern)` | `coloring` · Color conflicting Jacobian rows. |
    | `star_color_hessian(pattern)` | `coloring` · Equivalent to `pattern.star_color()`. |
    | `jacobian_pattern(equations, variables)` | `ad` · Find structural Jacobian nonzeros. |
    | `sparse_jacobian(equations, variables)` | `ad` · Compute the exact sparse Jacobian with column compression. |
    | `sparse_jacobian_by_rows(equations, variables)` | `ad` · Compute the exact sparse Jacobian with row compression. |
    | `sparse_hessian(objective, variables)` | `ad` · Compute the exact sparse Hessian via star coloring. |
    | `generate_sparse_kernel(matrix, variables, name, language, storage)` | `kernel` · Equivalent to `matrix.emit_kernel(variables, name, language, storage)`. |

    - **Types and paths:** use `symrs::{Expr, Symbol}` for scalar and symbol inputs.
    - **Bounds & `*Limits`:** `SparseAdLimits` and `KernelLimits` default to `unbounded()`. Sparse dimensions and entry counts must fit the CSR index and offset buffers. KKT limits the total primal and dual dimension to 4,096.
    - **Rust errors:** the sparse modules return `SparsityError`, `WorkLimit` or `StarColoringError`, `SparseAdError`, `KktError`, `KernelError`, `NlpError`, and `IntegratorError` at their respective boundaries.

??? info "Generated kernel calling convention"

    - Use a name suffix of at most 48 ASCII characters that starts with a lowercase letter and otherwise contains lowercase letters, digits, or underscores.
    - **Run a generated kernel:** supply every symbol required by the stored values in the declared input order, including parameters. `symrs_sparse_<name>` is the Rust module or the C99 prefix. Rust exposes `values(input, output)` and `batch(input, points, output)`; C99 exposes `_values(input, input_len, output, output_len)` and `_batch(input, input_len, points, output, output_len)` on that prefix. Batch buffers are variable-major for inputs and entry-major for outputs (`input[var*points + point]`, `output[entry*points + point]`). Check the Rust runtime error or C status (`0` means success); output can be partially written on error.

??? info "Verification, precision audit, and demo"

    Run from the repository root with the Python package installed. The native audit also requires `cc` and `rustc` on `PATH`.

    ```sh
    cargo test -p symrs-sparse-ad --lib
    cargo test -p symrs-sparse-ad --test sparse_ad_precision_audit -- --nocapture
    cargo test -p symrs --lib negative_power_lowers_reciprocal_first_and_small_c_powers_avoid_pow
    .venv/bin/python -B -m pytest -p no:cacheprovider python/tests/test_sparse_ad.py python/tests/test_stage_kernels.py -q
    .venv/bin/python -B demos/engineering_bio_verify.py
    ```

    - The [native audit](../../crates/compute/sparse-ad/tests/sparse_ad_precision_audit.rs) compiles both targets and compares outputs at binary64 sample points with dense symbolic derivatives, using exact rationals when possible and a 256-bit `HighPrecisionReal` oracle otherwise. The [benchmark notes](../BENCHMARKS.md#part-iii-external-industrial-oracle-audits-soundness-verification) report 68 outputs per target and at most 5 ULP for the sampled robotics Jacobian and Hessian. This is not a uniform error bound: the audit separately measures cancellation in `cos(a)-1` (including loss to zero) and near-pole division.
    - A [codegen regression](../../crates/symrs/src/math/numeric/codegen.rs) checks reciprocal-first lowering of negative integer powers against the subnormal result for $(-2^{348})^{-3}$.
    - The [Python tests](../../python/tests/test_sparse_ad.py) cover coloring, sparse entries, KKT, and both generators. The [engineering demo](../../demos/engineering_bio_verify.py) reports Hessian colors and emitted C99 source bytes. The crate has no dedicated Cargo benchmark target; the audit figures measure correctness and precision, not throughput.
    - The [NLP](../../crates/compute/sparse-ad/tests/nlp.rs), [Hamiltonian](../../crates/compute/sparse-ad/tests/integrator.rs), [stiff ODE](../../crates/compute/sparse-ad/tests/integrator_stiff.rs), and [Python control/NLP](../../python/tests/test_dom_control_nlp.py) regressions cover constrained solves and both integration APIs.

[Documentation Index](../index.md)
