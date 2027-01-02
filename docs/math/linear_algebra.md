# Linear Algebra

Use an exact matrix when fractions or parameters are part of the problem, not rounding errors to eliminate. SymRS can row-reduce systems, factor matrices, and compute eigenvalues and matrix exponentials while retaining the conditions needed for symbolic results.

## Quick Start

Row reduction reports both the reduced matrix and the zero-based pivot columns. Here two pivots account for both input columns.

```pycon
>>> from symrs.algebra import Matrix
>>> reduced, pivots = Matrix([[0, 1], [1, 2], [3, 5]]).rref()
>>> pivots
(0, 1)
>>> reduced.to_list() == [[1, 0], [0, 1], [0, 0]]
True
```

$$
\begin{pmatrix}1&0\\0&1\\0&0\end{pmatrix}
$$

![Symbolic eigenvalues and Jordan form, with inverse and RREF benchmark comparisons](../assets/figures/linear_algebra.svg){ .domain-figure }

## Core Workflows

### Invert a symbolic matrix

For a triangular matrix, the inverse makes the parameter restriction visible. Use `.solve(rhs)` when you want a solution for a right-hand side rather than the inverse itself.

```pycon
>>> from symrs import S
>>> a = S("a")
>>> A = Matrix([[a, 1], [0, 2]])
>>> inverse = A.inverse()
>>> A**-1 == inverse
True
```

$$
A^{-1}=\begin{pmatrix}1/a&-1/(2a)\\0&1/2\end{pmatrix},\qquad a\ne 0.
$$

Use `I` for the imaginary unit. Elimination works over $\mathbb{Q}(i)$ and rational functions in the parameters, with $i^2=-1$ imposed **before** choosing each pivot. This matters when a complex matrix loses rank:

```pycon
>>> from symrs import I
>>> H = Matrix([[2, I], [-I, 2]])
>>> H @ H.inverse() == Matrix.identity(2)
True
>>> singular = Matrix([[I, 1], [-1, I]])
>>> singular.rank(), singular.nullspace() == [Matrix([[I], [1]])]
(1, True)
```

### Factor over the reals or integers

Use LU for elimination with row permutations, QR for orthogonal columns, and Cholesky for a symmetric positive-definite matrix. Use Smith form to diagonalize an integer matrix by invertible integer row and column transformations.

```pycon
>>> B = Matrix([[4, 2], [2, 2]])
>>> L, U, permutation = B.lu()
>>> Q, R = B.qr()
>>> C = B.cholesky()
>>> Us, D, Vs = B.smith_normal_form()
>>> rows = B.to_list()
>>> (L @ U).to_list() == [rows[i] for i in permutation]
True
>>> qr_product = [[entry.simplify() for entry in row] for row in (Q @ R).to_list()]
>>> qr_product == (C @ C.T).to_list() == B.to_list()
True
>>> (Us @ B @ Vs).to_list() == D.to_list() == [[2, 0], [0, 2]]
True
```

$$
P_{\rm row}B=LU,\qquad B=QR=CC^{\mathsf T},\qquad U_s B V_s=\operatorname{diag}(2,2).
$$

### Find eigenvalues and evolve a linear system

A repeated eigenvalue need not give a basis of eigenvectors. A Jordan block separates the scalar eigenvalue from a nilpotent part, which contributes a polynomial factor to the matrix exponential.

```pycon
>>> A = Matrix([[2, 1], [0, 2]])
>>> eigenvalues = A.eigenvalues()
>>> P, J = A.jordan_form()
>>> flow = A.exp("t")
>>> (A @ P).to_list() == (P @ J).to_list()
True
```

$$
\lambda=2\text{ (multiplicity 2)},\qquad J=\begin{pmatrix}2&1\\0&2\end{pmatrix},\qquad e^{tA}=e^{2t}\begin{pmatrix}1&t\\0&1\end{pmatrix}.
$$

<a id="python-api"></a>

## API at a Glance

| `symrs.algebra.Matrix` | Use it to… |
| --- | --- |
| `Matrix(rows)`, `.identity(size)`, `.diag(*values)`, `.zeros(rows, cols=None)`, `.from_sympy(source)` | Construct an exact rectangular matrix. |
| `.shape`, `.rows`, `.cols`, `.T`, `.to_list()` | Inspect entries or transpose the matrix. |
| `.simplify(assumptions=None, *, full=False)` | Simplify each entry under shared assumptions. Set `full=True` for a broader search. |
| `A**k` | Raise a square matrix to an integer power. For negative `k`, invert once and keep the nonsingularity conditions. |
| `.rank()`, `.nullspace()` | Compute generic rank or a basis of column vectors in increasing free-column order. |
| `.rref()`, `.solve(rhs)`, `.inverse()`, `.determinant()` | Reduce or solve a system, invert a nonsingular matrix, or compute a determinant. |
| `.lu()`, `.qr()`, `.cholesky()`, `.smith_normal_form()` | Factor over the appropriate domain. |
| `.eigenvalues(var=None)`, `.jordan_form()`, `.exp(param=None)` | Find exact eigenvalues with multiplicities, change to Jordan coordinates, or compute the flow. |

## Guarantees, Internals & Verification

??? info "Exact entries, domains, and decomposition contracts"

    - **Expression-valued matrices.** Entries are exact `Expr` values; the accepted fragment depends on the
      operation. Rational-function row reduction computes generic pivots, not a classification of all numerical
      specializations. The Rust `RrefResult::domain_conditions()` exposes source restrictions and sufficient
      pivot conditions. Python returns the guarded matrix and a pivot tuple, not a separate condition list.
      Do not treat a plain list of output entries as a certificate at parameter values where a pivot vanishes.

    Python matrices take rectangular rows of exact entries; the binding maps Rust matrix errors to `ValueError`.

    - `.rref()` returns `(reduced, pivots)`; `.lu()` returns `(L, U, permutation)` with $PA=LU$. The pivot and permutation tuples use zero-based indices, and row `i` of `L @ U` comes from row `permutation[i]` of the input.
    - `.qr()` returns exact thin real factors with $Q^\mathsf TQ=I$. Symbolic parameters are treated as real and normalization guards are retained. `.cholesky()` requires symmetric rational-function input with provably positive Schur pivots.
    - `.smith_normal_form()` requires integer entries and returns `(U, S, V)` with $UAV=S$, unimodular transforms, and positive nonzero diagonal entries in divisibility order.
    - `.jordan_form()` returns `(P, J)` with $AP=PJ$ and nonsingular $P$ on the retained domain. Rational matrices may use exact algebraic eigenvalues; other nondiagonal inputs require a split spectrum over the rational-function field.
    - `.exp(param=None)` computes $e^A$ or $e^{tA}$ for a fresh symbol; the symbol must be fresh in the domain conditions too. Nondiagonal input needs an exact spectrum, and possible root collisions can impose guards.

??? info "Rust entry points and sparse modular solves"

    [`symrs`](../../crates/symrs/src/lib.rs) owns the expression-valued matrix, and [`symrs-algebra`](../../crates/algebra/src/lib.rs) owns dense and sparse modular elimination. The Python facade is exported by [`symrs.algebra`](../../python/symrs/algebra.py).

    | Type | Constructors | Key Methods |
    | --- | --- | --- |
    | [`SymbolicExprMatrix`](../../crates/symrs/src/math/structures/symbolic_expr_matrix/mod.rs) | `SymbolicExprMatrix::from_rows(rows)`, `::from_triplets(...)`, `::identity(...)`, `::zeros(...)`; limit-aware variants are available. | `.shape()`, `.entry(row, column)`, `.domain_conditions()`, `.rref()`, `.rref_with_limits(limits)`, `.lu_decomposition()`, `.qr_decomposition()`, `.cholesky_decomposition()`, `.smith_normal_form_int()`, `.jordan_form()`, `.matrix_exp(parameter)`. |
    | `RrefResult` | Returned by `.rref()` or `.rref_with_limits(limits)`. | `.matrix()`, `.into_matrix()`, `.pivot_columns()`, `.rank()`, `.domain_conditions()`. |
    | `SymbolicMatrixLimits` | `SymbolicMatrixLimits::default()` or a struct literal. | Bounds limit-aware constructors and reduction. |
    | [`SparseMatrixZp64`](../../crates/algebra/src/linear/sparse_zp64.rs) | `SparseMatrixZp64::from_triplets(field, rows, columns, entries)` | `.shape()`, `.get(row, column)`, `.row(index)`, `.try_rref()`, `.try_structured_rref(pivot_rows, parallel)`, `.try_rank()`, `.solve(...)`, `.try_nullspace()`. |
    | [`SparseRationalFunctionMatrix`](../../crates/algebra/src/linear/sparse_matrix.rs) | `SparseRationalFunctionMatrix::from_triplets(rows, columns, entries)` | `.get(row, column)`; used by exact sparse modular solves. |
    | [`ModularSolveLimits`](../../crates/algebra/src/linear/modular_solve.rs) | `ModularSolveLimits::new(max_primes, max_total_degree)` | Bounds prime trials and total interpolation degree per coordinate (numerator plus denominator). |

    - **Dense rational, algebraic, and parametric matrices.** Rational rows are cleared of denominators independently.
      [`DenseMatrix<BigInt>`](../../crates/algebra/src/linear/dense_modular/mod.rs) uses a streaming scalar Dixon divisor
      with refined Hadamard bounds and parallel modular CRT for signed determinants, and single-minor Dixon lifting for RREF
      (a full-column-rank modular image certifies the identity block in one prime). Matrices with algebraic constants (`I`,
      exact radicals) share [`AlgebraicLift`](../../crates/algebra/src/extension/lift.rs) across determinant, characteristic
      polynomial, RREF, nullspace, and inverse; univariate and multivariate rational-function determinants use certified
      modular reconstruction.
    - **Sparse systems.** `SparseMatrixZp64` works over a prime field. Its triplet constructor sums duplicate
      entries in the field; `solve` sets free coordinates to zero. `solve_sparse_rational_modular` accepts one
      right-hand side. Constant and univariate inputs can be rectangular or rank deficient; multivariate
      reconstruction requires full column rank. It skips inadmissible primes and poles, interpolates and lifts
      compatible images, and checks $Ax=b$ by exact row identities. `Some(x)` certifies a solution, not uniqueness;
      `None` also covers unsupported input and exhausted search, not just inconsistency.
    - For low-nullity systems a regular modular image supplies an independent minor of order $r$.
      Each remaining column is expressed in those $r$ columns and verified in every original row.
      These identities prove the complementary rank bound; the free-coordinate identity block proves
      independence. An unsuccessful reconstruction is not a rank verdict.
      For a one-dimensional polynomial kernel, a unit coordinate that clears every denominator
      is preferred to an arbitrary rational-function normalization.
      A large symbolic pivot determinant can remain a matrix-level `symrs::math::matrix_nonsingular`
      condition instead of an expanded polynomial. Its first argument is the order of the square minor,
      followed by zero-based `(row, column, value)` triples; unlisted entries are zero.

    [`solve_sparse_rational_modular` and `solve_sparse_rational_modular_with_limits`](../../crates/algebra/src/linear/modular_solve.rs) return a certified solution when they succeed. `ModularSolveLimits::new(max_primes, max_total_degree)` bounds prime trials and total interpolation degree (numerator plus denominator) per coordinate.

??? info "Tests, benchmarks, and examples"

    - [Rust matrix tests](../../crates/symrs/tests/symbolic_matrix.rs) check generic pivot conditions and bounds. [Python decomposition tests](../../python/tests/test_matrix_vector_simplify.py) check factorization identities and unsupported inputs; [Python matrix tests](../../python/tests/test_matrix.py) include SymPy comparisons.
    - The [SymPy benchmark](../../scripts/bench_sympy_vs_symrs.py) checks inverse and RREF results, including exact entries and pivot columns, before timing. The speedups in the figure are measurements on four cases per operation, not general bounds; see the [benchmark methodology and results](../BENCHMARKS.md#11-symbolic-algebra-linear-algebra).
    - The [sparse solve integration test](../../crates/algebra/tests/modular_solve.rs) compares with direct exact elimination. The [small-prime audit](../../crates/algebra/tests/small_prime_adversarial.rs) exercises rank drops, bad denominators, and rejection of modular-only solutions. `cargo bench -p symrs-benches --bench sparse_modular` runs [modular versus direct IBP-style solves](../../benches/sparse_modular.rs).
    - The [SymRS notebook](../../demos/symrs_demo.ipynb) includes symbolic matrix examples.

[Documentation Index](../index.md)
