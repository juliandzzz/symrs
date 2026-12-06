# Kernel Representation & Design Rationale

This document records the core representation choices across `symrs-core`, `symrs-algebra`, and `symrs::math::numeric`.

## 1. Symbolic Expression DAG (`crates/core/src/expr/`)

- **Structure**: `Expr` wraps an immutable `Arc<Node>` with n-ary boxed child slices (`Add`, `Mul`, `Function`), exact `BigRational` constants, integer `Pow`, real rational `RationalPow`, canonical `DomainCondition` slices, a derived `conditions_free: bool` flag, and a lazy `OnceLock<u64>` structural hash.
- **Why immutable `Arc` DAG**: independent lifetimes across threads/APIs (including PyO3 wrappers), constant-time handle cloning, structural sharing of reused subtrees, and flat n-ary sums/products without binary nesting.
- **Tradeoff**: `Arc<Node>` is optimized for correctness, thread-safe sharing, and exact domain tracking rather than bulk polynomial arithmetic. High-throughput polynomial and linear-algebra workloads convert into specialized flat representations instead of operating term-by-term on `Expr`.

## 2. Dual Polynomial Representations (`crates/algebra/src/polynomial/`)

- **Ambient-ring `Polynomial` (`polynomial/mod.rs`)**: `BTreeMap<Monomial, BigRational>` over a declared sorted symbol set `Q[variables]`. Preserves explicit ambient-ring tags required by Gröbner bases, polynomial ideals, and exact symbolic conversion.
- **Flat integer `CompactPoly` (`polynomial/compact/`)**: contiguous sorted term storage over `Z[x_1, ..., x_n]` combining:
  - `SmallInt` (`small_int.rs`): inline `i64` fast path with automatic promotion/demotion to `BigInt`.
  - `PackedMonomial` (`monomial.rs`): 1-word (`u64`) and 2-word (`[u64; 2]`) bitfield exponents in lexicographic significance order with automatic `Wide(Box<[u32]>)` fallback.
  - Chained Johnson / Monagan–Pearce binary-heap multiplication and exact division (`compact/mod.rs`, `packed_heap.rs`).
  - Full-degree affine `Zp64` line images, Newton interpolation, multi-prime `crt_bigint` lifting, exact divisibility + degree certification, and sparse primitive PRS fallback (`gcd_image.rs`, `zippel_gcd.rs`, `exact_gcd.rs`).

## 3. Finite-Field, Modular Linear Algebra & Number-Field Extensions (`crates/algebra/src/{modular,linear,extension}/`)

- `Zp64` (`modular/zp64.rs`) performs overflow-safe `u128` modular arithmetic, batch Montgomery inversion (`batch_inv`), and deterministic 63-bit prime generation (`large_primes`).
- `reconstruction.rs` implements multi-prime `BigInt` CRT, Wang rational reconstruction (`reconstruct_rational`), and univariate Newton–EEA rational-function interpolation (`reconstruct_univariate_rational_zp64`) with independent holdout verification.
- `SparseMatrixZp64` (`linear/sparse_zp64.rs`) maintains column incidence sets for indexed Markowitz-style sparse RREF, solving, and nullspace computation; `linear/modular_solve.rs` lifts `Q` and `Q(t)` sparse systems through `Zp64` and certifies exact solutions directly against the original matrix.
- `extension/` implements simple algebraic extensions $K = \mathbb{Q}[\alpha]/\langle m(\alpha)\rangle$, primitive-element tower merging (`merge_extensions`), Trager exact factorization (`factor_over_extension`), and certified real/complex root boxes (`AlgebraicRoot`, `ComplexAlgebraicRoot`).

## 4. Optimized Numerical Evaluation & VEGAS+ (`crates/symrs/src/math/numeric/`)

- `eval_optimize/`: `OptimizedProgram` lowers pure `Expr` trees into a flat SSA register program via global hash-consed DAG CSE, constant folding, greedy multivariate Horner factoring, and shared squaring chains; evaluates positional points (`eval_point_f64`), columnar batches, and Rayon row batches, and lowers cleanly to SSA C99/Rust code (`codegen/`).
- `special_eval/`: cleanroom `f64` numerical kernels for Gamma/Digamma/PolyGamma, Zeta, Erf/Erfc/Erfi, Bessel $J/Y/I/K$, AGM complete elliptic $K/E$, and `Ei`/`Si`/`Ci`/Fresnel/`Li_2` with deterministic Rayon batch evaluation.
- `vegas/`: cleanroom VEGAS+ adaptive continuous + discrete multi-channel Monte Carlo integrator with deterministic per-chunk Rayon sampling and exact bit-for-bit grid export/import/merge.
