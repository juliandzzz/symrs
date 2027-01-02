# SymRS Cleanroom Benchmark Ledger

Parts I and II list the Python and Rust benchmark commands. Part III separates reproducible checks from historical audits whose drivers were not committed.

1. **Part I — Python End-to-End Benchmarks (`symrs` vs SymPy & NumPy)**: `scripts/bench_sympy_vs_symrs.py` (4 categories) and `scripts/bench_native_evaluator.py`.
2. **Part II — Core Rust Kernel Benchmarks (`cargo bench`)**: standalone `[[bench]]` targets centralized in top-level `benches/` (`symrs-benches`), completely separated from `cargo test`, grouped by subsystem.
3. **Part III — External Industrial Oracle Audits & Soundness Verification**: offline tests, differential checks, and historical Z3, FLINT, control, and mutation results.

`scripts/bench_sympy_vs_symrs.py` builds inputs and checks results outside timed regions. It clears SymPy’s global cache before **each timed inner call** in symbolic workloads, excluding the cache clear itself. The numeric workloads reuse compiled functions.

---

## Part I — Python End-to-End Benchmarks (`symrs` vs SymPy & NumPy)

```sh
python scripts/bench_sympy_vs_symrs.py
python scripts/bench_sympy_vs_symrs.py --category algebra   # algebra | calculus | batch_symbolic | numeric
python scripts/bench_native_evaluator.py
```

Median wall-clock times over 5 release runs (9 runs for `bench_native_evaluator.py`), Python 3.12, SymPy 1.14, Apple Silicon (`arm64`), with symbolic or numerical cross-checks against SymPy or Python `math`:

### 1.1 Symbolic Algebra & Linear Algebra

| Benchmark | SymPy | `symrs` | SymPy / `symrs` |
| :--- | ---: | ---: | ---: |
| Multivariate expansion `(x+y+z+1)^9` | 17.43 ms | 101.6 µs | **171.50×** |
| Polynomial GCD (`CompactPoly::gcd_zp64`) | 6.47 ms | 44.1 µs | **146.84×** |
| Polynomial factorization (univariate) | 2.89 ms | 91.3 µs | **31.63×** |
| Multivariate factorization (3-var, Wang/EEZ Hensel) | 10.04 ms | 319.8 µs | **31.38×** |
| Symbolic `Matrix.inverse` (4 cases, fraction-free adjugate + `AlgebraicLift`) | 3.59 ms | 180.0 µs | **19.95×** |
| Symbolic `Matrix.rref` (4 cases) | 28.77 ms | 143.4 µs | **200.59×** |

### 1.2 Calculus & Integration

| Benchmark | SymPy | `symrs` | SymPy / `symrs` |
| :--- | ---: | ---: | ---: |
| Symbolic differentiation | 3.03 ms | 13.1 µs | **231.67×** |
| Taylor series (order 20) | 100.15 ms | 845.3 µs | **118.48×** |
| Batch integration (64 elementary expressions, 0 special, Rayon, GIL released) | 1.817 s | 2.50 ms | **726.82×** |

All 64 expressions are solved through the certified differential-algebraic integration engine (`cert::integrate_formal` / `integrate_liouvillian`) with Rayon parallelism and GIL release. In an untimed pass the script differentiates both systems’ antiderivatives and compares each derivative with the integrand at $3/5$, $3/4$, and $7/8$ on the positive real chart; non-finite values or deviations fail the check.

### 1.3 Batch Symbolic Transformations (96 exprs, Rayon GIL-free vs cold serial SymPy)

| Benchmark | SymPy | `symrs` | SymPy / `symrs` |
| :--- | ---: | ---: | ---: |
| Batch differentiation (96 exprs) | 206.48 ms | 218.9 µs | **943.37×** |
| Batch expansion (96 exprs) | 225.66 ms | 781.4 µs | **288.79×** |
| Batch simplification (96 exprs) | 257.92 ms | 5.19 ms | **49.73×** |
| Batch factorization (96 exprs) | 108.39 ms | 1.25 ms | **86.45×** |

### 1.4 Numeric Evaluation (Compiled VM, Batch SIMD & AOT C99)

Per-point Python loops (`eval_f64` dict path and `eval_point` positional path) cross the PyO3 FFI boundary once per point and are shown alongside single-crossing batch evaluation (`eval_batch` / `Evaluator.evaluate` / `NativeEvaluator`), which spreads the call overhead across the batch:

| Benchmark (`bench_sympy_vs_symrs.py --category numeric`) | SymPy | `symrs` | SymPy / `symrs` |
| :--- | ---: | ---: | ---: |
| Compiled scalar eval — `eval_f64` dict (2,000 pts) | 318.3 µs | 461.0 µs | 0.69× |
| Compiled scalar eval — `eval_point` positional (2,000 pts) | 306.1 µs | 359.6 µs | 0.85× |
| Compiled batch — nested analytic (2,000 pts) | 953.5 µs | 107.1 µs | **8.90×** |
| Compiled batch — nested analytic (20,000 pts, Rayon + L1/L2 blocked) | 10.18 ms | 841.5 µs | **12.09×** |
| Compiled batch — expanded `(x+y+z+1)^4` (2,000 pts) | 3.69 ms | 116.5 µs | **31.68×** |
| Compiled batch — expanded `(x+y+z+1)^4` (20,000 pts, Rayon + L1/L2 blocked) | 36.61 ms | 804.3 µs | **45.52×** |

Multi-output shared-CSE vector evaluation (`python scripts/bench_native_evaluator.py`, 20,000 points, 2 outputs, compilation excluded, binary64 without `-ffast-math`):

| Backend | Median Time | vs Native C99 | vs SymPy NumPy |
| :--- | ---: | ---: | ---: |
| **`symrs` Rust IR batch (`Evaluator.evaluate`)** | **111.7 µs** | 0.79× | **1.75× faster** |
| **`symrs` Native AOT C99 (`NativeEvaluator`)** | **142.2 µs** | 1.00× | **1.38× faster** |
| SymPy `lambdify(..., "numpy", cse=True)` | 195.7 µs | 1.38× | 1.00× |
| Python `math` loop (CSE) | 12.97 ms | 91.23× | — |
| SymPy `lambdify(..., "math", cse=True)` | 13.09 ms | 92.02× | — |

---

## Part II — Core Rust Kernel Benchmarks (`cargo bench`)

### 2.1 Polynomials, Sparse Linear Algebra, Factorization & Gröbner (`crates/algebra`)

```sh
cargo bench -p symrs-benches --bench compact_poly
cargo bench -p symrs-benches --bench sparse_modular
cargo bench -p symrs-benches --bench factor_groebner
```

| Workload | Kernel | Median Time | Notes |
| :--- | :--- | ---: | :--- |
| Fateman dense multiply `f*(f+1)` | `CompactPoly::mul` | **245.6 µs** | 495 × 495 terms, exact `Z[x,y,z,t]` |
| Monagan–Pearce sparse multiply `f*g` | `CompactPoly::mul` | **15.8 µs** | 462 × 6 terms |
| Sparse exact division `(f*g)/g` | `CompactPoly::div_exact` | **20.5 µs** | 792 / 6 terms |
| 4-var mixed quadratic GCD | `CompactPoly::gcd_zp64` | **41.3 µs** | 14 / 15 terms, adaptive Brown+Zippel `Zp64` |
| 24×24 coupled `Q(t)` sparse solve | `solve_sparse_rational_modular` | **932.0 µs** | vs `matrix.solve` 2.94 ms (**3.15×**) |
| 192×192 coupled `Q(t)` sparse solve (Rayon) | `solve_sparse_rational_modular` | **7.17 ms** | vs `matrix.solve` 24.43 ms (**3.41×**) |
| Univariate deg-24 factorization | Word-field C–Z + quadratic Hensel | **76.3 µs** | Certified over `Q` |
| 3-var multivariate factorization | Wang/EEZ Hensel + tiny Kronecker chart | **297.3 µs** | Certified over `Q` |
| Gröbner basis (Lex, `Cyclic-4` / `Katsura-4`) | F4 (Grevlex) → Lex / F4 + modular `Zp64` FGLM | **137.7 µs / 14.02 ms** | Exact verification over `Q` (parametric CGS 81-fiber circle/line: **1.70 ms** vs **6.41 ms** direct F4, **3.76×**) |

The [benchmark](../benches/factor_groebner.rs) requests Lex output for both ideals. `Cyclic-4` contains the one-dimensional family $(t, 1/t, -t, -1/t)$ for $t \ne 0$. FGLM requires a zero-dimensional ideal, so it declines after the Grevlex computation and the solver computes Lex directly. `Katsura-4` admits FGLM conversion.

- **Higher-degree Gröbner scaling (`RAYON_NUM_THREADS=4`, release, `cargo test --release -p symrs-algebra --lib measure_groebner_kernels -- --ignored --nocapture --test-threads=1`, verified over $\mathbb{Q}$)**:
  - `Katsura-4`: **17.05 ms** Grevlex F4 + **3.54 ms** modular FGLM (**20.59 ms** total Lex vs prior 63.10 ms)
  - `Cyclic-5`: **10.95 ms** Grevlex F4 + **948.6 µs** modular FGLM (**11.90 ms** total Lex vs prior 40.70 ms); 24 isolated 166-bit trace replays scale **9.39 ms → 4.41 ms** (**2.13×** on 1 → 4 workers)
  - `Katsura-5`: **160.1 ms** Grevlex F4 + **66.9 ms** modular FGLM (**227.0 ms** total Lex vs prior **2.725 s** — **12.00×** faster)
  - Quotient-dimension FGLM scaling (`D=16 / 27 / 36`): **436 µs / 2.85 ms / 12.65 ms** (exact certified over $\mathbb{Q}$)
- **Prime-field SIMD/blocked linear algebra, batched Zippel images, and series scaling (`cargo test --release -p symrs-algebra --lib -- --ignored --nocapture --test-threads=1 vector_throughput gemm_scaling pluq_scaling series_scaling zippel_batch_timing`, idle Apple Silicon `arm64`)**:
  - `Zp64::vec_fma_mod` (65,536 elements): 63-bit prime **1.02 ms** vs **4.46 ms** scalar (**4.38×**); 50-bit prime **1.03 ms** vs **4.67 ms** (**4.55×**); 30-bit prime **1.49 ms** vs **2.32 ms** (**1.56×**)
  - Dense modular `512×512` GEMM (blocked Winograd): 62-bit prime **64.0 ms** vs **230.1 ms** naive (**3.59×**); 24-bit prime **41.0 ms** vs **124.6 ms** (**3.04×**)
  - Dense modular `512×512` PLUQ: 62-bit prime **27.3 ms** vs **74.6 ms** naive (**2.73×**); 24-bit prime **17.6 ms** vs **40.8 ms** (**2.32×**)
  - Batched Zippel `Zp64` image (`n = 257`, 63-bit prime): eval **675 µs** vs **28.99 ms** scalar (**42.93×**); interp **224 µs** vs **1.97 ms** (**8.78×**)
  - Truncated power series (`p = 10^9 + 7`, `n = 4096`): modular mul **2.44 ms** vs **9.53 ms** (**3.91×**), inv **3.62 ms** vs **10.86 ms** (**3.00×**), exp **4.42 ms** vs **10.94 ms** (**2.48×**), log **4.31 ms** vs **11.03 ms** (**2.56×**); `n = 2048` compose **73.7 ms** vs **218.4 ms** (**2.96×**)

### 2.2 Exact Lattice Reduction (`crates/cs/crypto`)

```sh
cargo bench -p symrs-benches --bench lattice_lll
```

Exact certified integer LLL using an `f64` L² pre-reduction pass (`fp_lll`) followed by exact fraction-free Gram–Schmidt verification/polish (median of 5 batches of 25 random integer bases per rank, setup and `verify_lll` excluded from timing):

| Lattice Rank | Median per 25 Bases | Median per Basis | Speedup vs Pure `BigRational` GSO |
| ---: | ---: | ---: | ---: |
| 4 | **1.117 ms** | 44.7 µs | **~8.3×** |
| 6 | **3.232 ms** | 129.3 µs | **~14.0×** |
| 8 | **7.109 ms** | 284.4 µs | **~19.2×** |
| 12 | **22.024 ms** | 881.0 µs | **~32.0×** |
| 16 | **51.449 ms** | 2.06 ms | **~29.2×** |

### 2.3 Cache-Blocked Streaming & Single-Point Parallel VM (`crates/symrs`)

```sh
cargo bench -p symrs-benches --bench eval_streaming
```

- **L1/L2 point-blocked VM vs scalar VM (1 Rayon worker, 16,387 rows, median of 9, bit-exact)**:
  - Arithmetic 3,103 ops/point (`B=16`, 35 scratch slots): **74.52 ms → 14.22 ms** (**5.24×** batch; **14.26 ms** / **5.22×** L2-sized 464-pt streaming).
  - Transcendental shared DAG 3,873 ops/point, 195 scratch slots (`B=8`): **153.33 ms → 60.05 ms** (**2.55×** batch; **60.51 ms** / **2.53×** 440-pt streaming).
  - Register slot recycling: a 50,003-term sum evaluates with **1 scratch slot** (vs 50,003 SSA registers).
- **Single-point huge shared-CSE DAG parallelism (1 vs 4 Rayon workers, Shared Prelude + Parallel Regions + Epilogue, bit-exact)**:
  - Shared-CSE sum (147,460 primitive ops): **1014.11 µs → 508.24 µs** (**2.00×**).
  - Rational amplitude `big_shared_sum / D`: **1002.55 µs → 478.34 µs** (**2.10×**).

### 2.4 High-Energy Physics Laporta IBP, Cache & Multi-Loop Flows (`crates/physics/hep`)

```sh
cargo bench -p symrs-benches --bench ibp_reduction
cargo bench -p symrs-benches --bench graph_ibp
```

The Rust benchmarks time reduction after system generation. [`ibp_reduction`](../benches/ibp_reduction.rs) covers the four fixed-kinematics cases; [`graph_ibp`](../benches/graph_ibp.rs) covers the multiscale box. The multivariate modular path checks independent finite-field probes rather than proving exact row-space equality. See [HEP certification](physics/hep.md).

| Topology | Parameters | Direct `RationalFunction` | Rayon Modular `Zp64` | Speedup vs Direct |
| :--- | :--- | ---: | ---: | ---: |
| 1-loop equal-mass bubble (16 ids, 2 masters) | $Q(d)$ | **521.1 µs** | 1.58 ms | 0.33× (tiny system) |
| 1-loop massless box, fixed scale (48 ids, 3 masters) | $Q(d)$ | **331.0 µs** | 1.31 ms | 0.25× (tiny system) |
| 1-loop massless box, multiscale (80 ids, 3 masters) | $Q(d, t/s)$ | **1.00 ms** | 1.58 ms (1t) / 1.92 ms (4t) | 0.63× / 0.52× (sparse direct 18.5× faster) |
| 2-loop massive kite (114 ids, 10 masters) | $Q(d)$ | **2.76 ms** | 2.91 ms | 0.95× |
| 2-loop massless sunrise (372 ids, 1 master) | $Q(d)$ | 8.47 ms | **3.95 ms** | **2.15×** |

- **`IbpReductionCache` & symbolic recurrences (2 concurrent specialization directions × 3 targets)**: cold **65.22 ms** → warm **151.5 µs** (**430×**, 1 thread; zero warm Laporta leaves); 7-target tadpole cold **29.45 ms** → symbolic rule **7.14 ms** → warm **84.3 µs** (**349×**).
- **192/256-bit multiprecision DiffExp/AMFlow**: equal-mass bubble, massless 2-loop sunrise, and resonant log-Jordan systems certified to **`< 1e-45`** relative error.
- **Automated linear-reducibility & moving-letter fibration**: 3-loop $W_3$ period certified exactly as $6\zeta(3)$ in ~3 s; generic massless & two-mass kite periods certified to `< 1e-10`.

### 2.5 Certified Differential-Algebraic Integration (`crates/symrs/src/math/integration/`)

```sh
cargo bench -p symrs-benches --bench throughput
cargo bench -p symrs-benches --bench integration_fast_path
```

Integration runs through the certified differential-algebraic engine in [`crates/symrs/src/math/integration/`](../crates/symrs/src/math/integration/), combining guarded differential towers, Risch/Liouvillian decision procedures, algebraic/radical reductions, formal derivative verification (`cert::integrate_formal`), and real-interval piecewise/improper certification (`integrate_interval`).

- **Batch elementary throughput (64 expressions, GIL-free Rayon via `scripts/bench_sympy_vs_symrs.py`)**: **2.79 ms** (**22,900+ integrals/s**, **641.09×** faster than SymPy `1.788 s`).
- **Scaly Dual-IR staged OCP kernels (`SYMRS_STAGE_NATIVE=3 SYMRS_STAGE_FLAT_NATIVE=1 mitts test -c -p symrs-sparse-ad stage::benchmarks::`)**: at horizon `N = 150`, mapped stage compilation cuts `cc -O3` build times by **45×–66×** (`78–108 ms` vs `4.1–7.1 s` flat unrolled) and reduces Hessian scalar instruction counts by **100×–127×** (`26–69` ops vs `3,304–8,263`), staying constant up to `N = 1,000,000` with `1.06–3.94 µs` native Hessian evaluation.

### 2.6 Horizontal Solvers: Sparse AD, Logic & Verification (`crates/compute/sparse-ad`, `crates/cs/logic`, `crates/cs/verify`)

```sh
cargo test --release -p symrs-sparse-ad --lib -- nlp::scaling nlp::symmetric --nocapture --test-threads=1
cargo test --release -p symrs-logic --test scaling -- --nocapture --test-threads=1
cargo test --release -p symrs-verify --lib -- sos::tests nlsat:: --nocapture --test-threads=1
```

| Workload | Kernel | Release Time | Notes |
| :--- | :--- | ---: | :--- |
| Active-bound chain NLP (`n = 40 / 160 / 512`, 8 Newton steps) | Constrained min-degree + symbolic-reuse symmetric $LDL^T$ | **58.8 µs / 238.1 µs / 772.9 µs** | Exact inertia detection, max KKT residual `9.28e-9`, strictly linear $O(n)$ scaling |
| Quartic multiple-shooting NLP (`n = 41 / 161 / 513`, 4 steps) | Symbolic-reuse symmetric $LDL^T$ | **25.0 µs / 91.5 µs / 300.0 µs** | Max KKT residual `4.28e-9` |
| Symmetric KKT linear solve (`512+512` / `513+257`, same CSC) | Reusable $1\times 1 / 2\times 2$ block $LDL^T$ vs retained LU | **38.3 µs / 27.2 µs** | vs 116.2 µs / 87.8 µs LU (**3.04× / 3.23×**) |
| 24-variable $\exists\forall\exists\forall$ QBF (`true` / `false`) | Indexed QBF with unit/polarity prop + projected memo | **634.8 µs / 1.53 ms** | Independent exact `QbfStrategy` replay verified (14.1 ms / 5.70 ms replay) |
| 126-rule Knuth–Bendix completion & depth-99 normalization | Ranked discrimination trie + leftmost-outermost tags | **2.53 ms / 323.0 µs** | Certified convergent & confluent under exact reduction order |
| TSSOS sparse quartic SOS & multi-conflict NLSAT suite (67 tests) | Chordal clique block decomposition + query-local NLSAT cache | **90 ms total** | Covers 6/8/10-var chain, banded, and Putinar constrained quartics with exact `SosCertificate` replay |

---

## Part III — External Industrial Oracle Audits & Soundness Verification

### 3.1 Checks you can reproduce

Run these from the repository root. The Rust tests work offline without Z3. The Python scripts need a built `symrs` extension; the Z3 check calls the `z3` executable on `PATH`, and the SymPy check uses SymPy and mpmath.

```sh
cargo test -p symrs-verify --test smtlib_qfnra_corpus
cargo test -p symrs --test real_geometry_adversarial
cargo test -p symrs --lib cad_resultant_projection_captures_cross_curve_tangency_and_open_lens
python scripts/verify_z3_qfnra.py
python scripts/diff_sympy_vs_symrs.py --fail-on-wrong
```

- **Offline SMT-LIB corpus.** The [Rust test](../crates/cs/verify/tests/smtlib_qfnra_corpus.rs) checks 47 `QF_NRA` problems (25 SAT, 22 UNSAT). It evaluates both the supplied SAT reference points and the solver’s own models and checks the algebraic coordinate certificates. The SMT-LIB dump contains the reference points, not the solver models. Z3 4.13.3 agreed on all 47 verdicts and accepted all 25 reference points.
- **Z3 replay.** The [Z3 verifier](../scripts/verify_z3_qfnra.py) compares all 47 verdicts and replays the **25 actual SymRS models** against the original assertions. It pins each real coordinate by its defining polynomial and isolating interval. It also checks six closed nonlinear real arithmetic sentences and two outer existential witnesses.
- **SymPy and mpmath.** The [differential script](../scripts/diff_sympy_vs_symrs.py) uses a fixed seed and reports unsupported and undecidable cases separately from disagreements.
- **Geometry regressions.** The [adversarial suite](../crates/symrs/tests/real_geometry_adversarial.rs) exercises close roots, cusps, tangencies, and degenerate fibers. A [CAD unit test](../crates/symrs/src/math/solving/real_geometry/tests.rs) checks the cross-curve resultant needed to distinguish a tangency from an open lens. These tests do not replay the historical Z3 sweeps.
- **Algebra and control.** The [small-prime tests](../crates/algebra/tests/small_prime_adversarial.rs) inject small primes into GCD, factorization, sparse solve, and reconstruction. The [control validator](../crates/engineering/control/tests/control_semantic_validator.rs) checks Routh counts against independent roots and Hurwitz minors, and tests Lyapunov and CARE residuals.
- **Reaction networks.** The [16-network corpus](../crates/bioscience/crnt/tests/crnt_literature_corpus.rs) and [boundary regressions](../crates/bioscience/crnt/tests/crnt_boundary.rs) check steady states against saturated ideals and separate sign and boundary tests (20 classes, 23 positive roots, 8 boundary witnesses).
- **Sparse AD.** The [native kernel audit](../crates/compute/sparse-ad/tests/sparse_ad_precision_audit.rs) compares C99 and Rust outputs with exact rationals or 256-bit `HighPrecisionReal` values. The recorded run checked 68 outputs per target; the sampled robotics Jacobian and Hessian differed by at most 5 ULP. This is not a uniform error bound.

### 3.2 Historical pre-release audits

These offline runs have **no committed drivers**. Their counts and timings describe earlier implementations, not a rerun of the checks above.

- **Z3 `QF_NRA` before [NLSAT](cs/verification.md):** 16 adversarial and 500 randomized formulas in one to three variables. Of 516 cases, SymRS decided 341 SAT and 172 UNSAT with **0 disagreements among 513 decisions** and no witness failures. Three cases hit the step bound and returned `unknown`.
    - **Recorded speed vs Z3 C++ `nlsat`**: `1.46 s` vs `0.27 s` (~5.3×) on 300 2D/3D formulas; `8.94 s` vs `0.32 s` (~28×) on the 216-case mixed adversarial suite. These timings do not measure the current SymRS NLSAT backend.
- **Additional Z3 geometry checks:** no disagreements were recorded on 120 degenerate queries involving close roots, cusps, tacnodes, and non-well-oriented 3D strata. These are separate from the 47 offline cases.
- **Z3 Quantifier Elimination (`eliminate_quantifiers` & `decide_real_sentence`, 94 checks)**: **0 / 94 mismatches**.
- **FLINT (`python-flint`) differential audit (151 cases) and timings** *(snapshot recorded prior to the word-field/quadratic-Hensel factorization and `fp_lll` speedups in Part II)*:
    - **3-var `Polynomial.gcd` (60 cases incl. 64-bit coefficients & squared multiplicities)**: **0 mismatches**, `symrs = 4.83 ms` vs `FLINT = 4.02 ms` (**1.2×** of FLINT C).
    - **5-var degree-6 stress GCD**: exact match, `symrs = 0.05 ms` vs `FLINT = 0.03 ms` (**1.6×** of FLINT C).
    - **Univariate factorization (40 cases, deg ≤ 18 w/ multiplicities)**: **0 mismatches** (subsequently accelerated **3.6×** in Part II).
    - **3-var factorization (25 cases)**: **0 mismatches** (subsequently accelerated **2.8×** in Part II).
    - **Exact integer LLL (25 cases, dim 4–8)**: **0 unimodular mismatches** (subsequently accelerated **6.6×–13.5×** via `fp_lll` + fraction-free certification in Part II).
- **Lazard CAD with valuation lifting and Brown ordering:** compared with Collins truncations in fixed `[x, y, z]` order, projected polynomial counts fell from 3 to 2 for the hyperboloid and depressed cubic. Nonroot cell counts fell from 27 to 23 and 71 to 55 respectively. Exact rational Taylor jets handled the nullified origin of the Whitney and Cartan umbrellas.
- **Routh:** the opposite-parity GCD fix agreed with the expected root counts in all **25,802 factored cases** of degrees 1–8.
- **Mutation testing:** four changes were injected and reverted.
    - Existing tests detected missing CAD coefficient projection.
    - Removing cross-curve resultant projection exposed a gap now covered by `cad_resultant_projection_captures_cross_curve_tangency_and_open_lens`.
    - Injecting `{2, 3, 5, 7}` into `CompactPoly::gcd_zp64` did not break the tests. The implementation guards `bound == 0`, resets on degree drops, and verifies candidates by exact division.
    - Tests detected replacing strict `>` by `>=` in SMT-NRA. Tangent-disk and quartic strict-boundary cases now reinforce that check.
