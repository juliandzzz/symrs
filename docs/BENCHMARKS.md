# SymRS Cleanroom Benchmark Ledger

All measurements below are reproducible from this MITNC-1.0 repository with zero proprietary dependencies. Benchmarks are organized into three parts:

1. **Part I — Python End-to-End Benchmarks (`symrs` vs SymPy & NumPy)**: `scripts/bench_sympy_vs_symrs.py` (4 categories) and `scripts/bench_native_evaluator.py`.
2. **Part II — Core Rust Kernel Benchmarks (`cargo bench`)**: standalone `[[bench]]` targets centralized in top-level `benches/` (`symrs-benches`), completely separated from `cargo test`, grouped by subsystem.
3. **Part III — External Industrial Oracle Audits & Soundness Verification**: differential testing against Z3 and FLINT, cross-domain semantic audits, and mutation testing.

Input construction and exact correctness verification run outside timed regions. SymPy's global cache is cleared before every timed SymPy call.

---

## Part I — Python End-to-End Benchmarks (`symrs` vs SymPy & NumPy)

```sh
python scripts/bench_sympy_vs_symrs.py
python scripts/bench_sympy_vs_symrs.py --category algebra   # algebra | calculus | batch_symbolic | numeric
python scripts/bench_native_evaluator.py
```

Median wall-clock times over 5 release runs (9 runs for `bench_native_evaluator.py`), Python 3.12, SymPy 1.14, every output verified symbolically or numerically against SymPy/Python `math`:

### 1.1 Symbolic Algebra & Linear Algebra

| Benchmark | SymPy | `symrs` | SymPy / `symrs` |
| :--- | ---: | ---: | ---: |
| Multivariate expansion `(x+y+z+1)^9` | 25.90 ms | 1.14 ms | **22.72×** |
| Polynomial GCD (`CompactPoly::gcd_zp64`) | 9.37 ms | 82.0 µs | **114.26×** |
| Polynomial factorization (univariate) | 4.42 ms | 135.7 µs | **32.57×** |
| Multivariate factorization (3-var) | 15.58 ms | 375.1 µs | **41.54×** |
| Symbolic `Matrix.inv` (4 cases, fraction-free adjugate) | 3.80 ms | 422.9 µs | **8.99×** |
| Symbolic `Matrix.rref` (4 cases) | 32.99 ms | 429.0 µs | **76.91×** |

### 1.2 Calculus & Integration

| Benchmark | SymPy | `symrs` | SymPy / `symrs` |
| :--- | ---: | ---: | ---: |
| Symbolic differentiation | 1.23 ms | 29.8 µs | **41.21×** |
| Taylor series (order 20) | 142.85 ms | 784.7 µs | **182.04×** |
| Batch integration (64 elementary, 339+7,426 RUBI Rayon GIL-free) | 2.545 s | 4.52 ms | **563.35×** |

### 1.3 Batch Symbolic Transformations (96 exprs, Rayon GIL-free vs cold serial SymPy)

| Benchmark | SymPy | `symrs` | SymPy / `symrs` |
| :--- | ---: | ---: | ---: |
| Batch differentiation (96 exprs) | 323.09 ms | 564.2 µs | **572.64×** |
| Batch expansion (96 exprs) | 350.68 ms | 4.98 ms | **70.41×** |
| Batch simplification (96 exprs) | 420.63 ms | 5.33 ms | **78.85×** |
| Batch factorization (96 exprs) | 173.05 ms | 1.88 ms | **91.85×** |

### 1.4 Numeric Evaluation (Compiled VM, Batch SIMD & AOT C99)

Per-point Python loops (`eval_f64` dict path and `eval_point` positional path) cross the PyO3 FFI boundary once per point and are shown alongside single-crossing batch evaluation (`eval_batch` / `Evaluator.evaluate` / `NativeEvaluator`), which amortizes Python overhead completely:

| Benchmark (`bench_sympy_vs_symrs.py --category numeric`) | SymPy | `symrs` | SymPy / `symrs` |
| :--- | ---: | ---: | ---: |
| Compiled scalar eval — `eval_f64` dict (2,000 pts) | 341.4 µs | 522.5 µs | 0.65× |
| Compiled scalar eval — `eval_point` positional (2,000 pts) | 384.0 µs | 385.5 µs | 1.00× |
| Compiled batch — nested analytic (2,000 pts) | 1.25 ms | 245.4 µs | **5.10×** |
| Compiled batch — nested analytic (20,000 pts, Rayon + L1/L2 blocked) | 13.00 ms | 1.22 ms | **10.64×** |
| Compiled batch — expanded `(x+y+z+1)^4` (2,000 pts) | 4.17 ms | 222.5 µs | **18.75×** |
| Compiled batch — expanded `(x+y+z+1)^4` (20,000 pts, Rayon + L1/L2 blocked) | 48.79 ms | 1.67 ms | **29.24×** |

Multi-output shared-CSE vector evaluation (`python scripts/bench_native_evaluator.py`, 20,000 points, 2 outputs, compilation excluded, exact IEEE-754 without `-ffast-math`):

| Backend | Median Time | vs Native C99 | vs SymPy NumPy |
| :--- | ---: | ---: | ---: |
| **`symrs` Native AOT C99 (`NativeEvaluator`)** | **414.6 µs** | 1.00× | **2.20× faster** |
| **`symrs` Rust IR batch (`Evaluator.evaluate`)** | **617.3 µs** | 1.49× | **1.48× faster** |
| SymPy `lambdify(..., "numpy", cse=True)` | 913.9 µs | 2.20× | 1.00× |
| Python `math` loop (CSE) | 16.37 ms | 39.50× | — |
| SymPy `lambdify(..., "math", cse=True)` | 17.44 ms | 42.06× | — |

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
| Fateman dense multiply `f*(f+1)` | `CompactPoly::mul` | **1.59 ms** | 495 × 495 terms, exact `Z[x,y,z,t]` |
| Monagan–Pearce sparse multiply `f*g` | `CompactPoly::mul` | **19.3 µs** | 462 × 6 terms |
| Sparse exact division `(f*g)/g` | `CompactPoly::div_exact` | **243.3 µs** | 792 / 6 terms |
| 4-var mixed quadratic GCD | `CompactPoly::gcd_zp64` | **20.9 µs** | 14 / 15 terms, certified `Zp64` Zippel |
| 24×24 coupled `Q(t)` sparse solve | `solve_sparse_rational_modular` | **1.10 ms** | vs exact rational direct 7.41 ms (**6.74×**) |
| 192×192 coupled `Q(t)` sparse solve (Rayon) | `solve_sparse_rational_modular` | **8.39 ms** | vs exact rational direct 61.08 ms (**7.28×**) |
| Univariate deg-24 factorization | Word-field C–Z + quadratic Hensel | **53.3 µs** | Certified over `Q` (3.60× faster vs 191 µs baseline) |
| 3-var multivariate factorization | Kronecker chart + quadratic Hensel | **200.3 µs** | Certified over `Q` (2.77× faster vs 555 µs baseline) |
| Gröbner basis (Lex, `Cyclic-4` / `Katsura-4`) | Certified modular-trace F4 + FGLM | **673.7 µs / 55.0 ms** | Exact verification over `Q` |

- **Higher-degree Gröbner scaling (`RAYON_NUM_THREADS=4`, release, verified over $\mathbb{Q}$ for both $\langle G\rangle \subseteq I$ and $I \subseteq \langle G\rangle$)**:
  - `Cyclic-4`: **0.855 ms** Lex / **0.379 ms** Grevlex · `Katsura-4`: **63.10 ms** Lex / **23.71 ms** Grevlex
  - `Cyclic-5`: **40.70 ms** Lex / **35.48 ms** Grevlex · `Katsura-5`: **2.725 s** Lex (FGLM) / **0.494 s** Grevlex
  - `Cyclic-6` (Grevlex): **11.483 s** (45 reduced basis polynomials)

### 2.2 Exact Lattice Reduction (`crates/crypto`)

```sh
cargo bench -p symrs-benches --bench lattice_lll
```

Exact certified integer LLL using an `f64` L² pre-reduction pass (`fp_lll`) followed by exact fraction-free Gram–Schmidt verification/polish (median of 5 batches of 25 random integer bases per rank, setup and `verify_lll` excluded from timing):

| Lattice Rank | Median per 25 Bases | Median per Basis | Speedup vs Pure `BigRational` GSO |
| ---: | ---: | ---: | ---: |
| 4 | **1.405 ms** | 56.2 µs | **~6.6×** |
| 6 | **4.589 ms** | 183.6 µs | **~9.9×** |
| 8 | **10.113 ms** | 404.5 µs | **~13.5×** |
| 12 | **31.162 ms** | 1.25 ms | **~22.6×** |
| 16 | **71.161 ms** | 2.85 ms | **~21.1×** |

### 2.3 Cache-Blocked Streaming & Single-Point Parallel VM (`crates/symrs`)

```sh
cargo bench -p symrs-benches --bench eval_streaming
```

- **L1/L2 point-blocked VM vs scalar VM (1 Rayon worker, 16,387 rows, median of 9, bit-exact)**:
  - Arithmetic 3,103 ops/point (`B=16`, 35 scratch slots): **291.71 ms → 66.45 ms** (**4.39×** batch; **68.10 ms** / **4.28×** L2-sized 976-pt streaming).
  - Transcendental shared DAG 3,873 ops/point, 242 scratch slots (`B=8`): **422.38 ms → 194.21 ms** (**2.17×** batch; **195.13 ms** / **2.16×** 928-pt streaming).
  - Register slot recycling: a 50,003-term sum evaluates with **1 scratch slot** (vs 50,003 SSA registers).
- **Single-point huge shared-CSE DAG parallelism (1 vs 4 Rayon workers, Shared Prelude + Parallel Regions + Epilogue, bit-exact)**:
  - Shared-CSE sum (147,460 primitive ops): **1,360.74 µs → 443.92 µs** (**3.07×**).
  - Rational amplitude `big_shared_sum / D`: **1,505.82 µs → 465.05 µs** (**3.24×**).

### 2.4 High-Energy Physics Laporta IBP, Cache & Multi-Loop Flows (`crates/hep`)

```sh
cargo bench -p symrs-benches --bench ibp_reduction
cargo bench -p symrs-benches --bench graph_ibp
```

| Topology | Parameters | Direct `RationalFunction` | Rayon Modular `Zp64` | Speedup vs Direct |
| :--- | :--- | ---: | ---: | ---: |
| 1-loop equal-mass bubble (28 ids, 2 masters) | $Q(d)$ | 2.18 ms | **2.28 ms** | 0.96× (tiny system) |
| 1-loop massless box, fixed scale (48 ids, 3 masters) | $Q(d)$ | 3.88 ms | **2.67 ms** | **1.45×** |
| 1-loop massless box, multiscale (80 ids, 3 masters) | $Q(d, t/s)$ | 18.62 ms | **4.70 ms** | **3.96×** |
| 2-loop massive kite (138 ids, 11 masters) | $Q(d)$ | 35.92 ms | **5.64 ms** | **6.37×** |
| 2-loop massless sunrise (372 ids, 1 master) | $Q(d)$ | 167.34 ms | **7.67 ms** | **21.80×** |

- **`IbpReductionCache` & symbolic recurrences (2 concurrent specialization directions × 3 targets)**: cold **65.22 ms** → warm **151.5 µs** (**430×**, 1 thread; zero warm Laporta leaves); 7-target tadpole cold **29.45 ms** → symbolic rule **7.14 ms** → warm **84.3 µs** (**349×**).
- **192/256-bit multiprecision DiffExp/AMFlow**: equal-mass bubble, massless 2-loop sunrise, and resonant log-Jordan systems certified to **`< 1e-45`** relative error.
- **Automated linear-reducibility & moving-letter fibration**: 3-loop $W_3$ period certified exactly as $6\zeta(3)$ in ~3 s; generic massless & two-mass kite periods certified to `< 1e-10`.

### 2.5 Rule-Based Integration Throughput & Static RUBI Dispatch (`crates/integrate`)

```sh
cargo bench -p symrs-benches --bench throughput
cargo bench -p symrs-benches --bench rubi_dispatch
```

- **100-integral textbook corpus (339-rule indexed fast core + 7,426-rule static MIT RUBI IR fallback across all 198 active files, median of 3 × 80 batches, verification & trace off; 1,188+ distinct integrals independently certified across all 9 chapters)**:
  - **Serial**: **3,385 integrals/s**
  - **Rayon (4 threads, deterministic order)**: **9,687 integrals/s** (**2.86×** parallel scaling)
- **100-integral historical MIT RUBI chapter corpus (median of 3 × 80 batches)**:
  - **Serial**: **775 integrals/s**
  - **Rayon (4 threads, deterministic order)**: **2,345 integrals/s** (**3.03×** parallel scaling)
- **Static `RubiDecisionTree` dispatch (7,426 active rules)**: **0.13 µs** to first candidate.

---

## Part III — External Industrial Oracle Audits & Soundness Verification

Differential fuzzing against external C/C++ industrial oracles (**Z3** and **FLINT** via `python-flint`) plus targeted mutation testing on shared core algebraic engines:

- **Historical Z3 `QF_NRA` SMT-NRA differential audit (516 cases, before the NLSAT backend in [Verification](cs/verification.md))**: 16 hand-crafted adversarial traps (tangent double roots, strict-vs-nonstrict boundary gaps, cubic cusps, vanishing leading coefficients, irrational sandwiches, Motzkin polynomial) + 500 randomized 1D/2D/3D nonlinear formulas (341 SAT, 172 UNSAT, 3 bounded `unknown`, 0 witness failures):
  - **Soundness Mismatches**: **0 / 516**
  - **Recorded speed vs Z3 C++ `nlsat`**: `1.46 s` vs `0.27 s` (~5.3×) on 300 2D/3D formulas; `8.94 s` vs `0.32 s` (~28×) on the 216-case mixed adversarial suite. These timings do not measure the current SymRS NLSAT backend.
- **Z3 Quantifier Elimination (`eliminate_quantifiers` & `decide_real_sentence`, 94 checks)**: **0 / 94 mismatches**.
- **FLINT (`python-flint`) differential audit & peer timing** *(snapshot recorded prior to the word-field/quadratic-Hensel factorization and `fp_lll` speedups in Part II)*:
  - **3-var `Polynomial.gcd` (60 cases incl. 64-bit coefficients & squared multiplicities)**: **0 mismatches**, `symrs = 4.83 ms` vs `FLINT = 4.02 ms` (**1.2×** of FLINT C).
  - **5-var degree-6 stress GCD**: exact match, `symrs = 0.05 ms` vs `FLINT = 0.03 ms` (**1.6×** of FLINT C).
  - **Univariate factorization (40 cases, deg ≤ 18 w/ multiplicities)**: **0 mismatches** (subsequently accelerated **3.6×** in Part II).
  - **3-var factorization (25 cases)**: **0 mismatches** (subsequently accelerated **2.8×** in Part II).
  - **Exact integer LLL (25 cases, dim 4–8)**: **0 unimodular mismatches** (subsequently accelerated **6.6×–13.5×** via `fp_lll` + fraction-free certification in Part II).
- **Lazard CAD + valuation lifting, Brown ordering & SMT-LIB `QF_NRA` corpus**:
  - Strict projection/cell reductions over Collins truncations on fixed `[x, y, z]`: hyperboloid `3→2` projected polys (`27→23` nonroot cells); depressed cubic `3→2` (`71→55` cells); Whitney & Cartan umbrellas lift the nullified origin cleanly via exact rational Taylor jets.
  - **47-problem offline SMT-LIB `QF_NRA` corpus** (25 SAT with certified witnesses + 22 UNSAT) + **120 adversarial degenerate queries** (Mignotte/Wilkinson close roots, cusps/tacnodes, non-well-oriented 3D strata): **0 mismatches** vs Z3 (re-verified 47/47 verdicts + 25/25 witnesses on Z3 4.13.3).
- **Small-prime adversarial & cross-domain semantic audits**:
  - `PrimePool` injection (`5..43`) across GCD, factoring, sparse modular solve & CRT/Wang: caught and fixed separated quotient shared-content PRS underfactoring, `u64` residue offset overflow, and small-field sampling.
  - CRNT minimal siphons + boundary steady-state CAD + 16 published literature networks (20 classes, 23 positive roots, 8 boundary witnesses) cross-checked against saturated ideals.
  - Control Routh opposite-parity GCD fix verified against **25,802 factored cases (deg 1–8)** with 0 disagreements + independent companion-matrix/Lyapunov/CARE validator.
  - Sparse AD compiled C99/Rust `f64` kernels audited against exact rational & 256-bit `HighPrecisionReal` (68 outputs each; robotics Jacobian/Hessian ≤ 5 ULP) + reciprocal-first negative integer power lowering fixing `(-2^348)^(-3)` subnormal underflow.
- **Mutation testing audit (4 adversarial faults injected & reverted)**:
  - Dropping CAD coefficient projection → **killed immediately** by existing tests.
  - Dropping CAD cross-curve resultant projection (`project_intersections`) → exposed a real test gap, now **killed immediately** by `cad_resultant_projection_captures_cross_curve_tangency_and_open_lens`.
  - Injecting unlucky small primes `{2, 3, 5, 7}` into `CompactPoly::gcd_zp64` → survived cleanly because `gcd_zp64` guards `bound == 0`, resets degree drops, and certifies every candidate by exact integer division.
  - Conflating strict `>` with non-strict `>=` in `symrs-verify` SMT-NRA → **killed immediately** (and reinforced with 2D tangent disk & quartic strict-boundary UNSAT tests).
