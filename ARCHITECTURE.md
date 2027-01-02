# SymRS Architecture & FR–DP Matrix

This document defines the pure virtual Cargo workspace topology (31 workspace crates + standalone `symrs-python`), the 2D horizontal/vertical crate ownership model, acyclic dependency layering, and the **FR–DP (Functional Requirement → Design Parameter) coupling matrix** for `SymRS` (`symrs`).

## 2D Workspace Topology (Acyclic Pure Virtual Workspace)

```text
symrs/ (MITNC-1.0-licensed)
├── Cargo.toml                     # Pure virtual [workspace] (31 library crates + benches/ + examples/; excludes crates/python)
├── pyproject.toml                 # Root maturin build config for Python package `symrs` (`symrs._symrs`)
├── crates/
│   ├── core/                      # DP1 (`symrs-core`): Expr DAG, exact Q, DomainCondition, SymbolRegistry, AC/seq/alt/opt matching, AlgebraicRewrite, Rayon Transformer
│   ├── algebra/                   # DP2 (`symrs-algebra`): Polynomial/CompactPoly, Zp64/PrimePool/CRT/Wang/Newton-EEA & sparse support-replay reconstruction, AlgebraicLift & Q(alpha) Trager factorization, F4+FGLM Groebner, commutative/noncommutative ideals, dense Dixon/modular LA & SparseMatrixZp64, certified ball arithmetic, high_precision, ntheory
│   ├── symrs/                     # DP3 (`symrs`): High-level math facade (domain reasoning, simplify, calculus/series/limits/transforms, solving/CAD/QE/SOS/Wu/ODE dsolve+Pfaffian/PDE/LP, summation/holonomic/q-hypergeom, OptimizedProgram/codegen/VEGAS+, AlgebraicLift+modular symbolic matrices, Lie/Clifford, Mathematica/MathML I/O)
│   │   ├── src/math/integration/  # DP4: Guarded normalization, differential towers, radical and Carlson primitives, interval certification
│   │   └── src/math/structures/   # DP10–11: units (physical dimensions) and tensor_ir (symbolic extents, Pareto contraction planner and AD)
│   ├── math/                      # Pure mathematics horizontal foundation (6 crates)
│   │   ├── tensor/                # `symrs-tensor`: Z2-graded Butler-Portugal canonicalization, Young projectors, Bianchi/Schouten, manifold IBP
│   │   ├── diffgeom/              # `symrs-diffgeom`: Charts, metrics, curvature, Cartan forms/frames, Petrov/NP, Killing/geodesics, ADM 3+1, metric variations
│   │   ├── stats/                 # `symrs-stats`: Symbolic probability laws, conjugate Bayes, entropy/KL/Fisher, factor-graph variable elimination
│   │   ├── sde/                   # `symrs-sde`: Ito/Stratonovich calculus, Fokker-Planck/Feynman-Kac PDEs, moment ODEs, Malliavin/BEL, kernel codegen
│   │   ├── ant/                   # `symrs-ant`: Number fields and ideals, p-adics, Galois, elliptic curves over Q, modular forms
│   │   └── topology/              # `symrs-topology`: Simplicial/CW complexes, persistence, Morse theory, fundamental groups, homological algebra
│   ├── compute/                   # Horizontal HPC & AD backbones (2 crates)
│   │   ├── sparse-ad/             # `symrs-sparse-ad`: Graph-colored sparse Jacobian/Hessian AD, forward ODE sensitivities, Pantelides/BLT/tearing DAE charts, KKT/multiple-shooting NLP, CSR Krylov (CG/GMRES), symplectic integrators, C99/Rust codegen
│   │   └── distributed/           # DP5 (`symrs-distributed`): Communicator (LocalCluster/TCP/MPI), SYMR frames + canonical wire::codecs, CheckpointStore, distributed_rayon_map, workloads::{symbolic,reasoning,modular,hep_flow,integrate,vegas}
│   ├── physics/                   # Vertical physics domains (9 crates)
│   │   ├── hep/                   # `symrs-hep`: Dirac gamma5, SU/SO/Sp color, spinor-helicity, UFO, RAMBO, PV/Baikov/Landau, modular Laporta IBP, hyperlog, AMFlow, sector
│   │   ├── quantum/               # `symrs-quantum`: Wick/second quantization, Wigner, JW/BK, Schrieffer-Wolff, CCSD, circuits/ZX, Lindblad/QEC, QKD/NPA-SDP/Tsirelson
│   │   ├── string/                # `symrs-string`: Worldsheet CFT/VOA OPE & BRST, KLT/CHY/MZV/MGF amplitudes, D=10/11 SUGRA, toric CY3/GV, anomalies, conformal bootstrap
│   │   ├── condmat/               # `symrs-condmat`: Seitz space/magnetic groups, k.p Hamiltonians, Bloch geometry/Chern/Wilson loops, Kubo/shift optics, BdG/Hubbard/MPS, intrinsic topological orders (fusion/K-matrix/MTC/Levin-Wen string-nets)
│   │   ├── gravity/               # `symrs-gravity`: Schwarzschild RWZ, Kerr Teukolsky/QNM/Love, Cartesian STF multipoles, PN/PM/EOB dynamics, FLRW/cosmological bootstrap/EFTofLSS
│   │   ├── qft/                   # `symrs-qft`: Molien-Weyl EFT Hilbert series & SMEFT, 4D N=1 superspace, N=2 Seiberg-Witten & Nekrasov instantons, Haar Weingarten & symbolic Lattice QCD
│   │   ├── statmech/              # `symrs-statmech`: Yang-Baxter, XXX/XXZ Bethe Ansatz, 2D Ising Onsager, perturbative RG, Jarzynski/Crooks/MSRJD, cubic EOS/activity/TPD/SLE thermodynamics
│   │   ├── continuum/             # `symrs-continuum`: Euler/NS/MHD/Grad-Shafranov fluids, cold/MHD/kinetic plasma, Lax/Miura/soliton/Painleve PDEs, crystal elasticity/Christoffel
│   │   └── amo-optics/            # `symrs-amo-optics`: Weyl/Moyal/Gaussian QO, Wigner-Eckart/Boys-OS, CCSD/VPT2/TST/molgraph quantum chemistry, VSH/Mie/Fresnel/Jones-Mueller/Zernike
│   ├── cs/                        # Horizontal reasoning backbones + vertical CS domains (5 crates)
│   │   ├── logic/                 # `symrs-logic` (backbone): Presburger Cooper QE, ACF QE, QBF, Craig interpolation, classical/intuitionistic/modal sequents & Kripke, rewriting/KB, lambda/HM/STLC, regex/weighted automata
│   │   ├── verify/                # `symrs-verify` (backbone): CDCL + NLSAT/CAD SMT-NRA, symrs-logic Presburger/Craig bridge, Hoare VCs, polynomial invariants, ranking functions, SOS/Putinar/Lyapunov
│   │   ├── tcs/                   # `symrs-tcs`: Recurrences/Akra-Bazzi/amortized/competitive, Boolean Fourier/complexity, VP-VNP/permanent/PIT algebraic complexity, proof complexity, spectral graph/Tutte/Lovasz theta, tensor spectral geometry and certificates
│   │   ├── crypto/                # `symrs-crypto`: LLL/BKZ/SVP/CVP lattices, Fq/Boolean Groebner, cyclotomic NTT, ECC/pairings/Velu, R1CS/QAP/PlonKish/AIR ZK audits, linear/RS codes
│   │   └── ml/                    # `symrs-ml`: Typed noncommutative matrix rewriting, Fréchet/tensor AD, Loewner & trace SOS, rational witnesses, Haar moments & K-FAC, muP/NTK/roofline, free probability/RMT, PEP/SOS optim, MDP/RLHF, causal ID/EIF, diffusion/OT, info geom, equivariance
│   ├── engineering/               # Vertical engineering domains (4 crates)
│   │   ├── mechanics/             # `symrs-mechanics`: Euler-Lagrange/Kane/RNE multibody robotics, SO(3)/SE(3) PoE/IK, multibody DAE facade delegating to `symrs-sparse-ad::dae`
│   │   ├── control/               # `symrs-control`: State space, Routh-Hurwitz, Lyapunov, exact LQR/CARE, feedback linearization, H-infinity Riccati, Hopf bifurcation
│   │   ├── dsp/                   # `symrs-dsp`: Causal sequences, Z-transform/inverse Z-transform, DigitalFilter, Jury stability
│   │   └── circuits/              # `symrs-circuits`: Laplace-domain Modified Nodal Analysis (MNA) netlists, SPICE import/export, Bode sensitivity
│   ├── bioscience/                # Vertical bioscience domains (2 crates)
│   │   ├── crnt/                  # `symrs-crnt`: Mass-action ODEs, Feinberg deficiency, Shinar-Feinberg/algebraic ACR, multistationarity/Hopf regions, Fenichel QSSA reduction, stoichiometry balancing
│   │   └── bio/                   # `symrs-bio`: Phylogenetics/Hadamard/F4, Kimura/coalescent, King-Altman/EFMs/CME, PK/PD identifiability/TMDD/dosing/allostery, NGM R0, Zimm-Bragg/RNA/WLC/neural
│   └── python/                    # `symrs-python` (standalone): PyO3 abi3 bindings in src/math/, src/compute/, and src/domains/{physics,cs,engineering,bioscience}/
├── benches/                       # `symrs-benches` (publish = false): all standalone Rust kernel benchmarks (harness = false)
├── examples/                      # `symrs-examples` (publish = false): standalone Rust examples (incl. optional MPI smoke)
├── python/symrs/                  # Ergonomic Python package, .pyi type stubs, and py.typed marker
├── docs/                          # 1:1 mirrored domain guides (math/, compute/, physics/, cs/, engineering/, bioscience/), live SVG figures, Zensical site
└── skills/symrs/                  # Installable AI user skill for SymPy -> symrs migration
```

## Dependency Layering (Strictly Acyclic DAG)

The arrows below point from a crate to its **direct** production workspace dependencies. Crates in the same layer have no dependency on one another.

```text
Layer 0  symrs-core
Layer 1  symrs-algebra                 -> symrs-core
Layer 2  symrs, ant, crypto, topology  -> core, algebra
Layer 3  condmat, dsp, hep, logic, qft, quantum
                                       -> core, algebra, symrs
         sparse-ad, stats              -> core, symrs
         diffgeom, sde, tensor         -> symrs
Layer 4  amo-optics                    -> core, algebra, symrs, quantum, sparse-ad, tensor
         circuits                      -> core, algebra, symrs, sparse-ad
         continuum, gravity            -> core, algebra, symrs, diffgeom
         mechanics                     -> symrs, sparse-ad
         statmech                      -> core, algebra, symrs, sde
         string                        -> core, algebra, symrs, diffgeom, hep, tensor
         verify                        -> core, algebra, symrs, logic
Layer 5  control                       -> symrs, sparse-ad, verify
         crnt                          -> core, algebra, symrs, sparse-ad, verify
         tcs                           -> core, algebra, symrs, verify
Layer 6  bio                           -> core, algebra, symrs, control, crnt, sde, sparse-ad, stats
         distributed                   -> core, algebra, symrs, hep, logic, sparse-ad, tcs, verify
         ml                            -> algebra, symrs, control, diffgeom, qft, quantum, sde, stats, verify
Layer 7  python (standalone)           -> 30 workspace crates (core is transitive)
```

Except for the `symrs` facade, unprefixed crate names in the graph omit `symrs-`. In particular, `symrs-ant` and `symrs-topology` reuse the algebra kernel without depending on the facade or on each other.

## FR–DP Coupling Matrix

| Functional Requirement (FR) | Design Parameter (DP) | Primary Owner |
| :--- | :--- | :--- |
| **FR1**: Canonical DAG expressions, exact domain guards, AC/conditional rewriting | **DP1**: `Expr`, `DomainCondition`, `SymbolRegistry`, `AlgebraicRewrite`, Rayon `Transformer` | `crates/core/` |
| **FR2**: Exact multivariate polynomials, modular GCD/factorization, F4/FGLM Gröbner bases, commutative/NC ideals | **DP2**: `Polynomial`, `CompactPoly`, `Zp64`/`PrimePool`, `SparseMatrixZp64`, `ideal/*` | `crates/algebra/` |
| **FR3**: Exact calculus, CAD/real QE/SOS/Wu/ODE/PDE solvers, holonomic summation, compiled SIMD & C99/Rust eval | **DP3**: `symrs::math/*`, `OptimizedProgram`, `VEGAS+`, `io/` | `crates/symrs/` |
| **FR4**: Distinguish locally certified primitives, proved elementary obstructions, and unsupported integrands | **DP4**: `structure::normalize`, `risch` differential towers and algebraic reductions, `cert::integrate_formal`, `integrate_interval` | `crates/symrs/src/math/integration/` |
| **FR5**: Organic multi-rank & node-local parallel scaling across symbolic, reasoning, modular, and physics sweeps | **DP5**: `Communicator` (Local/TCP/MPI), canonical `wire::codecs`, `distributed_rayon_map`, `workloads/*` | `crates/compute/distributed/` |
| **FR6**: Composable formal reasoning (integer Presburger QE, Craig interpolation, real SMT-NRA, SOS/Lyapunov, sequents, rewriting) | **DP6**: Acyclic `symrs-verify -> symrs-logic` bridge + CDCL/NLSAT/CAD/SOS | `crates/cs/{logic,verify}/` |
| **FR7**: Unified domain modeling across physics (9), CS (3), engineering (4), bioscience (2), and pure math (6) | **DP7**: 1:1 mirrored crates, domain guides, live SVG figures, and `symrs.*` Python facades | `crates/{math,physics,cs,engineering,bioscience}/`, `crates/python/` |
| **FR8**: Compute exact arithmetic and local invariants of number fields, rational curves and modular forms | **DP8**: Maximal orders and prime ideals, $p$-adic balls, certified Galois/elliptic algorithms, exact $q$-expansions | [`crates/math/ant/`](crates/math/ant/) |
| **FR9**: Compute exact invariants of finite complexes, including filtered and derived constructions | **DP9**: Cellular matrices, Smith normal form, field persistence reduction, acyclic matchings and homological complexes | [`crates/math/topology/`](crates/math/topology/) |
| **FR10**: Check [physical dimensions](docs/math/units.md) without annotating scalar DAG nodes | **DP10**: `DimensionEnv`, rational dimension constraints, Buckingham products and CODATA restoration | [`structures/units/`](crates/symrs/src/math/structures/units/) |
| **FR11**: Differentiate [tensor contractions](docs/math/tensor_ir.md) before fixing axis sizes | **DP11**: `DimExpr` shared with ML, `TensorExpr` and row-major `TensorBindings` | [`structures/tensor_ir/`](crates/symrs/src/math/structures/tensor_ir/) |

## Architectural Invariants & Quality Posture

1. **Zero grab-bag directories**: `crates/applications/`, `docs/applications/`, and `crates/python/src/applications/` are eliminated; every crate lives in its semantic family (`math/`, `compute/`, `physics/`, `cs/`, `engineering/`, `bioscience/`).
2. **Two explicit semantic modes**: Domain-Certified Mode (`Expr` + `DomainCondition`) fails closed on partial functions; Fast Algebraic Mode (`AlgebraicRewrite`, `symrs-algebra`, `Zp64` lifting) requires exact algebraic or post-hoc verification.
3. **Organic cross-engine composition**: `symrs-distributed` provides reusable codecs and `distributed_rayon_map` over `LocalCluster`/TCP/MPI for symbolic, reasoning, modular, HEP, integration, and VEGAS workloads; `symrs-verify` composes `symrs-logic` directly for Presburger QE and Craig interpolation.
4. **Domain Guide & Figure Parity**: Every vertical and mathematical domain ships a standardized user guide (`Quick Start` + runnable Python + LaTeX + live SVG figure generated by `docs/scripts/generate_domain_figures.py` + `Core Workflows`), `.pyi` stubs, and strict `zensical build --strict` validation (plus offline `symrs.api` index & `llms.txt`).
5. **Structural Quality (`deslop-please`)**: 0 `module-cycle`, 0 `tangle`, 0 `field-leak`, 0 `wide-directory`, 0 `long-file` diagnostics across all 31 workspace crates and standalone `crates/python` (zero `.deslop-please.allow` waivers), plus zero `tombi lint --error-on-warnings` issues.

## Orthogonal Capability Matrix ($M \times N$ Coverage)

To prevent $M \times N$ patch duplication and silent feature holes when adding an operation ($M$) or a coefficient domain, evaluation backend, or interface surface ($N$), every cross-product cell below is explicitly classified:

- **`✓`** — Unified through the named shared horizontal primitive and locked by cross-matrix tests.
- **`—`** — Intentional exclusion with an explicit mathematical or architectural rationale (not a forgotten hole).
- **`✗` / `→`** — Open gap (`✗`) or active consolidation track (`→`) to be closed before release (currently zero).

### Matrix A — Linear Algebra Operations ($M$) × Coefficient Domains ($N$)

Shared primitives: `symrs_algebra::linear::dense_modular` (Dixon RREF/det/solve/nullspace over $\mathbb{Z}$/$\mathbb{Q}$), `symrs_algebra::linear::charpoly` (metered sparse Berkowitz), `symrs_algebra::extension::AlgebraicLift` ($\mathbb{Q}(\alpha)$), `SparseRationalFunctionMatrix` / modular $\mathbb{Q}(t)$ interpolation, and `SymbolicExprMatrix` (`crates/symrs/src/math/structures/symbolic_expr_matrix/`).

| Operation ($M$) | $\mathbb{Q}$ (Dense/Rect Dixon) | $\mathbb{Q}(t)$ (Rational Func) | $\mathbb{Q}(\alpha)$ (`AlgebraicLift`) | Guarded `Expr` | Owning Primitive / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `determinant` | ✓ | ✓ | ✓ | ✓ | `dense_modular::determinant_rational`, modular $\mathbb{Q}(t)$, `FieldWork` (`AlgebraicLift`) |
| `adjugate` | ✓ | ✓ | ✓ | ✓ | Fraction-free / `FieldWork` (`AlgebraicLift`) |
| `charpoly` | ✓ | ✓ | ✓ | ✓ | Shared `algebra::linear::charpoly` metered sparse Berkowitz + modular $\mathbb{Q}(t)$ + `AlgebraicLift` |
| `rref` ($m \times n$) | ✓ | ✓ | ✓ | ✓ | `dense_modular::rref_rational` (Dixon) + `FieldWork` (`AlgebraicLift`) |
| `rank` ($m \times n$) | ✓ | ✓ | ✓ | ✓ | `dense_modular::rref_rational` fast path + moderate-density threshold + `FieldWork` |
| `solve` ($m \times n$) | ✓ | ✓ | ✓ | ✓ | `dense_modular::solve_rational` / augmented `rref_rational` + `FieldWork` (`AlgebraicLift`) |
| `nullspace` ($m \times n$) | ✓ | ✓ | ✓ | ✓ | `dense_modular::nullspace_rational` + modular kernel + `FieldWork` (`AlgebraicLift`) |
| `inverse` | ✓ | ✓ | ✓ | ✓ | `dense_modular::inverse_rational` + `FieldWork` (`AlgebraicLift`) |
| `lu` / `qr` / `cholesky` | ✓ | ✓ | ✓ | ✓ | Unified in `decompositions.rs` via `self.field_work` (`AlgebraicLift`) + guard lowering |
| `eigenvalues` / `eigenvectors` / `jordan` | ✓ | ✓ | ✓ | — | Lifted charpoly + `nullspace` over $\mathbb{Q}(\alpha)$; transcendental entries intentionally unsupported (`—`) |
| `svd` | ✓ | — | — | — | Intentionally exact rational-only (`—`): general symbolic singular values require nested radical towers |
| `smith_normal_form` | ✓ ($\mathbb{Z}$) | — | — | — | Intentionally PID $\mathbb{Z}$-only (`—`) via `integer_smith_form_with_limits` |

### Matrix B — Special Functions ($M$) × Evaluation & Exchange Backends ($N$)

Shared primitives: `crates/algebra/src/ball/` (`RealBall`, `ComplexBall`, `RealBallSpecialFunctions`, `BallSpecial`, `ball::evaluator`), `crates/symrs/src/math/special/` (`derivatives.rs`, `registry/builtin.rs`), `crates/symrs/src/math/numeric/eval_engine/` (`to_float`/`evalf`, `Evaluator` IR, `NativeEvaluator` C99), `crates/symrs/src/io/`, and `python/symrs/sympy_bridge.py`.

| Function Family ($M$) | `RealBall` Expr | `ComplexBall` Expr | `evalf` / `Float` (Arbitrary Prec) | `Evaluator` / C99 (`f64`) | `PyRealBall` / `PyComplexBall` | `sympy_bridge` | Mathematica I/O | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Elementary (`sin`..`acsch`, `exp`, `log`, `sqrt`) | ✓ | ✓ (core set) | ✓ | ✓ (core set) | ✓ | ✓ | ✓ | `ComplexBall` core set covers `exp`/`log`/`sqrt`/`abs`, trig/hyperbolics, and `atan` |
| `ProductLog` (Lambert $W$) | ✓ | ✓ | ✓ | — | ✓ (`eval` expr) | ✓ | ✓ | Adaptive certified ball in `evalf` + `BallSpecial` |
| `PolyLog` ($\mathrm{Li}_s(z)$) | ✓ | ✓ | ✓ | — | ✓ | ✓ | ✓ | Certified 384+ bit real/complex ball + adaptive `evalf` |
| `Gamma` / `LogGamma` | ✓ | ✓ | ✓ | — | ✓ | ✓ | ✓ | Adaptive certified ball in `evalf` + `gamma`/`ln_gamma` methods |
| `Zeta` ($\zeta(s)$) | ✓ | ✓ | ✓ | — | ✓ | ✓ | ✓ | Adaptive certified ball in `evalf` + `zeta` method |
| `EllipticK` / `EllipticE` | ✓ | ✓ | ✓ | — | ✓ | ✓ | ✓ | Both unary `EllipticK`/`EllipticE` and complete `EllipticF`/`EllipticE(Pi/2, k)` + `elliptic_integral_real_domain` guard |
| `BesselJ` | ✓ | ✓ | ✓ | ✓ (`f64`) | ✓ | ✓ | ✓ | High-prec ball in `evalf` + `bessel_j` method + `Evaluator` IR |
| `erf` / `Erfc` / `Erfi` | ✓ | ✓ | ✓ | — | ✓ | ✓ | ✓ | Shared `algebra::ball` kernel + `erf`/`erfc`/`erfi` methods + `sympy.erfi` round-trip |
| `Hypergeometric0F1`/`1F1`/`2F1`/`PFQ` | ✓ | ✓ | ✓ | — | — | ✓ | ✓ (`2F1`) | Certified ball eval via `BallSpecial` + `sympy.hyper` round-trip |
| `Airy*` / `Fresnel*` / `ExpIntegral*` / `SinIntegral`..`LogIntegral` / `digamma` / `trigamma` | — | — | `f64` | — | — | ✓ | ✓ | Intentionally `f64`-only (`—` for arbitrary-precision balls); full `sympy_bridge` round-trip locked |

### Matrix C — Polynomial, Ideal, Resultant & Solver Engines ($M$) × Coefficient Domains ($N$)

Shared primitives: `symrs_algebra::extension::AlgebraicLift`, `symrs_algebra::fields::CoefficientDomain`, `symrs_algebra::ideal` (F4/FGLM/ParametricIdeal), `symrs_algebra::curves::projective`, `symrs::math::simplify::field_bridge`, and `symrs::math::solving`.

| Engine ($M$) | $\mathbb{Q}$ | $\mathbb{Q}(t)$ | $\mathbb{Q}(\alpha)$ (`AlgebraicLift`) | $\mathbb{Z}_p$ | Python Surface | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `CompactPoly::gcd` / `Polynomial::gcd` | ✓ | ✓ | — | ✓ | ✓ | Multi-prime Brown+Zippel `Zp64` |
| `factor` (univariate & multivariate) | ✓ | ✓ (content) | ✓ (Trager) | ✓ | ✓ | `crates/algebra/src/factorization/` + `extension/` |
| `resultant` (Sylvester / subresultant) | ✓ | ✓ (`CoefficientDomain`) | — | ✓ | ✓ | `crates/algebra/src/parametric/subresultant.rs` |
| `macaulay_resultant` | ✓ | ✓ | ✓ | ✓ (mod-$p$ probe) | ✓ | `macaulay_resultant_exprs_with_limits` via `AlgebraicLift` wired in `crates/python/src/algebra/ntheory.rs` |
| `groebner_basis` / `eliminate` / `normal_form` | ✓ | ✓ (`ParametricIdeal`) | ✓ | ✓ (F4 trace) | ✓ | Coefficient-block product order + `AlgebraicLift` wired in `crates/python/src/math/commutative/` |
| `primary_decomposition` / `radical` / `syzygy` / `hilbert` | ✓ | ✓ (`ParametricIdeal`) | — | — | ✓ | Commutative algebra over $\mathbb{Q}$ and $\mathbb{Q}(t)$ |
| `solve_real_system` / `solve_set` | ✓ | ✓ (parametric) | ✓ | — | ✓ | `AlgebraicLift` + Galois conjugate exclusion wired in `crates/python/src/solvers/roots.rs` |
| `simplify` / `together` / `cancel` (`ExprFieldBridge`) | ✓ | ✓ | ✓ | — | ✓ | Constant radicals + `gaussian_i` via `AlgebraicLift` wired in `crates/python/src/algebra/rational_ops.rs` |
| `puiseux` curve expansion | ✓ | — | ✓ (`AlgebraicLift`) | — | ✓ | Algebraic centers unified on `AlgebraicLift` |

### Matrix D — Core Types ($M$) × Cross-Cutting Surfaces ($N$)

| Type ($M$) | Rust `prelude` | Python `#[pyclass]` + `.pyi` | Jupyter `_repr_*_` | `sympy_bridge` | `WireCodec` (`SYMR`) | Cooperative `check_cancelled` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Expr` | ✓ | ✓ | ✓ (bounded DAG) | ✓ | ✓ | ✓ |
| `Polynomial` / `CompactPoly` / `UniPolynomial` | ✓ | ✓ (`Poly`) | ✓ | ✓ (via `Expr`) | ✓ | ✓ |
| `RationalFunction` | ✓ | ✓ (via `Expr`) | ✓ | ✓ | ✓ | ✓ |
| `SymbolicExprMatrix` (`Matrix`) | ✓ | ✓ | ✓ | ✓ | — (via `Expr` vec) | ✓ |
| `PolynomialIdeal` (`Ideal`) | ✓ (`symrs-algebra`) | ✓ | ✓ | — | — (via `Polynomial` vec) | ✓ |
| `RealBall` / `ComplexBall` | ✓ (`symrs-algebra`) | ✓ | ✓ | — (interval type) | — | ✓ |
| `Float` (arbitrary-precision decimal) | — (Python wrapper) | ✓ | ✓ | ✓ | — | ✓ |
| `ProofWitness` (`symrs-verify`) | ✓ (`symrs-verify`) | ✓ | ✓ | — | ✓ (streaming) | ✓ |

### Matrix E — Calculus, Series, Limits, Integration, ODE, Summation & Verification ($M$) × Coefficient & Function Domains ($N$)

Shared primitives: `crates/symrs/src/math/special/derivatives.rs`, `crates/symrs/src/math/integration/cert/proof.rs`, `crates/symrs/src/math/analysis/laurent/symbolic.rs`, `crates/symrs/src/math/analysis/limits/{piecewise,complex}.rs`, and `crates/symrs/src/math/solving/real_geometry/{qe/affine.rs, polynomials.rs}`.

| Operation ($M$) | $\mathbb{Q}$ / $\mathbb{Q}(t)$ | $\mathbb{Q}(\alpha)$ / $\mathbb{Q}(i)$ | Registered Specials | Python Surface | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `diff` | ✓ | ✓ | ✓ | ✓ | Shares `special::derivatives::direct_partial_derivative` for `Airy*`, `EllipticK`, `Hypergeometric0F1`/`1F1`, and orthogonal polynomials |
| `integrate` / `integrate_formal` | ✓ | ✓ | ✓ (certified subset) | ✓ | `DiffCert` enables `gaussian_i` + complex ball `spot_check` for $\mathbb{Q}(i)$ primitives |
| `series` | ✓ | ✓ | ✓ (analytic subset) | ✓ | Rational fast path + `symbolic_taylor`/`laurent`/`puiseux_series_at` for symbolic, `pi`, and radical centers |
| `limit` / `piecewise_limit` / `complex_limit` | ✓ | ✓ (real/Gaussian ray) | ✓ (asymptotic subset) | ✓ | Real `limit()` unchanged; opt-in `piecewise_limit()` and `complex_limit()` exposed cleanly |
| `dsolve` (constant-coeff / linear ODE) | ✓ | — | — | ✓ | Intentionally rational-coefficient (`—` for general $\mathbb{Q}(\alpha)$): algebraic resonance/ordered embedding requires dedicated solver |
| `rsolve` (linear constant / rational) | ✓ | — | — | ✓ | Intentionally $\mathbb{Q}$ and $\mathbb{Q}(n)$ (`—` for general parameter fields); IC RREF shared |
| `sos` / `putinar` / `smt` (`symrs-verify`) | ✓ | ✓ (total-real Gaussian) | — | ✓ | Shared `real_geometry::real_polynomial` (total-real $\mathbb{Q}(i)$ reduction) + `real_geometry::affine` margin-LP UNSAT short-circuit (`control`, `crnt`, `verify`) |

### Matrix Maintenance Rule

Whenever a new horizontal primitive, coefficient domain, special-function kernel, or core type is added, update the corresponding row/column above and extend the matching cross-matrix test suite (`python/tests/test_mxn_orthogonality.py` and crate-level matrix/ball/ideal regressions). Every cell must be explicitly classified as `✓` or `—` (with rationale); silent `✗` holes are prohibited before release.
