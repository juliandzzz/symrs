# SymRS (`symrs`) — Fast, MIT-Licensed Rust Computer Algebra System

`SymRS` (`symrs`) is a cleanroom, MIT-licensed computer algebra system built as a **32-crate Rust workspace** with first-class Python bindings and Jupyter Notebook rich display. It pairs a high-performance exact symbolic kernel (**F4 Gröbner bases**, **Lazard CAD**, **7,426 offline-compiled MIT RUBI integration rules**, **L1/L2 streaming SIMD & AOT C99/Rust codegen**, and **4-layer binomial-tree / native MPI + Rayon HPC**) with **horizontal reasoning backbones** (`symrs-logic`, `symrs-verify`, `symrs-sparse-ad`, `symrs-distributed`) and **vertical domains across Physics (9), Computer Science (3), Engineering (4), and Bioscience (2)**.

## Why SymRS?

- **10×–570× faster than SymPy on core symbolic & batch workloads**: built on packed integer polynomials (`CompactPoly`), 64-bit finite-field CRT/Wang reconstruction (`Zp64`), zero-copy binary RUBI decision trees, cache-blocked SIMD evaluation, GIL-free Rayon parallelism, and tree/native-MPI collectives.
- **Soundness first, verified against industrial oracles**: expressions track partial-function `DomainCondition`s automatically; fast algebraic and modular modes certify every candidate over $\mathbb{Q}$ or $\mathbb{Z}$ and are audited against **Z3** (`QF_NRA`/`QE`, 0 mismatches), **FLINT** (GCD/factorization/LLL, 0 mismatches), tiny-prime adversarial pools, and independent domain validators.
- **First-class Jupyter Notebook & human ergonomics**: `symrs.init_printing()` container LaTeX rendering, **native LaTeX/HTML/SVG rich display** (Gentzen proof trees, step-by-step RUBI traces, inline SVG automata, quantum circuits, ZX diagrams, CRNT graphs, causal ADMGs, Feynman diagrams), vectorized `lambdify()` + `symrs.plotting`, and PEP 562 lazy submodule loading.
- **Drop-in interop & permissive MIT license**: bidirectional SymPy conversion (`from_sympy`/`to_sympy`), Mathematica parser/formatter, LaTeX, Presentation MathML, and external solver bridges (`symrs.interop`) — with zero proprietary or GPL dependencies.

## 2D System Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────────┐
│ Delivery & UX       │ Python `symrs` (PyO3 abi3, lazy PEP 562, rich display)     │
│                     │ Jupyter `init_printing` · `pprint` · `lambdify` · `plot`   │
├─────────────────────┼────────────────────────────────────────────────────────────┤
│ Vertical Domains    │ Physics (9): HEP · Quantum · String · CondMat · Gravity ·  │
│ (18 Crates)         │   QFT · StatMech · Continuum · AMO/Optics (+ GR/DiffGeom)  │
│                     │ CS (3 vertical): TCS · Cryptography · ML Theory            │
│                     │ Engineering (4): Mechanics/DAE · Control · DSP · Circuits  │
│                     │ Bioscience (2): CRNT · Mathematical Biology                │
├─────────────────────┼────────────────────────────────────────────────────────────┤
│ Horizontal          │ Distributed HPC (`symrs-distributed`): O(log P) tree &     │
│ Backbones           │   native MPI collectives · WireCodec · map-reduce · race   │
│ (4 Crates)          │ Formal Reasoning (`symrs-logic` + `symrs-verify`):         │
│                     │   Presburger/ACF QE · Craig · Sequents · SMT-NRA · SOS     │
│                     │ Sparse AD & NLP (`symrs-sparse-ad`): Colored J/H · KKT     │
├─────────────────────┼────────────────────────────────────────────────────────────┤
│ Kernel & Pure Math  │ Expr DAG · DomainCondition · CompactPoly · Zp64 · F4+FGLM  │
│ (10 Crates)         │ Lazard CAD · 7,426 Binary RUBI · Holonomic · ODE/PDE       │
│                     │ Tensor · DiffGeom · Stats · SDE · Number Theory · Topology  │
└──────────────────────────────────────────────────────────────────────────────────┘
```

## Installation

### Python (`symrs`)

Prebuilt `abi3` wheels (Python ≥ 3.9, no Rust toolchain needed) for Linux (`x86_64`, `aarch64`), macOS (`arm64`, `x86_64`), and Windows (`x64`) are published on [GitHub Releases](https://github.com/juliandzzz/symrs/releases) — download the matching `.whl` and install with `pip install symrs-*.whl` (note: public PyPI `symrs` is an unrelated package).

To build from source (requires Rust and `maturin`):

```sh
# Editable release build in the active virtualenv
maturin develop --release

# Or standard pip install from repository root
pip install .
```

### Rust Workspace & Optional MPI HPC

```sh
cargo test --workspace --all-targets
cargo bench --workspace --no-run

# Optional OpenMPI / MPICH backend (zero libmpi dependency in default builds)
cargo build --release -p symrs-examples --features mpi --example mpi_smoke
mpirun -np 4 ./target/release/examples/mpi_smoke
```

## Quick Start

### Python

```python
import symrs as sr
from symrs import (
    Eq, Matrix, diff, exists, expand, factor, integrate, limit, oo, pi, series, simplify, solve, solveset, symbols,
)

x, y, t, s = symbols("x y t s")

# 1. Exact algebra, simplification & unified calculus verbs
factor(expand((x + y + 1) ** 4))
simplify(sr.sin(x)**2 + sr.cos(x)**2, full=True)        # -> 1
assert sr.sin(pi).simplify() == 0
diff(x**3 * sr.sin(x), x)
integrate(x**2 * sr.exp(x), x)                          # indefinite (core + RUBI)
assert integrate(sr.sin(x), (x, 0, pi)) == 2            # definite with exact pi
assert limit(1 / x, x, oo) == 0
series(sr.exp(x), x, 0, 5)

# 2. Solvers, transforms, exact matrices & compiled SIMD evaluation
solve([Eq(x + y, 5), Eq(x**2 - y, 1)], [x, y])
solve(Eq(x * sr.exp(x), 2), x)                          # -> [{x: ProductLog(2)}]
solveset(x**2 - 1 < 0, x)                               # -> (-1, 1)
sr.inverse_laplace_transform(1 / (s**3 + s + 1), s, t)  # -> exact RootSum
P, J = Matrix([[0, 1], [-1, 0]]).jordan_form()
prog = (x**2 + sr.sin(y)).compile([x, y])               # L1/L2 point-blocked
prog.eval_stream_rows([(0.1, 0.2), (0.3, 0.4)])

# 3. Unified polynomial formula DSL (real QE & SMT-NRA) & interop
assert exists(x, Eq(x**2, 2) & (x > 0)).decide().is_true
assert (Eq(x**2 + y**2, 1) & Eq(2 * x * y, 1) & (x > 0)).solve().is_sat
sr.to_sympy(integrate(x**2 * sr.exp(x), x))             # SymPy interop
sr.parse_mathematica("Cos[x] (a + b)^2").to_mathml()    # Mathematica / MathML
```

### Rust (`symrs::prelude::*`)

```rust
use symrs::prelude::*;

let x = sym("x");
let f = (&x + 1) * (&x - 1);
assert_eq!(f.expand()?.diff("x")?, 2 * &x);
assert_eq!(sin(pi()).simplify_full(), int(0));
assert_eq!(f.subs([(&x, int(3))])?, int(8));
```

## Capabilities by Layer

### 1. Mathematics (`docs/math/`)

| Topic | Highlights | Python | Rust | Guide |
| :--- | :--- | :--- | :--- | :--- |
| **Symbolic Core** | `Expr` DAG, `DomainCondition`, `SymbolRegistry` hooks, AC/conditional/`opt_*` matching, Rayon `Transformer` pipelines, CDCL SAT | `symrs.core`, `symrs.simplification`, `symrs.logic` | `symrs-core`, `symrs` | [symbolic_core.md](docs/math/symbolic_core.md) |
| **Polynomials** | `CompactPoly`, `RationalPolynomial`, `Zp64` + `PrimePool` CRT/Wang GCD & factorization, $\mathbb{Q}(\alpha)$ Trager extensions, `ntheory` | `symrs.algebra`, `symrs.ntheory` | `symrs-algebra` | [polynomials.md](docs/math/polynomials.md) |
| **Linear Algebra** | Exact `Matrix` (`inv`, `rref`, `lu`, `qr`, `cholesky`, `smith`, `jordan`, `exp`, `eigenvals`) & `SparseMatrixZp64` | `symrs.algebra` | `symrs`, `symrs-algebra` | [linear_algebra.md](docs/math/linear_algebra.md) |
| **Gröbner Bases** | Certified modular-trace **F4 + exact FGLM** (`Lex`/`Grevlex`), quotient/saturation/radical/Hilbert/GTZ primary/Schreyer Betti, noncommutative GB | `symrs.commutative` | `symrs-algebra` | [groebner.md](docs/math/groebner.md) |
| **Real Algebraic Geometry** | Theorem-5.1 **Lazard CAD** + exact Taylor valuation lifting, Brown ordering, real QE, Sturm–Habicht, SOS certificates, Wu's prover | `symrs.real_geometry` | `symrs` | [real_geometry.md](docs/math/real_geometry.md) |
| **Algebraic Number Theory** | Maximal orders, ideal factorization, class groups, $p$-adics, Galois groups, rational elliptic curves and modular forms | `symrs.ant` | `symrs-ant` | [ant.md](docs/math/ant.md) |
| **Tensor Algebra** | Coordinate-free abstract indices, slot permutation symmetries, Butler–Portugal canonicalization, Bianchi & Schouten identities | `symrs.tensor` | `symrs-tensor` | [tensor_algebra.md](docs/math/tensor_algebra.md) |
| **Differential Geometry** | Charts, coordinate metrics, Levi-Civita connections, Riemann/Ricci curvature, Cartan exterior forms, symplectic and gauge geometry | `symrs.diffgeom` | `symrs-diffgeom` | [differential_geometry.md](docs/math/differential_geometry.md) |
| **Lie Algebras** | $A_n\text{–}E_8$ root systems, Freudenthal weights, Casimirs, tensor products & branching rules | `symrs.lie` | `symrs` | [lie_algebras.md](docs/math/lie_algebras.md) |
| **Clifford Algebras** | Arbitrary-signature Clifford geometric algebra, 3D Projective GA (`Pga3d`), Conformal GA (`Cga3d`), rotors | `symrs.clifford` | `symrs` | [clifford_algebras.md](docs/math/clifford_algebras.md) |
| **Algebraic Topology** | Integral and field (co)homology, cup products, persistence, discrete Morse, fundamental groups, `Tor`/`Ext` and spectral sequences | `symrs.topology` | `symrs-topology` | [topology.md](docs/math/topology.md) |
| **Calculus** | Diff, Taylor/Laurent/Big-O, Gruntz limits, residues, Fourier/Mellin/Laplace transforms, **7,426 binary-packed MIT RUBI rules** | `symrs.calculus` | `symrs`, `symrs-integrate` | [calculus.md](docs/math/calculus.md) |
| **Special Functions** | Gamma/beta/zeta/polylog/erf/Fresnel/Lambert-$W$/Bessel/elliptic/hypergeometric, orthogonal polys | `symrs.special` | `symrs` | [special_functions.md](docs/math/special_functions.md) |
| **Ordinary Differential Equations** | `dsolve`, 1st/2nd/nth-order/Frobenius/linear ODE systems, plus `solve`/`solveset`/`rsolve_*` | `symrs.ode`, `symrs.solvers` | `symrs` | [ode.md](docs/math/ode.md) |
| **Holonomic Functions** | $D$-finite closures, P-recursive sequences, diagonals, certified asymptotics, $q$-Gosper/$q$-Zeilberger | `symrs.holonomic` | `symrs` | [holonomic.md](docs/math/holonomic.md) |
| **Partial Differential Equations** | `pdsolve`, characteristics, separation, 2nd-order Lie point symmetries, conservation laws, Fornberg FD stencils, $P_1/P_2/Q_1$ FEM, FEEC and time-stepping stability | `symrs.pde` | `symrs` | [pde.md](docs/math/pde.md) |
| **Probability** | Exact distributions, Bayes updates, Markov chains, likelihood inference and large deviations | `symrs.stats` | `symrs-stats` | [probability.md](docs/math/probability.md) |
| **Stochastic Calculus** | Itô/Stratonovich SDEs, Fokker–Planck & Feynman–Kac PDEs, Black–Scholes, closed moment ODEs | `symrs.sde` | `symrs-sde` | [stochastic_calculus.md](docs/math/stochastic_calculus.md) |

### 2. Computing & HPC (`docs/compute/`)

| Topic | Highlights | Python | Rust | Guide |
| :--- | :--- | :--- | :--- | :--- |
| **Compiled Evaluation** | Iterative CSE+Horner compiler, L1/L2 point-blocked SIMD (`B=1/4/8/16`), dual-jet AD, AOT C99/Rust codegen, 256-bit `HighPrecisionReal`, VEGAS+ | `symrs.numerics` | `symrs`, `symrs-algebra` | [compiled_evaluation.md](docs/compute/compiled_evaluation.md) |
| **Sparse Automatic Differentiation** | Jacobian/Hessian sparsity patterns, column & star graph coloring, KKT NLP systems, C99/Rust kernel codegen | `symrs.sparse_ad` | `symrs-sparse-ad` | [sparse_ad.md](docs/compute/sparse_ad.md) |
| **Distributed HPC** | 4-layer `Communicator` (O(log P) binomial tree + 7 native MPI overrides), canonical binary `WireCodec`, `distributed_rayon_map`/`map_reduce`/`race_first`, CRT linear solve, Laporta IBP, Sparse AD, Gröbner, RUBI, SMT/Presburger | `symrs.distributed` | `symrs-distributed` | [distributed_hpc.md](docs/compute/distributed_hpc.md) |
| **Interoperability** | SymPy, Mathematica, MathML, Kira/FORM/LHEF, QASM/PyZX/SDPA, SMT-LIB 2, MPS/IPOPT, URDF/SPICE | `symrs.interop` | `symrs` | [interoperability.md](docs/compute/interoperability.md) |

### 3. Physics (`docs/physics/`)

| Topic | Highlights | Python | Rust | Guide |
| :--- | :--- | :--- | :--- | :--- |
| **General Relativity** | Schwarzschild, Kerr, FLRW & AdS/dS spacetimes, Einstein tensor, Kretschmann scalar, Petrov/NP, ADM 3+1, geodesic equations | `symrs.diffgeom`, `symrs.tensor` | `symrs-diffgeom`, `symrs-tensor` | [general_relativity.md](docs/physics/general_relativity.md) |
| **High-Energy Physics** | $d$-dim Dirac traces, $SU/SO/Sp$ color, Feynman graphs + Symanzik $U,F$, Passarino–Veltman, multiscale `Zp64` Laporta IBP, HyperInt, 256-bit AMFlow | `symrs.hep` | `symrs-hep` | [hep.md](docs/physics/hep.md) |
| **Quantum Physics** | 2nd quantization, Fermi-vacuum Wick, BCH/Magnus, Wigner $3j/6j/9j$; stabilizer tableau, ZX-calculus, parameter-shift; Kraus, QKD, NPA/Tsirelson | `symrs.quantum` | `symrs-quantum` | [quantum.md](docs/physics/quantum.md) |
| **String Theory & CFT** | Worldsheet CFT/VOA OPE & BRST, KLT/CHY/MZV/modular & MGF amplitudes, 10D/11D SUGRA Clifford/Fierz/dualities, toric CY3 & GV invariants, Green–Schwarz anomalies, conformal bootstrap | `symrs.string` | `symrs-string` | [string.md](docs/physics/string.md) |
| **Condensed Matter** | Crystallographic/magnetic Seitz groups & symmetry indicators, symmetry-constrained $k \cdot p$ Hamiltonians, Bloch geometry/Chern/Wilson topology, Kubo & nonlinear optics, BdG/Hubbard/Kitaev/MPS–MPO | `symrs.condmat` | `symrs-condmat` | [condmat.md](docs/physics/condmat.md) |
| **Gravity & Cosmology** | Schwarzschild RWZ & Kerr Teukolsky BHPT, Leaver QNMs, MST/Tangherlini Love numbers, STF PN/PM/EOB dynamics & fluxes, FLRW perturbations, cosmological bootstrap & SPT/EFTofLSS | `symrs.gravity` | `symrs-gravity` | [gravity.md](docs/physics/gravity.md) |
| **QFT, SUSY & Lattice** | Molien–Weyl EFT Hilbert series & SMEFT counting, 4D $\mathcal{N}=1$ superspace & compiler, $\mathcal{N}=2$ Seiberg–Witten & Nekrasov instantons, $U(N)/SU(N)/O(N)$ Haar Weingarten & Wilson/Creutz series | `symrs.qft` | `symrs-qft` | [qft.md](docs/physics/qft.md) |
| **Statistical Mechanics** | Yang–Baxter, XXX/XXZ transfer matrices, Bethe Ansatz, Onsager 2D Ising, perturbative RG & $\epsilon$-expansions, Landau theory, Markov thermodynamics, Jarzynski/Crooks & MSRJD response actions | `symrs.statmech` | `symrs-statmech` | [statmech.md](docs/physics/statmech.md) |
| **Continuum & Plasma** | Euler/Navier–Stokes/MHD residuals, helicity balances & Grad–Shafranov, cold/MHD/kinetic plasma dispersion, Lax/Miura/Magri/zero-curvature/solitons/Painlevé, anisotropic crystal elasticity | `symrs.continuum` | `symrs-continuum` | [continuum.md](docs/physics/continuum.md) |
| **AMO & Optics** | Weyl/Moyal, Wigner/$Q$/$P$, Gaussian symplectic & cavity QED, Wigner–Eckart, molecular SALCs, Boys/Obara–Saika integrals, VSH, Mie, Fresnel, Jones/Mueller, Zernike & paraxial ABCD | `symrs.amo_optics` | `symrs-amo-optics` | [amo_optics.md](docs/physics/amo_optics.md) |

### 4. Computer Science, Logic & Verification (`docs/cs/`)

| Topic | Highlights | Python | Rust | Guide |
| :--- | :--- | :--- | :--- | :--- |
| **Formal Logic & Automata** | Presburger Cooper QE, ACF QE, QBF/Boolean games, Craig interpolation, classical/intuitionistic/modal sequents & Kripke models, Knuth–Bendix rewriting, $\lambda$/HM/STLC, Brzozowski DFA & weighted automata | `symrs.logic` | `symrs-logic` | [logic.md](docs/cs/logic.md) |
| **Program Verification** | Lazy CDCL + NLSAT/Lazard-CAD SMT-NRA, `symrs-logic` Presburger QE & Craig interpolation bridge, Hoare VCs, polynomial loop invariants, ranking functions, SOS/Putinar/Lyapunov certificates | `symrs.verify` | `symrs-verify` | [verification.md](docs/cs/verification.md) |
| **Theoretical CS & Algorithms** | Master/Akra–Bazzi recurrences, factor-revealing competitive LPs, Boolean Fourier/approx-degree, Jacobian/Waring/Brent algebraic complexity, Nullstellensatz/PC/SOS proof complexity, Tutte/chromatic/Ihara spectral graphs | `symrs.tcs` | `symrs-tcs` | [tcs.md](docs/cs/tcs.md) |
| **Cryptography** | Exact LLL/BKZ/CVP, $\mathbb{F}_{p^m}$, Boolean/$\mathbb{F}_p$ Gröbner/ANF, cyclotomic NTT, ECC/pairings/isogenies, ZK R1CS/PlonKish/AIR, Reed–Solomon | `symrs.crypto` | `symrs-crypto` | [cryptography.md](docs/cs/cryptography.md) |
| **Machine Learning & RL** | Matrix/tensor AD & K-FAC, $\mu$P & NNGP/NTK, free probability/RMT, PEP/SOS & SGD-SDE, symbolic RL/RLHF/LQR, Shpitser–Pearl ID & EIF, diffusion/OT, info geometry/DP/games, $SO(3)/S_n$/ReLU certificates | `symrs.ml` | `symrs-ml` | [ml.md](docs/cs/ml.md) |

### 5. Engineering & Bioscience (`docs/engineering/`, `docs/bioscience/`)

| Topic | Highlights | Python | Rust | Guide |
| :--- | :--- | :--- | :--- | :--- |
| **Multibody Mechanics** | Euler–Lagrange, Hamiltonian, Kane & RNE dynamics, $SO(3)/SE(3)$ PoE/IK, Pantelides DAE index reduction & BLT tearing | `symrs.mechanics` | `symrs-mechanics` | [mechanics.md](docs/engineering/mechanics.md) |
| **Control Theory** | Linear `StateSpace`, symbolic Routh–Hurwitz tables & margins, exact Lyapunov, LQR/CARE, feedback linearization, $H_\infty$ Riccati & Hopf | `symrs.control` | `symrs-control` | [control.md](docs/engineering/control.md) |
| **Signal Processing** | Causal discrete sequences, forward/inverse Z-transforms, digital transfer functions & Jury stability | `symrs.dsp` | `symrs-dsp` | [signal_processing.md](docs/engineering/signal_processing.md) |
| **Analog Circuits** | Modified Nodal Analysis (MNA) netlists, SPICE import/export, symbolic RLC/op-amp Laplace transfer functions & Bode sensitivity | `symrs.circuits` | `symrs-circuits` | [circuits.md](docs/engineering/circuits.md) |
| **Reaction Networks** | Mass-action ODEs, conservation laws, Feinberg deficiency, minimal siphons, boundary equilibria, multistationarity & Hopf | `symrs.crnt` | `symrs-crnt` | [reaction_networks.md](docs/bioscience/reaction_networks.md) |
| **Computational Biology** | Reversible DNA models & F4 phylogenetic invariants, Kimura diffusion & Kingman coalescent, King–Altman/EFM/CME/PK-PD, NGM $R_0$ epidemiology & ecology, Zimm–Bragg/RNA/WLC & neural Hopf | `symrs.bio` | `symrs-bio` | [bio.md](docs/bioscience/bio.md) |

## Runnable Demos (`uv`)

Run any standalone demo or the interactive notebook via [`uv`](https://docs.astral.sh/uv/) (installs demo extras into a local `.venv` without adding dependencies to the `symrs` wheel):

| Demo | Focus | Command |
| :--- | :--- | :--- |
| [symrs_demo.ipynb](demos/symrs_demo.ipynb) | Interactive Jupyter tour (`init_printing`, RUBI trace, Gentzen proof tree, SVG diagrams, `lambdify`+`plot`, `LocalCluster`) | `uv run --group demos jupyter lab demos/symrs_demo.ipynb` |
| [algebra_geometry_crypto.py](demos/algebra_geometry_crypto.py) | Commutative/NC algebra, CAD/QE/Wu, Lie/Clifford, holonomic, crypto | `uv run --group demos python demos/algebra_geometry_crypto.py` |
| [physics_gr_quantum.py](demos/physics_gr_quantum.py) | GR metrics/curvature, quantum many-body/ZX/QKD, PDE/FEM codegen | `uv run --group demos python demos/physics_gr_quantum.py` |
| [engineering_bio_verify.py](demos/engineering_bio_verify.py) | Robotics/DAE, control/sparse AD, SDE/DSP/MNA, CRNT, SMT-NRA | `uv run --group demos python demos/engineering_bio_verify.py` |
| [hep_dirac_color_algebra.py](demos/hep_dirac_color_algebra.py) | Long-chain Dirac traces, high-loop $SU(N_c)$ color, 6-var `Zp64` | `uv run --group demos python demos/hep_dirac_color_algebra.py` |
| [hep_ibp_flow.py](demos/hep_ibp_flow.py) | Multiscale 2-loop IBP, 256-bit AMFlow/DiffExp & HyperInt | `uv run --group demos python demos/hep_ibp_flow.py` |
| [hep_contour_eval.py](demos/hep_contour_eval.py) | Multi-loop contour deformation & 1M-point compiled benchmark | `uv run --group demos python demos/hep_contour_eval.py` |
| [hep_full_pipeline.py](demos/hep_full_pipeline.py) | End-to-end HEP: γ₅ schemes, Baikov/Landau, spinor-helicity, UFO, RAMBO | `uv run --group demos python demos/hep_full_pipeline.py` |
| [interop_external_solvers.py](demos/interop_external_solvers.py) | External solver I/O (`symrs.interop`): Kira/FORM/LHEF, QASM/PyZX/SDPA, SMT2/MPS/IPOPT, URDF/SPICE | `uv run --group demos python demos/interop_external_solvers.py` |

## Benchmarks & Soundness Audits

Full reproducible methodology and Cargo/Python commands live in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

### Python (`symrs`) vs SymPy (`python scripts/bench_sympy_vs_symrs.py`)

| Workload | SymPy | `symrs` | Speedup |
| :--- | ---: | ---: | ---: |
| Batch differentiation (96 expressions, Rayon) | 323.09 ms | 564.2 µs | **572.64×** |
| Batch integration (64 elementary, Rayon GIL-free) | 2.545 s | 4.52 ms | **563.35×** |
| Taylor series (order 20) | 142.85 ms | 784.7 µs | **182.04×** |
| Polynomial GCD (`CompactPoly` `Zp64`) | 9.37 ms | 82.0 µs | **114.26×** |
| Batch factorization (96 expressions, Rayon) | 173.05 ms | 1.88 ms | **91.85×** |
| Batch simplification (96 expressions, Rayon) | 420.63 ms | 5.33 ms | **78.85×** |
| Symbolic `Matrix.rref` (4 cases) | 32.99 ms | 429.0 µs | **76.91×** |
| Multivariate factorization (3-var) | 15.58 ms | 375.1 µs | **41.54×** |
| Compiled batch eval (20,000 pts, Rayon + L1/L2 blocked) | 48.79 ms | 1.67 ms | **29.24×** |
| Symbolic `Matrix.inv` (4 cases, fraction-free adjugate) | 3.80 ms | 422.9 µs | **8.99×** |

### External Industrial Oracles & Cross-Domain Audits

| Audit / Benchmark | Cases | Mismatches | Summary |
| :--- | ---: | ---: | :--- |
| Z3 `QF_NRA` (516 fuzz + 47 SMT-LIB + 120 degenerate/Lazard) | 683 | **0** | Lazard CAD + Brown ordering; 5.3×–28× vs Z3 `nlsat` (3 bounded `unknown`) |
| Z3 Quantifier Elimination (`eliminate_quantifiers`) | 94 | **0** | Exact agreement across all checks |
| FLINT 3-var & 5-var polynomial GCD | 61 | **0** | **1.2×–1.6×** of FLINT C |
| FLINT univariate & 3-var factorization | 65 | **0** | Certified over `Q`; word-field + quadratic Hensel (**53.3 µs** deg-24 / **200.3 µs** 3-var) |
| FLINT exact integer LLL (dim 4–8) | 25 | **0** | `fp_lll` + exact fraction-free GSO (**6.6×–22.6×** speedup across dims 4–16) |
| Certified F4 + FGLM Gröbner (`Cyclic-4..6`, `Katsura-4..5`) | 5 | **0** | `Cyclic-5` 35.5 ms Grevlex / 40.7 ms Lex; `Katsura-5` 0.49 s Grevlex / 2.73 s Lex; `Cyclic-6` Grevlex 11.5 s |
| Tiny-prime (`PrimePool` 5–43) & cross-domain semantic audits | 25,900+ | **0** | Modular GCD/factor/solve, 16 literature CRNT networks, 25,802 Routh polynomials, compiled C99/Rust vs exact/256-bit oracle |

## Using `symrs` with AI Coding Agents

Copy or symlink **[skills/symrs/](skills/symrs/SKILL.md)** into your agent's skills directory so SymPy-trained coding agents immediately use idiomatic `symrs` APIs (includes [SYMPY-DIFFS.md](skills/symrs/SYMPY-DIFFS.md) and [HEP-AND-NUMERICS.md](skills/symrs/HEP-AND-NUMERICS.md)).

## Documentation Map

- **Online Documentation & API Reference**: **[juliandzzz.github.io/symrs](https://juliandzzz.github.io/symrs/)** (Tutorial, Domain Guides, Interoperability Guide, and MkDocs Material + Griffe Python API Reference; see also [docs/README.md](docs/README.md) and `cargo doc --workspace --no-deps --open` for Rust rustdoc).
- **Python Users**: [Tutorial](docs/tutorial/index.md) · [Jupyter & Interactive Use](docs/tutorial/jupyter.md) · [Full Topic Index](docs/README.md) · [Benchmark Ledger](docs/BENCHMARKS.md) · [AI User Skill](skills/symrs/SKILL.md)
- **Rust Crate Guides**: [`symrs-python`](crates/python/README.md) · [`symrs-integrate`](crates/integrate/README.md) · [`symrs-hep`](crates/physics/hep/README.md) · [`symrs-distributed`](crates/compute/distributed/README.md) · [`symrs-logic`](crates/cs/logic/README.md) · [Workspace Architecture](ARCHITECTURE.md)
- **Contributors & Coding Agents**: [AGENTS.md](AGENTS.md) (ownership boundaries & mandatory Rust/Python verification gates)

## License

MIT. See [LICENSE](LICENSE).