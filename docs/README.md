# SymRS Documentation Index

Path-verified documentation map for the 31-crate `SymRS` Rust workspace and `symrs` Python package. Every link below maps directly to live files in this repository, mirroring the 2D horizontal/vertical workspace layout 1:1.

## 1. Start Here

| Audience | Entry Point | What It Covers |
| :--- | :--- | :--- |
| **Users (Python & Rust)** | [README.md](../README.md) | Overview, installation, quick start, topic map, demos, and benchmark summary |
| **Interactive API Reference** | `uv run --group docs python docs/scripts/gen_ref_pages.py && uv run --group docs zensical serve` / `cargo doc --workspace --no-deps --open` | Auto-generated Zensical + Griffe Python API Reference (`llms.txt` + `reference/api-index.json`) and Rust rustdoc |
| **Python Developers** | [crates/python/README.md](../crates/python/README.md) | PyO3 build/test workflow, module layout, and Python API semantics |
| **AI Users of `symrs`** | [skills/symrs/SKILL.md](../skills/symrs/SKILL.md) · `python -m symrs.api` | Concise SymPy-to-`symrs` skill plus offline CLI/JSON API search over all 1,300+ symbols (`llms.txt` on the docs site) |
| **Contributors & Repo Agents** | [AGENTS.md](../AGENTS.md) | 2D ownership, anti-debt governance rules, and mandatory verification gates |
| **System Architects** | [ARCHITECTURE.md](../ARCHITECTURE.md) | Acyclic 31-crate virtual workspace topology, FR–DP coupling matrix, $M \times N$ orthogonal capability matrix, and quality status |
| **Performance & Audits** | [BENCHMARKS.md](BENCHMARKS.md) | Python and Rust benchmarks, reproducible solver checks, and historical Z3/FLINT audits |

## 2. Core Architecture & Mathematical Semantics

- **[architecture/KERNEL_DESIGN.md](architecture/KERNEL_DESIGN.md)** — `Expr` DAG, `Polynomial` vs `CompactPoly`, `Zp64`/`SparseMatrixZp64`, and `OptimizedProgram` design rationale.
- **[architecture/SEMANTICS_BOUNDARY.md](architecture/SEMANTICS_BOUNDARY.md)** — Domain-Certified Mode vs Fast Algebraic Mode and post-hoc verification contracts.
- **[architecture/ROADMAP.md](architecture/ROADMAP.md)** — Post-`v0.1.0` algorithmic roadmap: anti-brittleness governance (the RUBI lesson), classical SOTA kernel tracks (TTN/`DPccp` contraction, `L²` LLL, Sparse FGLM, sparse-interpolated symbolic matrices, Bilu–Hanrot Thue), and certified frontier hybrids.
- **[semantics/DOMAIN_AND_REWRITING.md](semantics/DOMAIN_AND_REWRITING.md)** — `DomainCondition`, `GuardResult`, assumptions/piecewise, attributes/namespaces, AC/conditional/`opt_*` matching, and `Transformer` pipelines.
- **[semantics/RADICAL_SEMANTICS.md](semantics/RADICAL_SEMANTICS.md)** — Real `RationalPow` parity, principal-branch, and domain contracts.

## 3. Mathematics Guides (`docs/math/`)

| Topic | Guide | Python Namespace | Rust Source |
| :--- | :--- | :--- | :--- |
| Symbolic Core | [symbolic_core.md](math/symbolic_core.md) | `symrs.core`, `symrs.abc`, `symrs.simplification`, `symrs.logic` | `crates/core/src/`, `crates/symrs/src/math/reasoning/logic/` |
| Polynomials | [polynomials.md](math/polynomials.md) | `symrs.algebra`, `symrs.ntheory` | `crates/algebra/src/{polynomial,rational,modular,factorization,extension,ntheory}/` |
| Linear Algebra & Exact Normal Forms | [linear_algebra.md](math/linear_algebra.md) | `symrs.algebra` | `crates/algebra/src/linear/normal_forms/`, `crates/symrs/src/math/structures/symbolic_expr_matrix/` |
| Gröbner Bases | [groebner.md](math/groebner.md) | `symrs.commutative` | `crates/algebra/src/ideal/` |
| Real Algebraic Geometry | [real_geometry.md](math/real_geometry.md) | `symrs.real_geometry`, `symrs.formula` | `crates/symrs/src/math/solving/{real_geometry,real_algebraic}/` |
| Algebraic Number Theory: Maximal Orders, $p$-adics, Galois, Elliptic Curves & Modular Forms | [ant.md](math/ant.md) | `symrs.ant` | `crates/math/ant/src/` |
| Tensor Algebra and Canonicalization | [tensor_algebra.md](math/tensor_algebra.md) | `symrs.tensor` | `crates/math/tensor/src/` |
| Symbolic Tensor Shapes & Automatic Differentiation | [tensor_ir.md](math/tensor_ir.md) | `symrs.tensor_ir`, `symrs.ml` | `crates/symrs/src/math/structures/tensor_ir/` |
| Dimensional Analysis & Natural Units | [units.md](math/units.md) | `symrs.units` | `crates/symrs/src/math/structures/units/` |
| Differential, Symplectic & Gauge Geometry | [differential_geometry.md](math/differential_geometry.md) | `symrs.diffgeom` | `crates/math/diffgeom/src/` |
| Lie Algebras | [lie_algebras.md](math/lie_algebras.md) | `symrs.lie` | `crates/symrs/src/math/structures/algebras/lie/` |
| Clifford Algebras | [clifford_algebras.md](math/clifford_algebras.md) | `symrs.clifford` | `crates/symrs/src/math/structures/algebras/clifford/` |
| Algebraic Topology: (Co)homology, Persistence, Morse, Fundamental Groups & Derived Functors | [topology.md](math/topology.md) | `symrs.topology` | `crates/math/topology/src/` |
| Calculus & Integration | [calculus.md](math/calculus.md) | `symrs.calculus` | `crates/symrs/src/math/analysis/`, `crates/symrs/src/math/integration/` |
| Special Functions & Transforms | [special_functions.md](math/special_functions.md) | `symrs.special` | `crates/symrs/src/math/{special,analysis/transforms}/` |
| Ordinary Differential Equations | [ode.md](math/ode.md) | `symrs.ode` | `crates/symrs/src/math/diffeq/ode/` |
| Partial Differential Equations, FEEC & Stability | [pde.md](math/pde.md) | `symrs.pde` | `crates/symrs/src/math/diffeq/pde/`, `crates/symrs/src/math/numeric/discretize/` |
| Holonomic & $q$-Hypergeometric | [holonomic.md](math/holonomic.md) | `symrs.holonomic` | `crates/symrs/src/math/summation/` |
| Probability, Markov Chains & Likelihood Inference | [probability.md](math/probability.md) | `symrs.stats` | `crates/math/stats/src/` |
| Stochastic Calculus (SDEs) | [stochastic_calculus.md](math/stochastic_calculus.md) | `symrs.sde` | `crates/math/sde/src/` |

## 4. Compute, HPC & Interoperability (`docs/compute/`)

| Topic | Guide | Python Namespace | Rust Source |
| :--- | :--- | :--- | :--- |
| Compiled Evaluation & VEGAS+ | [compiled_evaluation.md](compute/compiled_evaluation.md) | `symrs.numerics` | `crates/symrs/src/math/numeric/` |
| Sparse AD, Stage Kernels, FEM & Optimal Control | [sparse_ad.md](compute/sparse_ad.md) | `symrs.sparse_ad` | `crates/compute/sparse-ad/src/` |
| Distributed & MPI/Rayon HPC | [distributed_hpc.md](compute/distributed_hpc.md) | `symrs.distributed` | `crates/compute/distributed/src/` |
| Interoperability, Solver Formats & Proof Exchange | [interoperability.md](compute/interoperability.md) | `symrs.interop`, `symrs.sympy_bridge` | `crates/symrs/src/io/`, `python/symrs/interop.py` |

## 5. Physics Guides (`docs/physics/`)

| Topic | Guide | Python Namespace | Rust Source |
| :--- | :--- | :--- | :--- |
| General Relativity & Metric Field Equations | [general_relativity.md](physics/general_relativity.md) | `symrs.diffgeom`, `symrs.tensor` | `crates/math/diffgeom/src/`, `crates/math/tensor/src/` |
| High-Energy Physics: Scattering, Loop Integrals & Positive Geometry | [hep.md](physics/hep.md) | `symrs.hep` | `crates/physics/hep/src/` |
| Quantum Many-Body, Circuits & Information | [quantum.md](physics/quantum.md) | `symrs.quantum` | `crates/physics/quantum/src/` |
| String Theory, CFT, SUGRA & Bootstrap | [string.md](physics/string.md) | `symrs.string` | `crates/physics/string/src/` |
| Condensed Matter & Topological Phases | [condmat.md](physics/condmat.md) | `symrs.condmat` | `crates/physics/condmat/src/` |
| Gravitational Waves, BHPT & Cosmology | [gravity.md](physics/gravity.md) | `symrs.gravity` | `crates/physics/gravity/src/` |
| QFT, EFT Hilbert Series, SUSY & Lattice QCD | [qft.md](physics/qft.md) | `symrs.qft` | `crates/physics/qft/src/` |
| Statistical Mechanics, Integrable, RG & Chemical Thermodynamics | [statmech.md](physics/statmech.md) | `symrs.statmech` | `crates/physics/statmech/src/` |
| Continuum: Fluids, Plasma, PDEs & Elasticity | [continuum.md](physics/continuum.md) | `symrs.continuum` | `crates/physics/continuum/src/` |
| Quantum Optics, AMO, Quantum Chemistry & Classical Optics | [amo_optics.md](physics/amo_optics.md) | `symrs.amo_optics` | `crates/physics/amo-optics/src/` |

## 6. Computer Science, Logic & Verification Guides (`docs/cs/`)

| Topic | Guide | Python Namespace | Rust Source |
| :--- | :--- | :--- | :--- |
| Logic, QE, First-Order Proofs, Temporal Logic & Automata | [logic.md](cs/logic.md) | `symrs.logic` | `crates/cs/logic/src/` |
| Program & Polynomial Verification (SMT-NRA, Presburger, Craig, SOS) | [verification.md](cs/verification.md) | `symrs.verify` | `crates/cs/verify/src/` |
| Theoretical Computer Science: Algorithms, Tensor Spectral Geometry, Matroids & Interactive Proofs | [tcs.md](cs/tcs.md) | `symrs.tcs` | `crates/cs/tcs/src/` |
| Cryptography: Lattices, Fields, Coding & Commitments | [cryptography.md](cs/cryptography.md) | `symrs.crypto` | `crates/cs/crypto/src/` |
| Machine Learning, Matrix Calculus, RL & Causal | [ml.md](cs/ml.md) | `symrs.ml` | `crates/cs/ml/src/` |

## 7. Engineering Guides (`docs/engineering/`)

| Topic | Guide | Python Namespace | Rust Source |
| :--- | :--- | :--- | :--- |
| Multibody Mechanics & DAEs | [mechanics.md](engineering/mechanics.md) | `symrs.mechanics` | `crates/engineering/mechanics/src/` |
| Linear & Nonlinear Control | [control.md](engineering/control.md) | `symrs.control` | `crates/engineering/control/src/` |
| Signal Processing (Z-Transform) | [signal_processing.md](engineering/signal_processing.md) | `symrs.dsp` | `crates/engineering/dsp/src/` |
| Analog Circuits (MNA) | [circuits.md](engineering/circuits.md) | `symrs.circuits` | `crates/engineering/circuits/src/` |

## 8. Bioscience Guides (`docs/bioscience/`)

| Topic | Guide | Python Namespace | Rust Source |
| :--- | :--- | :--- | :--- |
| Chemical Reaction Networks (CRNT, ACR, Bifurcation, QSSA & Stoichiometry) | [reaction_networks.md](bioscience/reaction_networks.md) | `symrs.crnt` | `crates/bioscience/crnt/src/` |
| Computational Biology & Quantitative Pharmacology (PK/PD/TMDD) | [bio.md](bioscience/bio.md) | `symrs.bio` | `crates/bioscience/bio/src/` |

## 9. Crate Guides & Runnable Demos

- **Crate Guides**: [crates/python/README.md](../crates/python/README.md) · [crates/physics/hep/README.md](../crates/physics/hep/README.md) · [crates/compute/distributed/README.md](../crates/compute/distributed/README.md) · [crates/cs/logic/README.md](../crates/cs/logic/README.md)

Run any standalone demo or the interactive notebook via [`uv`](https://docs.astral.sh/uv/) (installs demo extras into a local `.venv` without adding dependencies to the `symrs` wheel):

| Demo | Focus | Command |
| :--- | :--- | :--- |
| [symrs_demo.ipynb](../demos/symrs_demo.ipynb) | Interactive Jupyter tour (`init_printing`, Gentzen proof tree, SVG diagrams, `lambdify`+`plot`, `LocalCluster`) | `uv run --group demos jupyter lab demos/symrs_demo.ipynb` |
| [algebra_geometry_crypto.py](../demos/algebra_geometry_crypto.py) | Commutative/NC algebra, CAD/QE/Wu, Lie/Clifford, holonomic, crypto | `uv run --group demos python demos/algebra_geometry_crypto.py` |
| [physics_gr_quantum.py](../demos/physics_gr_quantum.py) | GR metrics/curvature, quantum many-body/ZX/QKD, PDE/FEM codegen | `uv run --group demos python demos/physics_gr_quantum.py` |
| [engineering_bio_verify.py](../demos/engineering_bio_verify.py) | Robotics/DAE, control/sparse AD, SDE/DSP/MNA, CRNT, SMT-NRA | `uv run --group demos python demos/engineering_bio_verify.py` |
| [hep_dirac_color_algebra.py](../demos/hep_dirac_color_algebra.py) | Long-chain Dirac traces, high-loop $SU(N_c)$ color, 6-var `Zp64` | `uv run --group demos python demos/hep_dirac_color_algebra.py` |
| [hep_ibp_flow.py](../demos/hep_ibp_flow.py) | Multiscale 2-loop IBP, 256-bit AMFlow/DiffExp & HyperInt | `uv run --group demos python demos/hep_ibp_flow.py` |
| [hep_contour_eval.py](../demos/hep_contour_eval.py) | Multi-loop contour deformation & 1M-point compiled benchmark | `uv run --group demos python demos/hep_contour_eval.py` |
| [hep_full_pipeline.py](../demos/hep_full_pipeline.py) | End-to-end HEP: $\gamma_5$ schemes, Baikov/Landau, spinor-helicity, UFO, RAMBO | `uv run --group demos python demos/hep_full_pipeline.py` |
| [interop_external_solvers.py](../demos/interop_external_solvers.py) | External solver I/O (`symrs.interop`): Kira/FORM/LHEF, QASM/PyZX/SDPA, SMT2/MPS/IPOPT, URDF/SPICE, `SYMS` streams & `ProofWitness` Lean 4 | `uv run --group demos python demos/interop_external_solvers.py` |
| [wave5_units_tensor_proofs.py](../demos/wave5_units_tensor_proofs.py) | Units, symbolic tensor IR, proof replay & exact algebra: `symrs.units` (SI/Buckingham $\Pi$/natural units), `symrs.tensor_ir` + `symrs.ml`, Putinar/Lean 4 replay, Gauss trig/`radsimp`/`sqrtdenest`, ECM `factor_int` | `uv run --group demos python demos/wave5_units_tensor_proofs.py` |
