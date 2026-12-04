# SymRS Architecture & FR–DP Matrix

This document defines the pure virtual Cargo workspace topology (30 workspace crates + standalone `symrs-python`), the 2D horizontal/vertical crate ownership model, acyclic dependency layering, and the **FR–DP (Functional Requirement → Design Parameter) coupling matrix** for `SymRS` (`symrs`).

## 2D Workspace Topology (Acyclic Pure Virtual Workspace)

```text
symrs/ (MIT)
├── Cargo.toml                     # Pure virtual [workspace] (30 crates; excludes crates/python)
├── pyproject.toml                 # Root maturin build config for Python package `symrs` (`symrs._symrs`)
├── crates/
│   ├── core/                      # DP1 (`symrs-core`): Expr DAG, exact Q, DomainCondition, SymbolRegistry, AC/seq/alt/opt matching, AlgebraicRewrite, Rayon Transformer
│   ├── algebra/                   # DP2 (`symrs-algebra`): Polynomial/CompactPoly, Zp64/PrimePool/CRT/Wang/Newton-EEA, uni/multivariate & Q(alpha) Trager factorization, F4+FGLM Groebner, commutative/noncommutative ideals, SparseMatrixZp64, high_precision, ntheory
│   ├── symrs/                     # DP3 (`symrs`): High-level math facade (domain reasoning, simplify, calculus/series/limits/transforms, solving/CAD/QE/SOS/Wu/ODE/PDE/LP, summation/holonomic/q-hypergeom, OptimizedProgram/codegen/VEGAS+, matrices, Lie/Clifford, Mathematica/MathML I/O)
│   ├── integrate/                 # DP4 (`symrs-integrate`): Compile-time rule integrator (339-rule core + 7,426 static-IR MIT RUBI rules, RubiDecisionTree, IntegrationTrace, Rayon batch)
│   ├── math/                      # Pure mathematics horizontal foundation (4 crates)
│   │   ├── tensor/                # `symrs-tensor`: Z2-graded Butler-Portugal canonicalization, Young projectors, Bianchi/Schouten, manifold IBP
│   │   ├── diffgeom/              # `symrs-diffgeom`: Charts, metrics, curvature, Cartan forms/frames, Petrov/NP, Killing/geodesics, ADM 3+1, metric variations
│   │   ├── stats/                 # `symrs-stats`: Symbolic probability laws, conjugate Bayes, entropy/KL/Fisher, factor-graph variable elimination
│   │   └── sde/                   # `symrs-sde`: Ito/Stratonovich calculus, Fokker-Planck/Feynman-Kac PDEs, moment ODEs, Malliavin/BEL, kernel codegen
│   ├── compute/                   # Horizontal HPC & AD backbones (2 crates)
│   │   ├── sparse-ad/             # `symrs-sparse-ad`: Graph-colored sparse Jacobian/Hessian AD, KKT/multiple-shooting NLP, symplectic integrators, C99/Rust codegen
│   │   └── distributed/           # DP5 (`symrs-distributed`): Communicator (LocalCluster/TCP/MPI), SYMR frames + canonical wire::codecs, CheckpointStore, distributed_rayon_map, workloads::{symbolic,reasoning,modular,hep_flow,integrate,vegas}
│   ├── physics/                   # Vertical physics domains (9 crates)
│   │   ├── hep/                   # `symrs-hep`: Dirac gamma5, SU/SO/Sp color, spinor-helicity, UFO, RAMBO, PV/Baikov/Landau, modular Laporta IBP, hyperlog, AMFlow, sector
│   │   ├── quantum/               # `symrs-quantum`: Wick/second quantization, Wigner, JW/BK, Schrieffer-Wolff, CCSD, circuits/ZX, Lindblad/QEC, QKD/NPA-SDP/Tsirelson
│   │   ├── string/                # `symrs-string`: Worldsheet CFT/VOA OPE & BRST, KLT/CHY/MZV/MGF amplitudes, D=10/11 SUGRA, toric CY3/GV, anomalies, conformal bootstrap
│   │   ├── condmat/               # `symrs-condmat`: Seitz space/magnetic groups, k.p Hamiltonians, Bloch geometry/Chern/Wilson loops, Kubo/shift optics, BdG/Hubbard/MPS
│   │   ├── gravity/               # `symrs-gravity`: Schwarzschild RWZ, Kerr Teukolsky/QNM/Love, Cartesian STF multipoles, PN/PM/EOB dynamics, FLRW/cosmological bootstrap/EFTofLSS
│   │   ├── qft/                   # `symrs-qft`: Molien-Weyl EFT Hilbert series & SMEFT, 4D N=1 superspace, N=2 Seiberg-Witten & Nekrasov instantons, Haar Weingarten & lattice
│   │   ├── statmech/              # `symrs-statmech`: Yang-Baxter, XXX/XXZ Bethe Ansatz, 2D Ising Onsager, perturbative RG/epsilon-expansions, Jarzynski/Crooks/MSRJD
│   │   ├── continuum/             # `symrs-continuum`: Euler/NS/MHD/Grad-Shafranov fluids, cold/MHD/kinetic plasma, Lax/Miura/soliton/Painleve PDEs, crystal elasticity/Christoffel
│   │   └── amo-optics/            # `symrs-amo-optics`: Weyl/Moyal/Wigner/Gaussian QO & cavity QED, Wigner-Eckart/SALCs/Boys-Obara-Saika AMO, VSH/Mie/Fresnel/Jones-Mueller/Zernike
│   ├── cs/                        # Horizontal reasoning backbones + vertical CS domains (5 crates)
│   │   ├── logic/                 # `symrs-logic` (backbone): Presburger Cooper QE, ACF QE, QBF, Craig interpolation, classical/intuitionistic/modal sequents & Kripke, rewriting/KB, lambda/HM/STLC, regex/weighted automata
│   │   ├── verify/                # `symrs-verify` (backbone): CDCL + NLSAT/CAD SMT-NRA, symrs-logic Presburger/Craig bridge, Hoare VCs, polynomial invariants, ranking functions, SOS/Putinar/Lyapunov
│   │   ├── tcs/                   # `symrs-tcs`: Recurrences/Akra-Bazzi/amortized/competitive, Boolean Fourier/complexity, VP-VNP/permanent/PIT algebraic complexity, proof complexity, spectral graph/Tutte/Lovasz theta
│   │   ├── crypto/                # `symrs-crypto`: LLL/BKZ/SVP/CVP lattices, Fq/Boolean Groebner, cyclotomic NTT, ECC/pairings/Velu, R1CS/QAP/PlonKish/AIR ZK audits, linear/RS codes
│   │   └── ml/                    # `symrs-ml`: Dimension-free matrix/tensor AD & K-FAC, muP/NTK/roofline, free probability/RMT, PEP/SOS optim, MDP/RLHF, causal ID/EIF, diffusion/OT, info geom, equivariance
│   ├── engineering/               # Vertical engineering domains (4 crates)
│   │   ├── mechanics/             # `symrs-mechanics`: Euler-Lagrange/Kane/RNE multibody robotics, SO(3)/SE(3) PoE/IK, Pantelides/BLT/tearing DAE reduction
│   │   ├── control/               # `symrs-control`: State space, Routh-Hurwitz, Lyapunov, exact LQR/CARE, feedback linearization, H-infinity Riccati, Hopf bifurcation
│   │   ├── dsp/                   # `symrs-dsp`: Causal sequences, Z-transform/inverse Z-transform, DigitalFilter, Jury stability
│   │   └── circuits/              # `symrs-circuits`: Laplace-domain Modified Nodal Analysis (MNA) netlists, SPICE import/export, Bode sensitivity
│   ├── bioscience/                # Vertical bioscience domains (2 crates)
│   │   ├── crnt/                  # `symrs-crnt`: Mass-action ODEs, conservation laws, Feinberg deficiency, complex balance, minimal siphons, multistationarity/Hopf
│   │   └── bio/                   # `symrs-bio`: Phylogenetics/Hadamard/F4 invariants, Kimura/coalescent/LD popgen, King-Altman/EFMs/Telegraph CME/PK-PD, NGM R0/ecology, Zimm-Bragg/RNA/WLC/neural/cable
│   └── python/                    # DP6 (`symrs-python`, standalone): PyO3 abi3 bindings mirroring domains in src/domains/{physics,cs,engineering,bioscience}/ + src/compute/
├── python/symrs/                  # Ergonomic Python package, .pyi type stubs, and py.typed marker
├── docs/                          # 1:1 mirrored domain guides (math/, compute/, physics/, cs/, engineering/, bioscience/), live SVG figures, MkDocs site
└── skills/symrs/                  # Installable AI user skill for SymPy -> symrs migration
```

## Dependency Layering (Strictly Acyclic DAG)

```text
Layer 0: symrs-core
Layer 1: symrs-algebra          -> symrs-core
Layer 2: symrs                  -> symrs-core, symrs-algebra
         symrs-hep              -> symrs-core, symrs-algebra, symrs
         symrs-crypto           -> symrs-core, symrs-algebra, symrs
Layer 3: symrs-integrate        -> symrs-core, symrs-algebra, symrs
         symrs-math/*           -> symrs-core, symrs-algebra, symrs (diffgeom -> tensor)
         symrs-sparse-ad        -> symrs-core, symrs-algebra, symrs
         symrs-quantum          -> symrs-core, symrs-algebra, symrs
         symrs-logic            -> symrs-core, symrs-algebra, symrs
         symrs-engineering/*    -> symrs-core, symrs-algebra, symrs
         symrs-crnt             -> symrs-core, symrs-algebra, symrs
Layer 4: symrs-verify           -> symrs-core, symrs-algebra, symrs, symrs-logic
         symrs-tcs              -> symrs-core, symrs-algebra, symrs
         symrs-ml               -> symrs-core, symrs-algebra, symrs, symrs-stats, symrs-verify
         symrs-bio              -> symrs-core, symrs-algebra, symrs, symrs-sde, symrs-crnt, symrs-control
         symrs-physics/{string,condmat,gravity,qft,statmech,continuum,amo-optics}
                                -> foundation + math/* + domain peers (strictly acyclic)
Layer 5: symrs-distributed      -> symrs-core, symrs-algebra, symrs, symrs-hep, symrs-integrate, symrs-logic, symrs-verify, symrs-tcs
Layer 6: symrs-python           -> all 30 workspace crates (standalone PyO3 extension)
```

## FR–DP Coupling Matrix

| Functional Requirement (FR) | Design Parameter (DP) | Primary Owner |
| :--- | :--- | :--- |
| **FR1**: Canonical DAG expressions, exact domain guards, AC/conditional rewriting | **DP1**: `Expr`, `DomainCondition`, `SymbolRegistry`, `AlgebraicRewrite`, Rayon `Transformer` | `crates/core/` |
| **FR2**: Exact multivariate polynomials, modular GCD/factorization, F4/FGLM Gröbner bases, commutative/NC ideals | **DP2**: `Polynomial`, `CompactPoly`, `Zp64`/`PrimePool`, `SparseMatrixZp64`, `ideal/*` | `crates/algebra/` |
| **FR3**: Exact calculus, CAD/real QE/SOS/Wu/ODE/PDE solvers, holonomic summation, compiled SIMD & C99/Rust eval | **DP3**: `symrs::math/*`, `OptimizedProgram`, `VEGAS+`, `io/` | `crates/symrs/` |
| **FR4**: High-coverage rule-based symbolic integration without runtime WL parsing | **DP4**: 339-rule core + 7,426 static-IR MIT RUBI rules (`rubi_tables.bin`, `RubiDecisionTree`) | `crates/integrate/` |
| **FR5**: Organic multi-rank & node-local parallel scaling across symbolic, reasoning, modular, and physics sweeps | **DP5**: `Communicator` (Local/TCP/MPI), canonical `wire::codecs`, `distributed_rayon_map`, `workloads/*` | `crates/compute/distributed/` |
| **FR6**: Composable formal reasoning (integer Presburger QE, Craig interpolation, real SMT-NRA, SOS/Lyapunov, sequents, rewriting) | **DP6**: Acyclic `symrs-verify -> symrs-logic` bridge + CDCL/NLSAT/CAD/SOS | `crates/cs/{logic,verify}/` |
| **FR7**: Unified domain modeling across physics (9), CS (3), engineering (4), bioscience (2), and pure math (4) | **DP7**: 1:1 mirrored crates, domain guides, live SVG figures, and `symrs.*` Python facades | `crates/{math,physics,cs,engineering,bioscience}/`, `crates/python/` |

## Architectural Invariants & Quality Posture

1. **Zero grab-bag directories**: `crates/applications/`, `docs/applications/`, and `crates/python/src/applications/` are eliminated; every crate lives in its semantic family (`math/`, `compute/`, `physics/`, `cs/`, `engineering/`, `bioscience/`).
2. **Two explicit semantic modes**: Domain-Certified Mode (`Expr` + `DomainCondition`) fails closed on partial functions; Fast Algebraic Mode (`AlgebraicRewrite`, `symrs-algebra`, `symrs-integrate`, `Zp64` lifting) requires exact algebraic or post-hoc verification.
3. **Organic cross-engine composition**: `symrs-distributed` provides reusable codecs and `distributed_rayon_map` over `LocalCluster`/TCP/MPI for symbolic, reasoning, modular, HEP, integration, and VEGAS workloads; `symrs-verify` composes `symrs-logic` directly for Presburger QE and Craig interpolation.
4. **Domain Guide & Figure Parity**: Every vertical and mathematical domain ships a standardized user guide (`Quick Start` + runnable Python + LaTeX + live SVG figure generated by `docs/scripts/generate_domain_figures.py` + `Core Workflows`), `.pyi` stubs, and strict `mkdocs build --strict` validation.
5. **Structural Quality (`deslop-please`)**: 0 `module-cycle`, 0 `tangle`, 0 `field-leak`, 0 `wide-directory`, 0 `long-file` diagnostics across all 30 workspace crates and standalone `crates/python` (zero `.deslop-please.allow` waivers), plus zero `tombi lint --error-on-warnings` issues.
