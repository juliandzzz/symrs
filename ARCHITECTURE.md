# SymRS Architecture & FR–DP Matrix

This document defines the pure virtual Cargo workspace topology (32 workspace crates + standalone `symrs-python`), the 2D horizontal/vertical crate ownership model, acyclic dependency layering, and the **FR–DP (Functional Requirement → Design Parameter) coupling matrix** for `SymRS` (`symrs`).

## 2D Workspace Topology (Acyclic Pure Virtual Workspace)

```text
symrs/ (MIT)
├── Cargo.toml                     # Pure virtual [workspace] (32 library crates + benches/ + examples/; excludes crates/python)
├── pyproject.toml                 # Root maturin build config for Python package `symrs` (`symrs._symrs`)
├── crates/
│   ├── core/                      # DP1 (`symrs-core`): Expr DAG, exact Q, DomainCondition, SymbolRegistry, AC/seq/alt/opt matching, AlgebraicRewrite, Rayon Transformer
│   ├── algebra/                   # DP2 (`symrs-algebra`): Polynomial/CompactPoly, Zp64/PrimePool/CRT/Wang/Newton-EEA, uni/multivariate & Q(alpha) Trager factorization, F4+FGLM Groebner, commutative/noncommutative ideals, SparseMatrixZp64, high_precision, ntheory
│   ├── symrs/                     # DP3 (`symrs`): High-level math facade (domain reasoning, simplify, calculus/series/limits/transforms, solving/CAD/QE/SOS/Wu/ODE/PDE/LP, summation/holonomic/q-hypergeom, OptimizedProgram/codegen/VEGAS+, matrices, Lie/Clifford, Mathematica/MathML I/O)
│   ├── integrate/                 # DP4 (`symrs-integrate`): Compile-time rule integrator (345-rule core + 7,426 static-IR MIT RUBI rules, RubiDecisionTree, IntegrationTrace, Rayon batch)
│   ├── math/                      # Pure mathematics horizontal foundation (6 crates)
│   │   ├── tensor/                # `symrs-tensor`: Z2-graded Butler-Portugal canonicalization, Young projectors, Bianchi/Schouten, manifold IBP
│   │   ├── diffgeom/              # `symrs-diffgeom`: Charts, metrics, curvature, Cartan forms/frames, Petrov/NP, Killing/geodesics, ADM 3+1, metric variations
│   │   ├── stats/                 # `symrs-stats`: Symbolic probability laws, conjugate Bayes, entropy/KL/Fisher, factor-graph variable elimination
│   │   ├── sde/                   # `symrs-sde`: Ito/Stratonovich calculus, Fokker-Planck/Feynman-Kac PDEs, moment ODEs, Malliavin/BEL, kernel codegen
│   │   ├── ant/                   # `symrs-ant`: Number fields and ideals, p-adics, Galois, elliptic curves over Q, modular forms
│   │   └── topology/              # `symrs-topology`: Simplicial/CW complexes, persistence, Morse theory, fundamental groups, homological algebra
│   ├── compute/                   # Horizontal HPC & AD backbones (2 crates)
│   │   ├── sparse-ad/             # `symrs-sparse-ad`: Graph-colored sparse Jacobian/Hessian AD, KKT/multiple-shooting NLP, symplectic integrators, C99/Rust codegen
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
│   │   ├── mechanics/             # `symrs-mechanics`: Euler-Lagrange/Kane/RNE multibody robotics, SO(3)/SE(3) PoE/IK, Pantelides/BLT/tearing DAE reduction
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
Layer 3  circuits, condmat, continuum, crnt, dsp, gravity, hep, logic, qft, quantum
                                       -> core, algebra, symrs
         integrate, sparse-ad, stats   -> core, symrs
         control, diffgeom, mechanics, sde, tensor
                                       -> symrs
Layer 4  amo-optics                    -> core, algebra, symrs, quantum, sparse-ad, tensor
         bio                           -> core, algebra, symrs, control, crnt, sde, sparse-ad, stats
         statmech                      -> core, algebra, symrs, sde
         string                        -> core, algebra, symrs, diffgeom, hep, tensor
         verify                        -> core, algebra, symrs, logic
Layer 5  ml                            -> algebra, symrs, control, diffgeom, qft, quantum, sde, stats, verify
         tcs                           -> core, algebra, symrs, verify
Layer 6  distributed                   -> core, algebra, symrs, hep, integrate, logic, sparse-ad, tcs, verify
Layer 7  python (standalone)           -> 31 workspace crates (core is transitive)
```

Except for the `symrs` facade, unprefixed crate names in the graph omit `symrs-`. In particular, `symrs-ant` and `symrs-topology` reuse the algebra kernel without depending on the facade or on each other.

## FR–DP Coupling Matrix

| Functional Requirement (FR) | Design Parameter (DP) | Primary Owner |
| :--- | :--- | :--- |
| **FR1**: Canonical DAG expressions, exact domain guards, AC/conditional rewriting | **DP1**: `Expr`, `DomainCondition`, `SymbolRegistry`, `AlgebraicRewrite`, Rayon `Transformer` | `crates/core/` |
| **FR2**: Exact multivariate polynomials, modular GCD/factorization, F4/FGLM Gröbner bases, commutative/NC ideals | **DP2**: `Polynomial`, `CompactPoly`, `Zp64`/`PrimePool`, `SparseMatrixZp64`, `ideal/*` | `crates/algebra/` |
| **FR3**: Exact calculus, CAD/real QE/SOS/Wu/ODE/PDE solvers, holonomic summation, compiled SIMD & C99/Rust eval | **DP3**: `symrs::math/*`, `OptimizedProgram`, `VEGAS+`, `io/` | `crates/symrs/` |
| **FR4**: High-coverage rule-based symbolic integration without runtime WL parsing | **DP4**: 345-rule core + 7,426 static-IR MIT RUBI rules (`rubi_tables.bin`, `RubiDecisionTree`) | `crates/integrate/` |
| **FR5**: Organic multi-rank & node-local parallel scaling across symbolic, reasoning, modular, and physics sweeps | **DP5**: `Communicator` (Local/TCP/MPI), canonical `wire::codecs`, `distributed_rayon_map`, `workloads/*` | `crates/compute/distributed/` |
| **FR6**: Composable formal reasoning (integer Presburger QE, Craig interpolation, real SMT-NRA, SOS/Lyapunov, sequents, rewriting) | **DP6**: Acyclic `symrs-verify -> symrs-logic` bridge + CDCL/NLSAT/CAD/SOS | `crates/cs/{logic,verify}/` |
| **FR7**: Unified domain modeling across physics (9), CS (3), engineering (4), bioscience (2), and pure math (6) | **DP7**: 1:1 mirrored crates, domain guides, live SVG figures, and `symrs.*` Python facades | `crates/{math,physics,cs,engineering,bioscience}/`, `crates/python/` |
| **FR8**: Compute exact arithmetic and local invariants of number fields, rational curves and modular forms | **DP8**: Maximal orders and prime ideals, $p$-adic balls, certified Galois/elliptic algorithms, exact $q$-expansions | [`crates/math/ant/`](crates/math/ant/) |
| **FR9**: Compute exact invariants of finite complexes, including filtered and derived constructions | **DP9**: Cellular matrices, Smith normal form, field persistence reduction, acyclic matchings and homological complexes | [`crates/math/topology/`](crates/math/topology/) |

## Architectural Invariants & Quality Posture

1. **Zero grab-bag directories**: `crates/applications/`, `docs/applications/`, and `crates/python/src/applications/` are eliminated; every crate lives in its semantic family (`math/`, `compute/`, `physics/`, `cs/`, `engineering/`, `bioscience/`).
2. **Two explicit semantic modes**: Domain-Certified Mode (`Expr` + `DomainCondition`) fails closed on partial functions; Fast Algebraic Mode (`AlgebraicRewrite`, `symrs-algebra`, `symrs-integrate`, `Zp64` lifting) requires exact algebraic or post-hoc verification.
3. **Organic cross-engine composition**: `symrs-distributed` provides reusable codecs and `distributed_rayon_map` over `LocalCluster`/TCP/MPI for symbolic, reasoning, modular, HEP, integration, and VEGAS workloads; `symrs-verify` composes `symrs-logic` directly for Presburger QE and Craig interpolation.
4. **Domain Guide & Figure Parity**: Every vertical and mathematical domain ships a standardized user guide (`Quick Start` + runnable Python + LaTeX + live SVG figure generated by `docs/scripts/generate_domain_figures.py` + `Core Workflows`), `.pyi` stubs, and strict `zensical build --strict` validation (plus offline `symrs.api` index & `llms.txt`).
5. **Structural Quality (`deslop-please`)**: 0 `module-cycle`, 0 `tangle`, 0 `field-leak`, 0 `wide-directory`, 0 `long-file` diagnostics across all 32 workspace crates and standalone `crates/python` (zero `.deslop-please.allow` waivers), plus zero `tombi lint --error-on-warnings` issues.
