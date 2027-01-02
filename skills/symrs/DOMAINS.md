# Task-Oriented Domain Router (`symrs.*`)

Use this map to pick the right submodule and catch domain-specific conventions that raw symbol listings omit. Once you have the submodule name, run `python -m symrs.api list <module>` and `python -m symrs.api show <symbol>` for exact signatures.

## Mathematics

| If your task involves… | Import | Non-obvious conventions & key entrypoints |
| :--- | :--- | :--- |
| Commutative / noncommutative ideals, primary decomposition, syzygies, Betti tables | `symrs.commutative` | Wrap generators in `PolynomialIdeal(polys, vars)` for `.groebner_basis(order=...)`, `.saturate`, `.radical()`, `.primary_decomposition()`, `.betti_table()`; NC uses `NcPolynomial` + `nc_groebner_basis` |
| Real QE, Lazard CAD, Sturm–Habicht, SOS decomposition, Wu geometry | `symrs.real_geometry` | Prefer Python comparison DSL (`(x > 0) & Eq(...)`, `exists`, `forall`) or `RealFormula`; `.decide()`, `.eliminate_quantifiers()`, `cad`, `wu_prove_theorem`. `decompose_sos(p)` and `SosCertificate` are shared with `symrs.verify`; check `cert is not None and cert.verify(p)` before reading `cert.weighted_squares`. |
| Number fields, $p$-adics, Galois/class groups, modular symbols, Kedlaya, Thue/$S$-unit, elliptic curves | `symrs.ant` | `NumberField`, `Qp`, `EllipticCurveQ`, `ModularSymbols`, `ModularFormSpace`, `solve_thue`, `solve_s_unit`, `kedlaya_zeta` |
| Homology/cohomology, persistence, discrete Morse, knots, Khovanov, Steenrod, Adams Ext | `symrs.topology` | `SimplicialComplex`, `CWComplex`, `Filtration` → `persistent_homology`, `LinkDiagram` → `jones_polynomial`/`khovanov_homology`, `Mod2Adem`/`OddAdem`, `adams_ext` |
| Abstract-index tensors, Butler–Portugal symmetry, Bianchi/Schouten identities | `symrs.tensor` | Build `Index` + `Variance` + `TensorHead` + `TensorProduct`/`TensorSum`, then run `canonicalize_tensor_expr(...)` |
| Symbolic axis sizes, contractions and tensor derivatives | `symrs.tensor_ir` | `DimExpr`, `TensorExpr.einsum`, `.gradient`, `.hvp`, `TensorBindings`; use `symrs.ml` objectives on the same tensors |
| Physical dimensions, similarity and natural units | `symrs.units` | `DimensionEnv`, `check_equation`, `buckingham_pi`, `nondimensionalize(target, scales, env, ...)`, `codata(name)` (set `uncertainty=True` for standard uncertainty), `restore_natural_units` |
| Manifolds, metrics, curvature, exterior forms, Newman–Penrose, ADM 3+1 | `symrs.diffgeom` | Start from `Chart` → `MetricTensor` (`.connection()`, `.curvature()`, `.einstein_tensor()`, `.geodesic_equations(...)`) and `DifferentialForm` |
| Lie algebras, irreps, tensor products, branching rules | `symrs.lie` | `SimpleLieAlgebra` (`A..E8`), `Irrep`, `RegularEmbedding`, `branching_rule` |
| Clifford / geometric algebras (Euclidean, STA, PGA3D, CGA3D) | `symrs.clifford` | Construct via `MetricSignature` → `Multivector`, or `Pga3d` / `Cga3d` |
| Holonomic functions, multivariate Ore telescoping, $q$-hypergeometric | `symrs.holonomic` | `diagonal(f, variables, certificate=True)`, `diagonal(f, radicand=Q)`, `OreAlgebra`, `HolonomicFunction`, `PRecursiveSequence`, `q_gosper`, `q_zeilberger` |
| ODEs, Kovacic, power series, linear systems | `symrs.ode` | `dsolve(Eq(diff(y(x), x), ...), y(x), ics=...)` (applied `y(x)` as 2nd arg); `dsolve(coeffs, forcing, func, var)`, `dsolve_system`, `kovacic`, `ode_series`, `lie_solve` |
| PDEs, jet symmetries, conservation laws, FD/FEM/FEEC stencils, Butcher/CFL | `symrs.pde` | `pdsolve`, `solve_characteristics`, `separate_pde`, `polynomial_point_symmetries`, `fd_stencil`, `fem_element`, `FeecElement` |
| Symbolic probability, conjugate Bayes, Markov chains, algebraic statistics | `symrs.stats` | `Distribution`, `MarkovChain`, `Ctmc`, `toric_ideal`, `ci_ideal`, `ml_degree`, `generic_identifiability` |
| Itô/Stratonovich SDEs, Fokker–Planck, Feynman–Kac, rough paths/signatures | `symrs.sde` | `SdeSystem` (`.ito_lemma`, `.fokker_planck`, `.moment_ode_system`), `RoughPath`, `path_signature`, `RegularityTree` |
| Hopf/B-series/shuffle, symmetric functions, Coxeter–Hecke, clusters, finite groups | `symrs.algebra` | `RootedTree`, `BSeries`, `ShuffleWord`, `SymmetricFunction`, `CoxeterGroup`, `HeckeAlgebra`, `ClusterAlgebra`, `FiniteGroup` |
| Risch, WKB, Borel/Padé, Fourier series, contour integrals | `symrs.calculus` | `risch`, `wkb_expansion`, `borel_transform`, `pade_approximant`, `FourierSeries`, `Contour` |
| Polyhedral homotopy, MILP, differential ideals, tropical matrices, variational | `symrs.solvers` | `polyhedral_homotopy_solve`, `mixed_volume`, `solve_milp`, `DifferentialIdeal`, `TropicalMatrix`, `VariationalProblem` |

## CS, Verification, Machine Learning & Compute

| If your task involves… | Import | Non-obvious conventions & key entrypoints |
| :--- | :--- | :--- |
| Dimension-free matrix calculus, Fréchet AD, Loewner order, trace SOS, matrix witness search, Haar moments | `symrs.ml.matrix_calc` (plus top-level `dims`, `MatrixSymbol`, `MatrixExpr`, `BlockMatrix`, `MatrixRelation`, `find_matrix_witness`) | Declare dimensions with `m, n = dims('m n')`; multiply with `@`; use `Fraction(p, q)` for rational powers; prove identities with `.equivalent(rhs, relations=...)`; Haar entry indices in `orthogonal_frame_moment` / `unitary_frame_moment` are 0-based |
| $\mu$P scaling, NTK, Marchenko–Pastur, PEP, RL, causal backdoor, Fisher metric | `symrs.ml` | Also inspect nested submodules via `python -m symrs.api list ml` |
| SMT-NRA, virtual substitution, rational Gram SOS rounding, Hoare VCs, invariants, ranking, Lean 4/Coq/Isabelle certificates | `symrs.verify` | `smt_solve`, `eliminate_exists`, `decompose_sos`, `SosCertificate.from_gram` (exact), `round_gram` (approximate input), `verify_certificate`, `export_lean4`/`export_coq`/`export_isabelle`, `verify_hoare_triple`, `synthesize_invariants` |
| Presburger QE, ACF QE, QBF, Craig interpolation, sequent/modal/Kripke, term rewriting/KB, $\lambda$/HM, automata | `symrs.logic` (+ `.fol`, `.temporal`, `.cfg`) | `PresburgerFormula`, `AcfFormula`, `QbfFormula`, `craig_interpolant`, `prove_sequent`, `knuth_bendix`, `Dfa`, `WeightedAutomaton` |
| Recurrences (Master/Akra–Bazzi), Boolean Fourier, algebraic/proof complexity, Tutte/Lovász $\vartheta$, asymptotic tensor spectral geometry | `symrs.tcs` (+ `.graph`, `.matroid`, `.interactive`, `.spectral_geom`) | `master_theorem`, `akra_bazzi`, `BooleanFunction`, `tutte_polynomial`, `lovasz_theta_bound`, `nullstellensatz_certificate`; for `spectral_geom` (intrinsic volumes, Axiom Profiles, CAT(0) SOS/SMT/LP, Lean 4 export) see [SPECTRAL-GEOM.md](SPECTRAL-GEOM.md) |
| LLL/BKZ/CVP lattices, finite-field Gröbner, NTT cyclotomics, pairings/isogenies, R1CS/QAP, RS/RM codes | `symrs.crypto` | `LatticeBasis`, `BooleanGroebnerBasis`, `FqGroebnerBasis`, `PrimeCurve`, `R1csSystem`, `ReedSolomonCode` |
| Graph-colored sparse Jacobian/Hessian AD, KKT/NLP, C99/Rust sparse kernels | `symrs.sparse_ad` | `jacobian_pattern`, `sparse_jacobian`, `sparse_hessian`, `NlpProblem`, `generate_sparse_kernel` |
| External solver/format exchange (SMT-LIB 2, Lean/Coq/Isabelle, Mathematica, MathML, SymPy) | `symrs.interop` | Use `python -m symrs.api list interop` for exact exporter/importer signatures |

## Physics

| If your task involves… | Import | Non-obvious conventions & key entrypoints |
| :--- | :--- | :--- |
| Scattering, Dirac/color, Feynman graphs, BPHZ, IBP, HyperInt, elliptic PF, AMFlow | `symrs.hep` | See [HEP-AND-NUMERICS.md](HEP-AND-NUMERICS.md) |
| Second quantization, BCH/Magnus, Wigner $3j/6j/9j$, Pauli/stabilizer, circuits/ZX, QKD, NPA/SOS | `symrs.quantum` | `SqExpr`, `bch`, `wigner_3j`, `Circuit` (`.to_zx()`), `ZxDiagram`, `DensityMatrix`, `NpaMatrix` |
| EFT Hilbert series, superspace, Seiberg–Witten, **Lattice QCD** (Wick, cubic irreps, Lüscher, HMC, LIME/Chroma) | `symrs.qft` (+ `.hilbert`, `.superspace`, `.seiberg_witten`, `.lattice`) | Query nested lattice APIs with `python -m symrs.api search "lattice"` or `list symrs.qft.lattice` |
| Integrable models, Onsager, Wilson–Fisher, Jarzynski, **Chemical Thermodynamics** (EOS, activity, TPD/SLE) | `symrs.statmech` (+ `.thermodynamics`) | Thermodynamics lives under `symrs.statmech.thermodynamics` (`CubicEos`, `ActivityModel`, `certify_tangent_plane_distance`, `certify_binary_eutectic`) |
| Quantum optics, AMO, **Quantum Chemistry** (CCSD/EOM-CCSD, Z-matrix/Wilson GF/VPT2/TST/RRKM, molgraph), classical optics | `symrs.amo_optics` (+ `.manybody`, `.vibrational`, `.molgraph`) | Quantum-chemistry workflows live in the three nested submodules (`derive_ccsd`, `ZMatrix`/`Vpt2`, `molecular_symmetry`/`huckel_spectrum`) |
| Black hole perturbations, PN/EOB, FLRW/cosmological correlators | `symrs.gravity` | `regge_wheeler_potential`, `zerilli_potential`, `teukolsky_radial`, `pn_binding_energy`, `flrw_background` |
| Space groups, $k\cdot p$, Berry curvature, Chern numbers, Wilson loops, Kubo, BdG, topological orders & Levin–Wen string-nets | `symrs.condmat` | `symmetry`, `kp`, `topology`, `response`, `lattice`, `topological_order` (`FusionCategory`, `KMatrix`, `BraidedCategory`, `StringNetModel`, `TubeAlgebra`) |
| Virasoro OPE, KLT, Veneziano, toric CY3 Hodge, anomaly polynomials, conformal blocks | `symrs.string` | `virasoro_ope`, `klt_kernel`, `veneziano_amplitude`, `toric_cy3_hodge` |
| Navier–Stokes, MHD Solovév, plasma dispersion, KdV Lax/Miura, elasticity | `symrs.continuum` | `navier_stokes_residual`, `solovev_equilibrium`, `cold_plasma_dispersion`, `kdv_lax_pair` |

## Engineering & Bioscience

| If your task involves… | Import | Non-obvious conventions & key entrypoints |
| :--- | :--- | :--- |
| Euler–Lagrange, Hamiltonian, Kane, robotics kinematics/IK, Pantelides DAE | `symrs.mechanics` | `LagrangianSystem`, `HamiltonianSystem`, `KinematicChain`, `RigidTransform`, `pantelides_reduce` |
| State-space, Routh–Hurwitz, Lyapunov, LQR, $H_\infty$ | `symrs.control` | `StateSpace`, `RouthTable`, `solve_lyapunov`, `solve_lqr` |
| Z-transform, causal sequences, Jury stability | `symrs.dsp` | `CausalSequence`, `z_transform`, `inverse_z_transform`, `DigitalFilter` |
| Analog circuits, Modified Nodal Analysis, Bode sensitivity | `symrs.circuits` | `Netlist`, `Component`, `Probe` |
| Reaction networks, deficiency, siphons, ACR, multistationarity/Hopf, QSSA, stoichiometry balancing | `symrs.crnt` | `ReactionNetwork` (`.mass_action_odes()`, `.deficiency()`, `.certify_shinar_feinberg()`, `.multistationarity_region()`), `FastSlowSystem`, `balance_equation` |
| Phylogenetics, popgen, enzyme kinetics, EFM, epidemiology, **PK/PD & Pharmacology** (TMDD, dosing, allostery) | `symrs.bio` (+ `.pharmacology`) | PK/PD workflows live in `symrs.bio.pharmacology` (`RationalOde`, `TmddRates`, `RepeatedRegimen`) |

## Drilling Down Into Nested Submodules

```sh
python -m symrs.api list symrs.ml.matrix_calc
python -m symrs.api list symrs.qft.lattice
python -m symrs.api list symrs.bio.pharmacology
python -m symrs.api list symrs.statmech.thermodynamics
python -m symrs.api list symrs.amo_optics.vibrational
```
