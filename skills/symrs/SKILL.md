---
name: symrs
description: Write fast exact symbolic math, calculus, RUBI integration, equation/ODE solving, algebraic number theory, computational topology, logic/SAT, compiled numerics/VEGAS+, and high-energy physics (Dirac, color, Feynman graphs, IBP, hyperlogarithms, AMFlow) using `symrs`. Trigger whenever a user asks to use `symrs`, port SymPy code to `symrs`, speed up symbolic algebra/batch integration/evaluation in Python, or solve particle-physics amplitude/loop problems with `symrs.hep`.
---

# Using `symrs` (for Agents Who Already Know SymPy)

`symrs` is a Rust-backed MIT CAS for Python with exact `BigInt`/`BigRational` arithmetic, 7,426 compiled MIT RUBI rules, GIL-free Rayon batch execution, compiled/C99 numerics, and `symrs.hep`. Use this skill to write idiomatic `symrs` code directly instead of guessing SymPy method names.

## Reference Routing

## Discovering Exact APIs (49 Submodules, 1,160+ Public Symbols)

Do **not** guess SymPy-style function names, argument orders, or class methods. `symrs` ships a zero-dependency offline API discovery module (`symrs.api`, parsed live from the packaged `.py`/`.pyi` stubs) queried directly via CLI or Python:

```sh
python -m symrs.api modules                     # list all 49 submodules + guide paths
python -m symrs.api list ant                    # list classes/functions/constants in a module
python -m symrs.api search "galois group"       # ranked search across names, methods & docstrings
python -m symrs.api show NumberField            # exact signatures, attributes, methods & guide
python -m symrs.api show NumberField.class_group --json
```

- Programmatic lookup in Python: `from symrs import api; api.search('persistent homology'); api.show('SimplicialComplex')`.
- Remote/web lookup without a local shell: `https://juliandzzz.github.io/symrs/llms.txt` (plus `llms-full.txt` and `reference/api-index.json`).

- Translating SymPy expressions, solvers, transforms, matrices, number theory, logic, or hitting subtle SymPy behavioral differences (`E(...)` vs `sympify`, `float` rejection, `DomainCondition`, `solve` return shape, `integrate_rules` vs `integrate`) -> read [SYMPY-DIFFS.md](SYMPY-DIFFS.md).
- Writing compiled numeric `Evaluator` / AOT C99 `NativeEvaluator` / `VEGAS+`, programmable `Symbol` hooks, `PatternRestriction` / `Transformer` pipelines, or `symrs.hep` (Dirac traces, $SU(N_c)$ color, Feynman graphs, IBP, hyperlogarithms, AMFlow/DiffExp) -> read [HEP-AND-NUMERICS.md](HEP-AND-NUMERICS.md).
- Computing maximal orders, $p$-adic lifts, Galois groups, or curve/modular invariants → [Algebraic Number Theory](https://juliandzzz.github.io/symrs/math/ant/). Computing torsion, cup products, persistence, group presentations, or derived functors → [Algebraic Topology](https://juliandzzz.github.io/symrs/math/topology/).

## Core Mental Model (6 Differences from SymPy)

1. **Constructors & interactive shorthands**: Use `symbols('x y', positive=True)`, the shorthand `S('x y', positive=True)` / `S('x', 'y')` (both split whitespace/commas; use `Symbol('literal name')` for literal spaces), or `from symrs.abc import x, y, alpha, theta` (predefined Latin `a`–`z`/`A`–`Z` and Greek symbols including `lamda`; kept under `symrs.abc` so they never shadow top-level `E`, `I`, `Q`, `M`, `N`, `S`, `T`, `pi`). Exact rational shorthand `Q(1, 3)` (`rational(1, 3)`), matrix shorthand `M([[...]])` (`Matrix`), and mathematical constants `pi`, `oo`, `I` live at top-level `symrs` (use `exp(1)` for Euler's number). Use `E('x^2 + 1/y')` for exact string/int/`Fraction` coercion (accepts both `^` and `**`), and `N(0.25)` only when intentionally converting a Python `float` to an exact rational. Passing raw Python `float` into `E(...)` raises `TypeError` to prevent silent binary-float inaccuracy.
2. **Unified top-level verbs & formula DSL**: Core verbs live at top-level `symrs`: `diff`, `integrate` (`integrate(e, x)` indefinite or `integrate(e, (x, a, b))` / `integrate(e, x, a, b)` definite), `limit`, `series`, `simplify(e, full=...)`, `expand`, `factor`, `collect`, `together`, `cancel`, `apart`, `gcd`, `subs`, `groebner(polys, vars=..., order='lex'|'grevlex')`, `solve`, `solveset`, `dsolve`, `pdsolve`. Build exact relations and real/SMT formulas naturally with `<`, `<=`, `>`, `>=`, `Eq`, `Ne`, `exists`, `forall`, `&`, `|`, `~`, then call `.decide()`, `.eliminate_quantifiers()`, `.solve()`, or pass them directly into `symrs.verify` (`smt_solve`, `verify_hoare_triple`, `synthesize_invariants`, `verify_ranking_function`).
3. **Strict domain mode vs. fast algebraic mode**: Standard `Expr` arithmetic and `simplify()` preserve exact domain guards (`expr.conditions`; so `x/x` keeps `x != 0` unless assumptions discharge it); check structural zero with `expr.is_zero()`. Rule-based integration (`integrate_rules`, `integrate_rubi_ir`, or `integrate(e, x, verify=..., trace=True)`) runs in unchecked algebraic mode and returns a `RuleIntegrateResult` (`.solved`, `.expr`, `.verified`, `.trace`, `.stop`).
4. **Explicit batch parallelism**: Prefer `batch_diff`, `batch_expand`, `batch_factor`, `batch_simplify`, `batch_integrate`, `batch_integrate_rubi_ir`, `factor_int_batch`, `eval_special_batch`, and `Evaluator.evaluate_batch` over Python loops; they release the GIL (`py.detach`) and run across Rayon threads in deterministic input order.
5. **Unified `solve` + specialized solvers**:
   - Algebraic / linear / parametric / real systems: `solve(Eq(lhs, rhs), x)` or `solve([eq1, eq2], [x, y], domain=Reals)` -> returns `list[dict]` (plus `solve_polynomial`, `real_roots`, `radical_roots`, `solve_real_system`).
   - Transcendental (Lambert-$W$, exp/log, periodic trig): `solveset(eq, x)` / `solve_transcendental(eq, x)` -> `SymbolicSet`.
   - Differential & recurrence equations: equation-first `dsolve(Eq(y.diff(x), ...), y, x)` (also string/expr forms), `solve_nth_order_ode`, `solve_ode_power_series`, `solve_linear_ode_system`, `pdsolve`, `rsolve_linear`, `rsolve_first_order`.
   - Inequalities, LP & numeric roots: `solve_rational_inequality`, `solve_linear_program`, `nsolve`.
6. **Callable symbols & interchange**: Every `Symbol` is directly callable (`f = S('f'); f(x, y)`) with hooks/attributes; convert freely via `from_sympy` / `to_sympy`, `parse_mathematica` / `expr.to_mathematica()`, `expr.to_latex()`, `expr.to_mathml()`, and `expr.format(FormatOptions(...))`.

## Minimal Idiomatic Pattern

```python
import symrs as sr
from symrs import E, Eq, batch_integrate, exists, integrate, pi, sin, solve, symbols

x, a = symbols("x a")
# Unified indefinite & definite integration (pass verify/trace for RuleIntegrateResult)
antideriv = integrate(E('1 / (x * (a + x)^2)'), x)
area = integrate(sin(x), (x, 0, pi))
checked = integrate(E('x^2 * exp(x)'), x, verify='both', trace=True)
assert area == 2 and checked.solved and checked.verified

# Equation solving, natural inequality formulas & parallel batch integration
roots = solve(Eq(x**2, 2), x)
assert exists(x, Eq(x**2, 2) & (x > 0)).decide().is_true
batch = batch_integrate([E('x^2*sin(x)'), E('exp(2*x)*cos(x)')], x, verify='both')
```

## Common Pitfalls to Avoid

- **Use `S('x y')` / `symbols('x y')` for multi-symbol unpacking, and `Symbol('x y')` only for literal names containing spaces**: both `S` and `symbols` split whitespace/commas.
- **Check `.solved` when requesting verified/traced rule integration**: `integrate_rules`, `integrate_rubi_ir`, and `integrate(..., verify=..., trace=True)` return `RuleIntegrateResult` (use `res.expr` after checking `res.solved`), whereas plain `integrate(expr, x)` returns `Expr` directly.
- **Do not mix Python `float` with exact `Expr` accidentally**: convert exact decimals with `E('0.5')`, `E(Fraction(1, 2))`, or `N(0.5)`; use `expr.to_float(prec)` or `Evaluator` for floating-point evaluation.
- **Use `verify='symbolic'` or `'both'` when correctness matters**: rule integration is unchecked by default for maximum speed (`~10,000 integrals/s` in Rust); enable `verify='both'` when certifying unfamiliar integrands.
- **Use `symrs.hep` for physics objects**: do not model Dirac gamma chains, $SU(N_c)$ color traces, or Feynman diagrams as raw `Symbol` products—use `hep.dirac_trace`, `hep.Color`, `hep.FeynmanGraph`, `hep.IntegralFamily`, `hep.HyperlogExpr`, and `hep.IntegralEvaluator`.

## Specialized Domain Submodules (`import symrs.<domain>`)

Import these as namespaced submodules (they are not star-exported into top-level `symrs` to avoid name collisions):

| Module | Scope & Primary Entrypoints |
| :--- | :--- |
| `symrs.algebra` | `FiniteGroup`, `CycleIndex`, `Poset`, `PlaneCurve`, `smith_normal_form`, `rational_canonical_form`, `FusionRing`, `HopfAlgebra`, `SuperMatrix` |
| `symrs.calculus` | `wkb_expansion`, `borel_transform`, `pade_approximant`, `FourierSeries`, `Contour` |
| `symrs.solvers` | `Polyhedron`, `solve_milp`, `TropicalMatrix`, `linearize_equilibrium`, `sturm_liouville_green`, `VariationalProblem`, `FredholmKernel` |
| `symrs.ant` | `NumberField` (`.prime_decomposition()`, `.class_group()`, `.unit_group()`), `Qp` (`.hensel_lift_root()`, `.teichmuller()`), `galois_group`, `splitting_field`, `EllipticCurveQ`, `ModularFormSpace`, `delta` |
| `symrs.topology` | `SimplicialComplex`, `CWComplex`, `integer_homology`, `field_cohomology_ring`, `Filtration.vietoris_rips` / `.cech`, `persistent_homology`, `DiscreteMorseResult`, `van_kampen`, `ChainComplex`, `tor` / `ext`, `DoubleComplex.spectral_sequence` |
| `symrs.commutative` | `PolynomialIdeal` (`.groebner_basis(order=...)`, `.quotient`, `.saturate`, `.eliminate`, `.radical()`, `.hilbert_series`, `.hilbert_polynomial`, `.krull_dimension`, `.primary_decomposition`, `.syzygies`, `.schreyer_resolution`, `.betti_table`), `NcPolynomial`, `nc_groebner_basis`, `nc_normal_form` |
| `symrs.real_geometry` | `RealFormula` (`.eq`/`.ne`/`.lt`/`.le`/`.gt`/`.ge`, `&`/`\|`/`~`, `.decide()`, `.eliminate_quantifiers()`), natural `<`/`<=`/`>`/`>=` + `Eq`/`Ne`/`exists`/`forall`, `cad`, `sturm_habicht_count`, `tarski_query`, `try_decompose_sos`, `wu_prove_theorem` |
| `symrs.lie` | `SimpleLieAlgebra` (`A..E8`, `.irrep()`, `.adjoint()`, `.dimension()`), `Irrep` (`.tensor()`, `.dimension()`, `.casimir()`, `.branch()`), `RegularEmbedding`, `branching_rule` |
| `symrs.clifford` | `MetricSignature` (`euclidean`/`sta`/`pga3d`/`cga3d`), `Multivector` (`.grade()`, `.wedge()`, `.reverse()`, `.inv()`), `Pga3d`, `Cga3d` |
| `symrs.holonomic` | `HolonomicFunction`, `PRecursiveSequence`, `diagonal`, `diagonal_square_root`, `rational_asymptotic`, `square_root_asymptotic`, `q_pochhammer`, `q_factorial`, `q_binomial`, `q_gosper`, `q_zeilberger` |
| `symrs.tensor` | `Index`, `Variance`, `SignedPermutation`, `TensorHead`, `TensorFactor`, `TensorProduct`, `TensorSum`, `canonicalize_tensor_expr` (Butler–Portugal slot symmetries, Bianchi & Schouten identities) |
| `symrs.diffgeom` | `Chart`, `MetricTensor` (`.connection()`, `.curvature()`, `.ricci_tensor()`, `.ricci_scalar()`, `.einstein_tensor()`, `.kretschmann_scalar()`, `.geodesic_equations(...)`), `DifferentialForm` (`.exterior_derivative()`, `.wedge()`, `.hodge_star()`), `OrthonormalFrame`, `SymplecticForm`, `ContactForm`, `GaugeConnection` |
| `symrs.pde` | `solve_characteristics`, `separate_pde`, `SolvedJetEquation`, `polynomial_point_symmetries`, `verify_conservation_law`, `similarity_reduction`, `fd_stencil`, `fem_element`, `FeecElement`, `whitney_form`, `ButcherTableau`, `cfl_interval` |
| `symrs.stats` | `Distribution` (12 laws, `.mean()`, `.variance()`, `.entropy()`, `.kl_divergence()`, `.fisher_information()`), `beta_binomial`, `gamma_poisson`, `normal_normal`, `normal_inverse_gamma`, `shannon_entropy`, `MarkovChain`, `Ctmc`, `log_likelihood`, `observed_fisher_information` |
| `symrs.sde` | `SdeSystem` (`.ito_lemma`, `.fokker_planck`, `.feynman_kac`, `.moment_ode_system`), `SdePde`, `MomentSystem` |
| `symrs.sparse_ad` | `jacobian_pattern`, `sparse_jacobian`, `sparse_hessian`, `color_columns`, `star_color_hessian`, `NlpProblem`, `KktSystem`, `generate_sparse_kernel` |
| `symrs.crypto` | `LatticeBasis` (`.lll()`, `.bkz()`, `.cvp()`), `FiniteExtField`, `BooleanGroebnerBasis`, `FqGroebnerBasis`, `CyclotomicRing` (`.multiply_ntt`), `PrimeCurve` (`.velu_isogeny`, `.weil_pairing`), `R1csSystem` (`.to_qap`, `.is_underconstrained()`), `ReedSolomonCode`, `ReedMullerCode`, `guruswami_sudan_list_decode`, `KzgSrs` |
| `symrs.quantum` | `Orbital`, `SqExpr` (`.normal_order`/`.wick_vev`), `bch`, `hausdorff`, `magnus`, `wigner_3j`/`6j`/`9j`, `clebsch_gordan`, `PauliString`, `StabilizerTableau`, `Circuit` (`.to_zx()`, `.parameter_shift()`), `ZxDiagram` (`.simplify()`), `DensityMatrix` (`.apply_channel`, `.von_neumann_entropy()`), `KrausMap`, `bb84_key_rate`, `e91_key_rate`, `NpaMatrix.for_chsh()`, `verify_tsirelson_sos` |
| `symrs.mechanics` | `LagrangianSystem` (`.euler_lagrange()`), `HamiltonianSystem`, `kane_equations`, `KinematicChain` (`.forward()`), `newton_euler_inverse_dynamics`, `RigidTransform`, `UnitQuaternion`, `planar_2r_ik`/`planar_3r_ik`/`spherical_wrist_ik`, `pantelides_reduce`, `blt_decompose` |
| `symrs.control` | `StateSpace` (`.routh()`, `.solve_lyapunov()`, `.solve_lqr()`), `RouthTable` (`.is_hurwitz()`, `.rhp_root_count()`), `solve_lyapunov`, `solve_lqr` |
| `symrs.dsp` | `CausalSequence`, `z_transform`, `inverse_z_transform`, `DigitalFilter` (Jury stability) |
| `symrs.circuits` | `Netlist`, `Component`, `Probe` (Modified Nodal Analysis & Bode sensitivity) |
| `symrs.crnt` | `ReactionNetwork` (`.mass_action_odes()`, `.deficiency()`, `.conservation_laws()`, `.minimal_siphons()`, `.decide_boundary_equilibria`, `.decide_multistationarity()`), `DeficiencyAnalysis`, `HurwitzAnalysis` |
| `symrs.verify` | `SmtFormula` (or plain `Formula` from `<`/`<=`/`>`/`>=`/`Eq`/`Ne`/`&`/`|`/`~`, `.solve()`), `smt_solve`, `smt_solve_all`, `Stmt`, `weakest_precondition`, `generate_vcs`, `verify_hoare_triple`, `Transition`, `synthesize_invariants`, `ideal_fixpoint`, `verify_ranking_function`, `synthesize_linear_ranking` |
| `symrs.logic` | `PresburgerFormula` (`decide_presburger`, `eliminate_presburger`), `AcfFormula`, `QbfFormula`, `BoolExpr` (`craig_interpolant`, `verify_interpolant`), `Sequent`/`ModalFormula`/`KripkeModel` (`prove_sequent`), `Term`/`Rule` (`unify`, `knuth_bendix`), `LambdaTerm`/`SkiTerm`, `Regex`/`Dfa`/`WeightedAutomaton`; `fol.prove_by_resolution`, `temporal.check_ltl`, `cfg.ContextFreeGrammar` |
| `symrs.tcs` | `master_theorem`, `akra_bazzi`, `potential_method`, `competitive_ratio`, `BooleanFunction` (`.fourier_expansion()`, `.influence()`, `.sensitivity()`), `tutte_polynomial`, `chromatic_polynomial`, `spanning_tree_count`, `lovasz_theta_bound`, `ryser_permanent`, `pit_verify`, `resolution_refute`, `pc_degree_bound`; `graph.UndirectedGraph`, `matroid.Matroid`, `interactive.SumCheckVerifier` |
| `symrs.hep` | `GrassmannianPoint`, `ProjectivePolygon`, `LogarithmicTwist`, `AffineBetaFibration` for positive geometry and twisted intersections; see [HEP and numerics](HEP-AND-NUMERICS.md) for scattering and loop APIs. |
| `symrs.ml` | `MatrixExpr` (matrix AD/K-FAC), `mup_scaling`, `ntk_kernel`, `marchenko_pastur_density`, `free_additive_convolution`, `pep_gradient_descent`, `rl_policy_gradient`, `backdoor_adjust`, `fisher_information_metric` |
| `symrs.bio` | `jc69_transition_matrix`, `hadamard_phylogeny`, `kimura_fixation_probability`, `kingman_coalescent_moments`, `king_altman_rate`, `elementary_flux_modes`, `next_generation_r0`, `zimm_bragg_partition`, `fitzhugh_nagumo_hopf` |
| `symrs.string` | `virasoro_ope`, `klt_kernel`, `veneziano_amplitude`, `toric_cy3_hodge`, `anomaly_polynomial`, `conformal_block_series` |
| `symrs.condmat` | `space_group_ops`, `kp_hamiltonian`, `bloch_berry_curvature`, `discrete_chern_number`, `wilson_loop_spectrum`, `kubo_conductivity`, `bdg_spectrum` |
| `symrs.gravity` | `regge_wheeler_potential`, `zerilli_potential`, `teukolsky_radial`, `pn_binding_energy`, `eob_hamiltonian`, `flrw_background`, `cosmological_correlator` |
| `symrs.qft` | `hilbert_series`, `smeft_operator_count`, `chiral_superfield_lagrangian`, `seiberg_witten_prepotential`, `nekrasov_partition`, `weingarten_unitary` |
| `symrs.statmech` | `yang_baxter_check`, `xxx_transfer_matrix`, `onsager_free_energy`, `onsager_magnetization`, `wilson_fisher_fixed_point`, `jarzynski_equality_check` |
| `symrs.continuum` | `navier_stokes_residual`, `solovev_equilibrium`, `cold_plasma_dispersion`, `kdv_lax_pair`, `miura_transform`, `christoffel_tensor` |
| `symrs.amo_optics` | `gaussian_wigner`, `moyal_star`, `wigner_eckart`, `boys_function`, `fresnel_coefficients`, `mie_efficiencies`, `jones_to_mueller`, `zernike_polynomial` |
| `symrs.distributed` | `encode_frame`/`decode_frame`, `encode_expr_batch`/`decode_expr_batch`, `distributed_diff_batch`/`distributed_expand_batch`/`distributed_simplify_batch`/`distributed_factor_batch`/`distributed_eval_grid`, `mpi_map_ordered` |
