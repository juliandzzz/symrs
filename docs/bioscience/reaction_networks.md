# Reaction Networks

Use `symrs.crnt` to turn a list of mass-action reactions into concentration equations and find what those equations conserve. Use the same model to ask whether a class can contain a positive steady state, where boundary equilibria can lie, or what the linearization says about stability.

## Quick Start

Let $A$ and $B$ combine into $C$, and let $C$ break back into $A$ and $B$. For initial concentrations $(3/2,1,0)$, the conserved totals $A+C=3/2$ and $B+C=1$ reduce the rate equation to one variable. Check the equilibrium against both the totals and the network’s flux balance.

```pycon
>>> from symrs import E
>>> from symrs.crnt import ReactionNetwork
>>> network = ReactionNetwork([("A+B -> C", "6/5"), ("C -> A+B", "1/2")])
>>> rate = E("6*A*B/5-C/2")
>>> assert network.mass_action_odes() == [(-rate).expand(), (-rate).expand(), rate]
>>> assert network.conservation_laws() == [E("B-A"), E("A+C")]
>>> reduced = rate.subs({E("A"): E("3/2-C"), E("B"): E("1-C")}).expand()
>>> assert reduced == E("6*C**2/5-7*C/2+9/5")
>>> assert reduced.subs({E("C"): E("2/3")}) == E(0)
>>> network.is_complex_balanced({"A": "5/6", "B": "1/3", "C": "2/3"})
True
```

$$
\dot A=\dot B=-\dot C,\qquad \dot C=\frac65 AB-\frac12 C
=\frac65 C^2-\frac72 C+\frac95,\qquad
(A_*,B_*,C_*)=\left(\frac56,\frac13,\frac23\right).
$$

![Concentrations for A plus B reversibly forming C approach the exact equilibrium from the stated initial concentrations](../assets/figures/reaction_networks.svg){ .domain-figure }

## Core Workflows

### Use deficiency to establish uniqueness

Reuse the reversible network above. Its two complexes are joined in one linkage class, with a reaction in each direction. The reaction vectors span one direction, so the deficiency is zero and the deficiency-zero theorem applies.

```pycon
>>> analysis = network.deficiency_analysis()
>>> assert analysis.weakly_reversible and analysis.stoichiometric_rank == 1
>>> assert analysis.deficiency == 0
>>> assert analysis.classify_deficiency_theorems() == "deficiency_zero_complex_balanced"
```

$$
\delta=\#\{\text{complexes}\}-\#\{\text{linkage classes}\}-\operatorname{rank}N
=2-1-1=0.
$$

### Check a boundary face, not just a siphon

For the irreversible reaction below, once $A$ is gone, no reaction can recreate it. The set containing just $A$ is therefore a minimal siphon. To check for a boundary equilibrium, also fix the total and ask whether that class contains a strictly positive point.

```pycon
>>> from symrs import E
>>> from symrs.crnt import ReactionNetwork
>>> irreversible = ReactionNetwork([("A -> B", 1)])
>>> assert irreversible.conservation_laws() == [E("A+B")]
>>> assert irreversible.minimal_siphons() == [["A"]]
>>> assert irreversible.decide_boundary_equilibria(totals=[1], zero_species=["A"])
>>> assert not irreversible.decide_boundary_equilibria(totals=[0], zero_species=["A"])
```

$$
\mathcal S_{\min}=\bigl\{\{A\}\bigr\},\qquad
(A,B)=(0,1)\quad\text{on the boundary of the positive class }A+B=1.
$$

### Test the spectrum at a steady state

For an abstract two-species model, a candidate Hopf point needs an imaginary conjugate pair. Inspect the characteristic polynomial of the Jacobian on the stoichiometric subspace and check the Hurwitz conditions at the proposed steady state. The rate parameters `A` and `B` are distinct from the species `X` and `Y`.

```pycon
>>> from symrs import E
>>> from symrs.crnt import ReactionNetwork
>>> model = ReactionNetwork([("0 -> X", "A"), ("X -> Y", "B"),
...                          ("2X+Y -> 3X", 1), ("X -> 0", 1)])
>>> point = {"A": 2, "B": 5, "X": 2, "Y": "5/2"}
>>> substitution = {E(name): E(value) for name, value in point.items()}
>>> assert all(eq.subs(substitution) == E(0) for eq in model.steady_state_equations())
>>> hopf = model.hurwitz_hopf_analysis()
>>> assert hopf.characteristic_polynomial.subs(substitution).expand() == E("lambda**2+4")
>>> hopf.is_spectral_hopf(point)
True
```

$$
\chi(\lambda)=\lambda^2+4,\qquad \Delta_1=0,\qquad \lambda=\pm 2i.
$$

This is a spectral check, not a proof of a Hopf bifurcation. For the nonlinear
criticality calculation at a candidate point, see [Control](../engineering/control.md); checking
transversality along the equilibrium branch is a separate step.

### Certify absolute concentration robustness (ACR)

ACR means the concentration of one species is the same at every positive
equilibrium at the same rates, even across different conservation classes.
Shinar–Feinberg candidates satisfy structural hypotheses but do not by
themselves prove that a positive equilibrium exists. Supply an exact positive
steady state to certify nonvacuity at its rates.

```python
from symrs.crnt import ReactionNetwork, certify_algebraic_acr

network = ReactionNetwork([("A + B -> 2 B", "k1"), ("B -> A", "k2")])
point = {"A": 3, "B": 2, "k1": 2, "k2": 6}
assert [candidate.species for candidate in network.shinar_feinberg_candidates()] == ["A"]
certificate = network.certify_shinar_feinberg("A", point)
assert certificate is not None
assert certificate.invariant.evaluate(point) == 3

conditional = certify_algebraic_acr(network, "A")
assert conditional.status == "conditional"
assert conditional.witness is None
assert network.certify_algebraic_acr("A", point).status == "certified"
```

The algebraic method saturates the steady-state ideal and eliminates other
species to seek an affine relation. Here the exact value is $A=k_2/k_1$.
Check the invariant’s `guard` even if factors canceled from `value`;
`evaluate()` returns `None` when the guard vanishes. No extracted linear
invariant is not evidence against ACR.

### Find parameter regions, not just individual equilibria

The region routines fix a compatibility class or retain a symbolic total per
conservation law, in the order of `network.conservation_laws()`. Use
`quantifier_free()` for a parameter predicate or `witness_at()` for exact
algebraic equilibrium samples at one rational parameter point.

```python
from symrs.crnt import ReactionNetwork

schlogl = ReactionNetwork([("2X -> 3X", 5), ("3X -> 2X", 1),
                            ("0 -> X", "c"), ("X -> 0", 7)])
multiple = schlogl.multistationarity_region().quantifier_free()
assert multiple.evaluate({"c": 2})
assert not multiple.evaluate({"c": 4})
assert schlogl.positive_steady_states({"c": 2}).count == 3
assert schlogl.positive_steady_states({"c": 3}).count == 2
assert schlogl.saddle_node_region("c").witness_at({"c": 3}) is not None

brusselator = ReactionNetwork([("0 -> X", "a"), ("X -> Y", "b"),
                               ("2X+Y -> 3X", 1), ("X -> 0", 1)])
hopf = brusselator.spectral_hopf_region().quantifier_free()
assert hopf.evaluate({"a": 2, "b": 5})
assert not hopf.evaluate({"a": 2, "b": 6})
```

At the Schlögl fold, a double root counts as one distinct equilibrium. An
infinite positive fiber has `count is None` and carries an exact `sample`.
The Brusselator’s spectral threshold is $b=1+a^2$ with $a>0$; this calculation
does not certify a nonlinear Hopf bifurcation or a periodic orbit.

### Reduce an explicitly scaled fast–slow model

Write the slow and fast right-hand sides without the formal time-scale
parameter. In a Michaelis–Menten chart with total enzyme `et`, the free
enzyme is `et - c`. List that reconstruction among the positive expressions.

```python
from symrs import E
from symrs.crnt import FastSlowSystem

system = FastSlowSystem(
    slow=[("s", "-ka*s*(et-c)+kd*c"), ("p", "kc*c")],
    fast=[("c", "ka*s*(et-c)-(kd+kc)*c")],
    positive=["s", "p", "c", "et-c", "ka", "kd", "kc"],
)
reduced = system.reduce()
point = {"s": 2, "p": 1, "et": 1, "ka": 2, "kd": 1, "kc": 3}
assert reduced.fast_graph["c"].subs({E(k): E(v) for k, v in point.items()}) == E("1/2")
assert reduced.conservation_laws[0].slow_limit_form == E("s+p")
assert reduced.fast_hurwitz_at(point)
```

The regular fast graph is $c=k_a s e_t/(k_a s+k_d+k_c)$. Use `reduced.domain`
with the graph and slow ODEs: it retains positivity, denominator, and
nonsingularity conditions. Fast equations must be affine in the fast
coordinates after clearing denominators. A Hurwitz fast Jacobian certifies
linear attraction with slow coordinates frozen, not convergence at finite
$\varepsilon$. `network.fast_slow_system(...)` scales chosen concentrations
but does not infer a physically appropriate time scale.

### Balance molecular equations and minimize net reaction uses

`balance_equation()` conserves elements and electric charge and minimizes the
sum of strictly positive integer coefficients. An absent balance returns
`None`; malformed inputs and exhausted search budgets raise errors.

```python
from symrs.crnt import MolecularFormula, ReactionNetwork, balance_equation

assert MolecularFormula("FeS2").elements == {"Fe": 1, "S": 2}
balanced = balance_equation(["FeS2", "O2"], ["Fe2O3", "SO2"])
assert balanced is not None
assert (balanced.reactants, balanced.products) == ([4, 11], [2, 8])

network = ReactionNetwork([("3 A -> 3 B", 1), ("A -> B", 1)])
result = network.minimum_net_pathway([-2, 2])  # species order: A, B
assert result.pathway is not None
assert result.pathway.reaction_uses == [0, 2]
```

A net pathway solves $N u=\Delta x$ with nonnegative integer reaction counts
in input order. It does not choose a firing sequence or check intermediate
inventories. With `max_reaction_uses`, a result of `"infeasible_within_limit"`
means no path fits the cap; a longer path may still exist.

## API at a Glance

| `symrs.crnt` entry point | Use it to… |
| --- | --- |
| `ReactionNetwork(reactions)`, `.species`, `.stoichiometric_matrix()`, `.mass_action_odes()` | Define reactions and inspect their stoichiometry and concentrations’ time derivatives. |
| `ReactionNetwork.conservation_laws`, `.deficiency`, `.deficiency_analysis`; `DeficiencyAnalysis.classify_deficiency_theorems` | Fix a compatibility class or check whether a deficiency theorem applies. |
| `ReactionNetwork.steady_state_equations`, `.is_complex_balanced`, `.decide_multistationarity` | Inspect steady states, verify balance at the complexes, or ask whether some positive class contains distinct equilibria. |
| `ReactionNetwork.minimal_siphons`, `.decide_boundary_equilibria` | Find minimal sets of species that cannot reappear when absent; test a specific boundary face at given totals. |
| `ReactionNetwork.jacobian`, `.reduced_jacobian`, `.hurwitz_hopf_analysis`; `HurwitzAnalysis` | Linearize and check the polynomial, Hurwitz minors, or spectral Hopf conditions. |
| `shinar_feinberg_candidates`, `certify_shinar_feinberg`, `certify_algebraic_acr`; `AcrInvariant` | Find structural candidates and certify guarded concentration invariants. |
| `multistationarity_region`, `saddle_node_region`, `spectral_hopf_region`, `positive_steady_states` | Project positive equilibrium loci and isolate exact equilibrium fibers. |
| `FastSlowSystem`, `ReducedSystem`, `ScaledConservationLaw` | Reduce explicitly scaled coordinates and inspect fast stability and scaled totals. |
| `MolecularFormula`, `balance_equation`, `minimum_net_pathway` | Conserve atoms and charge or optimize directed counts for a target net change. |

## Guarantees, Internals & Verification

??? info "Mathematical contracts"

    - For reaction $r$ with reactant complex $y_r$ and product $y_r^\prime$, use $v_r=k_r x^{y_r}$ and $\dot x=Nv$, where column $r$ of $N$ is $y_r^\prime-y_r$. Rates are positive rationals or symbolic positive parameters. The exact rational left nullspace of $N$ supplies conserved forms $c^{\mathsf T}x$; equality of all conserved forms defines the stoichiometric compatibility class.
    - Under deficiency zero, weak reversibility (every reaction is on a directed cycle) gives one positive complex-balanced equilibrium per positive class, locally asymptotically stable relative to that class. In the deficiency-zero case without weak reversibility, there is no positive equilibrium. The implemented deficiency-one test requires each linkage deficiency at most one, their sum equal to the global deficiency, and one terminal strong linkage class per linkage class. It gives uniqueness per positive class; existence follows from weak reversibility or, for the conditional case, a positive equilibrium at the same rates. It does not assert stability.
    - Complex balance requires zero net flux **at each complex**, stronger than $Nv=0$. `is_complex_balanced` checks a complete strictly positive rational assignment to concentrations and rate parameters. Rust also provides exact complex-balance residuals and spanning-tree binomials for weakly reversible networks.
    - A siphon is a nonempty species set such that every reaction producing any member consumes at least one member. The zero set of a boundary equilibrium is a siphon but need not be minimal. `ReactionNetwork` enumerates inclusion-minimal siphons under a candidate cap; a siphon alone does not establish a boundary equilibrium. The exact LP-backed boundary query sets precisely the specified species to zero, requires the others to be positive, and requires a compatibility class containing a positive point at the same totals. Rate parameters are existentially positive; independent symbolic totals are existentially real. In both languages, supply totals in the order of the conservation laws.
    - The positive multistationarity decision asks whether two distinct strictly positive equilibria share the same rates and conservation totals for **some** class. Rust’s ideal construction and elimination do not enforce inequalities; use `positive_locus` for positivity. Exact positive root counting is a separate Sturm–Habicht operation for one species with fixed rational rates; it counts distinct positive roots, not multiplicities or boundary roots.
    - `HurwitzAnalysis` constructs the characteristic polynomial and its leading Hurwitz minors. Use the Jacobian restricted to the stoichiometric subspace when there are conservation laws. For degree $n\ge2$, the API tests $\Delta_1,\ldots,\Delta_{n-2}>0$, $\Delta_{n-1}=0$, and $a_n>0$ (the constant coefficient). These are necessary for the Hopf case with one simple nonzero imaginary conjugate pair and all other eigenvalues in the open left half-plane; they are not a bifurcation certificate. Impose positivity and the steady-state equations separately, and check transversality and nonlinear nondegeneracy along the equilibrium branch.

??? info "Rust entry points and limits"

    [`symrs-crnt`](../../crates/bioscience/crnt/Cargo.toml) owns the implementation; see the [Python module](../../python/symrs/crnt.py), [type signatures](../../python/symrs/_domain_stubs.pyi#L11351), and [native bindings](../../crates/python/src/domains/bioscience/crnt/mod.rs). Exact scalar inputs can use rational strings such as `"1/3"`.

    | Rust entry point | Key operations |
    | --- | --- |
    | [`network::Species`](../../crates/bioscience/crnt/src/network/mod.rs), `Complex`, `Reaction` | `Species::new(name)` and `symbol`; build a `Complex` from `(Species, u32)` pairs or parse text, then query `coefficient` or `monomial`; use `Reaction::new(reactant, product, rate)` or `Reaction::parse(source, rate)` and inspect `endpoints` and `rate_constant`. |
    | `network::ReactionNetwork` | `new(reactions)`, `new_with_limits(reactions, limits)`; `species`, `reactions`, `stoichiometric_matrix`, `mass_action_odes`, `mass_action_polynomials`, `deficiency`, `conservation_laws`, `jacobian`, `is_complex_balanced`, `steady_state_system`, `minimal_siphons`, `minimal_siphons_with_limit`, `decide_boundary_equilibria`, `decide_multistationarity`. |
    | [`network::SteadyStateSystem`](../../crates/bioscience/crnt/src/network/mod.rs) | `new(&network, limits)` or `network.steady_state_system()`; also re-exported by `dynamics`. Use `equations`, `conservation_forms`, `ideal`, `eliminate`, `positive_locus`, `decide_boundary_steady_state`, `decide_multistationarity`, `count_positive_steady_states`. |
    | [`deficiency::DeficiencyAnalysis`](../../crates/bioscience/crnt/src/deficiency/mod.rs), `LinkageClass`, `ConservationLaw` | `new(&network, limits)`; inspect `stoichiometric_rank`, `deficiency`, `linkage_classes`, `terminal_class_count`, `is_weakly_reversible`, `conservation_laws`, `has_positive_conservation_law`. Linkage classes expose `complex_indices`, `terminal_classes`, `is_strongly_connected`, `deficiency`; conservation laws expose `terms` and `linear_form`. |
    | `deficiency::classify_deficiency_theorems` | Inspect the returned `DeficiencyTheorem`, including `Inconclusive`. |
    | [`dynamics`](../../crates/bioscience/crnt/src/dynamics/mod.rs) | `kinetic_laplacian` (column-conservative in complex order), `complex_balance_residuals`, `complex_balance_binomials`, `is_complex_balanced(&network, &point, max_value_bits)`, `jacobian`, `reduced_jacobian`, `reduced_determinant_sign` (sign of the determinant of the negated restricted Jacobian on the positive orthant, returned as `DeterminantSign`). |
    | [`dynamics::HurwitzAnalysis`](../../crates/bioscience/crnt/src/dynamics/mod.rs) | `from_jacobian(&jacobian, &lambda, limits)`, `characteristic_polynomial`, `coefficients`, `determinants`, `spectral_hopf_conditions` (a `RealFormula`). |
    | [`acr`](../../crates/bioscience/crnt/src/acr/mod.rs), [`bifurcation`](../../crates/bioscience/crnt/src/bifurcation/mod.rs) | Exact guarded ACR and witnesses; parameter loci, folds, spectral Hopf, and equilibrium fibers. |
    | [`reduction`](../../crates/bioscience/crnt/src/reduction/mod.rs), [`stoichiometry_balance`](../../crates/bioscience/crnt/src/stoichiometry_balance/mod.rs) | Regular affine-fast critical graph, admissibility and stability; molecular balancing and integer net pathways. |

    - **Construction and search:** `NetworkLimits::new(species, reactions, complexes, molecularity, rate_bits)` sets bounds; `NetworkLimits::default()` uses `(128, 256, 256, 128, 4096)`. Pass a separate distinct-candidate cap to `minimal_siphons_with_limit(max_candidates)` (Python’s argument is `max_siphons`); `CrntError::SiphonSearchLimit` returns no partial list.
    - **Exact algebra and decisions:** pass [`symrs::math::SymbolicMatrixLimits`](../../crates/symrs/src/math/structures/symbolic_expr_matrix/mod.rs#L96) for CRNT matrices and spectral work (default determinant order 6), [`symrs::real_geometry::CadLimits`](../../crates/symrs/src/math/solving/real_geometry/limits.rs#L12) for real decisions, and [`symrs_algebra::ideal::ideals::ModuleIdealLimits`](../../crates/algebra/src/ideal/ideals.rs#L20) for steady-state ideals and elimination. CAD defaults include 12 variables, 20,000 cells, and 1,000,000 steps.
    - **Errors:** an exhausted bound is an error, not evidence that no solution exists. Rust uses `CrntError` on fallible results. Python maps native domain errors to `ValueError`; argument conversion can fail separately.

??? info "Tests, demo, and benchmarks"

    - `cargo test -p symrs-crnt` includes the [CRNT unit suite](../../crates/bioscience/crnt/src/lib.rs), with deficiency and spectral cases.
    - `cargo test -p symrs-crnt --test crnt_boundary --test crnt_literature_corpus` runs the [boundary regressions](../../crates/bioscience/crnt/tests/crnt_boundary.rs) and the [16-network corpus](../../crates/bioscience/crnt/tests/crnt_literature_corpus.rs) of published models and labeled adaptations. The [correctness audit](../BENCHMARKS.md#part-iii-external-industrial-oracle-audits-soundness-verification) covers 20 classes, 23 positive roots, and 8 boundary witnesses. It compares saturated ideals against independently derived root ideals and checks signs and boundary witnesses separately. Saturation alone neither enforces positivity nor removes every boundary point of a positive-dimensional component.
    - `.venv/bin/python -B -m pytest -p no:cacheprovider python/tests/test_crnt.py python/tests/test_crnt_advanced.py -q` runs the [base](../../python/tests/test_crnt.py) and [advanced Python regressions](../../python/tests/test_crnt_advanced.py). The [engineering demo](../../demos/engineering_bio_verify.py#L78) shows an abstract spectral Hopf check and a siphon query.
    - The [benchmark and audit notes](../BENCHMARKS.md) describe a correctness audit, not a timing benchmark. This crate has no dedicated Cargo benchmark; the [workspace SymPy comparison](../../scripts/bench_sympy_vs_symrs.py) times generic symbolic-matrix operations, not this API.

[Documentation Index](../index.md)
