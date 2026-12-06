# symrs-bio

Exact symbolic models for mathematical biology in the SymRS workspace. Expressions use
arbitrary-precision rational coefficients and symbolic variables. Inputs and outputs are
mathematical objects; the crate does not ingest experimental or sequence data.

## Quick start

```rust
use symrs::{int, sym};
use symrs_bio::phylogenetics::DnaModel;

// JC69 with instantaneous rate 2 to each of the other three states.
let chain = DnaModel::Jc69 { rate: int(2) }.build()?;
assert_eq!(chain.expected_substitutions(&sym("t")), 6 * sym("t"));
# Ok::<(), Box<dyn std::error::Error>>(())
```

## What can I compute?

| Module | Examples of exact outputs |
| --- | --- |
| `phylogenetics` | Reversible nucleotide generators, stationary currents and expected jump counts; transition kernels and rational resolvents; Fourier-coordinate quartet ideals and site likelihoods on trees. |
| `popgen` | Wright–Fisher and Moran diffusion generators, boundary-value solutions, normalized tilted-beta stationary densities, size-change coalescent hazards, Kingman moments, unfolded spectra, neutrality statistics, and two-locus moment systems. |
| `systems` | Rooted enzyme-state tree sums; flux and conservation kernels, elementary flux modes; telegraph PGFs, probabilities and noise; cumulant closure; compartment transfer functions, AUC, terminal half-life, and exact inverse parameter families. |
| `pharmacology` | Structural identifiability, target-mediated drug disposition, periodic steady-state PK, therapeutic-window certificates, symbolic regimen KKT systems, and exact receptor binding and dose-additivity models. |
| `epidemiology` | Symbolic next-generation matrices, Perron-root relations and certified real algebraic values at rational parameter points; Routh stability and local backward branches; coexistence, mutation–selection and invasion criteria. |
| `biophysics` | Finite-chain partition sums and helicity; noncrossing matching counts, formal generating functions and algebraic asymptotics; polymer response; planar neural critical manifolds and Hopf coefficients; passive-cable kernels. |

### Two different questions about the same tree

`LikelihoodTree::site_likelihood` sums over unobserved states given edge transition
matrices. In contrast, `QuartetSplit::invariants` eliminates edge **parameters**
to find polynomial identities that every distribution on a specified split must satisfy:

```rust
use symrs_algebra::GroebnerLimits;
use symrs_bio::phylogenetics::{GroupModel, QuartetSplit};

let panel = [[1,0,1,0], [0,1,0,1], [1,0,0,1], [0,1,1,0]];
let basis = QuartetSplit::AbCd.invariants(GroupModel::Cfn, &panel, GroebnerLimits::default())?;
assert_eq!(basis.len(), 1); // q1010 q0101 = q1001 q0110
assert!(QuartetSplit::AcBd.invariants(GroupModel::Cfn, &panel, GroebnerLimits::default())?.is_empty());
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Core entry points

- `DnaModel::build` returns a `ReversibleDna`. Use `generator`, `balance_residuals`, `transition`, `transition_resolvent` or `expected_substitutions`. `GroupModel` supplies forward/inverse Hadamard transforms. `identifiable_cfn_split` distinguishes an interior edge from a star using six exact pair correlations.
- `FrequencyDiffusion` builds scalar Itô systems and evaluates boundary solutions. `NeutralSpectrum` computes class weights, Tajima’s D and standardized Fay–Wu H. `kingman_moments` takes a sample size and a raw moment order. `PiecewiseDemography`, `ExponentialDemography` and `OhtaKimuraMoments` handle varying clocks and two-locus moments.
- `KingAltman::derive` takes a finite directed state graph; the enzyme module gives mechanisms rather than hard-coding their fitted laws. `Stoichiometry` accepts either a rational matrix or a CRNT network. `Telegraph` exposes a Kummer PGF/PMF, moments, Fano factor and variance split. `PolynomialJumpProcess::closed_moment_rhs` lifts polynomial jump generators to a raw-moment hierarchy and applies an explicit cumulant closure. `CentralImpulseMetrics` and `PositiveTwoCompartmentFiber` distinguish transfer observables from unidentifiable exchange rates.
- `CompartmentalModel::disease_free` gives a `DiseaseFreeLinearization`; use its admissibility, characteristic-polynomial, Perron, and full-equilibrium Routh methods together. `endemic_locus` describes the whole feasible endemic set; `backward_bifurcation` is a local certificate. Ecological fields and derivative tests live in `epidemiology::ecology`.
- `biophysics::{helix,rna,polymer,neural,cable}` separate finite-chain thermodynamics, combinatorics, force response and dynamics. The long-chain WLC expansion uses the exact Legendre recurrence: in dimensionless load `h`, its first two nonzero extension terms are `2h/3 − 44h³/135`. It is not the global Marko–Siggia interpolation.

### Pharmacology workflows

- `pharmacology::identifiability` distinguishes local recovery, global recovery, and missing measurements for rational ODEs. Its structural conclusions are generic, not claims about sensitivity to noise or about singular parameter values.
- `pharmacology::tmdd` supplies the exact full balances and the QE/QSS binding closures. The reduced equations describe the slow regime, not the initial fast transient. `tmdd::repeated` treats **linear** elimination and reports peak-based accumulation relative to one dose of the same route.
- `pharmacology::dosing` separates certification over a full parameter box from the necessary KKT conditions of a schedule optimization problem. Resource exhaustion or a threshold the enclosure cannot separate does not certify safety.
- `pharmacology::allostery` derives site occupancy and cooperativity from equilibrium binding coefficients. Bliss and Loewe compare an observed response against different reference models; neither establishes clinical benefit.

### Conventions that affect interpretation

- Nucleotide rows run **from** the initial state, in A, C, G, T order. Clock rates are not automatically normalized. The distance is the expected number of jumps, not the probability of observing a different endpoint. For GTR, `transition_resolvent` gives an exact rational answer even at eigenvalue collisions; specialize rates before asking for a time-domain spectral formula on a collision locus.
- Population size counts **gene copies**. For frequency `x`, the instantaneous neutral variance is `x(1−x)/N` (Wright–Fisher) or `2x(1−x)/N` (Moran clock). Kingman time uses pair rate one, and the SFS is unfolded. Fixation formulae use absorbing boundaries, not recurrent mutation.
- Enzyme-state rates are pseudo-first order at fixed ligand concentrations. Telegraph noise is split conditional on the stationary random intensity. Cumulant closures are explicit approximations to a hierarchy, not exact laws for an arbitrary distribution. PK terminal half-life describes the slow observable exponential, not necessarily the first time a bolus response halves.
- New-infection flows and other infected transitions must be distinguished by the model author: their difference alone does not determine an epidemiological decomposition. At an admissible disease-free point the crate differentiates those fields, forms `F V⁻¹`, and certifies its Perron root. Local stability, a local backward branch, and global bistability are distinct claims.
- Helix and noncrossing-matching models are homogeneous, sequence-independent statistical models. Free and bound ends differ. Polymer interpolations and asymptotic approximations are labeled as such. Hopf coefficients require a valid rational-field equilibrium and mode supported by the control backend.

All calculations are in-process Rust. Symbolic denominators can introduce domain conditions; inspect them rather than stripping them when interpreting an answer. Gröbner elimination and other combinatorial routines expose limits or typed errors rather than silently returning incomplete answers.

Contributors: see the [workspace guide](../../../AGENTS.md).
