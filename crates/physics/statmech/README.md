# Exact statistical mechanics

`symrs-statmech` studies lattice spin models, perturbative renormalization groups and finite stochastic systems without replacing identities by numerical sampling. The APIs return rational functions, symbolic expressions, or polynomials with an explicit root-selection rule.

```rust
use symrs_statmech::integrable::vertex::VertexModel;
use symrs_statmech::integrable::ising::high_temperature_series;
use num_rational::BigRational;

// Check the full identity in the spectral parameters, not just at a pair of values.
assert!(VertexModel::Xxz.verify_yang_baxter()?);
assert!(VertexModel::Xxz.verify_transfer_commutation(3)?);

// [t²] (−βf − log 2), with t = tanh(βJ).
let coefficients = high_temperature_series(6)?;
assert_eq!(coefficients[2], BigRational::from_integer(1.into()));
# Ok::<(), Box<dyn std::error::Error>>(())
```

## What can be computed?

- **Lattice models.** `integrable::yang_baxter` tests arbitrary two-site rational-function matrices and returns the first unequal matrix element. `integrable::vertex` builds XXX and XXZ transfer matrices and their regular logarithmic derivatives. `integrable::bethe` provides periodic scattering equations, string data, finite-chain coordinate solutions and independent exact spin-sector spectra. The generic interacting six-site, three-magnon spectrum uses gap-coordinate matching; it is not a list of finite rapidity triples. `integrable::ising` expands the infinite square-lattice pressure on either side of criticality.
- **Critical phenomena.** `rg::flow` differentiates polynomial beta functions, solves supported real polynomial fixed-point systems, and lifts regular perturbative branches. It provides three-loop O(N) and hypercubic scalar profiles and derives the Wilson–Fisher exponents through ε². `rg::stability` computes exact fixed-point characteristic polynomials and supported explicit roots. `rg::critical` supplies projected Gross–Neveu and Potts profiles; their field and mass conventions are model-specific. `rg::landau` constructs critical and tricritical exponents, spinodals, and verified coexistence curves and latent heats for the scalar sextic free energy.
- **Stochastic dynamics.** `noneq::markov` analyzes finite irreducible continuous-time chains, including multiple physical channels between the same two states. A current on a two-state system with just one reversible channel cannot sustain steady winding; the two-state ring uses two channels. For positive-rate two- and three-state rings, the SCGF and current rate functions retain the physical algebraic branch. `noneq::work` builds forward and reverse work laws for driven harmonic and two-level systems. `noneq::response` generates the bulk Itô MSRJD integrand from an SDE and checks the positive-lag equilibrium FDT for a supplied response and correlation.
- **Chemical thermodynamics.** `thermodynamics::eos` constructs cubic equations of state and one-fluid mixtures with exact critical constants, spinodals and fugacities. `thermodynamics::activity` derives partial-molar activity coefficients from excess Gibbs energy and verifies Gibbs–Duhem. `thermodynamics::phase_stability` isolates physical and unphysical compressibility roots with multiplicities, compares physical roots with outward Gibbs bounds, verifies the activity-form tangent plane on the closed simplex, and certifies binary eutectics. Overlapping Gibbs bounds and exhausted subdivision budgets are not stability certificates.

Periodic Hamiltonians use unit nearest-neighbor exchange and zero energy for the all-up state. This rescaling and vacuum-energy subtraction are explicit and distinct from the *raw* transfer-matrix logarithmic derivative. Positive RG stability eigenvalues correspond to attraction in the infrared (`β = μ dg/dμ`).

Run `cargo test -p symrs-statmech --all-targets` for the verification suite. For contributor conventions, see [AGENTS.md](../../../AGENTS.md).
