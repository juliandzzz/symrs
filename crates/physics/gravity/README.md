# Symbolic gravity in SymRS

`symrs-gravity` computes perturbation equations and observables from exact rational numbers and symbolic expressions. A separate high-precision continued-fraction solver checks the fundamental Schwarzschild quasinormal frequency.

```sh
cargo run -p symrs-examples --example schwarzschild
cargo test -p symrs-gravity --all-targets
```

The example differentiates the Schwarzschild superpotential, checks both partner potentials as multivariate rational identities, then finds the damped gravitational quadrupole by secant iteration. The printed residual is evaluated with a deeper continued fraction than the one used to find the root.

| Family | What to use | Conventions that affect interpretation |
| --- | --- | --- |
| Black-hole perturbations | `bhpt::{schwarzschild, teukolsky, spectrum, response}` | Fourier modes are `exp(i m φ − i ω t)`. The angular eigenvalue `A` differs from the radial `λ=A+(aω)²−2maω`. The Darboux transformation preserves reflection probability, not reflection phase; its algebraically special kernel is excluded. |
| Static tides and low frequency | `bhpt::response` | The four-dimensional conservative Love coefficient is the real part of an analytically continued connection coefficient. Rotating, nonaxisymmetric modes can have an imaginary response. In higher dimensions the scalar and tensor-type gravitational responses can be finite, logarithmically running, or zero. The MST hypergeometric weights and near-horizon series are through `(2Mω)²`, for supported multipoles of subextremal Kerr. |
| Bound and unbound two-body motion | `pn_eft::{dynamics, harmonic}` | ADM momenta are canonical; harmonic-coordinate velocities are not. Use the harmonic Noether energy or the contact displacement to compare charts. The reduced angular momentum `j=J/(GMμ)` is not the physical impact parameter in units of `GM`. |
| Multipolar radiation | `pn_eft::radiation` | Cartesian index multiplicities replace explicit permutation sums; an STF projection does not assume the input vector is normalized. Input moments to the radiation sum are STF *radiative derivatives*. The binary flux routines derive the circular relative 1PN correction and the Newtonian eccentric orbit average. |
| Cosmology | `cosmology::{perturbations, bootstrap, conformal, structure}` | Scalar wavefunctions need an interaction and boundary data. Constant bulk `λφ³` for the conformally coupled scalar produces a logarithm and dilogarithms, not the rational constant-rescaled-coupling seed. The massless example is a time-derivative cubic. Tree-level boundary contractions convert real wavefunction coefficients to connected in-in correlators. EdS `F₃` is symmetrized and includes the opposite-momentum loop limit. |

The public APIs document input domains, expansion orders, normalizations, and primary references. Symbolic field identities hold on the common nonsingular domain; the numeric QNM residual is not an interval proof of uniqueness. See the [workspace agent guide](../../../AGENTS.md) for contributor conventions.
