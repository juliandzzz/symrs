# Symbolic gravity in SymRS

`symrs-gravity` computes perturbation equations and observables from exact rational numbers and symbolic expressions. A separate high-precision continued-fraction solver finds seeded Schwarzschild quasinormal frequencies.

```sh
cargo run -p symrs-examples --example schwarzschild
cargo test -p symrs-gravity --all-targets
```

The example differentiates the Schwarzschild superpotential, checks both partner potentials as multivariate rational identities, then finds the damped gravitational quadrupole by secant iteration. The printed residual is evaluated with a deeper continued fraction than the one used to find the root.

For other spin and multipole labels, pass two nearby complex seeds to `bhpt::spectrum::schwarzschild_leaver_root`; the seeds select the branch. For example, `bhpt.schwarzschild_leaver_root(0, 0, 0.10-0.09j, 0.12-0.12j)` gives the scalar fundamental in units of `Mω`. The deeper residual check is not a proof of uniqueness or a bound on the omitted tail.

| Family | What to use | Conventions that affect interpretation |
| --- | --- | --- |
| Black-hole perturbations | `bhpt::{schwarzschild, teukolsky, spectrum, response}` | Fourier modes are `exp(i m φ − i ω t)`. The angular eigenvalue `A` differs from the radial `λ=A+(aω)²−2maω`. The Darboux transformation preserves reflection probability, not reflection phase; its algebraically special kernel is excluded. |
| Static tides and low frequency | `bhpt::response` | Static Kerr response accepts a real symbolic spin `χ` and keeps the subextremal domain `-1 < χ < 1` on spin-dependent expressions. The four-dimensional conservative Love coefficient vanishes, but rotating, nonaxisymmetric modes can have an imaginary connection coefficient. The MST series through `(2Mω)²` still requires exact rational spin and a supported multipole. In higher dimensions the tidal response can be finite, logarithmically running, or zero. |
| Bound and unbound two-body motion | `pn_eft::{dynamics, harmonic}` | ADM momenta are canonical; harmonic-coordinate velocities are not. Use the harmonic Noether energy or the contact displacement to compare charts. The reduced angular momentum `j=J/(GMμ)` is not the physical impact parameter in units of `GM`. |
| Multipolar radiation | `pn_eft::radiation` | Cartesian index multiplicities replace explicit permutation sums; an STF projection does not assume the input vector is normalized. Input moments to the radiation sum are STF *radiative derivatives*. The binary flux routines derive the circular relative 1PN correction and the Newtonian eccentric orbit average. |
| Cosmology | `cosmology::{perturbations, bootstrap, conformal, structure}` | Scalar wavefunctions need an interaction and boundary data. Constant bulk `λφ³` for the conformally coupled scalar produces a logarithm and dilogarithms, not the rational constant-rescaled-coupling seed. The massless example is a time-derivative cubic. Tree-level boundary contractions convert real wavefunction coefficients to connected in-in correlators. EdS `F₃` is symmetrized and includes the opposite-momentum loop limit. |

The public APIs document input domains, expansion orders, normalizations, and primary references. Symbolic field identities hold on the specified domain. See the [workspace agent guide](../../../AGENTS.md) for contributor conventions.
