# Black Holes, Gravitational Waves & Cosmology

Use `symrs.gravity` to build black-hole perturbation equations, compute compact-binary energy and flux expansions, and analyze cosmological perturbations. Symbolic equations and series coefficients are exact at the stated order; numerical quasinormal-mode frequencies are approximations. The conventions below set $G=c=1$.

## Quick Start

Compare the odd- and even-parity potentials for Schwarzschild gravitational perturbations with $\ell=2$. Set the mass to one and evaluate at the photon sphere $r=3M$. The potentials are functions of the areal radius $r$, but the wave equation differentiates with respect to the tortoise coordinate $r_*$.

```python
from fractions import Fraction
from symrs.gravity import bhpt

axial = bhpt.regge_wheeler(3, 1, 2, spin=2)
polar = bhpt.zerilli(3, 1, 2)
assert axial == Fraction(4, 27)
assert polar == Fraction(110, 729)
```

$$
\frac{\mathrm d^2\Psi}{\mathrm d r_*^2}+(\omega^2-V)\Psi=0,
\qquad \frac{\mathrm d r_*}{\mathrm d r}=f^{-1},\qquad f=1-\frac{2M}{r}.
$$

$$
V_{\mathrm{RW}}=f\left(\frac{\ell(\ell+1)}{r^2}-\frac{6M}{r^3}\right),\qquad
V_{\mathrm Z}=\frac{2f\,\big[\lambda^2(\lambda+1)r^3+3\lambda^2Mr^2+9\lambda M^2r+9M^3\big]}
{r^3(\lambda r+3M)^2},\qquad \lambda=\frac{(\ell-1)(\ell+2)}{2}.
$$

![Axial Regge–Wheeler and polar Zerilli potential barriers for Schwarzschild gravitational perturbations at ell equals two](../assets/figures/gravity.svg){ .domain-figure }

*The plot compares $M^2 V(r)$ against $r/M$ on the exterior $r>2M$. Both potentials vanish toward the horizon and at infinity, but their barrier shapes differ.*

## Core Workflows

### Compute the fundamental Schwarzschild quasinormal mode

Use the numerical Leaver solver for the fundamental gravitational quadrupole. Check its continued-fraction residual at a deeper truncation; agreement at two depths checks convergence but is not an interval certificate.

```python
from symrs.gravity import bhpt

omega = bhpt.schwarzschild_gravitational_fundamental()
assert abs(complex(omega) - (0.373671684418 - 0.088962315689j)) < 1e-12
assert abs(complex(bhpt.schwarzschild_leaver_residual(-2, 2, omega, 1536))) < 1e-16
```

$$
M\omega\simeq 0.373671684418-0.088962315689\,i.
$$

The negative imaginary part describes decay with the time dependence $e^{-i\omega t}$.

### Expand the circular binding energy through 2PN

Supply the symmetric mass ratio $\nu=m_1m_2/M^2$ for total mass $M=m_1+m_2$, and the frequency variable $x=(M\Omega)^{2/3}$. Taking $\nu=0$ checks the test-particle limit of the reduced binding energy $E_b/\mu$. Each coefficient is exact but the approximation applies in the weak-field regime $x\ll 1$.

```python
from fractions import Fraction
from symrs.gravity import pn_eft

x = Fraction(1, 10)
energy = pn_eft.circular_binding_energy_2pn(0, x)
assert energy.through_2pn() == -x / 2 + 3 * x**2 / 8 + 27 * x**3 / 16
```

$$
\frac{E_b}{\mu}=-\frac{x}{2}+\frac{9+\nu}{24}x^2+\frac{81-57\nu+\nu^2}{48}x^3+O(x^4).
$$

### Evaluate leading slow-roll observables

Give the first two Hubble-flow parameters to `slow_roll_spectrum`. The returned tilts and tensor-to-scalar ratio are the leading-order expressions for the single-field slow-roll model, not predictions beyond that approximation.

```python
from fractions import Fraction
from symrs.gravity import cosmology

spectrum = cosmology.slow_roll_spectrum("1/100", Fraction(1, 50))
assert spectrum.scalar_tilt_minus_one == Fraction(-1, 25)
assert spectrum.tensor_tilt == Fraction(-1, 50)
assert spectrum.tensor_to_scalar == Fraction(4, 25)
```

$$
n_s-1=-2\epsilon_1-\epsilon_2,\qquad n_t=-2\epsilon_1,\qquad r=16\epsilon_1.
$$

## Module Map & Reference

| Module | Python Namespace | Rust Source | Highlights |
| :--- | :--- | :--- | :--- |
| **Black Hole Perturbation Theory** | `bhpt` | `crates/physics/gravity/src/bhpt/` | Regge–Wheeler & Zerilli potentials/ODEs and Chandrasekhar Darboux isospectrality (`schwarzschild`), Kerr Teukolsky radial/angular ODEs & spin-weighted spheroidal eigenvalues (`teukolsky`), Leaver continued-fraction QNM recurrence (`spectrum`), and MST / static Kerr / higher-dimensional Tangherlini tidal Love numbers (`response`) |
| **PN / PM / EOB Few-Body Gravity** | `pn_eft` | `crates/physics/gravity/src/pn_eft/` | Cartesian STF multipole algebra (`harmonic`), conservative PN/EOB/post-Minkowskian dynamics and quadrupolar tidal scattering (`dynamics`), and multipolar gravitational-wave radiation & circular-orbit fluxes (`radiation`) |
| **Cosmology & EFTofLSS** | `cosmology` | `crates/physics/gravity/src/cosmology/` | Conformal-time FLRW background (`conformal`), Mukhanov–Sasaki / Bardeen cosmological perturbations & slow-roll observables (`perturbations`), inflationary cosmological bootstrap / in-in correlators (`bootstrap`), and subhorizon EdS SPT / EFTofLSS kernels (`structure`) |

[Documentation index](../README.md) · [Rust crate](../../crates/physics/gravity/Cargo.toml) · [Python facade](../../python/symrs/gravity.py) · [Native binding](../../crates/python/src/domains/physics/gravity/mod.rs) · [Python tests](../../python/tests/test_gravity.py)
