# Continuum Physics

Use `symrs.continuum` to verify fluid and magnetohydrodynamic solutions, derive plasma dispersion relations, construct integrable waves, or compute elastic wave speeds. The engine returns exact expressions and residuals for the stated models. A zero residual certifies an identity on its domain; a residual that fails to simplify to zero is not by itself a disproof.

## Quick Start

Build a Korteweg–de Vries (KdV) soliton with wave number one and zero phase offset. The returned object contains the physical field and its tau function. Check the tau function in the bilinear KdV equation.

```python
from symrs import parse
from symrs.continuum import integrable_pde

x, t = parse("x"), parse("t")
pulse = integrable_pde.kdv_one_soliton(1, 0, x, t)
assert integrable_pde.kdv_tau_residual(pulse.tau, x, t).is_zero()
assert not pulse.field.is_zero()
```

$$
\tau=1+e^{2(x-4t)},\qquad
u=2\,\partial_x^2\log\tau=2\,\operatorname{sech}^2(x-4t),\qquad
u_t+6uu_x+u_{xxx}=0.
$$

![The same KdV one-soliton at times zero and one](../assets/figures/continuum.svg){ .domain-figure }

*The two snapshots use the exact field above. The crest travels from $x=0$ to $x=4$ while retaining its height and shape.*

## Core Workflows

### Verify the viscous residuals for plane Couette flow

Place parallel plates at $y=0$ and $y=2$. The lower plate is stationary and the upper plate moves at speed $3$. Build the exact flow and check incompressible Navier–Stokes with constant density and viscosity.

```python
from symrs.continuum import fluids

chart = fluids.Geometry.cartesian_2d("t", "x", "y")
flow = fluids.plane_couette(chart, 2, 3)
state = fluids.FluidState(flow.velocity, 2, fluids.PressureLaw.incompressible(flow.pressure))
assert fluids.fluid_residuals(chart, state, fluids.Stress.newtonian(1)).is_zero()
```

$$
\mathbf u=\left(\frac{3y}{2},0,0\right),\qquad
\nabla\cdot\mathbf u=0,\qquad
\rho\,\big(\partial_t\mathbf u+\mathbf u\cdot\nabla\mathbf u\big)+\nabla p-\mu\nabla^2\mathbf u=0.
$$

### Find the wave branches of ideal MHD

Provide the wave vector components parallel and perpendicular to the background magnetic field, then the squared sound and Alfvén speeds. The Friedrichs dispersion polynomial factors into the Alfvén root and two magnetosonic roots in $u=\omega^2$.

```python
from symrs import parse
from symrs.continuum import plasma

u = parse("u")
dispersion = plasma.FriedrichsDispersion(3, 4, 1, 4)
expected = (u - 36) * ((u - 116) * (u - 9) - 144)
assert dispersion.polynomial(u).expand() == expected.expand()
branches = dispersion.branches()
assert branches.alfven_squared == 36
assert dispersion.polynomial(branches.alfven_squared).is_zero()
```

$$
P(u)=(u-36)(u^2-125u+900).
$$

### Find acoustic modes of a cubic crystal

Use stiffnesses $C_{11}=4$, $C_{12}=1$, and $C_{44}=2$. Check the Born stability inequalities, then probe the $[110]$ propagation direction. The eigenvalues of the Christoffel tensor are $\rho v^2$; divide by the mass density before taking square roots to get speeds.

```python
from fractions import Fraction
from symrs.continuum import elasticity

crystal = elasticity.CubicElasticity(4, 1, 2)
assert crystal.born_stability() is True
modes = crystal.acoustic_modes(elasticity.CubicDirection.D110)
assert [mode.eigenvalue for mode in modes] == [Fraction(9, 2), Fraction(3, 2), 2]
```

$$
\Gamma_{ik}=\sum_{j,l} C_{ijkl}n_j n_l,\qquad
\operatorname{spec}\big(\Gamma_{[110]}\big)=\left\{\frac92,\frac32,2\right\}.
$$

## Module Map & Reference

| Module | Python Namespace | Rust Source | Highlights |
| :--- | :--- | :--- | :--- |
| **Fluid Dynamics & MHD** | `fluids` | `crates/physics/continuum/src/fluids/` | Euler, Navier–Stokes and ideal/resistive MHD residuals, exact flow benchmarks, vorticity and helicity, and Grad–Shafranov / Solov’ev equilibria |
| **Plasma Dispersion** | `plasma` | `crates/physics/continuum/src/plasma/` | Cold magnetized multi-fluid Stix parameters & Appleton–Hartree dielectric tensor (`cold`), ideal-MHD fast/slow/Alfvén magnetosonic waves (`mhd`), and Maxwellian kinetic Vlasov–Maxwell dispersion & Landau asymptotics (`kinetic`) |
| **Nonlinear Integrable PDEs** | `integrable_pde` | `crates/physics/continuum/src/integrable_pde/` | KdV, mKdV, and Boussinesq Lax pairs, Miura transformation & defect, Magri bi-Hamiltonian KdV hierarchy & conserved currents, AKNS / matrix zero-curvature residuals (`zero_curvature`), Bäcklund/Darboux soliton builders (`solitons`), and exact Painlevé resonance screening (`painleve`) |
| **Anisotropic Crystal Elasticity** | `elasticity` | `crates/physics/continuum/src/elasticity/` | 3D fourth-order elasticity tensors and engineering / Kelvin–Mandel $6\times 6$ Voigt conversions, isotropic (Lamé / Young–Poisson), cubic, transversely isotropic, and orthotropic media, Christoffel acoustic tensors & high-symmetry cubic wave speeds, and Navier–Cauchy / Beltrami–Michell compatibility residuals |

[Documentation index](../README.md) · [Rust crate](../../crates/physics/continuum/Cargo.toml) · [Python facade](../../python/symrs/continuum.py) · [Native binding](../../crates/python/src/domains/physics/continuum/mod.rs) · [Python tests](../../python/tests/test_continuum.py)
