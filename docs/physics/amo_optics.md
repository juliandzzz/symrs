# Quantum Optics, AMO & Classical Optics

Use `symrs.amo_optics` to compute phase-space distributions and Gaussian transformations, evaluate atomic and molecular matrix elements, or propagate polarization through optical elements. The symbolic routines preserve exact expressions and rational parameters; numerical evaluators are available where you need floating-point values instead.

## Quick Start

Compare the vacuum and one-photon Fock state in dimensionless quadratures $x,p$ with $\hbar=1$. Both have Wigner functions, but only the one-photon function becomes negative near the origin. Ask the library for an exact negativity witness.

```python
from symrs import pi
from symrs.amo_optics import qoptics

vacuum = qoptics.SingleModeState.fock(0)
photon = qoptics.SingleModeState.fock(1)
witness = photon.wigner_negativity()
assert witness is not None and witness.point == (0, 0)
assert witness.value == photon.wigner(0, 0) == -vacuum.wigner(0, 0)
assert witness.value == -1 / pi
```

$$
R^2=x^2+p^2,\qquad W_0(x,p)=\frac{e^{-R^2}}{\pi},\qquad
W_1(x,p)=\frac{(2R^2-1)e^{-R^2}}{\pi}.
$$

![Vacuum and single-photon Wigner functions on a shared phase-space color scale centered at zero](../assets/figures/amo_optics.svg){ .domain-figure }

*The vacuum is an everywhere positive Gaussian. The single-photon state has a negative center surrounded by a positive ring, so its Wigner function cannot be interpreted as a classical phase-space probability density.*

## Core Workflows

### Squeeze a two-mode vacuum without losing purity

Apply a Gaussian unitary with squeezing parameter $r=1/2$ to the vacuum covariance. The transformation changes the quadrature correlations but leaves the symplectic eigenvalues unchanged. The logarithmic negativity of the two-mode squeezed vacuum measures entanglement in natural-log units.

```python
from fractions import Fraction
from symrs.amo_optics import qoptics

r = Fraction(1, 2)
vacuum = qoptics.Covariance.vacuum(2)
squeezed = vacuum.transformed(qoptics.two_mode_squeezing(r))
assert squeezed.uncertainty() is True and squeezed.purity() == 1
assert squeezed.williamson_spectrum().eigenvalues == [Fraction(1, 2)] * 2
assert qoptics.tmsv_log_negativity(r) == 1
```

$$
V_{\mathrm{out}}=S V_{\mathrm{vac}}S^\mathsf T,\qquad
\nu_1=\nu_2=\tfrac12,\qquad E_{\mathcal N}=2|r|.
$$

### Compute Gaussian integrals and check an angular selection rule

At a shared center, an $s$ Gaussian and a $p_x$ Gaussian with the same exponent have zero overlap by parity. The integral routine uses unnormalized Cartesian primitives. Boys integrals used in Coulomb terms also have an exact zero-argument limit.

```python
from fractions import Fraction
from symrs import pi
from symrs.amo_optics import amo

s = amo.CartesianGaussian(1, (0, 0, 0))
px = amo.CartesianGaussian(1, (0, 0, 0), powers=(1, 0, 0))
assert amo.overlap_exact(s, px).is_zero()
assert amo.nuclear_attraction_exact(s, s, [0, 0, 0], 1) == -pi
assert amo.boys_expr(2, 0) == Fraction(1, 5)
```

$$
\langle s\mid p_x\rangle=0,\qquad
F_m(T)=\int_0^1 u^{2m}e^{-Tu^2}\,\mathrm du,\qquad F_m(0)=\frac{1}{2m+1}.
$$

### Pass circular polarization through a linear polarizer

Prepare the field $(1,i)$ and use a Jones polarizer aligned with the first axis. Convert the same element to its Mueller matrix to propagate Stokes parameters directly. The resulting Stokes vector describes pure linear polarization with half of the input intensity.

```python
from symrs.amo_optics import optics

field = (optics.ComplexExpr.from_real(1), optics.ComplexExpr(0, 1))
incoming = optics.PurePolarizationCertificate(field).stokes()
polarizer = optics.JonesMatrix.linear_polarizer(0)
outgoing = polarizer.to_mueller().apply(incoming)
assert (incoming.components, outgoing.components) == ((2, 0, 0, 2), (1, 1, 0, 0))
assert optics.PurePolarizationCertificate(polarizer.apply(field)).verify_stokes(outgoing) is True
```

$$
J=\begin{pmatrix}1&0\\0&0\end{pmatrix},\qquad
(I,Q,U,V)_{\mathrm{in}}=(2,0,0,2)\longmapsto (1,1,0,0).
$$

## Module Map & Reference

| Module | Python Namespace | Rust Source | Highlights |
| :--- | :--- | :--- | :--- |
| **Quantum Optics** | `qoptics` | `crates/physics/amo-optics/src/qoptics/` | Weyl/Moyal star products & commutators (`moyal`), exact Wigner, Husimi $Q$, and Glauber–Sudarshan $P$ distributions/characteristics for Fock, coherent, squeezed, and cat states (`states`), multimode Gaussian symplectic algebra, Williamson invariants & TMSV logarithmic negativity (`gaussian`), and Jaynes–Cummings / open-cavity Lindblad dynamics (`cavity`) |
| **AMO & Quantum Chemistry** | `amo` | `crates/physics/amo-optics/src/amo/` | Wigner–Eckart reduced matrix elements & exact angular couplings (`angular`), molecular point-group character projections & SALCs (`point_group`), and exact Boys functions plus Obara–Saika Gaussian overlap, kinetic, nuclear attraction, and two-electron repulsion integrals (`integrals`) |
| **Classical Electrodynamics & Optics** | `optics` | `crates/physics/amo-optics/src/optics/` | Vector spherical harmonics (`spherical`), Lorenz–Mie scattering coefficients & cross sections (`mie`), bulk anisotropic Fresnel matrix/determinant/dispersion & ordinary/extraordinary indices (`media`), Jones/Mueller polarization calculus (`polarization`), Zernike aberration polynomials (`zernike`), and ABCD paraxial / Gaussian beam propagation (`paraxial`) |

[Documentation index](../README.md) · [Rust crate](../../crates/physics/amo-optics/Cargo.toml) · [Python facade](../../python/symrs/amo_optics.py) · [Native binding](../../crates/python/src/domains/physics/amo_optics/mod.rs) · [Python tests](../../python/tests/test_amo_optics.py)
