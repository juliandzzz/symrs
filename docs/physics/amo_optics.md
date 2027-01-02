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

### Derive MP2 and coupled-cluster contractions

Use `manybody` to derive equations from the normal-ordered Hamiltonian. `derive_ccsd` returns the correlation energy and projected singles and doubles residuals, not solved amplitudes. `derive_eom_ccsd` returns normal-ordered EOM-EE-CCSD blocks, not excitation eigenvalues. Select `restricted_closed_shell` for closed-shell spatial tensors; the default uses spin orbitals. Amplitude indices are particle-first.

```python
from fractions import Fraction
from symrs.amo_optics import manybody

equations = manybody.derive_ccsd()
assert equations.singles.output_spaces == ["virtual", "occupied"]
mp2 = manybody.mp2_correlation_energy()
assert mp2.terms[0][0] == Fraction(1, 4)
assert manybody.mp2_inverse_gap(2, 3, -1, -2) == Fraction(-1, 8)
plans, = mp2.plan_contractions()
balanced = next(plan for plan in plans if plan.is_balanced)
assert balanced.flops_at(2, 3) > 0
assert "symrs_mp2" in mp2.generate_c99_kernel("mp2")
assert "pub fn symrs_mp2" in mp2.generate_rust_kernel("mp2")
```

$$
E_{\mathrm{MP2}}=\frac14\sum_{a b i j}
\frac{\langle ab\Vert ij\rangle\langle ij\Vert ab\rangle}
{\varepsilon_i+\varepsilon_j-\varepsilon_a-\varepsilon_b}.
$$

The planner keeps competing schedules as polynomials in the occupied and virtual orbital counts. Both emitters select the same balanced schedule for each term. Their generated kernels use floating-point tensors with caller-owned scratch; the derivations and cost models are exact.

### Contract normal-ordered blocks with SeQuant v2

`manybody.wick` contracts operators across blocks, never within a normal-ordered block. By default it returns full contractions in the Fermi vacuum. The closed spin line below gives a factor of two for a restricted closed shell.

```python
from symrs.amo_optics import manybody

axes = ["occupied", "virtual"]
pair = manybody.Network(axes, 2)
blocks = [[("create", 0), ("annihilate", 1)], [("create", 1), ("annihilate", 0)]]
assert manybody.wick(pair, blocks) == [(1, pair)]
assert manybody.wick(pair, blocks, reference="restricted_closed_shell") == [(2, pair)]
```

The first `output_rank` axes are free. In $d_i=\sum_a A_{ia}B_{aa}C_a$, axis 1 selects the diagonal of $B$ and is summed once across all three factors. Supply flat row-major arrays in factor order.

```python
from symrs.amo_optics import manybody

net = manybody.Network(["occupied", "virtual"], 1, [("A", [0, 1]), ("B", [1, 1]), ("C", [1])])
cost, tree = net.plan([2, 2])
inputs = [[1, 2, 3, 4], [2, 99, 99, 3], [1, 1]]
assert net.contract([2, 2], inputs) == [8, 18]
```

`plan` returns the arithmetic cost and contraction tree for the given axis sizes. Both `plan` and `contract` accept `strategy="greedy"` instead of the default `"optimal"`.

### Analyze normal modes, Fermi resonances, and reaction rates

For an idealized right-angle water geometry, differentiate two bond lengths and the bend to form the Wilson matrix $B$. Supply one mass per atom and a synthetic diagonal force matrix $F$ to recover three squared frequencies without numerical eigensolvers.

```python
from fractions import Fraction
from symrs.amo_optics import vibrational as vib

coord = vib.InternalCoordinate
sites = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
coordinates = [coord.bond(0, 1), coord.bond(0, 2), coord.angle(1, 0, 2)]
b = vib.wilson_b(coordinates, sites)
g = vib.wilson_g(b, [16, 1, 1])
f = [[8, 0, 0], [0, 8, 0], [0, 0, 4]]
modes = vib.gf_spectrum(f, g, "lambda")
assert [m.compare_rational(x) for m, x in zip(modes, [8, Fraction(17, 2), 9])] == [0, 0, 0]

model = vib.Vpt2([4, 2], [([0, 1, 1], 2)])
pair, = model.energy([1, 0], max_detuning=0).resonances
assert pair.states == ([0, 2], [1, 0]) and pair.coupling_squared == Fraction(1, 64)
wigner = vib.wigner_correction(2, 1)
assert vib.eyring_tst(1, 1, 0, wigner) == Fraction(7, 6)
assert vib.EckartBarrier(3, 1, 1).transmission(2) == 0  # channel threshold
reactant = vib.beyer_swinehart([1, 2, 2], 6)
dividing_surface = vib.beyer_swinehart([1], 6)
assert vib.rrkm_on_grid(reactant, dividing_surface, 4, 2, 3, 2) == Fraction(3, 4)
```

$$
G=BM^{-1}B^{\mathsf T},\qquad \det(\omega^2 I-GF)=0,\qquad
k_{\mathrm{RRKM}}(E)=\frac{N^\ddagger(E-E_0)}{h\,\rho(E)}.
$$

`ZMatrix` converts between internal coordinates and a canonical Cartesian frame. At a linear center, use two transverse `InternalCoordinate.linear_bend` components instead of differentiating the singular angle. VPT2 rejects exact coupled degeneracies by default; `max_detuning=0` omits and reports exactly degenerate pairs but does not diagonalize a coupled polyad. The Wigner factor is a high-temperature approximation; `EckartBarrier` supplies the exact symbolic transmission for its one-dimensional model.

### Count substitution orbits and fill an exact Hückel spectrum

Build a labeled benzene skeleton with one carbon per vertex and aromatic bond labels. Compute its automorphism action and count inequivalent two-color substitutions. Hückel theory uses the same skeleton but ignores the bond order, with one equivalent orbital per site and negative hopping parameter $\beta$.

```python
from fractions import Fraction
from symrs.amo_optics import molgraph

benzene = molgraph.MolecularGraph(
    [molgraph.Atom(6)] * 6,
    [molgraph.Bond(i, (i + 1) % 6, molgraph.BondOrder.Aromatic) for i in range(6)],
)
symmetry = molgraph.molecular_symmetry(benzene)
assert symmetry.group_order == 12
assert symmetry.cycle_index.count_colorings(2) == 13
assert molgraph.matching_numbers(benzene).hosoya_index == 18
spectrum = molgraph.huckel_spectrum(
    benzene, 6, bond_orders=[(0, 1)], enclosure_width=Fraction(1, 10**9),
)
bond_order = spectrum.coulson_bond_orders[0, 1].enclosure
assert bond_order is not None and bond_order.contains(Fraction(2, 3))
```

$$
Z_G(s_1,\ldots,s_n)=\frac1{|G|}\sum_{g\in G}\prod_{k=1}^n s_k^{c_k(g)},
\qquad H=\alpha I+\beta A.
$$

Use `cycle_index.inventory` to count orbits by substituent multiplicities. `stereochemistry` certifies supplied carbon ligand frames before counting orientation orbits; it does not infer stereocenters. `CyclohexaneFaces` counts relative up/down assignments under proper rotations of a planar ring, not chair conformations.

## Module Map & Reference

| Module | Python Namespace | Rust Source | Highlights |
| :--- | :--- | :--- | :--- |
| **Quantum Optics** | `qoptics` | `crates/physics/amo-optics/src/qoptics/` | Weyl/Moyal star products & commutators (`moyal`), exact Wigner, Husimi $Q$, and Glauber–Sudarshan $P$ distributions/characteristics for Fock, coherent, squeezed, and cat states (`states`), multimode Gaussian symplectic algebra, Williamson invariants & TMSV logarithmic negativity (`gaussian`), and Jaynes–Cummings / open-cavity Lindblad dynamics (`cavity`) |
| **AMO & Quantum Chemistry** | `amo` | `crates/physics/amo-optics/src/amo/` | Wigner–Eckart reduced matrix elements & exact angular couplings (`angular`), molecular point-group character projections & SALCs (`point_group`), and exact Boys functions plus Obara–Saika Gaussian overlap, kinetic, nuclear attraction, and two-electron repulsion integrals (`integrals`) |
| **Classical Electrodynamics & Optics** | `optics` | `crates/physics/amo-optics/src/optics/` | Vector spherical harmonics (`spherical`), Lorenz–Mie scattering coefficients & cross sections (`mie`), bulk anisotropic Fresnel matrix/determinant/dispersion & ordinary/extraordinary indices (`media`), Jones/Mueller polarization calculus (`polarization`), Zernike aberration polynomials (`zernike`), and ABCD paraxial / Gaussian beam propagation (`paraxial`) |
| **Quantum Chemistry Many-Body** | `manybody` | `crates/physics/amo-optics/src/amo/manybody/` | SeQuant v2 Wick expansion and exact network contraction; MP2, CCSD, and EOM-EE-CCSD tensor derivation; Pareto contraction planning and C99/Rust kernel emission |
| **Vibrational Spectroscopy & Kinetics** | `vibrational` | `crates/physics/amo-optics/src/amo/vibrational/` | Z-matrices, Wilson B/G and exact normal modes, VPT2/Fermi resonances, Eyring/Wigner/Eckart and RRKM rates |
| **Molecular Graphs** | `molgraph` | `crates/physics/amo-optics/src/amo/molgraph/` | BSGS automorphisms, Pólya substitution and signed stereochemistry, matching/Hosoya/Wiener, and certified Hückel observables |

[Documentation index](../index.md) · [Rust crate](../../crates/physics/amo-optics/Cargo.toml) · [Python facade](../../python/symrs/amo_optics.py) · [Native binding](../../crates/python/src/domains/physics/amo_optics/mod.rs) · [Python tests](../../python/tests/test_amo_optics.py) · [Chemistry and graph tests](../../python/tests/test_quantum_chemistry_and_molgraph.py)
