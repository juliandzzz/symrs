# Condensed Matter & Band Topology

Use `symrs.condmat` to construct symmetry-constrained Hamiltonians, compute Bloch-band geometry and response, and derive effective lattice models. The symbolic and rational branches preserve exact coefficients, including rational real–imaginary pairs. Sampled Bloch eigensystems and Wilson loops instead use numerical matrices on a finite mesh.

## Quick Start

Construct the two-band Qi–Wu–Zhang model at mass parameter $m=-1$. Evaluate the lower-band Berry curvature at the center of the Brillouin zone without choosing an eigenvector gauge. At this point the direct gap is $2$, so the nonzero-gap condition is satisfied.

```python
from symrs import parse, symbols
from symrs.condmat import topology

kx, ky = symbols("kx", "ky")
model = topology.TwoBand(0, "sin(kx)", "sin(ky)", "-1 + cos(kx) + cos(ky)")
curvature = model.geometry(topology.Band.Minus, kx, ky).curvature
at_origin = curvature.subs({kx: 0, ky: 0}).simplify()
assert at_origin.without_conditions() == parse("1/2")
```

$$
H(\mathbf k)=\mathbf d\cdot\boldsymbol\sigma,\qquad
\mathbf d=(\sin k_x,\sin k_y,-1+\cos k_x+\cos k_y),
\qquad \Omega^-_{xy}=\frac{\mathbf d\cdot(\partial_{k_x}\mathbf d\times\partial_{k_y}\mathbf d)}{2|\mathbf d|^3}.
$$

![Occupied-band Berry curvature and x-directed Wilson-loop center of the Qi–Wu–Zhang model at mass minus one](../assets/figures/condmat.svg){ .domain-figure }

*The left panel shows the curvature across the Brillouin torus. The right follows the Wilson-loop center in turns as $k_y$ varies: in the library’s conventions the band has Chern number $+1$, while the center winds by $-1$.*

## Core Workflows

### Compute a sampled Chern number and Hall response

Use a periodic mesh with $k_x$ varying fastest and do not duplicate the endpoint. Sample the lowest band, then use its Chern number in the quantized Hall response (here in units with $e=h=1$). The calculation requires a gapped occupied subspace; when using a new model, check that the mesh resolves the gap and that the result is stable under refinement.

```python
from math import cos, sin, tau
from symrs.condmat import response, topology

nx, ny = 16, 24
hamiltonians = []
for j in range(ny):
    y = tau * j / ny
    for i in range(nx):
        x = tau * i / nx
        diagonal = -1 + cos(x) + cos(y)
        off_diagonal = complex(sin(x), -sin(y))
        hamiltonians.append(topology.BlochHamiltonian(
            [[diagonal, off_diagonal], [off_diagonal.conjugate(), -diagonal]]
        ))
occupied = topology.OccupiedBands.sample((nx, ny), 1, hamiltonians)
assert occupied.chern_number() == 1
assert len(occupied.wilson_x()) == ny
assert response.tknn_conductivity(occupied.chern_number(), 1, 1) == 1
```

$$
C=\frac{1}{2\pi}\int_{\mathrm{BZ}}\Omega^-_{xy}\,\mathrm d k_x\,\mathrm d k_y,
\qquad \sigma_{xy}=C\frac{e^2}{h}.
$$

### Determine which linear spin–orbit terms symmetry permits

Find Hermitian invariants through degree one for a two-band surface Hamiltonian. For $C_{4v}$ only a scalar shift and the Rashba term are allowed; lowering the symmetry to $C_{2v}$ in this model also permits the Dresselhaus term.

```python
from symrs.condmat import kp

c4v = kp.surface_spin_orbit_generators(kp.SurfaceSymmetry.C4v)
c2v = kp.surface_spin_orbit_generators(kp.SurfaceSymmetry.C2v)
assert len(kp.invariant_basis(2, 2, 1, c4v)) == 2
assert len(kp.invariant_basis(2, 2, 1, c2v)) == 3
```

$$
H_{\mathrm R}\propto k_y\sigma_x-k_x\sigma_y,\qquad
H_{\mathrm D}\propto k_x\sigma_x-k_y\sigma_y
$$

in the axes used by these generators.

### Derive the strong-coupling energy of a Hubbard dimer

At half filling, expand the effective spin Hamiltonian for one bond with hopping $t=-3/2$. The returned entries at second and fourth order are the coefficients of $1/U$ and $1/U^3$, respectively, for on-site repulsion $U$. In the antiparallel spin sector the singlet is antisymmetric, so its coefficient is the diagonal entry minus the exchange entry.

```python
from fractions import Fraction
from symrs.condmat import lattice

dimer = lattice.half_filled_hubbard(2, [(1, 0, Fraction(-3, 2))])
second = dict(dimer.column(lattice.HubbardOrder.Second, 1))
fourth = dict(dimer.column(lattice.HubbardOrder.Fourth, 1))
assert second[1] - second[2] == -9
assert fourth[1] - fourth[2] == 81
```

$$
E_{\mathrm{singlet}}=-\frac{4t^2}{U}+\frac{16t^4}{U^3}+O(t^6/U^5),\qquad |t|\ll U.
$$

## Module Map & Reference

| Module | Python Namespace | Rust Source | Highlights |
| :--- | :--- | :--- | :--- |
| **Symmetry & Indicators** | `symmetry` | `crates/physics/condmat/src/symmetry/` | Exact fractional-coordinate `Seitz` operators, `MagneticGroup` closure, crystallographic `PointGroup`, `SpinDoubleCover`, `ProjectiveLittleGroup`, and symmetry-indicator / elementary-band-representation compatibility witnesses (`indicators`) |
| **$k \cdot p$ Method of Invariants** | `kp` | `crates/physics/condmat/src/kp/` | Exact rational/Gaussian-rational solver for symmetry-constrained Hermitian polynomial $k \cdot p$ Hamiltonians (`Unitary`, `Antiunitary`, `Chiral`, `ParticleHole`) plus built-in Rashba/Dresselhaus surface spin–orbit, BHZ, Kane–Mele, and $\mathrm{Bi}_2\mathrm{Se}_3$ Dirac generators (`models`) |
| **Band Geometry & Topology** | `topology` | `crates/physics/condmat/src/topology/` | Symbolic Bloch Hamiltonians (`symbolic_bloch`), Fubini–Study quantum geometric tensor & Berry curvature (`geometry`), 1D winding (`winding`), Fukui–Hatsugai–Suzuki discrete Chern number & Wilson loops (`discrete`), and exact rational link/gauge-invariant checks (`exact_links`) |
| **Kubo & Nonlinear Optics** | `response` | `crates/physics/condmat/src/response/` | Quantized TKNN Hall conductivity, exact Kubo Berry-curvature summands, Berry curvature dipole density, and shift / injection nonlinear optical response kernels (`optics`) |
| **Correlated & Superconducting Lattices** | `lattice` | `crates/physics/condmat/src/lattice/` | Bogoliubov–de Gennes particle-hole / Nambu Hamiltonians (`bdg`), Hubbard Schrieffer–Wolff strong-coupling expansion (`hubbard`), Kitaev chain/honeycomb (`kitaev`), and exact symbolic/rational MPS–MPO contractions & AKLT ground states (`mps`) |

[Documentation index](../README.md) · [Rust crate](../../crates/physics/condmat/Cargo.toml) · [Python facade](../../python/symrs/condmat.py) · [Native binding](../../crates/python/src/domains/physics/condmat/mod.rs) · [Python tests](../../python/tests/test_condmat.py)
