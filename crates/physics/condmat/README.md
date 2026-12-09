# symrs-condmat

Build symmetry-constrained low-energy Hamiltonians and compute crystalline, band, and lattice invariants. The symbolic APIs use SymRS expressions; the exact linear-algebra kernels use arbitrary-precision rationals or Gaussian rationals (ℚ(i)).

## An example: which spin–orbit couplings are allowed?

A two-dimensional spin doublet with time reversal and a fourfold rotation with vertical mirrors has one independent term linear in momentum: the Rashba coupling. Lowering the symmetry to the two diagonal mirrors admits a second, Dresselhaus coupling. Generate the bases rather than supplying either Hamiltonian:

```rust
use symrs_condmat::kp::{invariant_basis, models::{SurfaceSymmetry, surface_spin_orbit_generators}};

fn main() -> Result<(), symrs_condmat::kp::KpError> {
    for (group, expected) in [(SurfaceSymmetry::C4v, 1), (SurfaceSymmetry::C2v, 2)] {
        let generators = surface_spin_orbit_generators(group)?;
        let basis = invariant_basis(2, 2, 1, &generators)?;
        // The remaining term is the constant scalar energy shift.
        assert_eq!(basis.len() - 1, expected);
    }
    Ok(())
}
```

## What can be certified?

| Domain | Input and result |
| --- | --- |
| Crystalline symmetry | Generate a point group (including all 32 crystallographic classes) or supply magnetic Seitz generators in a primitive lattice basis. Compute translational carries, projective little-group factors including spin, and degeneracy witnesses. Supplied parity/rotation eigenvalues and irrep branching tables support symmetry indicators and EBR checks. |
| Effective Hamiltonians | Solve the homogeneous Hermitian invariance equations exactly for polynomial terms of a chosen maximum degree. Inputs are linear momentum maps and projective electronic matrices; unitary, antiunitary, chiral and particle–hole constraints are distinguished. Built-in generator sets also cover BHZ, intrinsic Kane–Mele, Bi₂Se₃ and cubic Luttinger quartets. |
| Band topology | Differentiate two-band Bloch vectors for the quantum metric and signed Berry curvature. Compute lattice Chern and half-zone Fu–Kane–Mele indices exactly for Gaussian-rational frames. General floating-point Hermitian matrices support sampled Chern numbers and polar-transport Wilson spectra. The SSH winding can be evaluated directly from exact hoppings. |
| Transport | Construct TKNN conductivity, interband Kubo curvature, Berry-dipole density, and interband shift/injection kernels. The shift vector is defined away from dipole zeros; its intensity-weighted kernel remains regular there. |
| Interacting lattices | Check Nambu block particle–hole symmetry, open Kitaev-chain edge residuals, and honeycomb matter bands in the flux-free gauge. Compute the half-filled Hubbard effective spin operator through fourth order. Contract symbolic uniform MPS and MPOs, including AKLT energies, spin correlations and Schmidt weights. |
| Intrinsic topological orders & string-net models | Validate fusion rings and compute exact Perron–Frobenius quantum dimensions, verify/solve pentagon ($F$-symbols) and hexagon ($R$-symbols) equations via Gröbner elimination, analyze Abelian $K$-matrix Chern–Simons theories (Smith normal form discriminant groups, exact chiral central charge, Hall conductance, modular $(S,T)$, and Lagrangian subgroups), verify modular tensor categories (Verlinde, Gauss sums, $c_- \bmod 8$, Deligne products), and build exact Levin–Wen string-net lattice operators ($A_v, B_p^s, B_p$) and Ocneanu tube algebra / Drinfeld center $\mathcal{Z}(\mathcal{C})$ spectra. |

## Reading the result

- Berry curvature uses `A = i⟨u|du⟩`. For `H = d·σ` the **positive** band has `Ω_xy = −d·(∂ₓd × ∂ᵧd)/(2|d|³)`. The opposite band has the opposite sign. Meshes use x-right, y-up orientation.
- A discrete index certifies the supplied mesh, not a continuum gap or convergence as the mesh is refined. Singular overlaps and ambiguous plaquette branches are rejected. The exact half-zone index checks the Kramers sewing convention at its boundaries and does not require spin conservation.
- A symmetry-enforced four-dimensional eigenspace alone does not establish a linear dispersion. Finite open-chain Majoranas likewise need not have exactly zero energy: inspect their residual.
- The AKLT bond energy `−2/3` refers to `Sᵢ·Sⱼ + (Sᵢ·Sⱼ)²/3`; the unshifted spin-two projector has zero energy. The one-component correlator is `⟨Sᶻ₀Sᶻᵣ⟩ = (4/3)(−1/3)ʳ` for `r ≥ 1`.

Run `cargo test -p symrs-condmat --all-targets` to exercise the exact and numerical reference cases. See the [workspace contributor guidance](../../../AGENTS.md) for development conventions.
