# SymRS Continuum

`symrs-continuum` builds exact symbolic residuals for fluids and MHD, plasma waves, integrable PDEs, and crystal elasticity.
Use it to check analytic solutions and derive identities with `symrs_core::Expr` instead of evaluating them on a numerical grid.

## Quick start

Check the KdV Lax equation after substituting its evolution law:

```rust
use symrs_continuum::integrable_pde::{EvolutionJet, kdv_lax_pair, kdv_residual};
use symrs_core::int;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let u = EvolutionJet::new("u");
    let u_t = -kdv_residual(&u, &int(0));
    assert!(kdv_lax_pair(&u).residual(&u_t)?.is_zero());
    Ok(())
}
```

## What it covers

| Module | Operations |
| --- | --- |
| `fluids` | Euler, Navier–Stokes and MHD residuals for Cartesian and axisymmetric cylindrical charts; exact benchmark flows, helicity balances, and Solov’ev equilibria. |
| `plasma` | Cold-plasma, kinetic and ideal-MHD dispersion, with exact coefficients and explicit approximation regimes for asymptotic formulas. |
| `integrable_pde` | Differential and matrix Lax equations, Miura, Bäcklund and Darboux transformations, local movable-pole analysis, and Lenard–Magri currents. |
| `elasticity` | Crystal stiffness and compliance, engineering Voigt and orthonormal Kelvin–Mandel conventions, acoustic modes, elastodynamic residuals, and Beltrami–Michell stress compatibility. |

A symbolic zero certifies an identity on the expression’s domain. Retain the attached domain conditions and check the physical assumptions in each API. A residual that does not simplify to zero may be inconclusive. The finite kinetic expansions are approximations, and passing the local Painlevé pole test is not a proof of integrability.

See [AGENTS.md](../../../AGENTS.md) for workspace architecture and verification conventions.
