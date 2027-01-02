//! ADM Hamiltonian, invariant bound-orbit observables, and 2PN EOB map.

use symrs_core::{Expr, ExprError, rat};

use super::sqrt_exact;

/// Contributions through relative 2PN order; each term includes its powers of
/// the reduced physical variables (units `c = 1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TwoPnTerms {
    /// Leading (Newtonian) contribution.
    pub newtonian: Expr,
    /// Relative 1PN contribution.
    pub one_pn: Expr,
    /// Relative 2PN contribution.
    pub two_pn: Expr,
}

impl TwoPnTerms {
    /// Sum all terms through 2PN order.
    pub fn through_2pn(&self) -> Expr {
        &self.newtonian + &self.one_pn + &self.two_pn
    }
}

/// Effective metric in areal radius `R`: `ds² = -A dt² + (D/A) dR² + R² dΩ²`.
/// Here `D = A B`, not the inverse potential often denoted `Dbar`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EobPotentials {
    a: Expr,
    d: Expr,
}

impl EobPotentials {
    /// Temporal potential, `A = -g_tt`.
    pub fn a(&self) -> &Expr {
        &self.a
    }

    /// Product `A g_RR` in the effective metric.
    pub fn d(&self) -> &Expr {
        &self.d
    }

    /// Effective total energy `H_eff/mu` evaluated with these potentials.
    ///
    /// The inputs are squares of the reduced canonical radial momentum and
    /// tangential momentum: `p_r² = (P_R/mu)²`, `p_t² = j² u²`, `u = GM/R`.
    /// The caller sets both at the same `u` used to construct the potentials.
    /// The square root is kept intact: terms beyond 2PN are not controlled.
    /// The physical branch has `A,D > 0` and nonnegative momentum squares.
    pub fn effective_hamiltonian(
        &self,
        radial_momentum_sq: &Expr,
        tangential_momentum_sq: &Expr,
    ) -> Result<Expr, ExprError> {
        sqrt_exact(
            &self.a * (1 + tangential_momentum_sq)
                + (&self.a * &self.a * radial_momentum_sq).div(&self.d)?,
        )
    }
}

/// ADM center-of-mass binding Hamiltonian `(H - M)/mu` through 2PN.
///
/// Inputs are `u = GM/R_ADM`, `p_sq = P²/mu²`, `p_r_sq = (n·P/mu)²`,
/// and `nu`. These are ADM canonical variables, not harmonic positions and
/// velocities. The 2PN harmonic generalized Lagrangian is related by a contact
/// transformation that removes its acceleration dependence, followed by a
/// Legendre transform; changing only the name of the radius is not valid.
/// See [Buonanno and Damour](https://arxiv.org/abs/gr-qc/9811091), Eqs. (2.2),
/// (2.5)–(2.6).
pub fn adm_hamiltonian_2pn(
    nu: &Expr,
    u: &Expr,
    p_sq: &Expr,
    p_r_sq: &Expr,
) -> Result<TwoPnTerms, ExprError> {
    let u_sq = u * u;
    let p_fourth = p_sq * p_sq;
    let nu_sq = nu * nu;

    let one_pn = (3 * nu - 1) * &p_fourth * rat(1, 8)?
        - u * ((3 + nu) * p_sq + nu * p_r_sq) * rat(1, 2)?
        + &u_sq * rat(1, 2)?;
    let two_pn = (1 - 5 * nu + 5 * &nu_sq) * &p_fourth * p_sq * rat(1, 16)?
        + u * ((5 - 20 * nu - 3 * &nu_sq) * p_fourth - &nu_sq * p_r_sq * (2 * p_sq + 3 * p_r_sq))
            * rat(1, 8)?
        + &u_sq * ((5 + 8 * nu) * p_sq + 3 * nu * p_r_sq) * rat(1, 2)?
        - u_sq * u * (1 + 3 * nu) * rat(1, 4)?;

    Ok(TwoPnTerms {
        newtonian: p_sq * rat(1, 2)? - u,
        one_pn,
        two_pn,
    })
}

/// Circular binding energy `(H - M)/mu` through 2PN in `x = (GM Ω_phi)^(2/3)`.
///
/// See [Damour, Jaranowski and Schäfer](https://arxiv.org/abs/gr-qc/9912092),
/// Eq. (5.13). The frequency is measured in asymptotic real time.
pub fn circular_binding_energy_2pn(nu: &Expr, x: &Expr) -> Result<TwoPnTerms, ExprError> {
    let x_sq = x * x;
    Ok(TwoPnTerms {
        newtonian: x * rat(-1, 2)?,
        one_pn: (9 + nu) * &x_sq * rat(1, 24)?,
        two_pn: (81 - 57 * nu + nu * nu) * x_sq * x * rat(1, 48)?,
    })
}

/// Bound-orbit periastron factor `K = Ω_phi/Ω_r = 1 + ΔΦ/(2π)` through 2PN.
///
/// `binding_energy` is `(H - M)/mu`, negative for bound orbits; `j` is the
/// positive reduced angular momentum. Degenerate radial and strong-field
/// orbits are outside the bound PN approximation. See Eq. (4.16) of
/// [Damour, Jaranowski and Schäfer](https://arxiv.org/abs/gr-qc/9912092).
pub fn periastron_advance_2pn(
    nu: &Expr,
    binding_energy: &Expr,
    j: &Expr,
) -> Result<TwoPnTerms, ExprError> {
    let inv_j_sq = j.pow_i64(-2)?;
    Ok(TwoPnTerms {
        newtonian: 1.into(),
        one_pn: 3 * &inv_j_sq,
        two_pn: (rat(15, 4)? * (7 - 2 * nu) * &inv_j_sq
            + rat(3, 2)? * (5 - 2 * nu) * binding_energy)
            * inv_j_sq,
    })
}

/// Circular limit of `K`, expressed in `x = (GM Ω_phi)^(2/3)` through 2PN.
///
/// This is the limit of vanishing eccentricity, with `Ω_r` the radial epicyclic
/// frequency. The circular reduction uses `j⁻² = x - (9+nu)x²/3 + ...`
/// and `binding_energy = -x/2 + ...` in the bound-orbit invariant.
pub fn circular_periastron_advance_2pn(nu: &Expr, x: &Expr) -> Result<TwoPnTerms, ExprError> {
    Ok(TwoPnTerms {
        newtonian: 1.into(),
        one_pn: 3 * x,
        two_pn: (rat(27, 2)? - 7 * nu) * x * x,
    })
}

/// 2PN EOB potentials for `u = GM/R_EOB` in the areal-radius gauge.
///
/// [Buonanno and Damour](https://arxiv.org/abs/gr-qc/9811091), Secs. IV–V,
/// match the invariant radial action at fixed angular momentum and mapped
/// energy, with a Schwarzschild linearized metric. No equality of the ADM
/// and EOB coordinate Hamiltonians at the same phase-space point is implied.
/// The finite PN metric is not exact in velocity; the separate Schwarzschild
/// PM energy gauge is documented by
/// [`super::ScatteringKinematics::eob_mass_shell_correction_2pm`].
pub fn eob_potentials_2pn(nu: &Expr, u: &Expr) -> EobPotentials {
    let u_sq = u * u;
    EobPotentials {
        a: 1 - 2 * u + 2 * nu * &u_sq * u,
        d: 1 - 6 * nu * u_sq,
    }
}

/// Buonanno–Damour real/effective energy map: `H_real/M = sqrt(1 + 2 nu (h_eff - 1))`.
/// Here `h_eff = H_eff/mu`; energies include rest mass.
pub fn eob_real_energy_per_m(nu: &Expr, h_eff: &Expr) -> Result<Expr, ExprError> {
    sqrt_exact(1 + 2 * nu * (h_eff - 1))
}

/// Real EOB binding energy `(H_real - M)/mu`, continuous at `nu = 0`.
pub fn eob_binding_energy_per_mu(nu: &Expr, h_eff: &Expr) -> Result<Expr, ExprError> {
    (2 * (h_eff - 1)).div(&(eob_real_energy_per_m(nu, h_eff)? + 1))
}
