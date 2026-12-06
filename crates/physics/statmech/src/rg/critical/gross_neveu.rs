use symrs_core::Expr;

use super::{CriticalRgError, LoopOrder, coupling_terms, parameter_poly, scaled, zeta3};

/// Projected MS RG functions of the nonchiral Gross–Neveu model.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GrossNeveuRg {
    beta: Expr,
    gamma_psi: Expr,
    gamma_mass: Expr,
}

impl GrossNeveuRg {
    /// `μ dg/dμ`; at the interacting UV fixed point, `1/ν = -β′(g*)`.
    pub fn beta(&self) -> &Expr {
        &self.beta
    }

    /// `μ d(log Zψ)/dμ`; in this convention `ηψ = γψ(g*)`.
    pub fn gamma_psi(&self) -> &Expr {
        &self.gamma_psi
    }

    /// `μ d(log m)/dμ` for the dimensionful fermion mass. The source `m/μ`
    /// thus has beta function `(-1 + γm) m/μ`.
    pub fn gamma_mass(&self) -> &Expr {
        &self.gamma_mass
    }

    /// Anomalous shift of the composite scalar `φ ~ ψ̄ψ` from its engineering
    /// dimension `d - 1`. It equals `γm`, so `ηφ = d + 2 γm(g*)` under
    /// the scalar exponent convention `2 Δφ = d - 2 + ηφ`.
    /// This theory has no independent elementary scalar wavefunction.
    pub fn gamma_phi(&self) -> &Expr {
        &self.gamma_mass
    }
}

/// Computes the nonchiral Gross–Neveu flow in `d = 2 + ε`, through four loops.
///
/// `n` counts Dirac flavors with `tr(1) = 2` (equivalently `2n` Majorana
/// flavors); it may be a symbolic flavor parameter. `g` is the coupling of
/// [Gracey, Luthe and Schröder](https://arxiv.org/abs/1609.05071), Eq. (2.1),
/// divided by `π`. The coefficients are the projected functions in
/// Eqs. (4.4) and (4.9), including the four-loop evanescent-operator
/// contribution, not the multivariate flow of the evanescent couplings.
/// `1/ν` is obtained from the coupling eigenvalue, not the explicit fermion
/// mass source. The usual fixed-point expansion with `g* = O(ε)` requires
/// `n != 1`.
///
/// # Errors
/// Propagates an exact expression construction error from the algebra kernel.
pub fn gross_neveu(
    n: &Expr,
    g: &Expr,
    epsilon: &Expr,
    order: LoopOrder,
) -> Result<GrossNeveuRg, CriticalRgError> {
    let n_minus_one = parameter_poly(n, &[-1, 1]);
    let twice_n_minus_one = parameter_poly(n, &[-1, 2]);
    let zeta = zeta3();
    let beta_loop = coupling_terms(
        g,
        order,
        2,
        1,
        [
            Expr::integer(-1),
            Expr::rational(1, 2)?,
            scaled(parameter_poly(n, &[-7, 2]), 1, 16)?,
            scaled(
                Expr::add([
                    parameter_poly(n, &[24, -19, -2]),
                    Expr::mul([zeta.clone(), parameter_poly(n, &[102, -66])]),
                ]),
                1,
                48,
            )?,
        ],
    )?;
    let psi_loop = coupling_terms(
        g,
        order,
        1,
        1,
        [
            Expr::integer(0),
            Expr::rational(1, 8)?,
            scaled(n_minus_one.clone(), -1, 16)?,
            scaled(parameter_poly(n, &[7, -14, 4]), 1, 128)?,
        ],
    )?;
    let mass_loop = coupling_terms(
        g,
        order,
        1,
        1,
        [
            Expr::rational(-1, 2)?,
            Expr::rational(1, 8)?,
            scaled(parameter_poly(n, &[-3, 4]), 1, 32)?,
            scaled(
                Expr::add([
                    parameter_poly(n, &[57, -46, -20]),
                    Expr::mul([
                        Expr::integer(12),
                        n_minus_one.clone(),
                        parameter_poly(n, &[-13, 2]),
                        zeta,
                    ]),
                ]),
                1,
                384,
            )?,
        ],
    )?;
    Ok(GrossNeveuRg {
        beta: Expr::add([
            Expr::mul([epsilon.clone(), g.clone()]),
            Expr::mul([n_minus_one, beta_loop]),
        ]),
        gamma_psi: Expr::mul([twice_n_minus_one.clone(), psi_loop]),
        gamma_mass: Expr::mul([twice_n_minus_one, mass_loop]),
    })
}
