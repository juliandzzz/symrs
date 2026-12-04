//! Certified Noether currents for scalar first-jet Lagrangians in 1+1 dimensions.

use crate::{DomainCondition, Expr, differentiate};

use super::analysis::{PdeAnalysisError, neg, normal_form, zero};
use super::jet::{JetAxis, JetCoordinate, JetSpace};
use super::lie_symmetry::LiePointSymmetry;

/// A current certified by the off-shell identity `D_t T + D_x X = -Q E(L)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NoetherCurrent {
    density: Expr,
    flux: Expr,
    characteristic: Expr,
    euler_lagrange: Expr,
    conditions: Vec<DomainCondition>,
}

impl NoetherCurrent {
    /// Returns the time component `T`.
    pub fn density(&self) -> &Expr {
        &self.density
    }

    /// Returns the space component `X`.
    pub fn flux(&self) -> &Expr {
        &self.flux
    }

    /// Returns `Q = eta - tau*u_t - xi*u_x` for `V = xi*d_x + tau*d_t + eta*d_u`.
    pub fn characteristic(&self) -> &Expr {
        &self.characteristic
    }

    /// Returns `E(L) = L_u - D_t(L_{u_t}) - D_x(L_{u_x})`.
    pub fn euler_lagrange(&self) -> &Expr {
        &self.euler_lagrange
    }

    /// Returns the joint domain conditions retained by both exact identity checks.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.conditions
    }
}

/// Constructs the conserved current for a point divergence symmetry of `L`.
///
/// The first-jet expression `L` represents the density in `(t, x)` coordinates.
/// Pass `Some([B_t, B_x])` to verify
/// `pr^(1) V(L) + L(D_t tau + D_x xi) = D_t B_t + D_x B_x`, or
/// `None` for strict invariance (zero boundary current). Boundary expressions
/// may use up to second jets; other non-coordinate symbols are parameters.
///
/// The result uses `T = tau*L + Q*L_{u_t} - B_t` and
/// `X = xi*L + Q*L_{u_x} - B_x`. With this sign convention, forward
/// time translation gives the negative of the canonical energy density.
/// Both checks use free jets; neither assumes the Euler–Lagrange equation.
/// The certification holds on the joint domain reported by the current.
///
/// # Errors
/// Returns [`PdeAnalysisError::VerificationFailed`] if either identity does
/// not reduce to exact zero. This does not distinguish failure of the identity
/// from failure of the bounded normalizer to prove it. Jet-order, symbolic
/// differentiation, and computation-limit errors propagate.
pub fn noether_conservation_law(
    jet: &JetSpace,
    lagrangian: &Expr,
    generator: &LiePointSymmetry,
    boundary: Option<[&Expr; 2]>,
) -> Result<NoetherCurrent, PdeAnalysisError> {
    let zero_boundary = Expr::integer(0);
    let boundary = boundary.unwrap_or([&zero_boundary, &zero_boundary]);
    let variation_residual = certify_variational_symmetry(jet, lagrangian, generator, boundary)?;

    let [xi, tau, eta] = generator.infinitesimals();
    let characteristic = Expr::add([
        eta.clone(),
        neg(Expr::mul([tau.clone(), jet.coordinate(JetCoordinate::Ut)])),
        neg(Expr::mul([xi.clone(), jet.coordinate(JetCoordinate::Ux)])),
    ]);
    let p_t = differentiate(lagrangian, jet.coordinate_symbol(JetCoordinate::Ut))?;
    let p_x = differentiate(lagrangian, jet.coordinate_symbol(JetCoordinate::Ux))?;
    let euler_lagrange = Expr::add([
        differentiate(lagrangian, jet.coordinate_symbol(JetCoordinate::U))?,
        neg(divergence(jet, [&p_t, &p_x])?),
    ]);

    let [b_t, b_x] = boundary;
    let [density, flux] =
        [(tau, p_t, b_t), (xi, p_x, b_x)].map(|(component, momentum, boundary_term)| {
            Expr::add([
                Expr::mul([component.clone(), lagrangian.clone()]),
                Expr::mul([characteristic.clone(), momentum]),
                neg(boundary_term.clone()),
            ])
        });
    let current_residual = certify_zero(
        Expr::add([
            divergence(jet, [&density, &flux])?,
            Expr::mul([characteristic.clone(), euler_lagrange.clone()]),
        ]),
        "Noether off-shell identity",
    )?;

    Ok(NoetherCurrent {
        density,
        flux,
        characteristic,
        euler_lagrange,
        conditions: current_residual
            .with_conditions(variation_residual.domain_conditions().iter().cloned())
            .domain_conditions()
            .to_vec(),
    })
}

fn certify_variational_symmetry(
    jet: &JetSpace,
    lagrangian: &Expr,
    generator: &LiePointSymmetry,
    boundary: [&Expr; 2],
) -> Result<Expr, PdeAnalysisError> {
    let varied = generator.prolong(jet, 1)?.apply(lagrangian)?;
    let [xi, tau, _] = generator.infinitesimals();
    certify_zero(
        Expr::add([
            varied,
            Expr::mul([lagrangian.clone(), divergence(jet, [tau, xi])?]),
            neg(divergence(jet, boundary)?),
        ]),
        "Noether variational symmetry",
    )
}

fn divergence(jet: &JetSpace, [time, space]: [&Expr; 2]) -> Result<Expr, PdeAnalysisError> {
    Ok(Expr::add([
        jet.total_derivative(time, JetAxis::T)?,
        jet.total_derivative(space, JetAxis::X)?,
    ]))
}

fn certify_zero(expression: Expr, identity: &'static str) -> Result<Expr, PdeAnalysisError> {
    let residual = normal_form(expression)?;
    if !zero(&residual) {
        return Err(PdeAnalysisError::VerificationFailed(identity));
    }
    Ok(residual)
}

#[cfg(test)]
mod tests;
