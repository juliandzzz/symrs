use symrs_core::Expr;

use super::{CriticalRgError, LoopOrder, coupling_terms, parameter_poly, scaled, zeta3};

/// MS RG functions for the cubic Landau–Potts theory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PottsRg {
    beta: Expr,
    gamma_phi: Expr,
    gamma_mass_squared: Expr,
}

impl PottsRg {
    /// `μ dg/dμ`; the correction-to-scaling eigenvalue is `β′(g*)`.
    pub fn beta(&self) -> &Expr {
        &self.beta
    }

    /// Anomalous shift of the elementary field dimension from `(d - 2)/2`.
    /// At a fixed point `η = 2 γφ(g*)`.
    pub fn gamma_phi(&self) -> &Expr {
        &self.gamma_phi
    }

    /// `-μ d(log m²)/dμ` for the singlet quadratic deformation. With this
    /// sign, `β(m²/μ²) = -(2 + γm²) m²/μ²` to linear order in the mass,
    /// and `1/ν = 2 + γm²(g*)`.
    pub fn gamma_mass_squared(&self) -> &Expr {
        &self.gamma_mass_squared
    }
}

/// Computes the cubic Landau–Potts flow in `d = 6 - ε`, through three loops.
///
/// `g = q λ` in the convention of [Safari, Vacca and Zanusso, Sec. 6 and
/// the author ancillary file](https://arxiv.org/abs/2009.02589v2). The
/// polynomial in `q` can be used symbolically or continued to the spanning
/// forest (`q = 0`) and percolation (`q = 1`) limits. The singlet mass
/// function is the ancillary `theta2s0 - 2`; nonsinglet masses are not included.
///
/// At `q = 2` the cubic tensor vanishes, so the continued coupling beta
/// function is formal, not an interacting Ising flow. The standard fixed-point
/// expansion with `g*² = O(ε)` also degenerates at `q = 10/3`, where the
/// one-loop beta coefficient vanishes. No physical fixed point is presumed.
///
/// # Errors
/// Returns [`CriticalRgError::UnsupportedPottsOrder`] for [`LoopOrder::Four`]
/// or propagates an exact expression construction error.
pub fn potts(
    q: &Expr,
    g: &Expr,
    epsilon: &Expr,
    order: LoopOrder,
) -> Result<PottsRg, CriticalRgError> {
    if order == LoopOrder::Four {
        return Err(CriticalRgError::UnsupportedPottsOrder);
    }
    let q_minus_two = parameter_poly(q, &[-2, 1]);
    let zeta = zeta3();
    let beta_loop = coupling_terms(
        g,
        order,
        3,
        2,
        [
            scaled(parameter_poly(q, &[10, -3]), 1, 4)?,
            scaled(parameter_poly(q, &[-1340, 794, -125]), 1, 144)?,
            Expr::add([
                scaled(
                    parameter_poly(q, &[1_159_112, -1_021_920, 309_924, -33_085]),
                    1,
                    20_736,
                )?,
                scaled(
                    Expr::mul([zeta.clone(), parameter_poly(q, &[212, -158, 44, -5])]),
                    1,
                    8,
                )?,
            ]),
        ],
    )?;
    let phi_loop = coupling_terms(
        g,
        order,
        2,
        2,
        [
            Expr::rational(1, 12)?,
            scaled(parameter_poly(q, &[-50, 13]), 1, 432)?,
            Expr::add([
                scaled(parameter_poly(q, &[56_852, -32_750, 5_195]), 1, 62_208)?,
                scaled(
                    Expr::mul([zeta.clone(), parameter_poly(q, &[10, -6, 1])]),
                    -1,
                    24,
                )?,
            ]),
        ],
    )?;
    let mass_loop = coupling_terms(
        g,
        order,
        2,
        2,
        [
            Expr::rational(5, 6)?,
            scaled(parameter_poly(q, &[-290, 97]), 1, 108)?,
            Expr::add([
                scaled(parameter_poly(q, &[495_532, -310_006, 52_225]), 1, 31_104)?,
                scaled(Expr::mul([zeta, parameter_poly(q, &[82, -48, 7])]), 1, 12)?,
            ]),
        ],
    )?;
    Ok(PottsRg {
        beta: Expr::add([
            scaled(Expr::mul([epsilon.clone(), g.clone()]), -1, 2)?,
            beta_loop,
        ]),
        gamma_phi: Expr::mul([q_minus_two.clone(), phi_loop]),
        gamma_mass_squared: Expr::mul([q_minus_two, mass_loop]),
    })
}
