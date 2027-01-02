//! Landau-contour plasma dispersion and the warm Langmuir-wave limit.

use symrs::exp;
use symrs_core::{ExactConstant, Expr, ExprError};

use super::{square, square_root};
use crate::symbolic::{integer, ratio};

/// Leading real frequency and leading weak Landau damping of the positive-frequency Langmuir branch.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LangmuirApproximation {
    /// `ω_r²` to second order in `k λ_D` (the Bohm–Gross result).
    pub real_frequency_squared: Expr,
    /// Imaginary part `γ` of `ω = ω_r + iγ` for the phase `exp(i(kx - ωt))`.
    pub damping_rate: Expr,
}

/// Exact Landau-contour plasma dispersion function `Z(z)`.
///
/// This is the entire continuation of `π^(-1/2) ∫ exp(-t²)/(t-z) dt` from
/// `Im(z) > 0`, with the contour passing below the pole on continuation. The
/// symbolic expression is `i√π exp(-z²) erfc(-iz)` (complex `erfc`).
#[must_use]
pub fn landau_z(z: &Expr) -> Expr {
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    landau_z_at_zero() * exp(-square(z)) * Expr::apply("Erfc", [-i * z])
}

/// The boundary value `Z(0) = i√π` selecting the Landau solution of the ODE.
#[must_use]
pub fn landau_z_at_zero() -> Expr {
    let root_pi =
        square_root(Expr::exact_constant(ExactConstant::Pi)).expect("pi has a real square root");
    Expr::exact_constant(ExactConstant::ImaginaryUnit) * root_pi
}

/// Constructs the exact first-order ODE right-hand side `Z'(z) = -2 (1 + z Z(z))`.
#[must_use]
pub fn landau_z_ode_rhs(z: &Expr, value: &Expr) -> Expr {
    -2 * (1 + z * value)
}

/// Returns the first `terms` Taylor coefficients in ascending powers of `z`.
///
/// The globally convergent series has `a₀ = i√π`, `a₁ = -2`, and
/// `aₙ = -2 aₙ₋₂/n` for `n >= 2`.
#[must_use]
pub fn landau_z_taylor_coefficients(terms: usize) -> Vec<Expr> {
    let mut previous = [landau_z_at_zero(), integer(-2)];
    (0..terms)
        .map(|n| {
            let parity = n % 2;
            if n >= 2 {
                previous[parity] = (-2 * &previous[parity])
                    .div(&Expr::integer(n))
                    .expect("Taylor recurrence divides by a positive index");
            }
            previous[parity].clone()
        })
        .collect()
}

/// Returns the first `terms` Poincaré coefficients of the powers `z^(-2n-1)`.
///
/// `b₀ = -1`, `bₙ₊₁ = (2n+1) bₙ/2`. This is the algebraic part as `|z| → ∞`,
/// not a convergent expansion. In the closed upper half-plane the remainder after
/// `N` terms is `O(|z|^(-2N-1))`. In the closed lower half-plane the same estimate
/// holds for `Z(z) - 2i√π exp(-z²)` by reflection. On the real axis the imaginary
/// part is exactly `√π exp(-z²)`, and the power series approximates the real part.
/// Where `Re(z²) > 0` the exponential can be beyond all algebraic orders; it grows
/// where `Re(z²) < 0` in the lower half-plane.
#[must_use]
pub fn landau_z_poincare_coefficients(terms: usize) -> Vec<Expr> {
    let mut b = integer(-1);
    let half = ratio(1, 2);
    (0..terms)
        .map(|n| {
            if n != 0 {
                b = &b * (2 * Expr::integer(n) - 1) * &half;
            }
            b.clone()
        })
        .collect()
}

/// Maxwellian electron longitudinal dielectric `1 + (1 + z Z(z))/(k λ_D)²`.
///
/// The ions are immobile, `v_t = √(2 T_e/m_e)`, `λ_D = v_t/(√2 ω_p)`,
/// `k > 0`, `k λ_D > 0`, and `z = ω/(k v_t)`. Temperature is in energy units.
///
/// # Errors
/// Returns [`ExprError::UndefinedZeroPower`] for `k_lambda_d = 0`.
pub fn maxwellian_longitudinal_dielectric(z: &Expr, k_lambda_d: &Expr) -> Result<Expr, ExprError> {
    Ok(1 + (1 + z * landau_z(z)).div(&square(k_lambda_d))?)
}

impl LangmuirApproximation {
    /// Computes the small-`q = k λ_D > 0` expansion for Maxwellian electrons with immobile ions.
    ///
    /// With `v_t = √(2 T_e/m_e)` and `λ_D = v_t/(√2 ω_p)`, this retains
    /// `ω_r²/ω_p² = 1 + 3q² + O(q⁴)` and
    /// `γ/ω_p = -√(π/8) q⁻³ exp(-1/(2q²) - 3/2) [1 + O(q²)]`.
    /// The constant `-3/2` in the exponent comes from the thermal frequency shift; the
    /// prefactor retains only its leading power. The returned expressions omit the
    /// indicated higher orders and assume `ω_p > 0`, `q ≪ 1`, and `|γ| ≪ ω_r`.
    ///
    /// # Errors
    /// Returns [`ExprError::UndefinedZeroPower`] for `k_lambda_d = 0`.
    pub fn weakly_damped(plasma_frequency: &Expr, k_lambda_d: &Expr) -> Result<Self, ExprError> {
        let q_squared = square(k_lambda_d);
        let exponent = -ratio(1, 2).div(&q_squared)? - ratio(3, 2);
        let prefactor = square_root(ratio(1, 8) * Expr::exact_constant(ExactConstant::Pi))
            .expect("pi over eight has a real square root");
        Ok(Self {
            real_frequency_squared: square(plasma_frequency) * (1 + 3 * q_squared),
            damping_rate: -plasma_frequency * prefactor * k_lambda_d.pow_i64(-3)? * exp(exponent),
        })
    }
}

#[cfg(test)]
mod tests {
    use symrs::differentiate;

    use super::*;
    use crate::symbolic::normalize;

    #[test]
    fn landau_dispersion_satisfies_the_first_order_ode() {
        let z = Expr::symbol("z");
        let value = landau_z(&z);
        let derivative = differentiate(&value, z.as_symbol().expect("z is a symbol"))
            .expect("the Landau contour function is differentiable");
        let residual = derivative - landau_z_ode_rhs(&z, &value);
        assert!(normalize(&residual).unwrap().is_zero(), "{residual}");
        assert_eq!(
            symrs::simplify_full(&residual, None).without_conditions(),
            Expr::integer(0)
        );
    }
}
