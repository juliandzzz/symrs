//! Circular, nonspinning binary energy flux through relative 1PN order.

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_core::{Expr, ExprError, int};

use super::{MultipoleKind, multipole_energy_weight, positive_power};

/// Coefficient of `x` multiplying the leading circular luminosity.
///
/// Here `x = (GMΩ/c³)^(2/3)` and `ν = μ/M` is the symmetric mass ratio.
/// Uses the 1PN correction to the mass quadrupole, the 1PN circular Kepler
/// law, and the Newtonian mass octupole and current quadrupole.
#[must_use]
pub fn circular_relative_1pn_coefficient(symmetric_mass_ratio: &Expr) -> Expr {
    relative_coefficient(symmetric_mass_ratio, &circular_multipole_weights())
}

/// Outgoing luminosity of a circular, nonspinning compact binary through relative 1PN.
///
/// Pass `frequency_parameter = x = (GMΩ/c³)^(2/3)` for orbital angular frequency
/// `Ω` and total mass `M`, and `symmetric_mass_ratio = ν = μ/M`. The returned
/// expression keeps the `x^5` and `x^6` terms; it omits the 1.5PN tail and all
/// higher-order terms. The expansion is for small `x`, with `0 < ν ≤ 1/4`.
///
/// The source moments and circular Kepler law are from [Blanchet,
/// Eqs. (376) and (451)–(456)](https://arxiv.org/html/1310.1528); the invariant
/// luminosity can be compared with the first two terms of Eq. (486).
///
/// # Errors
/// Returns an expression error when `gravitational_constant` is exactly zero.
pub fn circular_energy_flux_1pn(
    gravitational_constant: &Expr,
    light_speed: &Expr,
    frequency_parameter: &Expr,
    symmetric_mass_ratio: &Expr,
) -> Result<Expr, ExprError> {
    let weights = circular_multipole_weights();
    let correction = relative_coefficient(symmetric_mass_ratio, &weights);
    Ok(Expr::mul([
        Expr::from_normalized_rational(weights[0].clone()),
        positive_power(light_speed, 5),
        Expr::pow(gravitational_constant.clone(), -1)?,
        positive_power(symmetric_mass_ratio, 2),
        positive_power(frequency_parameter, 5),
        Expr::add([int(1), Expr::mul([correction, frequency_parameter.clone()])]),
    ]))
}

fn relative_coefficient(nu: &Expr, [quadrupole, octupole, current]: &[BigRational; 3]) -> Expr {
    // I_ij/(μr²) = (1 + γ A₁)n_<ij> + γ B₀ λ_<ij>, with γ=GM/(rc²).
    // λ is n rotated by π/2, so the m=2 derivative of λ_<ij> is the
    // negative of that of n_<ij>. Their interference gives 2(A₁−B₀).
    let a1 = [ratio(-1, 42), ratio(-13, 14)];
    let b0 = [ratio(11, 21), ratio(-11, 7)];

    // At fixed x, r⁴Ω⁶ contributes (x/γ)⁴ to the leading x⁵ flux.
    // Kepler gives x/γ = 1 + (-3+ν)γ/3 through 1PN; γ may be replaced by x
    // in the first-order term. The higher multipoles are already relative 1PN.
    // Their leading extra factor r²Ω²/c² becomes x at this accuracy.
    let kepler = [ratio(-3, 1), ratio(1, 1)];
    let unequal_mass_weight = (octupole + current) / quadrupole;
    let mass_difference_squared = [ratio(1, 1), ratio(-4, 1)]; // Δ² = 1−4ν
    let [constant, linear] = std::array::from_fn(|i| {
        (&a1[i] - &b0[i]) * BigInt::from(2)
            + ratio(4, 3) * &kepler[i]
            + &unequal_mass_weight * &mass_difference_squared[i]
    });
    Expr::add([
        Expr::from_normalized_rational(constant),
        Expr::mul([Expr::from_normalized_rational(linear), nu.clone()]),
    ])
}

fn circular_multipole_weights() -> [BigRational; 3] {
    use MultipoleKind::{Current, Mass};
    // In the contraction of two directions separated by phase θ, the STF
    // mass multipole kernels are (2/3)P₂(cos θ) and (2/5)P₃(cos θ).
    // The current quadrupole shape n_<i z_j> has kernel cos θ/2. Keep the
    // nonconstant Fourier components (mode, numerator, denominator).
    [
        multipole_energy_weight(Mass, 2) * phase_derivative_norm(3, &[(2, 1, 2)]),
        multipole_energy_weight(Mass, 3) * phase_derivative_norm(4, &[(1, 3, 20), (3, 1, 4)]),
        multipole_energy_weight(Current, 2) * phase_derivative_norm(3, &[(1, 1, 2)]),
    ]
}

fn phase_derivative_norm(order: u32, harmonics: &[(u32, i64, i64)]) -> BigRational {
    // Differentiate the two slots independently and set their phases equal:
    // ∂φ^k ∂φ′^k cos[m(φ−φ′)] at φ=φ′ is m^(2k).
    harmonics
        .iter()
        .map(|&(mode, numerator, denominator)| {
            ratio(numerator, denominator) * BigInt::from(mode).pow(order).pow(2)
        })
        .sum()
}

fn ratio(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
