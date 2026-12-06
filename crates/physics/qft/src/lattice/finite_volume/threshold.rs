use num_rational::BigRational;
use num_traits::Signed;
use symrs::pi;
use symrs_core::Expr;

use super::FiniteVolumeError;

/// Return `k cot(δ₀) = 2 Z₀₀/(sqrt(π) γ L)` as an exact expression.
///
/// Supply an **unsubtracted**, normalized zeta at `q² = (k L/2π)²`.
/// Applies to a single elastic channel of two equal masses in a periodic
/// cubic box, truncating to the S-wave and neglecting exponential finite-
/// volume effects. `L > 0` and `γ ≥ 1` are assumed for symbolic inputs.
///
/// # Errors
/// Rejects known rational inputs outside those size and boost conditions.
pub fn luscher_kcot_delta(
    zeta: Expr,
    box_length: Expr,
    gamma: Expr,
) -> Result<Expr, FiniteVolumeError> {
    check_positive(&box_length, "box_length")?;
    if gamma
        .as_rational()
        .is_some_and(|g| g < &BigRational::from_integer(1.into()))
    {
        return Err(FiniteVolumeError::QuantizationBoost);
    }
    // The exact circle constant is positive; its reciprocal root needs no domain guard.
    let inverse_root_pi =
        Expr::pow_rational(pi(), BigRational::new((-1).into(), 2.into()))?.without_conditions();
    Ok(Expr::mul([
        Expr::integer(2),
        zeta,
        inverse_root_pi,
        Expr::pow(gamma, -1)?,
        Expr::pow(box_length, -1)?,
    ]))
}

/// Rest-frame lowest two-particle scattering-level shift through `L⁻⁵`.
///
/// Uses `k cot(δ₀) = 1/a + O(k²)` and `ΔE = E − 2m` (so positive
/// `a` gives a negative leading shift). This is a fixed-`a`, large-`L`
/// expansion for a single elastic S-wave of equal masses, not a bound
/// state formula. Effective range and relativistic corrections enter at
/// `L⁻⁶`, and exponential range effects are not included.
/// The factor multiplying `−4πa/(mL³)` is `1 + I x + (I²−J) x²` for
/// `x = a/(π L)`.
///
/// The shape inputs default to the exact formal symbols `luscher_shape_i`
/// and `luscher_shape_j`. Their definitions are `I = lim_{Λ→∞}
/// [Σ_{0<|n|<Λ} 1/|n|² − 4πΛ] ≈ −8.913632918` (spherical cutoff)
/// and `J = Σ_{n≠0} 1/|n|⁴ ≈ 16.532315960`, over the integer cubic lattice.
///
/// # Errors
/// Rejects a known rational nonpositive box size or mass.
pub fn luscher_threshold_energy_shift(
    scattering_length: Expr,
    mass: Expr,
    box_length: Expr,
    shape_i: Option<Expr>,
    shape_j: Option<Expr>,
) -> Result<Expr, FiniteVolumeError> {
    check_positive(&mass, "mass")?;
    check_positive(&box_length, "box_length")?;
    let shape_i = shape_i.unwrap_or_else(|| Expr::symbol("luscher_shape_i"));
    let shape_j = shape_j.unwrap_or_else(|| Expr::symbol("luscher_shape_j"));
    let length_inverse = Expr::pow(box_length, -1)?;
    let a_over_l = Expr::mul([scattering_length.clone(), length_inverse.clone()]);
    let quadratic = Expr::add([
        Expr::pow(shape_i.clone(), 2)?,
        Expr::mul([(-1).into(), shape_j]),
    ]);
    Ok(Expr::mul([
        (-4).into(),
        scattering_length,
        Expr::pow(mass, -1)?,
        Expr::pow(length_inverse, 3)?,
        Expr::add([
            pi(),
            Expr::mul([shape_i, a_over_l.clone()]),
            Expr::mul([quadratic, Expr::pow(a_over_l, 2)?, inverse_pi()]),
        ]),
    ]))
}

/// Return the physical S-wave pion scattering length at tree level in SU(2) ChPT.
///
/// Uses isospin symmetry, the `k cot(δ₀) = 1/a + O(k²)` convention,
/// and the decay constant convention `F_π ≈ 92 MeV`. The result is a
/// length in natural units, not the dimensionless product `M_π a`.
/// At LO, `a₀ = 7 M_π/(32π F_π²)` and `a₂ = −M_π/(16π F_π²)`.
/// Electromagnetic, isospin-breaking and higher chiral orders are absent.
///
/// # Errors
/// Rejects isospin other than 0 or 2, or a known rational nonpositive
/// pion mass or decay constant.
pub fn chpt_pion_scattering_length(
    isospin: i32,
    pion_mass: Expr,
    pion_decay_constant: Expr,
) -> Result<Expr, FiniteVolumeError> {
    let coefficient = match isospin {
        0 => Expr::rational(7, 32)?,
        2 => Expr::rational(-1, 16)?,
        _ => return Err(FiniteVolumeError::PionIsospin),
    };
    check_positive(&pion_mass, "pion_mass")?;
    check_positive(&pion_decay_constant, "pion_decay_constant")?;
    Ok(Expr::mul([
        coefficient,
        pion_mass,
        inverse_pi(),
        Expr::pow(pion_decay_constant, -2)?,
    ]))
}

fn inverse_pi() -> Expr {
    // The core cannot discharge its generic nonzero guard for this exact constant.
    Expr::pow(pi(), -1)
        .expect("π is nonzero")
        .without_conditions()
}

fn check_positive(expression: &Expr, input: &'static str) -> Result<(), FiniteVolumeError> {
    if expression.as_rational().is_some_and(|x| !x.is_positive()) {
        return Err(FiniteVolumeError::NonPositive(input));
    }
    Ok(())
}
