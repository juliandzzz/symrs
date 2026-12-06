//! Symmetrized growing-mode kernels in Einstein–de Sitter (Bernardeau et al.,
//! Phys. Rep. **367**, 1–248, §2.4). Velocities use θ = −∇·v/ℋ.

use symrs_algebra::{RationalFunction, RationalFunctionError};
use symrs_core::{Expr, ExprError, int, rat};

/// EdS density and normalized velocity-divergence kernels at second order.
#[derive(Debug, Clone)]
pub struct SecondOrderKernels {
    pub density: Expr,
    pub velocity: Expr,
}

/// F₂ and G₂ from the squared external momenta and their Euclidean dot product.
pub fn eds_second_order(
    p_squared: &Expr,
    q_squared: &Expr,
    p_dot_q: &Expr,
) -> Result<SecondOrderKernels, ExprError> {
    let dipole = rat(1, 2)? * p_dot_q * (p_squared.pow_i64(-1)? + q_squared.pow_i64(-1)?);
    let cosine_squared = (p_dot_q * p_dot_q).div(&(p_squared * q_squared))?;
    Ok(SecondOrderKernels {
        density: rat(5, 7)? + &dipole + rat(2, 7)? * &cosine_squared,
        velocity: rat(3, 7)? + dipole + rat(4, 7)? * cosine_squared,
    })
}

/// Symmetric F₃ for three nonzero real Cartesian wavevectors.
/// Internal soft pairs are extended by continuity at exact opposition; for
/// collinear pairs the removable pole is cancelled before specialization.
pub fn eds_third_order(momenta: [&[Expr; 3]; 3]) -> Result<Expr, RationalFunctionError> {
    let squared = momenta.map(|k| dot(k, k));
    // The incoming modes, unlike an internal pair, must all have nonzero norm.
    let inverses: [Expr; 3] = [
        squared[0].pow_i64(-1)?,
        squared[1].pow_i64(-1)?,
        squared[2].pow_i64(-1)?,
    ];
    let cross_norms =
        std::array::from_fn(|i| cross_norm_squared(momenta[(i + 1) % 3], momenta[(i + 2) % 3]));
    let kernel = if cross_norms.iter().all(Expr::is_zero) {
        plane_parallel(momenta, &inverses)?
    } else {
        couple_pairs(momenta, &squared, &inverses, &cross_norms)?
    };
    Ok(kernel.with_conditions(
        inverses
            .iter()
            .flat_map(|inv| inv.domain_conditions().iter().cloned()),
    ))
}

/// Leading one-loop EFT contribution to the matter power spectrum, in the
/// convention δ_ct = −cₛ² k² δ_lin, so that the cross power has a factor of two.
pub fn power_counterterm(
    sound_speed_squared: &Expr,
    k_squared: &Expr,
    linear_power: &Expr,
) -> Expr {
    -2 * sound_speed_squared * k_squared * linear_power
}

fn plane_parallel(
    momenta: [&[Expr; 3]; 3],
    inverses: &[Expr; 3],
) -> Result<Expr, RationalFunctionError> {
    // The exact plane-parallel displacement gives F₃ = (Σ kᵢ)³/(6 Π kᵢ).
    let total = std::array::from_fn(|a| Expr::add(momenta.map(|k| k[a].clone())));
    let kernel = rat(1, 6)? * Expr::mul((0..3).map(|i| dot(momenta[i], &total) * &inverses[i]));
    match RationalFunction::from_expr_algebraic(&kernel) {
        Ok(value) => {
            Ok(specializable_form(&value)?
                .with_conditions(kernel.domain_conditions().iter().cloned()))
        }
        // Non-rational external components still have an exact pole-free contraction.
        Err(RationalFunctionError::UnsupportedExpression(_)) => Ok(kernel),
        Err(error) => Err(error),
    }
}

fn specializable_form(value: &RationalFunction) -> Result<Expr, RationalFunctionError> {
    let denominator = value.denominator();
    let mut terms = denominator.terms();
    let (Some((powers, coefficient)), None) = (terms.next(), terms.next()) else {
        return value.to_expr();
    };
    // A Laurent monomial keeps inverse factors on the same bases as the
    // numerator after equal-momentum substitution.
    let mut factors = vec![
        value.numerator().to_expr(),
        Expr::from_normalized_rational(coefficient.recip()),
    ];
    for (symbol, &power) in denominator.variables().iter().zip(powers) {
        factors.push(Expr::from(symbol.clone()).pow_i64(-i64::from(power))?);
    }
    Ok(Expr::mul(factors))
}

fn couple_pairs(
    momenta: [&[Expr; 3]; 3],
    squared: &[Expr; 3],
    inverses: &[Expr; 3],
    cross_norms: &[Expr; 3],
) -> Result<Expr, ExprError> {
    let mut sum = int(0);
    for i in 0..3 {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        let (p, q) = (momenta[j], momenta[k]);
        let pair: [Expr; 3] = std::array::from_fn(|a| &p[a] + &q[a]);
        let pair_squared = dot(&pair, &pair);
        if pair_squared.is_zero() {
            // Both second-order kernels vanish quadratically in the soft pair.
            continue;
        }
        let d = dot(momenta[i], &pair);
        let alpha = 1 + &d * &inverses[i];
        let total_squared = &squared[i] + &pair_squared + 2 * &d;
        let vertex = 7 * (&pair_squared + &d) + 2 * total_squared * &d * &inverses[i];
        let inv_norms = &inverses[j] * &inverses[k];
        let parallel = rat(1, 2)? * dot(p, q) * &inv_norms;
        let transverse = &cross_norms[i] * inv_norms;
        // F₂ = |p+q|² * parallel + 5/7 * transverse; G₂ has 3/7 instead.
        let density = &pair_squared * &parallel + rat(5, 7)? * &transverse;
        let velocity_over_pair_norm = if transverse.is_zero() {
            parallel
        } else {
            parallel + rat(3, 7)? * transverse.div(&pair_squared)?
        };
        sum = sum + 7 * alpha * density + vertex * velocity_over_pair_norm;
    }
    Ok(rat(1, 54)? * sum)
}

fn dot(a: &[Expr; 3], b: &[Expr; 3]) -> Expr {
    Expr::add(a.iter().zip(b).map(|(x, y)| x * y))
}

fn cross_norm_squared(p: &[Expr; 3], q: &[Expr; 3]) -> Expr {
    Expr::add((0..3).map(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        let component = &p[j] * &q[k] - &p[k] * &q[j];
        &component * &component
    }))
}
