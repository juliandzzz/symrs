//! Force–extension and zero-load end-to-end size for ideal chains.

/// Exact thermodynamic-limit WLC perturbation series.
pub mod response;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use symrs::math::CombinatoricsError;
use symrs::math::combinatorics::sequences::{MAX_SEQUENCE_INDEX, bernoulli_number};
use symrs::{Expr, Piecewise, Predicate, exp};

use crate::ScalarDomain::{Nonnegative, Positive, Real};

use super::{PhysicalDomainError, ratio, restrict, square};

/// Exact fractional extension of a three-dimensional freely jointed chain
/// under dimensionless signed load `load = force * link_length / thermal_energy`.
/// The Langevin function is `coth(load) - 1/load` off zero and has removable
/// value zero at zero.
///
/// # Errors
/// Rejects a known nonreal load or propagates a reciprocal-construction error.
pub fn fjc_extension_fraction(load: &Expr) -> Result<Piecewise, PhysicalDomainError> {
    let at_zero = Predicate::equal(load.clone(), Expr::integer(0));
    let load = restrict(load, "load", Real)?;
    let zero = Expr::integer(0).with_conditions(load.domain_conditions().iter().cloned());
    if load.is_zero() {
        return Ok(Piecewise::new([], Some(zero)).expect("no conditional branches"));
    }
    let off_zero = Expr::apply("coth", [load.clone()]) - Expr::pow(load.clone(), -1)?;
    Ok(Piecewise::new([(zero, at_zero)], Some(off_zero)).expect("one conditional branch"))
}

/// Exact Taylor coefficients of `coth(h) - 1/h` through `order`, in ascending
/// powers of the dimensionless load. Even powers are zero. From
/// `L(h) = sum_{n>=1} 2^(2n) B_(2n) h^(2n-1)/(2n)!`; this is the weak-force
/// Taylor series of [`fjc_extension_fraction`], not a finite-force law.
///
/// # Errors
/// Rejects an order above [`MAX_SEQUENCE_INDEX`] before allocating coefficients.
pub fn fjc_extension_series(order: usize) -> Result<Vec<BigRational>, CombinatoricsError> {
    symrs::check_cancelled()?;
    if order > MAX_SEQUENCE_INDEX {
        return Err(CombinatoricsError::SequenceIndexLimitExceeded {
            requested: order,
            maximum: MAX_SEQUENCE_INDEX,
        });
    }
    let length = order
        .checked_add(1)
        .filter(|&len| len.saturating_mul(size_of::<BigRational>()) <= 1 << 30)
        .ok_or(CombinatoricsError::CoefficientCapacity {
            length: order.saturating_add(1),
        })?;
    let mut coefficients = Vec::new();
    coefficients
        .try_reserve_exact(length)
        .map_err(|_| CombinatoricsError::CoefficientCapacity { length })?;
    coefficients.resize(length, BigRational::zero());
    for degree in (1..=order).step_by(2) {
        symrs::check_cancelled()?;
        let index = degree + 1;
        let factorial: BigInt = (1..=index).map(BigInt::from).product();
        let power = BigInt::from(1) << index;
        coefficients[degree] = bernoulli_number(index)? * BigRational::new(power, factorial);
    }
    Ok(coefficients)
}

/// Linear small-load approximation to [`fjc_extension_fraction`].
/// The omitted terms begin at order `load³`.
///
/// # Errors
/// Rejects a known nonreal load.
pub fn fjc_linear_extension_approximation(load: &Expr) -> Result<Expr, PhysicalDomainError> {
    Ok(Expr::rational(1, 3).expect("fixed nonzero denominator") * restrict(load, "load", Real)?)
}

/// Exact zero-load mean squared end-to-end distance of independent rigid links.
///
/// # Errors
/// Rejects a known negative or nonreal link length.
pub fn fjc_mean_square_end_to_end(
    link_count: usize,
    link_length: &Expr,
) -> Result<Expr, PhysicalDomainError> {
    Ok(Expr::integer(link_count) * square(&restrict(link_length, "link length", Nonnegative)?))
}

/// Exact zero-load mean squared end-to-end distance of an isotropic WLC,
/// from the tangent correlation `exp(-|s-t|/persistence)`. Valid for nonnegative
/// contour length and positive persistence length.
/// For `L/p → 0`, `⟨R²⟩/L² → 1`; for `L/p → ∞`, `⟨R²⟩/(2pL) → 1`.
///
/// # Errors
/// Rejects contour or persistence lengths outside their respective domains.
pub fn wlc_mean_square_end_to_end(
    contour: &Expr,
    persistence: &Expr,
) -> Result<Expr, PhysicalDomainError> {
    let contour = restrict(contour, "contour length", Nonnegative)?;
    let persistence = restrict(persistence, "persistence length", Positive)?;
    let decay = exp(ratio(-&contour, persistence.clone())?);
    Ok(Expr::integer(2) * &persistence * contour
        - Expr::integer(2) * square(&persistence) * (Expr::integer(1) - decay))
}

/// Linear-response WLC approximation for the dimensionless force `F p/(k_B T)`.
/// The exact zero-load fluctuation response is `d⟨R_z⟩/d(β F) = ⟨R²⟩/3`,
/// so the small-extension force is `3 p L ξ/⟨R²⟩` to first order in `ξ`.
/// This is not a finite-force interpolation.
///
/// # Errors
/// Rejects nonpositive lengths or a known fractional extension outside `[0, 1)`.
pub fn wlc_linear_response_force_approximation(
    contour: &Expr,
    persistence: &Expr,
    fraction: &Expr,
) -> Result<Expr, PhysicalDomainError> {
    let contour = restrict(contour, "contour length", Positive)?;
    let fraction = nonnegative_fraction_below_one(fraction)?;
    let size = wlc_mean_square_end_to_end(&contour, persistence)?;
    Ok(ratio(
        Expr::integer(3) * persistence * contour * fraction,
        size,
    )?)
}

/// Long-chain Gaussian approximation to the dimensionless WLC force.
/// This is the `L/p → ∞` limit of the linear-response slope, not a
/// finite-force or near-full-extension approximation.
///
/// # Errors
/// Rejects a known fractional extension outside `[0, 1)`.
pub fn wlc_gaussian_force_approximation(fraction: &Expr) -> Result<Expr, PhysicalDomainError> {
    Ok(Expr::rational(3, 2).expect("fixed nonzero denominator")
        * nonnegative_fraction_below_one(fraction)?)
}

/// Marko–Siggia interpolation for the dimensionless WLC force `F p / (k_B T)`.
/// This is an approximation, not the exact finite-contour WLC force law.
/// The fractional extension is restricted to `0 <= fraction < 1`.
///
/// # Errors
/// Rejects a known fractional extension outside `[0, 1)`.
pub fn wlc_marko_siggia_force_approximation(fraction: &Expr) -> Result<Expr, PhysicalDomainError> {
    let fraction = nonnegative_fraction_below_one(fraction)?;
    let quarter = Expr::rational(1, 4).expect("fixed nonzero denominator");
    let remaining = Expr::integer(1) - &fraction;
    Ok(quarter.clone() * Expr::pow(remaining, -2)? - quarter + fraction)
}

fn nonnegative_fraction_below_one(fraction: &Expr) -> Result<Expr, PhysicalDomainError> {
    let fraction = restrict(fraction, "fractional extension", Nonnegative)?;
    let remaining = restrict(
        &(Expr::integer(1) - &fraction),
        "unextended fraction",
        Positive,
    )?;
    Ok(fraction.with_conditions(remaining.domain_conditions().iter().cloned()))
}
