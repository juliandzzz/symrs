//! Exact results for the zero-field, isotropic ferromagnetic square-lattice Ising model.
//!
//! Write `K = J/(k_B T)` and `P(K) = lim log(Z)/N = -F/(N k_B T)` for the
//! thermodynamic-limit reduced pressure per site. The series expand `P`, not `-P`.
//! Their analytic corrections have rational coefficients; the elementary parts
//! `log(2)` (high temperature) and `2K` (low temperature) are separated.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::{Expr, ExprError};
use thiserror::Error;

/// Input and exact-expression errors for the square-lattice Ising model.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum IsingError {
    /// The requested dense series cannot be allocated.
    #[error("Ising series order {order} exceeds coefficient storage capacity")]
    SeriesOrderTooLarge { order: usize },
    /// The temperature weight is not a rational in the closed unit interval.
    #[error("Kramers–Wannier temperature weight must be a rational in [0, 1]")]
    InvalidDualWeight,
    /// The hyperbolic temperature parameter is not a nonnegative rational.
    #[error("sinh(2K) must be a nonnegative rational")]
    InvalidMagnetizationParameter,
    /// Construction of an exact algebraic expression failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Coefficients through `order` (inclusive) of `P(K) - log(2)` in `t = tanh(K)`.
///
/// The vector is indexed by the power of `t`, including zero coefficients. It
/// starts with `t² + (3/2)t⁴ + (7/3)t⁶`. The difference from the low-temperature
/// correction at the same formal weight is `-log(1-t²)` by Kramers–Wannier duality.
///
/// # Errors
/// Returns [`IsingError::SeriesOrderTooLarge`] if dense coefficient storage cannot be reserved.
pub fn high_temperature_series(order: usize) -> Result<Vec<BigRational>, IsingError> {
    let mut coefficients = low_temperature_series(order)?;
    for (n, coefficient) in coefficients.iter_mut().step_by(2).enumerate().skip(1) {
        *coefficient += BigRational::new(1.into(), BigInt::from(n));
    }
    Ok(coefficients)
}

/// Coefficients through `order` (inclusive) of `P(K) - 2K` in `u = exp(-2K)`.
///
/// The vector is indexed by the power of `u`, including zero coefficients. It
/// starts with `u⁴ + 2u⁶ + (9/2)u⁸`. The computation expands the Onsager
/// integral with exact arithmetic, using quadratically many integer operations
/// and linearly many coefficient slots in `order`.
///
/// # Errors
/// Returns [`IsingError::SeriesOrderTooLarge`] if dense coefficient storage cannot be reserved.
pub fn low_temperature_series(order: usize) -> Result<Vec<BigRational>, IsingError> {
    let len = order
        .checked_add(1)
        .ok_or(IsingError::SeriesOrderTooLarge { order })?;
    let mut coefficients = zero_coefficients(len, order)?;
    let moments = compose_lattice_moments(order)?;
    let mut prefix = BigInt::zero();
    let mut alternating_prefix = BigInt::zero();
    for (n, moment) in moments.into_iter().enumerate().skip(1) {
        // For x = u², 4x P_reg' = 4x/(1+x) - (x q'/q)(H(q)-1).
        let log_term = if n.is_multiple_of(2) { -4 } else { 4 };
        let numerator = (&prefix << 1usize) + (&alternating_prefix << 2usize) - &moment + log_term;
        coefficients[2 * n] = BigRational::new(numerator, BigInt::from(n) << 2usize);
        prefix += &moment;
        alternating_prefix = moment - alternating_prefix;
    }
    Ok(coefficients)
}

/// Dual weight `(1-w)/(1+w)` for `w = tanh(K)` or `w = exp(-2K)`.
///
/// It is an involution within either weight convention. In particular
/// `tanh(K*) = exp(-2K)`, and `sinh(2K) sinh(2K*) = 1` for `0 < K < ∞`.
/// The two endpoint weights represent the zero- and infinite-temperature limits.
///
/// # Errors
/// Returns [`IsingError::InvalidDualWeight`] if `weight` is not a rational in `[0, 1]`.
pub fn kramers_wannier_dual_weight(weight: &BigRational) -> Result<BigRational, IsingError> {
    let one = BigRational::one();
    if weight.denom().is_zero() || weight.is_negative() || weight > &one {
        return Err(IsingError::InvalidDualWeight);
    }
    Ok((&one - weight) / (&one + weight))
}

/// Exact critical coupling `K_c = asinh(1)/2 = log(1 + √2)/2`.
///
/// The Onsager logarithm first becomes singular at zero momentum when
/// `sinh(2K)/(1+sinh²(2K))` attains `1/2`, at the duality fixed point `sinh(2K)=1`.
#[must_use]
pub fn critical_coupling() -> Expr {
    Expr::mul([
        Expr::from_normalized_rational(BigRational::new(1.into(), 2.into())),
        Expr::apply("ArcSinh", [Expr::integer(1)]),
    ])
}

/// Yang's exact spontaneous magnetization in the positive pure phase.
///
/// The input is `s = sinh(2K)`, so the critical point `s = 1` is representable
/// exactly. The result is `0` for `0 <= s <= 1`, or the positive real eighth
/// root of `1 - s^(-4)` for `s > 1`.
///
/// # Errors
/// Returns [`IsingError::InvalidMagnetizationParameter`] for a negative or
/// malformed rational, or [`IsingError::Expression`] if exact power construction fails.
pub fn spontaneous_magnetization(sinh_2k: &BigRational) -> Result<Expr, IsingError> {
    if sinh_2k.denom().is_zero() || sinh_2k.is_negative() {
        return Err(IsingError::InvalidMagnetizationParameter);
    }
    let one = BigRational::one();
    if sinh_2k <= &one {
        return Ok(Expr::integer(0));
    }
    let radicand = Expr::from_normalized_rational(one - sinh_2k.recip().pow(4));
    Ok(Expr::pow_rational(
        radicand,
        BigRational::new(1.into(), 8.into()),
    )?)
}

fn zero_coefficients<C: Zero>(len: usize, order: usize) -> Result<Vec<C>, IsingError> {
    let mut coefficients = Vec::new();
    coefficients
        .try_reserve_exact(len)
        .map_err(|_| IsingError::SeriesOrderTooLarge { order })?;
    coefficients.resize_with(len, C::zero);
    Ok(coefficients)
}

// Onsager's momentum integral is P = log(2 cosh(2K)) + 1/2 <log(1 - r S)>,
// with S = cos(theta) + cos(phi), r = sinh(2K)/cosh²(2K), and the average
// uniform on the two-torus. Odd moments vanish. Counting closed square-grid
// walks (or taking the Laurent constant term) gives <S^(2m)> = binom(2m,m)^2/4^m.
// Thus the logarithmic integral is -sum_{m>=1} binom(2m,m)^2 q^m/(4m),
// where q = (r/2)^2 = x(1-x)^2/(1+x)^4 for x = u² (equally for x = t²).
// Compose H(q)-1 for H(q) = sum_{m>=0} binom(2m,m)^2 q^m. Multiplying by
// -q'/(4q) gives the derivative of the integral, so only the final
// coefficient of each degree needs a rational division.
fn compose_lattice_moments(order: usize) -> Result<Vec<BigInt>, IsingError> {
    let degree = order / 2;
    let mut moments = zero_coefficients(degree + 1, order)?;
    let mut central_binomial = BigInt::one();
    for n in 1..=degree {
        central_binomial *= BigInt::from(2 * n - 1) << 1usize;
        central_binomial /= n;
    }
    // Horner composition. Every remaining multiplication by q raises the
    // valuation by one, so only progressively longer prefixes are needed.
    for n in (1..=degree).rev() {
        moments[0] = &central_binomial * &central_binomial;
        multiply_by_moment_argument(&mut moments[..=degree + 1 - n]);
        central_binomial *= n;
        central_binomial /= BigInt::from(2 * n - 1) << 1usize;
    }
    Ok(moments)
}

fn multiply_by_moment_argument(coefficients: &mut [BigInt]) {
    // Multiply by x(1-x)^2 in descending order to preserve the input terms.
    for n in (1..coefficients.len()).rev() {
        let mut coefficient = coefficients[n - 1].clone();
        if n >= 2 {
            coefficient -= &coefficients[n - 2] << 1usize;
        }
        if n >= 3 {
            coefficient += &coefficients[n - 3];
        }
        coefficients[n] = coefficient;
    }
    coefficients[0].set_zero();
    // Divide by (1+x)^4 via four triangular solves with unit diagonal.
    for _ in 0..4 {
        for n in 2..coefficients.len() {
            let (lower, higher) = coefficients.split_at_mut(n);
            higher[0] -= &lower[n - 1];
        }
    }
}

#[cfg(test)]
mod tests;
