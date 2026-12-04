//! Exact algebraic–logarithmic transfer and conditional Hayman estimates.

mod hayman;

pub use hayman::{HaymanError, hayman_log_coefficient};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::UniPolynomial;
use thiserror::Error;

use super::binomial_row;
use super::sequences::bernoulli_values;

const MAX_POWER_ORDER: usize = 32;
const MAX_LOG_ORDER: usize = 32;
const MAX_EXPONENT_BITS: u64 = 256;

/// Input and resource errors for exact singularity transfer.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum TransferError {
    /// The requested inverse-power degree exceeds the hard limit.
    #[error("inverse-power order {requested} exceeds limit {maximum}")]
    PowerOrder { requested: usize, maximum: usize },
    /// The requested inverse-logarithm degree exceeds the hard limit.
    #[error("inverse-logarithm order {requested} exceeds limit {maximum}")]
    LogarithmicOrder { requested: usize, maximum: usize },
    /// The requested coefficient is outside the computed rectangle.
    #[error("coefficient ({power}, {logarithm}) is outside the transfer rectangle")]
    CoefficientOutOfRange { power: usize, logarithm: usize },
    /// The input contains a raw rational with zero denominator.
    #[error("{parameter} has zero denominator")]
    ZeroDenominator { parameter: &'static str },
    /// An exact exponent is too large for bounded rational specialization.
    #[error("{parameter} numerator or denominator exceeds {maximum} bits")]
    ExponentSize {
        parameter: &'static str,
        maximum: u64,
    },
}

/// Universal exact coefficients for an algebraic–logarithmic singularity.
///
/// With `L = log n`, the expansion is normalized by
/// `rho^(-n) n^(alpha-1) L^beta`. Its coefficient at `n^(-k) L^(-j)` is
/// `binomial(beta, j) * (d/d alpha)^j [C_k(alpha) / Gamma(alpha)]`.
/// The reciprocal gamma function is entire, including at the nonpositive
/// integers, where replacing it by division by a gamma value is invalid.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SingularityTransfer {
    powers: Vec<UniPolynomial>,
    logarithms: Vec<UniPolynomial>,
}

impl SingularityTransfer {
    /// Exact `C_k` polynomials in `alpha`, indexed by `k` starting at zero.
    /// The `C_k(alpha)` are the coefficients of `n^(-k)` in the expansion of
    /// `Gamma(n+alpha) / (Gamma(n+1) n^(alpha-1))`.
    pub fn power_polynomials(&self) -> &[UniPolynomial] {
        &self.powers
    }

    /// Exact generalized binomial polynomials in `beta`, indexed by `j`.
    pub fn logarithmic_polynomials(&self) -> &[UniPolynomial] {
        &self.logarithms
    }

    /// Specializes one coefficient to exact rational `alpha` and `beta`.
    ///
    /// Entry `h` of the result multiplies the `h`-th derivative of reciprocal
    /// gamma at `alpha`. The result has `logarithm + 1` entries, including any
    /// zeros. This representation requires no transcendental evaluation.
    ///
    /// # Errors
    /// Returns an error for an index beyond the computed rectangle, a zero
    /// denominator, or an exponent whose raw numerator or denominator exceeds
    /// 256 bits. Valid raw fractions are reduced before evaluation.
    pub fn coefficient_weights(
        &self,
        power: usize,
        logarithm: usize,
        alpha: &BigRational,
        beta: &BigRational,
    ) -> Result<Vec<BigRational>, TransferError> {
        let (Some(polynomial), Some(log_factor)) =
            (self.powers.get(power), self.logarithms.get(logarithm))
        else {
            return Err(TransferError::CoefficientOutOfRange { power, logarithm });
        };
        let alpha = checked_exponent("alpha", alpha)?;
        let beta = checked_exponent("beta", beta)?;
        let factor = log_factor.evaluate(&beta);
        let mut weights = vec![BigRational::zero(); logarithm + 1];
        if factor.is_zero() {
            return Ok(weights);
        }

        let mut derivative = polynomial.clone();
        for (weight, choose) in weights.iter_mut().rev().zip(binomial_row(logarithm)) {
            if derivative.is_zero() {
                break;
            }
            *weight = &factor * derivative.evaluate(&alpha) * choose;
            derivative = derivative.derivative();
        }
        Ok(weights)
    }
}

/// Computes the transfer of `(1-z/rho)^(-alpha) log(1/(1-z/rho))^beta`.
///
/// Both requested orders are inclusive. The polynomials are universal: the
/// theorem permits any fixed complex `alpha` and `beta`, and a nonzero `rho`.
/// The branches agree with real logarithms when `w=z/rho` approaches 1 from
/// below. For general `beta` this is a **local singular germ**, not a power
/// series at zero (the unshifted logarithm vanishes there). In particular,
/// an analytic normalization of the logarithm changes the local expansion
/// and must be transferred as such.
///
/// To use the result for a function, assume it is analytic at the origin and
/// throughout a Δ-domain `|w| < R, |arg(w-1)| > phi`, with `R > 1` and
/// `0 < phi < pi/2`. If it equals the displayed germ there near `w=1`, up to
/// `O(|1-w|^(K+1-Re(alpha)) |log(1/(1-w))|^Re(beta))`, its coefficients are
/// the sum in [`SingularityTransfer`] through `(K,J) = (power_order, logarithmic_order)`
/// with absolute error bounded by the magnitude of the common normalization
/// times `O(n^(-K-1) + (log n)^(-J-1))`. A constant multiplier of the germ
/// also multiplies its transfer. Other local terms must be accounted for
/// separately unless covered by the remainder assumption.
///
/// The log error disappears if `beta` is a nonnegative integer and `J >= beta`.
/// Otherwise, omitted log terms can dominate retained inverse-power terms:
/// the rectangle does not give a single Poincaré ordering beyond the log error.
/// This routine does not locate singularities or check analytic continuation.
///
/// # Errors
/// Returns an error if either requested order exceeds 32.
pub fn singularity_transfer(
    power_order: usize,
    logarithmic_order: usize,
) -> Result<SingularityTransfer, TransferError> {
    if power_order > MAX_POWER_ORDER {
        return Err(TransferError::PowerOrder {
            requested: power_order,
            maximum: MAX_POWER_ORDER,
        });
    }
    if logarithmic_order > MAX_LOG_ORDER {
        return Err(TransferError::LogarithmicOrder {
            requested: logarithmic_order,
            maximum: MAX_LOG_ORDER,
        });
    }
    Ok(SingularityTransfer {
        powers: gamma_ratio_polynomials(power_order),
        logarithms: binomial_polynomials(logarithmic_order),
    })
}

fn checked_exponent(
    parameter: &'static str,
    exponent: &BigRational,
) -> Result<BigRational, TransferError> {
    if exponent.denom().is_zero() {
        return Err(TransferError::ZeroDenominator { parameter });
    }
    if exponent.numer().bits().max(exponent.denom().bits()) > MAX_EXPONENT_BITS {
        return Err(TransferError::ExponentSize {
            parameter,
            maximum: MAX_EXPONENT_BITS,
        });
    }
    Ok(exponent.reduced())
}

fn gamma_ratio_polynomials(order: usize) -> Vec<UniPolynomial> {
    let bernoulli = bernoulli_values(order);
    let log_derivative = (1..=order)
        .map(|m| log_ratio_derivative_coefficient(m, &bernoulli))
        .collect::<Vec<_>>();
    let mut powers = Vec::with_capacity(order + 1);
    powers.push(UniPolynomial::one());
    for k in 1..=order {
        let sum: UniPolynomial = log_derivative[..k]
            .iter()
            .rev()
            .zip(&powers)
            .map(|(log_term, power)| log_term * power)
            .sum();
        powers.push(sum.scale(&BigRational::new(BigInt::one(), k.into())));
    }
    powers
}

// The Stirling–Bernoulli expansion gives m*[t^m] of the logarithm of
// Gamma(n+a)/(Gamma(n+1) n^(a-1)), for t=1/n: it is
// (-1)^(m+1) (B_(m+1)(a) - B_(m+1)(0))/(m+1).
fn log_ratio_derivative_coefficient(m: usize, bernoulli: &[BigRational]) -> UniPolynomial {
    let degree = m + 1;
    let sign = if m.is_multiple_of(2) { -1 } else { 1 };
    let scale = BigRational::new(sign.into(), degree.into());
    std::iter::once(BigRational::zero())
        .chain(
            binomial_row(degree)
                .skip(1)
                .zip(bernoulli[..=m].iter().rev())
                .map(|(choose, number)| &scale * number * choose),
        )
        .collect()
}

fn binomial_polynomials(order: usize) -> Vec<UniPolynomial> {
    let mut logarithms = Vec::with_capacity(order + 1);
    let mut polynomial = UniPolynomial::one();
    logarithms.push(polynomial.clone());
    for j in 1..=order {
        let divisor = BigInt::from(j);
        let factor = UniPolynomial::from_coefficients([
            BigRational::new(BigInt::one() - &divisor, divisor.clone()),
            BigRational::new(BigInt::one(), divisor),
        ]);
        polynomial *= factor;
        logarithms.push(polynomial.clone());
    }
    logarithms
}

#[cfg(test)]
mod tests;
