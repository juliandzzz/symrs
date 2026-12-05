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
mod tests {
    use std::f64::consts::PI;

    use num_traits::ToPrimitive;

    use super::*;

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    #[test]
    fn catalan_transfer_includes_two_exact_power_corrections() {
        let transfer = singularity_transfer(2, 0).unwrap();
        let alpha = rational(-1, 2);
        let beta = BigRational::zero();
        let weights: Vec<_> = (0..=2)
            .map(|k| transfer.coefficient_weights(k, 0, &alpha, &beta).unwrap())
            .collect();
        assert_eq!(
            weights,
            [
                vec![rational(1, 1)],
                vec![rational(3, 8)],
                vec![rational(25, 128)]
            ]
        );

        // Cat_n = -[z^(n+1)] (1-4z)^(1/2) / 2. Compare in units of 4^n.
        let n = 1_000;
        let m = f64::from(n + 1);
        let correction = weights
            .iter()
            .rev()
            .fold(0.0, |sum, weight| sum / m + weight[0].to_f64().unwrap());
        // The shift supplies a factor -2; Gamma(-1/2) = -2 sqrt(pi).
        let approximation = m.powf(-1.5) * correction / PI.sqrt();
        let exact_scaled = (1..=n).map(|k| 1.0 - 0.5 / f64::from(k)).product::<f64>() / m;
        assert!((approximation / exact_scaled - 1.0).abs() < 2e-10);
    }

    #[test]
    fn transfer_polynomials_match_exact_integer_gamma_ratio() {
        let transfer = singularity_transfer(8, 0).unwrap();
        for alpha in 1..=8 {
            // Gamma(n+a)/(Gamma(n+1) n^(a-1)) = product(1 + j/n, j=1..a-1).
            let product: UniPolynomial = (1..alpha)
                .map(|j| UniPolynomial::from_coefficients([BigRational::one(), rational(j, 1)]))
                .product();
            for (k, polynomial) in transfer.power_polynomials().iter().enumerate() {
                assert_eq!(
                    polynomial.evaluate(&rational(alpha, 1)),
                    product.coefficient(k)
                );
            }
        }
    }

    #[test]
    fn derangement_egf_transfers_its_pole_but_not_its_factorial_scale() {
        let transfer = singularity_transfer(3, 0).unwrap();
        // exp(-z)/(1-z) has the germ exp(-1)/(1-z) plus an entire function.
        for (k, polynomial) in transfer.power_polynomials().iter().enumerate() {
            assert_eq!(
                polynomial.evaluate(&BigRational::one()),
                rational(i64::from(k == 0), 1)
            );
        }

        // Exact raw counts: D_n = n D_(n-1) + (-1)^n, D_0 = 1.
        let n = 10;
        let raw = (1..=n).fold(1, |count, k| k * count + if k % 2 == 0 { 1 } else { -1 });
        assert_eq!(raw, 1_334_961);
        let factorial = f64::from((1..=n).product::<i32>());
        let amplitude = (-1.0_f64).exp();
        let alternation_bound = 1.0 / f64::from(n + 1);
        assert!((f64::from(raw) / factorial - amplitude).abs() < alternation_bound / factorial);
        assert!((f64::from(raw) - factorial * amplitude).abs() < alternation_bound);
    }

    #[test]
    fn integral_logarithm_recovers_the_harmonic_number_corrections() {
        let transfer = singularity_transfer(2, 2).unwrap();
        let one = BigRational::one();
        // [z^n] log(1/(1-z))/(1-z) = H_n. At alpha=1, reciprocal gamma is 1
        // and its first derivative is Euler's constant.
        for (k, expected) in [[(0, 1), (1, 1)], [(1, 2), (0, 1)], [(-1, 12), (0, 1)]]
            .into_iter()
            .enumerate()
        {
            let weights = transfer.coefficient_weights(k, 1, &one, &one).unwrap();
            assert_eq!(weights, expected.map(|(n, d)| rational(n, d)));
            assert_eq!(
                transfer.coefficient_weights(k, 2, &one, &one).unwrap(),
                [rational(0, 1), rational(0, 1), rational(0, 1)]
            );
        }
    }

    #[test]
    fn fractional_and_negative_logarithms_have_exact_nonterminating_sectors() {
        let transfer = singularity_transfer(1, 2).unwrap();
        let zero = BigRational::zero();
        let half = rational(1, 2);
        let two = rational(2, 1);
        // At alpha=0, 1/Gamma(0) = 0 and its first derivative is 1.
        assert_eq!(
            transfer.coefficient_weights(0, 1, &zero, &half).unwrap(),
            [zero.clone(), half.clone()]
        );
        assert_eq!(
            transfer.coefficient_weights(1, 2, &two, &half).unwrap(),
            [rational(-1, 8), rational(-3, 8), rational(-1, 8)]
        );
        assert_eq!(
            transfer.coefficient_weights(0, 2, &two, &-half).unwrap(),
            [zero.clone(), zero, rational(3, 8)]
        );
    }

    #[test]
    fn order_and_specialization_bounds_are_checked() {
        assert!(matches!(
            singularity_transfer(usize::MAX, 0),
            Err(TransferError::PowerOrder { .. })
        ));
        assert!(matches!(
            singularity_transfer(0, usize::MAX),
            Err(TransferError::LogarithmicOrder { .. })
        ));
        let transfer = singularity_transfer(0, 0).unwrap();
        let one = BigRational::one();
        let oversize = BigRational::from_integer(BigInt::one() << MAX_EXPONENT_BITS);
        assert_eq!(
            transfer.coefficient_weights(1, 0, &one, &one),
            Err(TransferError::CoefficientOutOfRange {
                power: 1,
                logarithm: 0
            })
        );
        assert_eq!(
            transfer.coefficient_weights(0, 0, &one, &oversize),
            Err(TransferError::ExponentSize {
                parameter: "beta",
                maximum: MAX_EXPONENT_BITS
            })
        );
        let invalid = BigRational::new_raw(BigInt::one(), BigInt::zero());
        assert_eq!(
            transfer.coefficient_weights(0, 0, &invalid, &one),
            Err(TransferError::ZeroDenominator { parameter: "alpha" })
        );
    }
}
