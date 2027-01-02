//! Exact Jacobi-matrix coefficients and normalization of the classical measures.

use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::high_precision::{
    BinaryPrecision, HighPrecisionError, HighPrecisionReal as Real, MAX_NUMERIC_SERIES_ITERATIONS,
};

use symrs_core::ExactConstant;
use thiserror::Error;

use crate::math::{GammaError, gamma};
use crate::{Expr, ExprError};

/// The weight and interval for a Gaussian quadrature rule.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GaussianFamily {
    /// Unit weight on `[-1, 1]`.
    Legendre,
    /// Weight `(1 - x)^alpha (1 + x)^beta` on `[-1, 1]`.
    Jacobi {
        /// Exponent at the right endpoint; must be greater than −1.
        alpha: BigRational,
        /// Exponent at the left endpoint; must be greater than −1.
        beta: BigRational,
    },
    /// Weight `exp(-x)` on `[0, ∞)`.
    Laguerre,
    /// Physicists’ Hermite weight `exp(-x²)` on the real line.
    Hermite,
    /// Unit weight on `[-1, 1]` with both endpoints as nodes.
    Lobatto,
    /// Unit weight on `[-1, 1]` with one prescribed endpoint as a node.
    Radau(RadauEndpoint),
}

/// Prescribed endpoint of a Legendre–Radau rule.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RadauEndpoint {
    /// Include `-1`.
    Left,
    /// Include `1`.
    Right,
}

/// Failure to construct a Gaussian quadrature rule.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum GaussianRuleError {
    /// The caller cancelled construction or its deadline elapsed.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// The requested table cannot be allocated.
    #[error("cannot allocate Gaussian quadrature nodes and weights")]
    NodeStorage,
    /// The number of nodes is outside the supported range for the family.
    #[error("Gaussian quadrature order {order} is outside {minimum}..={maximum}")]
    InvalidOrder {
        /// Requested number of nodes.
        order: usize,
        /// Minimum for the family.
        minimum: usize,
        /// Maximum for the implementation.
        maximum: usize,
    },
    /// A Jacobi parameter is not a rational greater than −1.
    #[error("Jacobi exponents must be rationals greater than -1")]
    InvalidJacobiParameters,
    /// A rational parameter exceeds the documented bit-size bound.
    #[error("Jacobi parameter numerator or denominator exceeds 256 bits")]
    JacobiParameterLimit,
    /// The exact Jacobi normalization exceeds the bounded power-of-two scale.
    #[error("exact Jacobi normalization exponent exceeds 16384")]
    ExactJacobiScaleLimit,
    /// The requested order has no supported symbolic construction.
    #[error("no exact Gaussian quadrature construction for order {order}")]
    UnsupportedExactOrder {
        /// Requested number of nodes.
        order: usize,
    },
    /// Rounding erased a positive coefficient or weight, or moved or merged nodes.
    #[error("insufficient precision to separate Gaussian nodes or represent positive weights")]
    InsufficientPrecision,
    /// A high-precision operation exceeded a numeric or resource bound.
    #[error(transparent)]
    HighPrecision(#[from] HighPrecisionError),
    /// An exact expression constructor rejected a generated term.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Exact Gamma normalization failed or was interrupted.
    #[error(transparent)]
    Gamma(#[from] GammaError),
}

const MAX_ORDER: usize = 128;
const MAX_PARAMETER_BITS: u64 = 256;

pub(super) struct Measure {
    weight: Weight,
    endpoints: Endpoints,
    order: usize,
}

enum Weight {
    Uniform,
    Jacobi { p: BigRational, q: BigRational },
    Laguerre,
    Hermite,
}

#[derive(Clone, Copy)]
enum Endpoints {
    None,
    Both,
    Radau(RadauEndpoint),
}

impl Measure {
    pub(super) fn new(family: &GaussianFamily, order: usize) -> Result<Self, GaussianRuleError> {
        let minimum = if matches!(family, GaussianFamily::Lobatto) {
            2
        } else {
            1
        };
        if !(minimum..=MAX_ORDER).contains(&order) {
            return Err(GaussianRuleError::InvalidOrder {
                order,
                minimum,
                maximum: MAX_ORDER,
            });
        }

        let (weight, endpoints) = match family {
            GaussianFamily::Legendre => (Weight::Uniform, Endpoints::None),
            GaussianFamily::Jacobi { alpha, beta } => {
                let p = shifted_parameter(alpha)?;
                let q = shifted_parameter(beta)?;
                let weight = if p.is_one() && q.is_one() {
                    Weight::Uniform
                } else {
                    Weight::Jacobi { p, q }
                };
                (weight, Endpoints::None)
            }
            GaussianFamily::Laguerre => (Weight::Laguerre, Endpoints::None),
            GaussianFamily::Hermite => (Weight::Hermite, Endpoints::None),
            GaussianFamily::Lobatto => (Weight::Uniform, Endpoints::Both),
            GaussianFamily::Radau(endpoint) => (Weight::Uniform, Endpoints::Radau(*endpoint)),
        };
        Ok(Self {
            weight,
            endpoints,
            order,
        })
    }

    pub(super) fn degree(&self) -> usize {
        2 * self.order
            - match self.endpoints {
                Endpoints::None => 1,
                Endpoints::Radau(_) => 2,
                Endpoints::Both => 3,
            }
    }

    pub(super) fn fixed_node(&self, index: usize) -> Option<i32> {
        if index == 0
            && matches!(
                self.endpoints,
                Endpoints::Both | Endpoints::Radau(RadauEndpoint::Left)
            )
        {
            Some(-1)
        } else if index == self.order - 1
            && matches!(
                self.endpoints,
                Endpoints::Both | Endpoints::Radau(RadauEndpoint::Right)
            )
        {
            Some(1)
        } else {
            None
        }
    }

    pub(super) fn support(&self) -> (Option<i32>, Option<i32>) {
        match self.weight {
            Weight::Uniform | Weight::Jacobi { .. } => (Some(-1), Some(1)),
            Weight::Laguerre => (Some(0), None),
            Weight::Hermite => (None, None),
        }
    }

    pub(super) fn is_symmetric(&self) -> bool {
        !matches!(self.endpoints, Endpoints::Radau(_))
            && match &self.weight {
                Weight::Uniform | Weight::Hermite => true,
                Weight::Jacobi { p, q } => p == q,
                Weight::Laguerre => false,
            }
    }

    /// Each row stores its diagonal and the square of its preceding off-diagonal.
    pub(super) fn coefficients(&self) -> Vec<(BigRational, BigRational)> {
        let mut rows = (0..self.order)
            .map(|k| {
                let k = i32::try_from(k).expect("bounded quadrature order");
                match &self.weight {
                    Weight::Uniform => (
                        integer(0),
                        if k == 0 {
                            integer(0)
                        } else {
                            rational(k * k, 4 * k * k - 1)
                        },
                    ),
                    Weight::Jacobi { p, q } => jacobi_coefficients(k, p, q),
                    Weight::Laguerre => (integer(2 * k + 1), integer(k * k)),
                    Weight::Hermite => (integer(0), rational(k, 2)),
                }
            })
            .collect::<Vec<_>>();

        // Modify the last row using the monic Legendre ratio at ±1:
        // P_(k-1)(±1) / P_k(±1) = ±(2k-1)/k.
        let k = i32::try_from(self.order - 1).expect("bounded quadrature order");
        let (diagonal, coupling_squared) = &mut rows[self.order - 1];
        match self.endpoints {
            Endpoints::None => {}
            Endpoints::Both => *coupling_squared = rational(k, 2 * k - 1),
            Endpoints::Radau(endpoint) => {
                let direction = match endpoint {
                    RadauEndpoint::Left => -1,
                    RadauEndpoint::Right => 1,
                };
                *diagonal = rational(direction * (k + 1), 2 * k + 1);
            }
        }
        rows
    }

    pub(super) fn exact_mass(&self) -> Result<Expr, GaussianRuleError> {
        match &self.weight {
            Weight::Uniform => Ok(Expr::integer(2)),
            Weight::Laguerre => Ok(Expr::integer(1)),
            Weight::Hermite => Ok(Expr::pow_rational(pi(), rational(1, 2))?),
            Weight::Jacobi { p, q } => exact_jacobi_mass(p, q),
        }
    }

    pub(super) fn numeric_mass(
        &self,
        precision: BinaryPrecision,
    ) -> Result<Real, HighPrecisionError> {
        match &self.weight {
            Weight::Uniform => Real::from_integer(&2.into(), precision),
            Weight::Laguerre => Ok(Real::one(precision)),
            Weight::Hermite => Real::pi(precision)?.sqrt(),
            Weight::Jacobi { p, q } => {
                let p = Real::from_rational(p, precision)?;
                let q = Real::from_rational(q, precision)?;
                beta_half_series(&p, &q)?.checked_add(&beta_half_series(&q, &p)?)
            }
        }
    }

    pub(super) fn mass_guard_bits(&self) -> u32 {
        match &self.weight {
            // The terms divide by p and q, and their rounding errors also depend on these inputs.
            Weight::Jacobi { p, q } => 2 * small_scale_bits(p).max(small_scale_bits(q)),
            _ => 0,
        }
    }
}

fn shifted_parameter(value: &BigRational) -> Result<BigRational, GaussianRuleError> {
    if value.denom().is_zero() {
        return Err(GaussianRuleError::InvalidJacobiParameters);
    }
    if value.numer().bits().max(value.denom().bits()) > MAX_PARAMETER_BITS {
        return Err(GaussianRuleError::JacobiParameterLimit);
    }
    let shifted = BigRational::new(value.numer().clone(), value.denom().clone()) + integer(1);
    if shifted <= integer(0) {
        return Err(GaussianRuleError::InvalidJacobiParameters);
    }
    Ok(shifted)
}

fn jacobi_coefficients(k: i32, p: &BigRational, q: &BigRational) -> (BigRational, BigRational) {
    let sum = p + q;
    let difference = q - p;
    if k == 0 {
        return (difference / sum, integer(0));
    }
    let s = integer(2 * k - 2) + &sum;
    let diagonal = difference * (&sum - integer(2)) / (&s * (&s + integer(2)));
    // For k=1 cancel the common p+q-1, which vanishes for Chebyshev and other Jacobi weights.
    let square = if k == 1 {
        integer(4) * p * q / (&sum * &sum * (&sum + integer(1)))
    } else {
        let k = integer(k);
        integer(4) * &k * (&k + p - integer(1)) * (&k + q - integer(1)) * (&k + sum - integer(2))
            / (&s * &s * (&s * &s - integer(1)))
    };
    (diagonal, square)
}

fn exact_jacobi_mass(p: &BigRational, q: &BigRational) -> Result<Expr, GaussianRuleError> {
    let sum = p + q;
    let scale_exponent = &sum - integer(1);
    if scale_exponent > integer(16_384) {
        return Err(GaussianRuleError::ExactJacobiScaleLimit);
    }
    let scale = Expr::pow_rational(Expr::integer(2), scale_exponent)?;
    let beta = if p.is_one() {
        exact(q.recip())
    } else if q.is_one() {
        exact(p.recip())
    } else if *p == rational(1, 2) && p == q {
        pi()
    } else {
        Expr::mul([
            gamma_factor(p.clone())?,
            gamma_factor(q.clone())?,
            Expr::pow(gamma_factor(sum)?, -1)?,
        ])
    };
    Ok(Expr::mul([scale, beta]))
}

fn gamma_factor(value: BigRational) -> Result<Expr, GammaError> {
    let argument = exact(value);
    match gamma(&argument) {
        Err(GammaError::ResourceLimit { .. }) => Ok(Expr::apply("gamma", [argument])),
        result => result,
    }
}

/// Euler-transform the incomplete beta integral at 1/2. Rescaling to [-1,1]
/// cancels the 2^(-p-q) factor, leaving a positive series divided by 2p.
fn beta_half_series(p: &Real, q: &Real) -> Result<Real, HighPrecisionError> {
    let precision = p.precision();
    let one = Real::one(precision);
    let two = one.checked_add(&one)?;
    let three = two.checked_add(&one)?;
    let four = two.checked_add(&two)?;
    let mut term = one.clone();
    let mut sum = one.clone();
    let mut numerator = p.checked_add(q)?;
    let mut denominator = p.checked_add(&one)?.checked_mul(&two)?;
    let cutoff = binary_step(precision, 2)?;
    for _ in 0..MAX_NUMERIC_SERIES_ITERATIONS {
        term = term.checked_mul(&numerator)?.checked_div(&denominator)?;
        sum = sum.checked_add(&term)?;
        if term.compare(&cutoff)? != Ordering::Greater
            && numerator
                .checked_mul(&four)?
                .compare(&denominator.checked_mul(&three)?)?
                != Ordering::Greater
        {
            return sum.checked_div(&p.checked_mul(&two)?);
        }
        numerator = numerator.checked_add(&one)?;
        denominator = denominator.checked_add(&two)?;
    }
    Err(HighPrecisionError::ResourceLimit {
        resource: "Gaussian Jacobi normalization series",
        limit: MAX_NUMERIC_SERIES_ITERATIONS,
    })
}

fn pi() -> Expr {
    Expr::exact_constant(ExactConstant::Pi)
}

pub(super) fn binary_step(
    precision: BinaryPrecision,
    offset: u32,
) -> Result<Real, HighPrecisionError> {
    Real::from_rational(
        &BigRational::new(
            1.into(),
            num_bigint::BigInt::from(1) << (precision.bits() - offset),
        ),
        precision,
    )
}

pub(super) fn small_scale_bits(value: &BigRational) -> u32 {
    if value.is_zero() {
        0
    } else {
        u32::try_from(value.denom().bits().saturating_sub(value.numer().bits()))
            .expect("bounded rational coefficients")
    }
}

pub(super) fn exact(value: BigRational) -> Expr {
    Expr::from_normalized_rational(value)
}

pub(super) fn rational(numerator: i32, denominator: i32) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

pub(super) fn integer(value: i32) -> BigRational {
    BigRational::from_integer(value.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_jacobi_normalization_returns_an_error() {
        let token = crate::CancellationToken::new();
        token.cancel();
        let mass = crate::with_cancellation(&token, || exact_jacobi_mass(&integer(5), &integer(6)));
        assert!(matches!(
            mass,
            Err(GaussianRuleError::Gamma(GammaError::Cancelled(_)))
        ));
    }
}
