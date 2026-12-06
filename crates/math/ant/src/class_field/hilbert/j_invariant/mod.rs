//! Ball evaluation of the modular j-invariant at reduced CM points.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{
    ball::{self, ComplexBall, RealBall},
    high_precision::BinaryPrecision,
};

use crate::{
    AntError, Result,
    modular::{ModularLimits, QExpansion, eisenstein_series},
};

// A reduced point has Im(τ) ≥ √3/2, so |q| ≤ exp(−π√3) < 2⁻⁷.
const MIN_DECAY_BITS: u64 = 7;

pub(super) struct CmEvaluator {
    pi: RealBall,
    pi_sqrt_discriminant: RealBall,
    eisenstein: QExpansion,
    tail: ComplexBall,
}

impl CmEvaluator {
    pub(super) fn new(magnitude: u64, precision: BinaryPrecision) -> Result<Self> {
        let pi = RealBall::pi(precision).map_err(ball_error)?;
        let sqrt_discriminant =
            RealBall::from_rational(&BigRational::from_integer(magnitude.into()), precision)
                .sqrt()
                .map_err(ball_error)?;
        let terms = truncation(precision, MIN_DECAY_BITS);
        let eisenstein = eisenstein_series(4, terms as usize, ModularLimits::default())?;
        let radius = BigRational::new(BigInt::one(), BigInt::one() << precision.bits());
        let tail = RealBall::from_midpoint_radius(BigRational::zero(), radius, precision)
            .map_err(ball_error)?;
        Ok(Self {
            pi_sqrt_discriminant: pi.mul(&sqrt_discriminant),
            pi,
            eisenstein,
            tail: ComplexBall::new(tail.clone(), tail),
        })
    }

    pub(super) const fn precision(&self) -> BinaryPrecision {
        self.pi.precision()
    }

    // j(τ) = q⁻¹ E₄(q)³ / (∏ₘ≥₁(1 − q^m))²⁴.
    pub(super) fn evaluate(&self, a: u64, b: u64) -> Result<Option<ComplexBall>> {
        let (q, inverse_q, decay_bits) = self.nome(a, b).map_err(ball_error)?;
        let n = truncation(self.precision(), decay_bits);
        let e4 = self.eisenstein.coefficients()[..n as usize]
            .iter()
            .rev()
            .fold(ComplexBall::zero(self.precision()), |value, coefficient| {
                let coefficient =
                    ComplexBall::from_real(RealBall::from_rational(coefficient, self.precision()));
                value.mul(&q).add(&coefficient)
            })
            .add(&self.tail);
        let euler = euler_truncation(&q, n).add(&self.tail);
        let denominator = euler.pow_u32(24);
        if denominator.contains_zero() {
            return Ok(None);
        }
        let j = e4
            .pow_u32(3)
            .div(&denominator)
            .map_err(ball_error)?
            .mul(&inverse_q);
        Ok(Some(j))
    }

    fn nome(&self, a: u64, b: u64) -> ball::Result<(ComplexBall, ComplexBall, u64)> {
        let precision = self.precision();
        let scale = RealBall::from_rational(&BigRational::new(1.into(), a.into()), precision);
        let attenuation = self.pi_sqrt_discriminant.mul(&scale);
        let phase = if b == 0 {
            ComplexBall::one(precision)
        } else if b == a {
            ComplexBall::one(precision).neg()
        } else {
            let ratio = RealBall::from_rational(&BigRational::new(b.into(), a.into()), precision);
            let angle = self.pi.mul(&ratio).neg();
            ComplexBall::new(RealBall::zero(precision), angle).exp()?
        };
        let magnitude = attenuation.neg().exp()?;
        let upper = magnitude.upper();
        // The bit lengths bound upper < 2^(numerator_bits − denominator_bits + 1).
        let decay_bits = upper
            .denom()
            .bits()
            .saturating_sub(upper.numer().bits() + 1)
            .max(MIN_DECAY_BITS);
        // Compute exp(+attenuation) directly: the rounded ball for q can contain zero.
        let inverse = ComplexBall::from_real(attenuation.exp()?).mul(&phase.conjugate());
        Ok((
            ComplexBall::from_real(magnitude).mul(&phase),
            inverse,
            decay_bits,
        ))
    }
}

fn truncation(precision: BinaryPrecision, decay_bits: u64) -> u32 {
    // For |q| ≤ 2^(-decay_bits), successive majorants n⁴|q|ⁿ have ratio
    // at most 16|q| ≤ 1/8. Using σ₃(n) ≤ n⁴ and Euler coefficients in
    // {−1, 0, 1}, both tails from n onward are bounded by 480 n⁴ |q|ⁿ.
    let mut n = 1_u32;
    while u64::from(n) * decay_bits < u64::from(precision.bits() + 9 + 4 * (n.ilog2() + 1)) {
        n += 1;
    }
    n
}

fn euler_truncation(q: &ComplexBall, n: u32) -> ComplexBall {
    // Euler’s pentagonal theorem for ∏ₘ≥₁(1 − q^m).
    let mut value = ComplexBall::one(q.precision());
    for k in 1_u32.. {
        let first = k * (3 * k - 1) / 2;
        if first >= n {
            break;
        }
        for exponent in [first, first + k]
            .into_iter()
            .take_while(|&exponent| exponent < n)
        {
            let term = q.pow_u32(exponent);
            value = if k.is_multiple_of(2) {
                value.add(&term)
            } else {
                value.sub(&term)
            };
        }
    }
    value
}

fn ball_error(error: ball::Error) -> AntError {
    match error {
        ball::Error::Limit(resource) => AntError::ResourceLimit(resource),
        _ => AntError::Arithmetic("modular j ball evaluation"),
    }
}
