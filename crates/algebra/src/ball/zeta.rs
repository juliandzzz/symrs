//! Certified Riemann zeta via Euler acceleration and Euler–Maclaurin continuation.

use std::f64::consts::{PI, TAU};
use std::sync::OnceLock;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use crate::high_precision::binary64::{BERNOULLI_OVER_FACTORIAL, log_gamma_positive, sin_cos_pi};
use crate::high_precision::{HighPrecisionError, scaled_bernoulli};

use super::dyadic::{GUARD_BITS, unit, working_precision};
use super::{BinaryPrecision, ComplexBall, Error, RealBall, Result};

impl RealBall {
    /// Encloses ζ(s) on a real interval not containing the pole at one.
    pub fn zeta(&self) -> Result<Self> {
        symrs_core::check_cancelled()?;
        let (lo, hi) = self.elementary_endpoints()?;
        let p = self.precision();
        if self.contains(&BigRational::one()) {
            return Err(Error::Domain("zeta has a pole at 1"));
        }
        if lo > BigRational::one() && lo != hi {
            // Each term of the absolutely convergent Dirichlet series decreases.
            let lower = Self::from_rational(&hi, p).zeta()?.lower();
            let upper = Self::from_rational(&lo, p).zeta()?.upper();
            return Self::from_bounds(lower, upper, p);
        }
        if lo >= BigRational::from_integer(BigInt::from(p.bits()) + 2) {
            // ∑_{k≥2} k^-s ≤ 2^-s (1 + 2/(s-1)).
            return Ok(Self::ordered_bounds(
                BigRational::one(),
                BigRational::one() + unit(p),
                p,
            ));
        }
        if lo == hi && lo.is_integer() {
            return Self::integer_zeta(lo.numer(), p);
        }
        let offset = self.pole_offset();
        let (n, m, work) = zeta_parameters(p, lo, self.abs().upper(), offset.abs().lower())?;
        let value = self
            .lift(work)
            .euler_maclaurin(&offset.lift(work), n, m, work)?;
        Ok(value.widen_zeta(&unit(p), p))
    }

    /// Approximates ζ(s) in binary64, using ball refinement for integer orders,
    /// the critical strip and near the pole, and reflection to avoid large sums.
    /// Use [`Self::zeta`] for a certified enclosure.
    ///
    /// # Errors
    /// Returns an error for nonfinite input, the pole at one, overflow, cancellation,
    /// or insufficient backend precision to determine rounding.
    pub fn zeta_binary64(s: f64) -> Result<f64> {
        symrs_core::check_cancelled()?;
        if !s.is_finite() {
            return Err(Error::Domain("nonfinite zeta argument"));
        }
        // For s >= 54 the tail bound 2^-s (1 + 2/(s-1)) is below half an ulp.
        const ROUNDS_TO_ONE: usize = f64::MANTISSA_DIGITS as usize + 1;
        if s >= ROUNDS_TO_ONE as f64 {
            return Ok(1.0);
        }
        if s < 0.0 && s % 2.0 == 0.0 {
            return Ok(0.0);
        }
        // For x = -s >= 288 not an even integer, |sin(πx/2)| >= 2^-44 by
        // binary64 spacing. Reflection and Γ(x+1) >= (x/e)^x then give
        // |ζ(-x)| >= 2^-44 (x/(2πe))^x / π > 2^1024.
        if s <= -288.0 {
            return Err(Error::Limit("zeta binary64 overflow"));
        }

        // Cache only successful rounds of the finite set of nontrivial positive
        // integer orders, shared across Laurent expansions and cubature programs.
        if s >= 2.0 && s.fract() == 0.0 {
            static ORDERS: [OnceLock<f64>; ROUNDS_TO_ONE - 2] =
                [const { OnceLock::new() }; ROUNDS_TO_ONE - 2];
            let slot = &ORDERS[s as usize - 2];
            if let Some(&value) = slot.get() {
                return Ok(value);
            }
            let value = Self::round_zeta(s)?;
            return Ok(*slot.get_or_init(|| value));
        }
        if s.fract() != 0.0 {
            if s < -0.5 {
                return Self::reflected_zeta(s);
            }
            if s > 1.0 + f64::EPSILON.sqrt() {
                return dirichlet_zeta(s);
            }
        }
        // Retain directed rounding where the pole or cancellation in the
        // critical strip makes binary64 summation poorly conditioned.
        Self::round_zeta(s)
    }

    // ζ(s) = (2π)^s Γ(1-s) sin(πs/2) ζ(1-s)/π. Reduce the phase before
    // multiplying by π so the distance to a trivial zero survives.
    fn reflected_zeta(s: f64) -> Result<f64> {
        let t = 1.0 - s;
        let factor = sin_cos_pi(s / 2.0).0 * Self::zeta_binary64(t)? / PI;
        // On -288 < s < -1/2 even √Γ(1-s) fits in binary64. Splitting the
        // scale avoids subtracting large logarithms; applying the sine before
        // the second multiplication also preserves finite values near zeros.
        let scale = (0.5 * log_gamma_positive(t)).exp() * TAU.powf(0.5 * s);
        let value = scale * factor * scale;
        if value.is_finite() {
            Ok(value)
        } else {
            Err(Error::Limit("zeta binary64 overflow"))
        }
    }

    fn round_zeta(s: f64) -> Result<f64> {
        let argument =
            BigRational::from_float(s).ok_or(Error::Domain("nonfinite zeta argument"))?;
        let mut precision = BinaryPrecision::new(64).map_err(|_| Error::NoCertificate)?;
        loop {
            let enclosure = Self::from_rational(&argument, precision).zeta()?;
            let lower = enclosure.lower().to_f64().ok_or(Error::NoCertificate)?;
            let upper = enclosure.upper().to_f64().ok_or(Error::NoCertificate)?;
            if lower.to_bits() == upper.to_bits() {
                return if lower.is_finite() {
                    Ok(lower)
                } else {
                    Err(Error::Limit("zeta binary64 overflow"))
                };
            }
            precision = precision.next_adaptive().ok_or(Error::NoCertificate)?;
        }
    }

    // Keep s-1 exact: a singleton off the pole can round across it.
    fn pole_offset(&self) -> Self {
        Self::ordered_bounds(
            self.lower() - BigInt::one(),
            self.upper() - BigInt::one(),
            self.precision(),
        )
    }

    fn widen_zeta(&self, error: &BigRational, p: BinaryPrecision) -> Self {
        Self::outround(self.lower() - error, self.upper() + error, p)
    }

    // Euler's transform for η(s) = (1-2^(1-s)) ζ(s). For s > 0 its nth difference
    // is the integral of (1-exp(-t))^n against a Gamma(s,1) probability density,
    // so the tail after N terms is at most 2^-N. For s = -d the differences
    // vanish above degree d, giving the exact continued value (also at zero).
    fn integer_zeta(order: &BigInt, p: BinaryPrecision) -> Result<Self> {
        if order.is_negative() && !order.bit(0) {
            return Ok(RealBall::zero(p));
        }
        let degree = order
            .magnitude()
            .to_u32()
            .ok_or(Error::Limit("zeta order"))?;
        let positive = order.is_positive();
        let n = if positive {
            p.bits()
                .checked_add(GUARD_BITS)
                .ok_or(Error::Limit("zeta summation length"))?
        } else {
            degree
                .checked_add(1)
                .ok_or(Error::Limit("zeta summation length"))?
        };
        degree
            .checked_mul(n.ilog2() + 1)
            .ok_or(Error::Limit("zeta integer power size"))?;
        let scale = BigInt::one() << n;
        let mut weight = scale.clone();
        let mut choose = BigInt::one();
        let mut sum = BigInt::zero();
        // Swap the finite sums: weight(k) = ∑_{j=k+1}^N binom(N,j). This needs
        // one row of binomial coefficients, streamed without a difference table.
        for k in 0..n {
            symrs_core::check_cancelled()?;
            if positive && (k + 1).ilog2() * degree >= n {
                break; // All remaining integer quotients are zero.
            }
            weight -= &choose;
            let power = BigInt::from(k + 1).pow(degree);
            let term = if positive {
                &weight / power
            } else {
                &weight * power
            };
            if k.is_multiple_of(2) {
                sum += term;
            } else {
                sum -= term;
            }
            choose = choose * (n - k) / (k + 1);
        }
        if !positive {
            let denominator = &scale - (&scale << n);
            return Ok(RealBall::from_rational(
                &BigRational::new(sum, denominator),
                p,
            ));
        }
        let denominator = &scale - (&scale >> (degree - 1));
        let error = BigInt::from(n) + 1u32; // One scaled unit per quotient plus the tail.
        Ok(RealBall::outround(
            BigRational::new(&sum - &error, denominator.clone()),
            BigRational::new(sum + error, denominator),
            p,
        ))
    }
}

impl ComplexBall {
    /// Encloses ζ(s) on a rectangle not containing 1, preserving the real axis.
    pub fn zeta(&self) -> Result<Self> {
        if self.is_real() {
            return self.real().zeta().map(Self::from_real);
        }
        symrs_core::check_cancelled()?;
        self.real().elementary_endpoints()?;
        self.imaginary().elementary_endpoints()?;
        if self.contains(&BigRational::one(), &BigRational::zero()) {
            return Err(Error::Domain("zeta has a pole at 1"));
        }
        let p = self.precision();
        if self.real().lower() >= BigRational::from_integer(BigInt::from(p.bits()) + 2) {
            return Ok(Self::one(p).widen_zeta(&unit(p), p));
        }
        let real_offset = self.real().pole_offset();
        let gap = real_offset
            .abs()
            .lower()
            .max(self.imaginary().abs().lower());
        let norm = self.real().abs().upper() + self.imaginary().abs().upper();
        let (n, m, work) = zeta_parameters(p, self.real().lower(), norm, gap)?;
        let s = self.lifted(work);
        let offset = Self::new(real_offset.lift(work), self.imaginary().lift(work));
        let image = s.euler_maclaurin(&offset, n, m, work)?;
        Ok(image.widen_zeta(&unit(p), p))
    }

    fn widen_zeta(&self, error: &BigRational, p: BinaryPrecision) -> Self {
        Self::new(
            self.real().widen_zeta(error, p),
            self.imaginary().widen_zeta(error, p),
        )
    }
}

fn dirichlet_zeta(s: f64) -> Result<f64> {
    // For 1 < s <= 2 the ten-correction remainder is bounded by
    // 4·21!/(2πN)^20 < 2^-65. For s >= 2 the bound only decreases:
    // d log((s)_20 N^-s)/ds <= H_21 - 1 < log N.
    const N: u32 = 16;
    let n = f64::from(N);
    s.zeta_sum(
        N,
        |k| Ok(f64::from(k).powf(-s)),
        n / (s - 1.0) + 0.5,
        n.recip(),
        BERNOULLI_OVER_FACTORIAL.into_iter(),
    )
}

// Both ball types implement directed operations, but not the std operators.
trait BallZeta: EulerMaclaurin + From<RealBall> {
    fn quotient(&self, rhs: &Self) -> Result<Self>;
    fn exponential(&self) -> Result<Self>;

    fn euler_maclaurin(
        &self,
        offset: &Self,
        n: u32,
        m: usize,
        work: BinaryPrecision,
    ) -> Result<Self> {
        let term = |k: u32| {
            let log = RealBall::from_rational(&BigRational::from_integer(k.into()), work).ln()?;
            self.times(&Self::from(log.neg())).exponential()
        };
        let integral =
            Self::real_constant(BigRational::from_integer(n.into()), work).quotient(offset)?;
        let half = Self::real_constant(BigRational::new(1.into(), 2.into()), work);
        // Absorb 4^(2j-1) into each coefficient so the rising factors stay contractive.
        let step = Self::real_constant(BigRational::new(1.into(), BigInt::from(n) * 4), work);
        self.zeta_sum(
            n,
            term,
            integral.plus(&half),
            step,
            bernoulli_weights(m)?.map(|c| Self::real_constant(c, work)),
        )
    }

    fn real_constant(value: BigRational, p: BinaryPrecision) -> Self {
        Self::from(RealBall::from_rational(&value, p))
    }
}

pub(super) fn bernoulli_weights(m: usize) -> Result<impl Iterator<Item = BigRational>> {
    scaled_bernoulli(m).map_err(|error| match error {
        HighPrecisionError::Cancelled(reason) => Error::Cancelled(reason),
        _ => Error::Limit("Bernoulli coefficient storage"),
    })
}

trait EulerMaclaurin: Clone {
    fn plus(&self, rhs: &Self) -> Self;
    fn times(&self, rhs: &Self) -> Self;

    // N^-s [N/(s-1) + 1/2 + ∑ B_(2j)/(2j)! · (s)_(2j-1) / N^(2j-1)].
    fn zeta_sum(
        &self,
        n: u32,
        term: impl Fn(u32) -> Result<Self>,
        mut tail: Self,
        step: Self,
        coefficients: impl Iterator<Item = Self>,
    ) -> Result<Self> {
        let mut factor = self.times(&step);
        let mut product = factor.clone();
        for (j, coefficient) in coefficients.enumerate() {
            symrs_core::check_cancelled()?;
            if j != 0 {
                for _ in 0..2 {
                    factor = factor.plus(&step);
                    product = product.times(&factor);
                }
            }
            tail = tail.plus(&product.times(&coefficient));
        }
        // Accumulate small terms first for positive binary64 orders.
        let mut sum = term(n)?.times(&tail);
        for k in (1..n).rev() {
            symrs_core::check_cancelled()?;
            sum = sum.plus(&term(k)?);
        }
        Ok(sum)
    }
}

impl EulerMaclaurin for f64 {
    fn plus(&self, rhs: &Self) -> Self {
        self + rhs
    }
    fn times(&self, rhs: &Self) -> Self {
        self * rhs
    }
}

impl EulerMaclaurin for RealBall {
    fn plus(&self, rhs: &Self) -> Self {
        self.add(rhs)
    }
    fn times(&self, rhs: &Self) -> Self {
        self.mul(rhs)
    }
}

impl BallZeta for RealBall {
    fn quotient(&self, rhs: &Self) -> Result<Self> {
        self.div(rhs)
    }
    fn exponential(&self) -> Result<Self> {
        self.exp()
    }
}

impl EulerMaclaurin for ComplexBall {
    fn plus(&self, rhs: &Self) -> Self {
        self.add(rhs)
    }
    fn times(&self, rhs: &Self) -> Self {
        self.mul(rhs)
    }
}

impl BallZeta for ComplexBall {
    fn quotient(&self, rhs: &Self) -> Result<Self> {
        self.div(rhs)
    }
    fn exponential(&self) -> Result<Self> {
        self.exp()
    }
}

// The remainder integral uses |B_(2m)({x})|/(2m)! ≤ 4/(2π)^(2m).
// With b ≥ max(0,-Re(s)) and 2m ≥ b+2, the periodic Bernoulli remainder is
// bounded by 4 N^(1+b) ∏_{j<2m} |s+j|/(2πN), using 2ζ(2m) < 4. Choose N so
// each factor is ≤ 1/3, then 3m ≥ p+2+(1+b)ceil(log2 N) suffices.
fn zeta_parameters(
    p: BinaryPrecision,
    lower: BigRational,
    norm: BigRational,
    gap: BigRational,
) -> Result<(u32, usize, BinaryPrecision)> {
    let size = Error::Limit("zeta summation length");
    let b = (-lower)
        .max(BigRational::zero())
        .ceil()
        .to_integer()
        .to_u32()
        .ok_or_else(|| size.clone())?;
    let half_norm = (norm / BigInt::from(2))
        .ceil()
        .to_integer()
        .to_u32()
        .ok_or_else(|| size.clone())?;
    let mut m = b / 2 + 2;
    loop {
        let n = half_norm.checked_add(m).ok_or_else(|| size.clone())?;
        let log_n = (n - 1).ilog2() + 1;
        let growth = (u64::from(b) + 1) * u64::from(log_n);
        let bits = u64::from(p.bits()) + 2 + growth;
        if 3 * u64::from(m) >= bits {
            return Ok((n, m as usize, working_precision(p, growth, &gap)));
        }
        m = u32::try_from(bits.div_ceil(3)).map_err(|_| size.clone())?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Expr;
    use crate::ball::enclose_expr;

    fn q(a: i32, b: i32) -> BigRational {
        BigRational::new(a.into(), b.into())
    }

    #[test]
    fn zeta_binary64_rounds_extreme_orders_and_nearby_zeros() {
        for (s, expected) in [
            (-f64::MAX, 0.0),
            (-3.0, 1.0 / 120.0),
            (-2.0, 0.0),
            (0.0, -0.5),
            (0.5, -1.460_354_508_809_586_8),
            (3.0, 1.202_056_903_159_594_2),
            (53.0, 1.0_f64.next_up()),
            (54.0, 1.0),
            (f64::MAX, 1.0),
        ] {
            assert_eq!(RealBall::zeta_binary64(s).unwrap(), expected, "s = {s}");
        }
        let near = RealBall::zeta_binary64((-2.0_f64).next_up()).unwrap();
        // ζ′(-2) = -ζ(3)/(4π²).
        let expected =
            -1.202_056_903_159_594_2 * f64::EPSILON / (4.0 * std::f64::consts::PI.powi(2));
        assert!((near / expected - 1.0).abs() < 4.0 * f64::EPSILON);
    }

    #[test]
    fn zeta_binary64_continuation_tracks_ball_results_and_preserves_small_sines() {
        for s in [1.125, 3.125, 46.5, -1.5, -10.000_01] {
            let exact = RealBall::round_zeta(s).unwrap();
            let value = RealBall::zeta_binary64(s).unwrap();
            assert!((value / exact - 1.0).abs() < 1e-14, "s = {s}");
        }
        // The scaled gamma factor overflows near -260, but the product does not.
        let left = RealBall::zeta_binary64((-260.0_f64).next_down()).unwrap();
        let right = RealBall::zeta_binary64((-260.0_f64).next_up()).unwrap();
        assert!(left.is_sign_negative() && right.is_sign_positive());
        assert!((left / right + 1.0).abs() < 1e-12);
    }

    #[test]
    fn zeta_binary64_rejects_bad_inputs_and_cancels_cached_orders() {
        for s in [1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert!(matches!(RealBall::zeta_binary64(s), Err(Error::Domain(_))));
        }
        for s in [-261.0, -1_000_000_001.0, -1_000_000.5] {
            assert!(matches!(RealBall::zeta_binary64(s), Err(Error::Limit(_))));
        }
        let cached = RealBall::zeta_binary64(3.0).unwrap();
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        for s in [3.0, 54.0] {
            let result = symrs_core::with_cancellation(&token, || RealBall::zeta_binary64(s));
            assert!(matches!(result, Err(Error::Cancelled(_))));
        }
        assert_eq!(RealBall::zeta_binary64(3.0).unwrap(), cached);
    }

    #[test]
    fn zeta_three_encloses_consecutive_apery_sums_at_increasing_precision() {
        let expression = Expr::apply("zeta", [Expr::integer(3)]);
        let mut sum = BigRational::zero();
        let mut choose = BigInt::one();
        let mut k = 0_u32;
        for bits in [132, 256, 512] {
            let p = BinaryPrecision::new(bits).unwrap();
            let value = enclose_expr(&expression, p).unwrap();
            assert_eq!(value.precision(), p);
            assert!(value.width() < unit(p) * BigInt::from(256));
            while k < bits / 2 + 16 {
                k += 1;
                choose = choose * (4 * k - 2) / k;
                let sign = if k.is_multiple_of(2) { -5 } else { 5 };
                let term = BigRational::new(sign.into(), &choose * (2 * k.pow(3)));
                if k == bits / 2 + 16 {
                    assert!(value.contains(&sum));
                }
                sum += term;
            }
            assert!(value.contains(&sum));
        }
    }

    #[test]
    fn zeta_integers_include_known_values_and_extreme_orders() {
        let p = BinaryPrecision::new(96).unwrap();
        let pi = RealBall::pi(BinaryPrecision::new(160).unwrap()).unwrap();
        for (s, denominator) in [(2, 6), (4, 90)] {
            let reference = pi
                .pow_i32(s)
                .unwrap()
                .mul(&RealBall::from_rational(&q(1, denominator), pi.precision()));
            let result = RealBall::from_rational(&q(s, 1), p).zeta().unwrap();
            assert!(result.encloses(&reference));
            assert!(result.width() <= unit(p) * BigInt::from(2));
        }
        for (s, expected) in [
            (0, q(-1, 2)),
            (-1, q(-1, 12)),
            (-2, q(0, 1)),
            (-3, q(1, 120)),
            (-11, q(691, 32760)),
        ] {
            let raw = Expr::apply("zeta", [Expr::integer(s)]);
            assert_eq!(
                enclose_expr(&raw, p).unwrap(),
                RealBall::from_rational(&expected, p)
            );
        }
        let huge = BigRational::from_integer(BigInt::one() << 200);
        let value = RealBall::from_rational(&huge, p).zeta().unwrap();
        assert_eq!(value.lower(), BigRational::one());
        assert_eq!(value.width(), unit(p));
        assert_eq!(
            RealBall::from_rational(&-huge, p).zeta().unwrap(),
            RealBall::zero(p)
        );
    }

    #[test]
    fn zeta_continues_across_the_critical_strip_and_encloses_intervals() {
        let p = BinaryPrecision::new(80).unwrap();
        for (numerator, decimal) in [
            (3, 2612375348685488343348567568_i128),
            (1, -1460354508809586812889499153),
            (-1, -207886224977354566017306725),
        ] {
            let reference = BigRational::new(decimal.into(), BigInt::from(10).pow(27));
            let s = Expr::rational(numerator, 2).unwrap();
            let value = enclose_expr(&Expr::apply("zeta", [s]), p).unwrap();
            assert!(value.contains(&reference), "s={numerator}/2, {value:?}");
            assert!(value.width() < unit(p) * BigInt::from(1024));
        }
        let positive = RealBall::from_bounds(q(2, 1), q(4, 1), p)
            .unwrap()
            .zeta()
            .unwrap();
        let negative = RealBall::from_bounds(q(-4, 1), q(-2, 1), p)
            .unwrap()
            .zeta()
            .unwrap();
        assert!(positive.encloses(&RealBall::from_rational(&q(3, 1), p).zeta().unwrap()));
        assert!(negative.contains_zero() && negative.contains(&q(1, 120)));
    }

    #[test]
    fn zeta_complex_rectangles_preserve_the_real_axis_and_conjugation() {
        let p = BinaryPrecision::new(80).unwrap();
        let real = RealBall::from_rational(&q(3, 1), p);
        let embedded = ComplexBall::from_real(real.clone()).zeta().unwrap();
        assert_eq!(embedded, ComplexBall::from_real(real.zeta().unwrap()));
        let s = ComplexBall::from_rationals(&q(16, 1), &q(1, 1), p);
        let value = s.zeta().unwrap();
        // Direct series: the omitted tail past 64 has modulus ≤ 64^-15/15.
        let work = BinaryPrecision::new(128).unwrap();
        let mut reference = ComplexBall::one(work);
        for k in 2..=64 {
            let log = RealBall::from_rational(&q(k, 1), work).ln().unwrap();
            let phase = ComplexBall::new(RealBall::zero(work), log.neg())
                .exp()
                .unwrap();
            let denominator = ComplexBall::real_constant(q(k, 1).pow(16), work);
            reference = reference.add(&phase.div(&denominator).unwrap());
        }
        let bound = q(1, 64).pow(15) / BigInt::from(15);
        assert!(value.encloses(&reference.widen_zeta(&bound, work)));
        assert!(value.diameter().upper() < unit(p) * BigInt::from(1024));
        let off_axis = ComplexBall::from_rationals(&q(1, 1), &q(1, 1), p);
        assert!(
            off_axis
                .zeta()
                .unwrap()
                .conjugate()
                .overlaps(&off_axis.conjugate().zeta().unwrap())
        );
    }

    #[test]
    fn zeta_reserves_fractional_bits_for_growth_and_the_pole() {
        let p = BinaryPrecision::new(132).unwrap();
        let delta = BigRational::new(BigInt::one(), BigInt::one() << 150);
        for d in [delta.clone(), -delta] {
            let s = RealBall::from_rational(&(BigRational::one() + &d), p);
            let value = s.zeta().unwrap();
            assert!(value.width() < unit(p) * BigInt::from(256));
            assert!(value.lower() - d.recip() > q(57721, 100000));
            assert!(value.upper() - d.recip() < q(57722, 100000));
        }
        let left = RealBall::from_rational(&q(-9, 2), p).zeta().unwrap();
        let right = RealBall::from_rational(&q(11, 2), p).zeta().unwrap();
        let ratio = RealBall::from_rational(&q(-945, 1024), p)
            .div(&RealBall::pi(p).unwrap().pow_u32(5))
            .unwrap();
        assert!(left.overlaps(&ratio.mul(&right)));
        assert!(left.width() < unit(p) * BigInt::from(256));
    }

    #[test]
    fn zeta_resolves_the_finite_part_across_a_4096_bit_pole_gap() {
        let p = BinaryPrecision::new(32).unwrap();
        let gap = BigRational::new(BigInt::one(), BigInt::one() << 4096);
        let near = RealBall::from_rational(&(BigRational::one() + &gap), p);
        let value = near.zeta().unwrap();
        assert_eq!(value.precision(), p);
        // ζ(1+h) − 1/h = γ + O(h); resolve the finite part, not just the residue.
        let finite = value.sub(&RealBall::from_rational(&gap.recip(), p));
        assert!(finite.lower() > q(57_721_566, 100_000_000));
        assert!(finite.upper() < q(57_721_567, 100_000_000));
        assert!(finite.width() <= unit(p) * BigInt::from(4));
    }

    #[test]
    fn zeta_excludes_exactly_the_pole_and_observes_cancellation() {
        let p = BinaryPrecision::new(64).unwrap();
        for input in [
            RealBall::one(p),
            RealBall::from_bounds(q(0, 1), q(2, 1), p).unwrap(),
        ] {
            assert!(matches!(input.zeta(), Err(Error::Domain(_))));
            let rectangle =
                ComplexBall::new(input, RealBall::from_bounds(q(-1, 1), q(1, 1), p).unwrap());
            assert!(matches!(rectangle.zeta(), Err(Error::Domain(_))));
        }
        let tiny = BigRational::new(BigInt::one(), BigInt::one() << 90);
        let near = RealBall::from_rational(&(BigRational::one() + tiny), p);
        assert!(near.zeta().unwrap().is_strictly_positive());
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let result = symrs_core::with_cancellation(&token, || near.zeta());
        assert!(matches!(result, Err(Error::Cancelled(_))));
    }
}
