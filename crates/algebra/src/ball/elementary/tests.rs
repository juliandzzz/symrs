use super::*;
use crate::MAX_NUMERIC_RATIONAL_BITS;

#[test]
fn constants_and_inverse_tangent_enclose_independent_rational_brackets() {
    let p = BinaryPrecision::new(80).unwrap();
    let (e_lo, e_hi) = direct_exp(&r(1, 1));
    assert_bracket(&RealBall::e(p).unwrap(), &e_lo, &e_hi);
    let (pi_lo, pi_hi) = direct_pi(64);
    assert_bracket(&RealBall::pi(p).unwrap(), &pi_lo, &pi_hi);

    // atan(3) = atan(1) + atan(1/2), a different reduction from the reciprocal path.
    let (small_lo, small_hi) = direct_atan(2, 64);
    let two = BigInt::from(2);
    let (a, b) = direct_atan(3, 64);
    let angle = RealBall::from_rational(&r(3, 4), p).atan().unwrap();
    assert_bracket(&angle, &(a * &two), &(b * &two));
    let angle = RealBall::from_rational(&r(4, 3), p).atan().unwrap();
    assert_bracket(&angle, &(&small_lo * &two), &(&small_hi * &two));

    let cut = BigInt::from(4);
    let lo = pi_lo / &cut + small_lo;
    let hi = pi_hi / &cut + small_hi;
    assert_bracket(
        &RealBall::from_rational(&r(3, 1), p).atan().unwrap(),
        &lo,
        &hi,
    );
    assert_bracket(
        &RealBall::from_rational(&r(-3, 1), p).atan().unwrap(),
        &-hi,
        &-lo,
    );
}

#[test]
fn exponential_and_hyperbolic_ranges_enclose_independent_endpoint_series() {
    let p = BinaryPrecision::new(80).unwrap();
    let (a, b) = (r(-7, 5), r(6, 5));
    let input = RealBall::from_bounds(a.clone(), b.clone(), p).unwrap();
    let (e_a_lo, _) = direct_exp(&a);
    let (_, e_b_hi) = direct_exp(&b);
    let (_, e_neg_a_hi) = direct_exp(&-a);
    let (e_neg_b_lo, _) = direct_exp(&-b);
    let two = BigInt::from(2);
    assert_bracket(&input.exp().unwrap(), &e_a_lo, &e_b_hi);
    assert_bracket(
        &input.sinh().unwrap(),
        &((e_a_lo - e_neg_a_hi) / &two),
        &((e_b_hi - e_neg_b_lo) / &two),
    );
    let cosh = input.cosh().unwrap();
    assert_eq!(cosh.lower(), r(1, 1));
    let a = r(7, 5);
    let (_, high) = direct_exp(&a);
    let (_, low) = direct_exp(&-a);
    assert!(cosh.contains(&((high + low) / two)));
}

#[test]
fn logarithm_reduces_above_and_below_one_and_rejects_zero() {
    let p = BinaryPrecision::new(80).unwrap();
    let input = RealBall::from_bounds(r(1, 2), r(4, 1), p).unwrap();
    // -ln(1-t) = sum t^k/k; use the geometric tail, not the atanh series.
    let (sum, tail) = direct_neg_ln_one_minus(&r(1, 2));
    let lo = -sum - tail;
    let (sum, tail) = direct_neg_ln_one_minus(&r(3, 4));
    let hi = sum + tail;
    assert_bracket(&input.ln().unwrap(), &lo, &hi);
    let (sum, tail) = direct_neg_ln_one_minus(&r(1, 3));
    let ln = RealBall::from_rational(&r(3, 2), p).ln().unwrap();
    assert_bracket(&ln, &sum, &(&sum + tail));
    let (sum, tail) = direct_neg_ln_one_minus(&r(1, 4));
    let ln = RealBall::from_rational(&r(3, 4), p).ln().unwrap();
    assert_bracket(&ln, &(-&sum - tail), &-sum);
    assert_eq!(RealBall::one(p).ln().unwrap(), RealBall::zero(p));
    let touches_zero = RealBall::from_bounds(r(0, 1), r(1, 1), p).unwrap();
    assert!(matches!(touches_zero.ln(), Err(Error::Domain(_))));
}

#[test]
fn trigonometric_ranges_include_interior_extrema_without_losing_endpoint_bounds() {
    let p = BinaryPrecision::new(80).unwrap();
    let positive = RealBall::from_bounds(r(1, 1), r(2, 1), p).unwrap();
    let sine = positive.sin().unwrap();
    let (sin_one_lo, _) = direct_trig(&r(1, 1), true);
    assert!(!sine.contains_zero());
    assert_bracket(&sine, &sin_one_lo, &r(1, 1));
    assert_eq!(sine.upper(), r(1, 1));
    assert_eq!(positive.neg().sin().unwrap(), sine.neg());

    let around_zero = RealBall::from_bounds(r(-2, 1), r(1, 1), p).unwrap();
    let (cos_two_lo, _) = direct_trig(&r(2, 1), false);
    let cos = around_zero.cos().unwrap();
    assert_bracket(&cos, &cos_two_lo, &r(1, 1));
    assert_eq!(cos.upper(), r(1, 1));
    assert!(cos.lower() > r(-1, 2));
    assert_eq!(positive.sin_cos().unwrap(), (sine, positive.cos().unwrap()));

    let three = r(3, 1);
    let (s, c) = RealBall::from_rational(&three, p).sin_cos().unwrap();
    let (lo, hi) = direct_trig(&three, true);
    assert_bracket(&s, &lo, &hi);
    let (lo, hi) = direct_trig(&three, false);
    assert_bracket(&c, &lo, &hi);

    let wide = RealBall::from_bounds(r(-8, 1), r(8, 1), p).unwrap();
    assert_eq!(
        wide.sin().unwrap(),
        RealBall::from_bounds(r(-1, 1), r(1, 1), p).unwrap()
    );
    assert_eq!(wide.cos().unwrap(), wide.sin().unwrap());
}

#[test]
fn trigonometry_retains_precision_after_large_argument_cancellation() {
    let p = BinaryPrecision::new(80).unwrap();
    let (lo, hi) = direct_pi(128);
    let scale = BigInt::one() << 120_u32;
    let residual = r(1, 3);
    let x = (&lo + &hi) * (&scale >> 1_u32) + &residual;
    let err = (hi - lo) * (scale >> 1_u32);
    let input = RealBall::from_rational(&x, p);
    let (sin, cos) = input.sin_cos().unwrap();
    let (sin_lo, sin_hi) = direct_trig(&residual, true);
    let (cos_lo, cos_hi) = direct_trig(&residual, false);
    assert_bracket(&sin, &(sin_lo - &err), &(sin_hi + &err));
    assert_bracket(&cos, &(cos_lo - &err), &(cos_hi + &err));
    assert!(sin.width() <= r_unit(p) * BigInt::from(2));
    assert!(cos.width() <= r_unit(p) * BigInt::from(2));
    assert_eq!(input.neg().sin().unwrap(), sin.neg());
}

#[test]
fn large_exponential_stays_tight_in_absolute_precision() {
    let p = BinaryPrecision::new(128).unwrap();
    let x = RealBall::from_rational(&r(64, 1), p);
    let exp = x.exp().unwrap();
    let power = |base: u32| BigRational::from_integer(BigInt::from(base).pow(64));
    assert!(exp.lower() > power(2));
    assert!(exp.upper() < power(3));
    assert!(exp.width() <= r_unit(p) * BigInt::from(2));
    assert!(x.neg().exp().unwrap().is_strictly_positive());
}

#[test]
fn exact_special_values_and_argument_limits() {
    let p = BinaryPrecision::new(4096).unwrap();
    let zero = RealBall::zero(p);
    let one = RealBall::one(p);
    assert_eq!(zero.exp().unwrap(), one);
    assert_eq!(zero.sin().unwrap(), zero);
    assert_eq!(zero.cos().unwrap(), one);
    assert_eq!(zero.atan().unwrap(), zero);
    assert_eq!(zero.sinh().unwrap(), zero);
    assert_eq!(zero.cosh().unwrap(), one);
    assert!(RealBall::pi(p).unwrap().width() <= r_unit(p) * BigInt::from(2));
    assert!(RealBall::e(p).unwrap().width() <= r_unit(p) * BigInt::from(2));
    let large = RealBall::from_rational(&r(100_000, 1), p);
    assert!(matches!(large.exp(), Err(Error::Limit(_))));
    assert!(matches!(large.neg().cosh(), Err(Error::Limit(_))));
    let tiny = large.neg().exp().unwrap();
    assert_eq!(tiny.lower(), r(0, 1));
    assert_eq!(tiny.upper(), r_unit(p));
    let oversized = BigRational::from_integer(BigInt::one() << MAX_NUMERIC_RATIONAL_BITS);
    assert!(matches!(
        RealBall::from_rational(&oversized, p).sin(),
        Err(Error::Limit(_))
    ));
}

#[test]
fn fixed_point_results_lie_inside_certified_high_precision_intervals() {
    use crate::HighPrecisionReal;

    for bits in [8_192, 16_384] {
        let p = BinaryPrecision::new(bits).unwrap();
        let x = r(1, 2) + r_unit(p);
        let point = HighPrecisionReal::from_rational(&x, p).unwrap();
        assert_eq!(point.to_rational(), x);
        let ball = RealBall::from_high_precision(&point);
        let (sin, cos) = ball.sin_cos().unwrap();
        for (result, enclosure) in [
            (HighPrecisionReal::pi(p), RealBall::pi(p).unwrap()),
            (point.sqrt(), ball.sqrt().unwrap()),
            (point.ln(), ball.ln().unwrap()),
            (point.exp(), ball.exp().unwrap()),
            (point.atan(), ball.atan().unwrap()),
            (point.sin(), sin),
            (point.cos(), cos),
        ] {
            let result = result.unwrap();
            assert_eq!(result.precision(), p);
            assert!(enclosure.contains(&result.to_rational()));
        }
    }
}

#[test]
fn certified_elementary_functions_resolve_full_precision_above_4096_bits() {
    use crate::ball::ComplexBall;

    for bits in [8_192, 16_384] {
        let p = BinaryPrecision::new(bits).unwrap();
        let unit = r_unit(p);
        let x = r(1, 2) + &unit;
        let value = RealBall::from_rational(&x, p);
        let root = value.sqrt().unwrap();
        assert!(root.checked_pow_u32(2).unwrap().contains(&x));
        assert!(root.width() <= unit);
        let back = value.exp().unwrap().ln().unwrap();
        assert!(back.contains(&x) && back.width() <= &unit * BigInt::from(4));
        let angle = value.atan().unwrap();
        let (s, c) = angle.sin_cos().unwrap();
        let tangent = s.div(&c).unwrap();
        assert!(tangent.contains(&x) && tangent.width() <= &unit * BigInt::from(16));

        let pi = ComplexBall::pi(p).unwrap();
        assert!(pi.real().width() <= &unit * BigInt::from(2));
        let minus_one = ComplexBall::new(RealBall::zero(p), pi.real().clone())
            .exp()
            .unwrap();
        assert!(minus_one.contains(&r(-1, 1), &r(0, 1)));
        assert!(minus_one.imaginary().width() <= &unit * BigInt::from(4));

        let z = ComplexBall::from_rationals(&x, &x, p);
        let squared = z.sqrt().square();
        let round_trip = z.exp().unwrap().ln().unwrap();
        // atan(i/2) = i ln(3)/2.
        let imaginary = ComplexBall::from_rationals(&r(0, 1), &r(1, 2), p);
        let angle = imaginary.atan().unwrap();
        assert!(angle.real().contains_zero());
        assert!(
            angle
                .imaginary()
                .mul_int(2)
                .overlaps(&RealBall::from_integer(3, p).ln().unwrap())
        );
        for result in [&squared, &round_trip] {
            assert!(result.contains(&x, &x));
        }
        for result in [squared, round_trip, angle] {
            for part in [result.real(), result.imaginary()] {
                assert_eq!(part.precision(), p);
                assert!(part.width() <= &unit * BigInt::from(32));
            }
        }
    }
}

#[test]
fn high_precision_compositions_and_sparse_slices_remain_tight() {
    for bits in [384, 1536, 4096] {
        let p = BinaryPrecision::new(bits).unwrap();
        let unit = r_unit(p);
        let x = r(1, 2) + (&unit * BigInt::from(5));
        let value = RealBall::from_rational(&x, p);
        let back = value.neg().exp().unwrap().ln().unwrap();
        assert!(back.contains(&-&x));
        assert!(back.width() <= &unit * BigInt::from(8));
        let root = value.sqrt().unwrap();
        assert!(root.mul(&root).contains(&x));
        assert!(root.width() <= unit);
        let angle = value.atan().unwrap();
        let tan = angle.tan().unwrap();
        assert!(tan.contains(&x));
        assert!(tan.width() <= &unit * BigInt::from(16));
        let tiny = RealBall::from_rational(&(&unit / BigInt::from(3)), p);
        let (s, c) = tiny.sin_cos().unwrap();
        assert!(s.contains_zero() && s.width() <= &unit * BigInt::from(2));
        assert!(c.contains(&BigRational::one()) && c.width() <= &unit * BigInt::from(2));
    }
}

#[test]
fn small_grid_and_quadrant_boundaries_enclose_extrema() {
    for bits in [2, 64, 1024] {
        let p = BinaryPrecision::new(bits).unwrap();
        let one = BigRational::one();
        let unit = r_unit(p);
        let pi = RealBall::pi(p).unwrap();
        for (k, s, c) in [
            (-3, 1, 0),
            (-2, 0, -1),
            (-1, -1, 0),
            (0, 0, 1),
            (1, 1, 0),
            (2, 0, -1),
            (3, -1, 0),
        ] {
            let angle = pi.mul_int(k).div_int(2).unwrap();
            let (sin, cos) = angle.sin_cos().unwrap();
            assert!(sin.contains(&r(s, 1)) && cos.contains(&r(c, 1)));
            assert!(sin.width() <= &unit * BigInt::from(6));
            assert!(cos.width() <= &unit * BigInt::from(6));
        }
        let (s, c) = RealBall::from_bounds(-&one, one.clone(), p)
            .unwrap()
            .sin_cos()
            .unwrap();
        assert!(s.contains_zero() && c.contains(&one));
        assert!(c.is_strictly_positive());
    }
}

#[test]
fn working_scale_and_cancelled_evaluation_fail_closed() {
    let p = BinaryPrecision::new(1024).unwrap();
    assert!(matches!(working_scale(p, u64::MAX), Err(Error::Limit(_))));
    let x = RealBall::from_rational(&r(9, 7), p);
    for evaluate in [
        RealBall::sin,
        RealBall::cos,
        RealBall::ln,
        RealBall::atan,
        RealBall::exp,
    ] {
        let result = symrs_core::with_timeout(std::time::Duration::ZERO, || evaluate(&x));
        assert!(matches!(result, Err(Error::Cancelled(_))));
    }
}

fn r(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn r_unit(p: BinaryPrecision) -> BigRational {
    BigRational::new(BigInt::one(), BigInt::one() << p.bits())
}

fn assert_bracket(ball: &RealBall, lo: &BigRational, hi: &BigRational) {
    assert!(lo <= hi);
    assert!(ball.contains(lo), "lower oracle bound is not enclosed");
    assert!(ball.contains(hi), "upper oracle bound is not enclosed");
}

fn direct_exp(x: &BigRational) -> (BigRational, BigRational) {
    assert!(x.abs() <= r(2, 1));
    let mut term = r(1, 1);
    let mut sum = term.clone();
    for n in 1..=48 {
        term = term * x / BigInt::from(n);
        sum += &term;
    }
    let tail = (term * x / BigInt::from(49)).abs() * BigInt::from(2);
    (&sum - &tail, sum + tail)
}

fn direct_neg_ln_one_minus(t: &BigRational) -> (BigRational, BigRational) {
    let mut power = t.clone();
    let mut sum = BigRational::zero();
    for n in 1..=256 {
        sum += &power / BigInt::from(n);
        power *= t;
    }
    (sum, power / (r(1, 1) - t) / BigInt::from(257))
}

fn direct_pi(terms: u32) -> (BigRational, BigRational) {
    // atan(1/2) + atan(1/3) has tangent one and lies in (0, π/2).
    let (a_lo, a_hi) = direct_atan(2, terms);
    let (b_lo, b_hi) = direct_atan(3, terms);
    (
        (a_lo + b_lo) * BigInt::from(4),
        (a_hi + b_hi) * BigInt::from(4),
    )
}

fn direct_atan(denominator: i64, terms: u32) -> (BigRational, BigRational) {
    let x = r(1, denominator);
    let square = &x * &x;
    let mut power = x;
    let mut sum = BigRational::zero();
    for n in 0..terms {
        sum += &power / BigInt::from(2 * n + 1);
        power *= -&square;
    }
    let other = &sum + power / BigInt::from(2 * terms + 1);
    (sum.clone().min(other.clone()), sum.max(other))
}

fn direct_trig(x: &BigRational, sine: bool) -> (BigRational, BigRational) {
    assert!(x.abs() <= r(3, 1));
    let offset = u32::from(sine);
    let square = -(x * x);
    let mut term = if sine { x.clone() } else { r(1, 1) };
    let mut sum = term.clone();
    for n in 1..=32 {
        let degree = 2 * n + offset;
        term = term * &square / BigInt::from(degree * (degree - 1));
        sum += &term;
    }
    let degree = 66 + offset;
    let other = &sum + term * square / BigInt::from(degree * (degree - 1));
    (sum.clone().min(other.clone()), sum.max(other))
}
