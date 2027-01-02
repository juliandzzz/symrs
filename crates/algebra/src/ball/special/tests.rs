use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{BinaryPrecision, ComplexBall, RealBall};
use crate::ball::Error;
use crate::ball::dyadic::unit;

fn q(a: i32, b: i32) -> BigRational {
    BigRational::new(a.into(), b.into())
}

fn point(re: i32, im: i32, denominator: i32, p: BinaryPrecision) -> ComplexBall {
    ComplexBall::from_rationals(&q(re, denominator), &q(im, denominator), p)
}

fn narrow(value: &ComplexBall) {
    let limit = unit(value.precision()) * BigInt::from(64);
    assert!(
        value.real().width() < limit && value.imaginary().width() < limit,
        "{value:?}"
    );
}

#[test]
fn gamma_half_integers_and_factorial() {
    let p = BinaryPrecision::new(120).unwrap();
    let factorial: BigInt = (1..=99).map(BigInt::from).product();
    assert_eq!(
        point(100, 0, 1, p).gamma().unwrap(),
        ComplexBall::from_real(RealBall::from_integer(factorial, p))
    );
    let root = RealBall::pi(p).unwrap().sqrt().unwrap();
    for (n, expected) in [
        (1, root.clone()),
        (-1, root.mul_int(-2)),
        (-3, root.mul_int(4).div_int(3).unwrap()),
    ] {
        let z = point(n, 0, 2, p);
        let gamma = z.gamma().unwrap();
        narrow(&gamma);
        assert!(gamma.is_real() && gamma.real().overlaps(&expected));
        let log = z.ln_gamma().unwrap();
        narrow(&log);
        assert!(log.exp().unwrap().overlaps(&gamma));
        assert!(
            log.imaginary()
                .overlaps(&RealBall::pi(p).unwrap().mul_int(n.div_euclid(2)))
        );
    }
}

#[test]
fn gamma_recurrence_reflection_and_winding_across_precisions() {
    for bits in [48, 96, 192] {
        let p = BinaryPrecision::new(bits).unwrap();
        let z = point(-15, 5, 4, p);
        let shifted = point(-11, 5, 4, p);
        let gamma = z.gamma().unwrap();
        let log = z.ln_gamma().unwrap();
        narrow(&gamma);
        narrow(&log);
        assert!(z.mul(&gamma).overlaps(&shifted.gamma().unwrap()));
        assert!(
            log.add(&z.ln().unwrap())
                .overlaps(&shifted.ln_gamma().unwrap())
        );
        assert!(log.imaginary().upper() < q(-10, 1));
        assert!(log.conjugate().overlaps(&z.conjugate().ln_gamma().unwrap()));
        let half = point(1, 7, 2, p).gamma().unwrap();
        narrow(&half);
        let pi = RealBall::pi(p).unwrap();
        let expected = pi
            .div(&pi.mul_int(7).div_int(2).unwrap().cosh().unwrap())
            .unwrap();
        assert!(half.norm_squared().overlaps(&expected));
    }
}

#[test]
fn gamma_rectangles_include_both_log_sheets_and_detect_poles() {
    let p = BinaryPrecision::new(72).unwrap();
    let vertical = RealBall::from_bounds(q(-1, 32), q(1, 32), p).unwrap();
    let strip = ComplexBall::new(
        RealBall::from_bounds(q(-7, 4), q(-5, 4), p).unwrap(),
        vertical.clone(),
    );
    let gamma = strip.gamma().unwrap();
    let log = strip.ln_gamma().unwrap();
    assert!(gamma.real().is_strictly_positive());
    for y in [-1, 0, 1] {
        let sample = point(-48, y, 32, p);
        assert!(gamma.encloses(&sample.gamma().unwrap()));
        assert!(log.encloses(&sample.ln_gamma().unwrap()));
    }
    let pole = ComplexBall::new(
        RealBall::from_bounds(q(-1, 1), q(-3, 4), p).unwrap(),
        vertical,
    );
    assert!(matches!(pole.gamma(), Err(Error::Domain(_))));
    assert!(matches!(pole.ln_gamma(), Err(Error::Domain(_))));
    let tiny = BigRational::new(BigInt::one(), BigInt::one() << 96);
    let near = ComplexBall::from_rationals(&(q(-2, 1) + &tiny), &BigRational::zero(), p);
    let residue = near
        .gamma()
        .unwrap()
        .real()
        .mul(&RealBall::from_rational(&tiny, p));
    assert!(residue.lower() > q(49999, 100000) && residue.upper() < q(50001, 100000));
}

#[test]
fn zeta_functional_equation_tests_euler_maclaurin_against_gamma() {
    for bits in [44, 88, 132] {
        let p = BinaryPrecision::new(bits).unwrap();
        let s = point(-1, 11, 2, p);
        let reflected = point(3, -11, 2, p);
        let pi = ComplexBall::pi(p).unwrap();
        let log_tau = pi.add(&pi).ln().unwrap();
        let prefactor = log_tau.mul(&s).exp().unwrap().div(&pi).unwrap();
        let expected = prefactor
            .mul(&s.mul(&pi).divided_by(2).unwrap().sin().unwrap())
            .mul(&reflected.gamma().unwrap())
            .mul(&reflected.zeta().unwrap());
        let actual = s.zeta().unwrap();
        narrow(&actual);
        assert!(actual.overlaps(&expected) && !actual.contains_zero());
    }
}

#[test]
fn dilogarithm_closed_forms_check_disk_unit_circle_and_lower_lip() {
    for bits in [48, 96, 144] {
        let p = BinaryPrecision::new(bits).unwrap();
        let log = RealBall::from_integer(2, p).ln().unwrap();
        let pi = RealBall::pi(p).unwrap();
        let square = pi.pow_u32(2);
        let half = point(1, 0, 2, p).polylog(2).unwrap();
        narrow(&half);
        assert!(half.is_real());
        assert!(
            half.real().overlaps(
                &square
                    .div_int(12)
                    .unwrap()
                    .sub(&log.pow_u32(2).div_int(2).unwrap())
            )
        );
        let i = point(0, 1, 1, p).polylog(2).unwrap();
        narrow(&i);
        assert!(i.real().overlaps(&square.div_int(-48).unwrap()));
        assert!(
            i.imaginary().lower() > q(915965, 1000000)
                && i.imaginary().upper() < q(915966, 1000000)
        );
        let cut = point(2, 0, 1, p).polylog(2).unwrap();
        narrow(&cut);
        assert!(cut.real().overlaps(&square.div_int(4).unwrap()));
        assert!(cut.imaginary().overlaps(&pi.mul(&log).neg()));
    }
}

#[test]
fn polylogarithm_duplication_couples_three_analytic_regions() {
    let p = BinaryPrecision::new(80).unwrap();
    for (z, n) in [
        (point(3, 1, 5, p), 3),
        (point(-7, 4, 5, p), 5),
        (point(2, 3, 1, p), 4),
    ] {
        let a = z.polylog(n).unwrap();
        let b = z.neg().polylog(n).unwrap();
        let expected = z
            .square()
            .polylog(n)
            .unwrap()
            .divided_by(1 << (n - 1))
            .unwrap();
        narrow(&a);
        narrow(&b);
        assert!(a.add(&b).overlaps(&expected));
    }
    let z = point(1, 1, 8, p);
    let s = point(1, 3, 2, p);
    let value = z.polylog_complex(&s).unwrap();
    narrow(&value);
    let left = value.add(&z.neg().polylog_complex(&s).unwrap());
    let scale = ComplexBall::one(p)
        .sub(&s)
        .mul(&point(2, 0, 1, p).ln().unwrap())
        .exp()
        .unwrap();
    assert!(left.overlaps(&scale.mul(&z.square().polylog_complex(&s).unwrap())));
}

#[test]
fn polylogarithm_endpoint_rational_orders_and_large_indices() {
    let p = BinaryPrecision::new(64).unwrap();
    let z = point(1, 0, 2, p);
    assert!(z.polylog(-3).unwrap().real().contains(&q(26, 1)));
    assert!(z.polylog(0).unwrap().real().contains(&q(1, 1)));
    assert!(
        z.polylog(1)
            .unwrap()
            .overlaps(&point(2, 0, 1, p).ln().unwrap())
    );
    let one = ComplexBall::one(p);
    assert_eq!(one.polylog(3).unwrap(), point(3, 0, 1, p).zeta().unwrap());
    assert!(matches!(one.polylog(1), Err(Error::Domain(_))));
    assert!(matches!(one.polylog(-1), Err(Error::Domain(_))));
    assert!(one.neg().polylog(i32::MIN).unwrap().is_zero());
    for argument in [z, point(5, 2, 1, p)] {
        let large = argument.polylog(i32::MAX).unwrap();
        narrow(&large);
        assert!(large.encloses(&argument));
    }
}

#[test]
fn multiple_zeta_duality_stuffle_and_repeated_twos() {
    for (bits, depth) in [(48, 3usize), (112, 6), (224, 12)] {
        let p = BinaryPrecision::new(bits).unwrap();
        let zeta = |indices: &[u32]| ComplexBall::multiple_zeta(indices, p).unwrap();
        let mut dual = vec![1; depth];
        dual.push(2);
        let a = zeta(&dual);
        narrow(&a);
        assert!(a.overlaps(&zeta(&[depth as u32 + 2])));
        let twos = zeta(&vec![2; depth]);
        narrow(&twos);
        assert!(twos.is_real());
        let factorial: BigInt = (1..=2 * depth + 1).map(BigInt::from).product();
        let reference = RealBall::pi(p)
            .unwrap()
            .checked_pow_usize(2 * depth)
            .unwrap()
            .div_int(factorial)
            .unwrap();
        assert!(twos.real().overlaps(&reference));
        let stuffle = zeta(&[3, 5]).add(&zeta(&[5, 3])).add(&zeta(&[8]));
        assert!(stuffle.overlaps(&zeta(&[3]).mul(&zeta(&[5]))));
    }
}

#[test]
fn multiple_polylogarithm_shuffle_checks_strict_summation_bounds() {
    let p = BinaryPrecision::new(88).unwrap();
    let z = point(1, 2, 5, p);
    let log = z.polylog(1).unwrap();
    let mut expected = ComplexBall::one(p);
    for depth in 1..=5 {
        expected = expected.mul(&log).divided_by(depth).unwrap();
        let value = z.multiple_polylog(&vec![1; depth]).unwrap();
        narrow(&value);
        assert!(value.overlaps(&expected));
    }
    let one = ComplexBall::one(p);
    assert_eq!(ComplexBall::multiple_zeta(&[], p).unwrap(), one);
    assert!(
        one.multiple_polylog(&[1, 2])
            .unwrap()
            .overlaps(&one.polylog(3).unwrap())
    );
    assert!(matches!(
        ComplexBall::multiple_zeta(&[2, 1], p),
        Err(Error::Domain(_))
    ));
    assert!(matches!(z.multiple_polylog(&[0, 2]), Err(Error::Domain(_))));
    assert!(matches!(
        point(0, 1, 1, p).multiple_polylog(&[1, 1]),
        Err(Error::Domain(_))
    ));
    let tiny = ComplexBall::multiple_zeta(&[1, u32::MAX], p).unwrap();
    assert_eq!(tiny.real().upper(), unit(p));
}

#[test]
fn special_functions_observe_cancellation_before_exact_shortcuts() {
    let p = BinaryPrecision::new(64).unwrap();
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        let z = ComplexBall::one(p);
        for result in [
            z.gamma(),
            z.ln_gamma(),
            z.zeta(),
            z.polylog(3),
            z.polylog_complex(&z),
            z.multiple_polylog(&[]),
            ComplexBall::multiple_zeta(&[], p),
        ] {
            assert!(matches!(result, Err(Error::Cancelled(_))));
        }
    });
}

#[test]
fn factorial_tree_exceeds_fixed_point_magnitude_and_rejects_unrepresentable_size() {
    let p = BinaryPrecision::new(32).unwrap();
    for n in [1, 257, 4097] {
        let expected = (1..n).fold(BigInt::one(), |a, b| a * b);
        let value = point(n, 0, 1, p).gamma().unwrap();
        assert_eq!(
            value,
            ComplexBall::from_real(RealBall::from_integer(expected, p))
        );
    }
    let huge = ComplexBall::from_real(RealBall::from_integer(usize::MAX, p));
    assert!(matches!(huge.gamma(), Err(Error::Limit(_))));
    assert!(matches!(
        point(1, 0, 2, p).polylog(i32::MIN),
        Err(Error::Limit(_))
    ));
}

#[test]
fn critical_strip_rectangle_resolves_the_first_zero_from_a_nearby_nonzero() {
    let p = BinaryPrecision::new(84).unwrap();
    // The box brackets the known first ordinate; inclusion alone is not a root proof.
    let ordinate = BigInt::from(14_134_725_141_734_693_790u64);
    let scale = BigInt::from(10u32).pow(18);
    let im = RealBall::from_bounds(
        BigRational::new(&ordinate - 1, scale.clone()),
        BigRational::new(ordinate + 1, scale),
        p,
    )
    .unwrap();
    let strip = ComplexBall::new(RealBall::from_rational(&q(1, 2), p), im);
    let value = strip.zeta().unwrap();
    assert!(value.contains_zero());
    assert!(value.abs().upper() < q(1, 1_000_000_000));
    assert!(!point(1, 28, 2, p).zeta().unwrap().contains_zero());
}

#[test]
fn disk_enclosures_cover_wide_rectangles_and_growing_coefficients() {
    let p = BinaryPrecision::new(56).unwrap();
    let side = RealBall::from_bounds(q(-1, 2), q(1, 2), p).unwrap();
    let wide = ComplexBall::new(side.clone(), side).polylog(3).unwrap();
    for z in [point(1, 1, 2, p), point(-1, 0, 2, p)] {
        assert!(wide.encloses(&z.polylog(3).unwrap()));
    }
    let z = point(1, 0, 8, p);
    let s = point(-1, 0, 2, p);
    let actual = z.polylog_complex(&s).unwrap();
    narrow(&actual);
    let work = BinaryPrecision::new(96).unwrap();
    let mut partial = RealBall::zero(work);
    for k in 1..=32 {
        let term = RealBall::from_integer(k, work)
            .sqrt()
            .unwrap()
            .div_int(BigInt::one() << (3 * k))
            .unwrap();
        partial = partial.add(&term);
    }
    // Σ_{k>32} √k / 8^k ≤ Σ_{k>32} k / 8^k < 8 / 8^32.
    let bound = RealBall::from_rational(&BigRational::new(1.into(), BigInt::one() << 93), work);
    assert!(actual.is_real() && actual.real().encloses(&partial.widen(&bound)));
    assert!(matches!(
        point(3, 0, 2, p).polylog_complex(&s),
        Err(Error::Domain(_))
    ));
}
