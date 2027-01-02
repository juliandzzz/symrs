use num_traits::Zero;

use super::*;
use crate::high_precision::BinaryPrecision;

fn p(bits: u32) -> BinaryPrecision {
    BinaryPrecision::new(bits).unwrap()
}

fn q(a: i32, b: i32) -> BigRational {
    BigRational::new(a.into(), b.into())
}

fn point(re: i32, im: i32, divisor: i32, p: BinaryPrecision) -> ComplexBall {
    ComplexBall::from_rationals(&q(re, divisor), &q(im, divisor), p)
}

fn real(x: i32, p: BinaryPrecision) -> ComplexBall {
    ComplexBall::from_real(RealBall::from_integer(x, p))
}

fn tight(x: &ComplexBall, slack: u32) {
    let bound = BigRational::new(
        BigInt::one(),
        BigInt::one() << (x.precision().bits() - slack),
    );
    assert!(x.diameter().upper() < bound, "wide enclosure: {x:?}");
}

#[test]
fn long_complex_series_agree_with_elementary_functions() {
    for bits in [72, 144, 288] {
        let p = p(bits);
        let z = point(-32, 7, 1, p);
        let exp = z.hypergeometric_pfq(&[], &[]).unwrap();
        assert!(exp.overlaps(&z.exp().unwrap()));
        tight(&exp, 3);
        let a = point(-6, 1, 4, p);
        let params = std::slice::from_ref(&a);
        let shifted = z.hypergeometric_pfq(params, params).unwrap();
        assert!(shifted.overlaps(&exp));
        tight(&shifted, 3);

        // |z| < 1 but |Re z|+|Im z| > 1: a componentwise ratio test fails.
        let z = point(2, 3, 4, p);
        let a = point(4, 3, 12, p);
        let value = z.hypergeometric_pfq(std::slice::from_ref(&a), &[]).unwrap();
        let power = real(1, p)
            .sub(&z)
            .ln()
            .unwrap()
            .mul(&a.neg())
            .exp()
            .unwrap();
        assert!(value.overlaps(&power));
        tight(&value, 3);

        let z = point(15, 0, 16, p);
        let one = real(1, p);
        let value = z
            .hypergeometric_pfq(&[one.clone(), one.clone()], &[real(2, p)])
            .unwrap();
        assert!(value.is_real());
        assert!(value.mul(&z).overlaps(&one.sub(&z).ln().unwrap().neg()));
        tight(&value, 3);
    }
}

#[test]
fn terminating_polynomials_work_outside_the_disk_and_at_excess_order() {
    let p = p(128);
    for n in [24, 96, 384] {
        let z = point(3, 0, 2, p);
        let value = z.hypergeometric_pfq(&[real(-n, p)], &[]).unwrap();
        let expected = BigRational::new(BigInt::one(), BigInt::one() << n);
        assert!(value.contains(&expected, &BigRational::zero()));
        tight(&value, 3);
    }
    let value = real(2, p)
        .hypergeometric_pfq(&[real(-2, p), real(3, p)], &[])
        .unwrap();
    assert!(value.encloses(&real(37, p)));
    tight(&value, 3);
}

#[test]
fn series_cover_rectangle_samples_and_use_the_lowest_precision() {
    let bounds = |a, b, bits| RealBall::from_bounds(q(a, 16), q(b, 16), p(bits)).unwrap();
    let z = ComplexBall::new(bounds(1, 2, 80), bounds(-1, 1, 80));
    let a = ComplexBall::from_real(bounds(7, 9, 96));
    let b = ComplexBall::from_real(bounds(31, 33, 72));
    let value = z.hypergeometric_pfq(&[a], &[b]).unwrap();
    assert_eq!(value.precision(), p(72));
    assert!(value.diameter().upper() < q(1, 2));
    for (x, y, u, v) in [(1, -1, 7, 33), (2, 1, 9, 31), (1, 0, 8, 32)] {
        let point = |x, y| point(x, y, 16, p(144));
        let sample = point(x, y)
            .hypergeometric_pfq(&[point(u, 0)], &[point(v, 0)])
            .unwrap();
        assert!(value.encloses(&sample));
    }
}

#[test]
fn bessel_integer_orders_match_alternating_rational_brackets() {
    // At x=32 the initial terms grow well before the alternating tail.
    for (bits, n) in [(80, 0_u32), (160, 5), (320, 21)] {
        let p = p(bits);
        let z = real(32, p);
        let order = ComplexBall::from_real(RealBall::from_integer(n, p));
        let value = z.bessel_j(&order).unwrap();
        let mut term = BigRational::one();
        for j in 1..=n {
            term = term * BigInt::from(16) / BigInt::from(j);
        }
        let mut sum = term.clone();
        let threshold = BigRational::new(BigInt::one(), BigInt::one() << (bits + 40));
        for k in 1_u32.. {
            term = term * BigInt::from(-256) / BigInt::from(k * (k + n));
            if term.abs() < threshold {
                break;
            }
            sum += &term;
        }
        assert!(value.is_real());
        assert!(value.real().contains(&sum));
        assert!(value.real().contains(&(sum + term)));
        tight(&value, 4);
        let reflected = z.bessel_j(&order.neg()).unwrap();
        let expected = if n.is_multiple_of(2) {
            value
        } else {
            value.neg()
        };
        assert_eq!(reflected, expected);
        assert_eq!(z.neg().bessel_j(&order).unwrap(), expected);
    }
}

#[test]
fn bessel_principal_half_order_and_origin() {
    let p = p(96);
    let nu = point(1, 0, 2, p);
    for z in [point(5, 2, 3, p), real(-3, p)] {
        let prefactor = real(2, p)
            .div(&ComplexBall::pi(p).unwrap())
            .unwrap()
            .sqrt()
            .div(&z.sqrt())
            .unwrap();
        let value = z.bessel_j(&nu).unwrap();
        assert!(value.overlaps(&prefactor.mul(&z.sin().unwrap())));
        tight(&value, 10);
    }
    let zero = real(0, p);
    assert_eq!(zero.bessel_j(&zero).unwrap(), real(1, p));
    for order in [real(-3, p), nu.clone(), point(1, 1, 1, p)] {
        assert!(zero.bessel_j(&order).unwrap().is_zero());
    }
    assert!(zero.bessel_j(&nu.neg()).is_err());
}

#[test]
fn shifted_complex_order_bessel_recurrence() {
    let p = p(80);
    let z = point(7, -3, 4, p);
    let nu = point(3, 1, 4, p);
    let prev = z.bessel_j(&nu.sub(&real(1, p))).unwrap();
    let next = z.bessel_j(&nu.add(&real(1, p))).unwrap();
    let value = z.bessel_j(&nu).unwrap();
    let lhs = z.mul(&prev.add(&next));
    let rhs = real(2, p).mul(&nu).mul(&value);
    tight(&lhs, 10);
    tight(&rhs, 10);
    assert!(lhs.overlaps(&rhs));
}

#[test]
fn complex_agm_rectangles_cover_interior_and_corners() {
    let p = p(96);
    let bounds = |lo, hi| RealBall::from_bounds(q(lo, 128), q(hi, 128), p).unwrap();
    let box_m = ComplexBall::new(bounds(63, 65), bounds(31, 33));
    let k = box_m.elliptic_k().unwrap();
    let e = box_m.elliptic_e().unwrap();
    assert!(k.diameter().upper() < q(1, 2));
    assert!(e.diameter().upper() < q(1, 2));
    for (x, y) in [(63, 31), (65, 31), (64, 32), (63, 33), (65, 33)] {
        let m = point(x, y, 128, p);
        assert!(k.encloses(&m.elliptic_k().unwrap()));
        assert!(e.encloses(&m.elliptic_e().unwrap()));
    }
}

#[test]
fn agm_agrees_with_independent_gauss_series_on_complex_parameters() {
    for bits in [72, 144, 288] {
        let p = p(bits);
        let m = point(3, -2, 6, p);
        let one = real(1, p);
        let half = point(1, 0, 2, p);
        let scale = ComplexBall::pi(p).unwrap().mul(&half);
        for (value, a) in [
            (m.elliptic_k().unwrap(), half.clone()),
            (m.elliptic_e().unwrap(), half.neg()),
        ] {
            let reference = m
                .hypergeometric_pfq(&[a, half.clone()], std::slice::from_ref(&one))
                .unwrap();
            assert!(value.overlaps(&scale.mul(&reference)));
            tight(&value, 8);
        }
    }
}

#[test]
fn agm_legendre_relation_near_one_and_beyond_the_unit_disk() {
    for bits in [80, 160, 320] {
        let p = p(bits);
        let delta = BigRational::new(BigInt::one(), BigInt::one() << (bits / 2));
        let complement = ComplexBall::from_real(RealBall::from_rational(&delta, p));
        for m in [real(1, p).sub(&complement), point(2, 3, 1, p)] {
            let mc = real(1, p).sub(&m);
            let k = m.elliptic_k().unwrap();
            let e = m.elliptic_e().unwrap();
            let kc = mc.elliptic_k().unwrap();
            let ec = mc.elliptic_e().unwrap();
            let lhs = e.mul(&kc).add(&k.mul(&ec.sub(&kc)));
            assert!(lhs.overlaps(&ComplexBall::pi(p).unwrap().divided_by(2).unwrap()));
            tight(&lhs, 20);
        }
    }
}

#[test]
fn real_agm_boxes_include_endpoints_and_branch_cuts_fail_closed() {
    let p = p(128);
    let interval =
        |a, b| ComplexBall::from_real(RealBall::from_bounds(q(a, 1), q(b, 1), p).unwrap());
    let m = interval(-8, 1);
    let e = m.elliptic_e().unwrap();
    assert!(e.is_real() && e.encloses(&real(1, p)));
    assert!(e.encloses(&real(-8, p).elliptic_e().unwrap()));
    assert!(matches!(m.elliptic_k(), Err(Error::Domain(_))));
    let crossing = ComplexBall::new(
        interval(0, 2).real().clone(),
        interval(-1, 1).real().clone(),
    );
    assert!(matches!(crossing.elliptic_e(), Err(Error::Domain(_))));
    assert!(matches!(crossing.elliptic_k(), Err(Error::Domain(_))));
    assert!(crossing.bessel_j(&point(1, 0, 2, p)).is_err());
    assert!(crossing.bessel_j(&real(2, p)).is_ok());
}

#[test]
fn lower_poles_boundary_divergence_and_cancellation_are_rejected() {
    let p = p(80);
    let z = point(1, 1, 3, p);
    let pole = ComplexBall::from_real(RealBall::from_bounds(q(-7, 2), q(-5, 2), p).unwrap());
    for b in [pole, real(0, p), real(-1, p)] {
        assert!(matches!(
            z.hypergeometric_pfq(&[], &[b]),
            Err(Error::Domain(_))
        ));
    }
    for boundary in [point(3, 4, 5, p), real(-1, p), real(2, p)] {
        assert!(matches!(
            boundary.hypergeometric_pfq(&[real(1, p)], &[]),
            Err(Error::Domain(_))
        ));
    }
    assert!(matches!(
        z.hypergeometric_pfq(&[z.clone(), z.clone()], &[]),
        Err(Error::Domain(_))
    ));
    let huge = ComplexBall::from_real(RealBall::from_integer(BigInt::one() << usize::BITS, p));
    assert!(matches!(
        huge.hypergeometric_pfq(&[], &[]),
        Err(Error::Limit(_))
    ));
    assert!(matches!(
        z.hypergeometric_pfq(&[huge.neg()], &[]),
        Err(Error::Limit(_))
    ));
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        for result in [
            z.hypergeometric_pfq(&[], &[]),
            z.bessel_j(&z),
            z.elliptic_k(),
            z.elliptic_e(),
        ] {
            assert!(matches!(result, Err(Error::Cancelled(_))));
        }
    });
}
