use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{BinaryPrecision, ComplexBall, Error, RealBall};

fn dyadic(bits: u32) -> BigRational {
    BigRational::new(BigInt::one(), BigInt::one() << bits)
}

fn point(x: i64, y: i64, p: BinaryPrecision) -> ComplexBall {
    ComplexBall::new(RealBall::from_integer(x, p), RealBall::from_integer(y, p))
}

fn forward(w: &ComplexBall) -> ComplexBall {
    w.mul(&w.exp().unwrap())
}

#[test]
fn real_lips_distinguish_the_two_roots_of_the_same_equation() {
    let p = BinaryPrecision::new(160).unwrap();
    let log_two = RealBall::from_integer(2, p).ln().unwrap();
    let z = ComplexBall::from_real(log_two.neg().div_int(2).unwrap());
    let main = z.lambert_w(0).unwrap();
    let lower = z.lambert_w(-1).unwrap();
    assert!(main.is_real() && lower.is_real() && main.disjoint(&lower));
    assert!(main.real().encloses(&log_two.neg()));
    assert!(lower.real().encloses(&log_two.mul_int(-2)));
    assert!(forward(&main).encloses(&z));
    assert!(forward(&lower).encloses(&z));
}

#[test]
fn cut_uses_the_upper_limit_and_the_lower_lip_switches_sheets() {
    let p = BinaryPrecision::new(128).unwrap();
    let half_pi = RealBall::pi(p).unwrap().div_int(2).unwrap();
    // (±iπ/2) exp(±iπ/2) = -π/2; the equation alone cannot pick a sign.
    let z = ComplexBall::from_real(half_pi.neg());
    let main = z.lambert_w(0).unwrap();
    let lower = z.lambert_w(-1).unwrap();
    assert!(main.real().contains_zero() && main.imaginary().encloses(&half_pi));
    assert!(lower.real().contains_zero() && lower.imaginary().encloses(&half_pi.neg()));
    let below = ComplexBall::new(half_pi.neg(), RealBall::from_rational(&-dyadic(70), p));
    let above = below.conjugate();
    for (branch, positive) in [(0, false), (1, true)] {
        let w = below.lambert_w(branch).unwrap();
        assert_eq!(w.imaginary().is_strictly_positive(), positive);
        assert!(forward(&w).encloses(&below));
        assert!(w.conjugate().overlaps(&above.lambert_w(-branch).unwrap()));
    }
}

#[test]
fn doubling_precision_tracks_known_preimages_across_sheets() {
    for bits in [64, 128, 256, 512] {
        let p = BinaryPrecision::new(bits).unwrap();
        // Each y + arg(x+iy) is in ((2k-1)π,(2k+1)π). The inputs
        // include a small principal value, an outer one, and both signs.
        for (x, y, branch) in [(0, 1, 0), (3, -1, 0), (-3, 5, 1), (2, -13, -2)] {
            let exact = point(x, y, p);
            let z = forward(&exact);
            let w = z.lambert_w(branch).unwrap();
            assert_eq!(w.precision(), p);
            assert!(w.encloses(&exact), "{bits} bits, expected {x}+{y}i");
            assert!(w.diameter().upper() < dyadic(bits - 10));
            assert!(forward(&w).encloses(&z));
        }
    }
}

#[test]
fn full_width_indices_are_exact_turn_counts() {
    let p = BinaryPrecision::new(128).unwrap();
    let proof = BinaryPrecision::new(288).unwrap();
    let pi = RealBall::pi(proof).unwrap();
    for k in [i64::MIN, -1_000_000, 1_000_000, i64::MAX] {
        // W_k(e (1 + 2πik)) = 1 + 2πik, even when 2k overflows i64.
        let known = ComplexBall::new(RealBall::one(proof), pi.mul_int(BigInt::from(k) * 2));
        let z = ComplexBall::e(proof).unwrap().mul(&known).rounded(p);
        let w = z.lambert_w(k).unwrap();
        assert!(w.encloses(&known), "branch {k}");
        assert!(w.diameter().upper() < dyadic(124));
    }
}

#[test]
fn a_complex_neighborhood_can_include_zero_only_on_the_principal_sheet() {
    let p = BinaryPrecision::new(96).unwrap();
    let span = RealBall::from_bounds(-dyadic(6), dyadic(6), p).unwrap();
    let z = ComplexBall::new(span.clone(), span);
    let image = z.lambert_w(0).unwrap();
    assert!(image.contains_zero());
    for x in [-dyadic(6), dyadic(6)] {
        for y in [-dyadic(6), dyadic(6)] {
            let corner = ComplexBall::from_rationals(&x, &y, p);
            assert!(image.encloses(&corner.lambert_w(0).unwrap()));
        }
    }
    for k in [-1, 1, i64::MAX] {
        assert!(matches!(z.lambert_w(k), Err(Error::Domain(_))));
    }
    assert!(ComplexBall::zero(p).lambert_w(0).unwrap().is_zero());
}

#[test]
fn rectangular_inputs_enclose_independently_refined_corners() {
    let p = BinaryPrecision::new(96).unwrap();
    let proof = BinaryPrecision::new(160).unwrap();
    let span = RealBall::from_midpoint_radius(BigRational::one(), dyadic(5), p).unwrap();
    let z = ComplexBall::new(span.clone(), span.clone());
    for k in [0, -1, 7] {
        let image = z.lambert_w(k).unwrap();
        assert!(image.diameter().upper() < dyadic(2));
        for x in [span.lower(), span.upper()] {
            for y in [span.lower(), span.upper()] {
                let corner = ComplexBall::from_rationals(&x, &y, proof);
                assert!(image.encloses(&corner.lambert_w(k).unwrap()), "branch {k}");
            }
        }
    }
}

#[test]
fn near_the_square_root_branch_point_the_two_boxes_stay_separate() {
    let p = BinaryPrecision::new(192).unwrap();
    let proof = BinaryPrecision::new(448).unwrap();
    let minimum = RealBall::one(proof).neg().exp().unwrap().neg();
    let z = ComplexBall::from_rationals(minimum.midpoint(), &dyadic(220), p);
    let main = z.lambert_w(0).unwrap();
    let lower = z.lambert_w(-1).unwrap();
    assert!(main.real().lower() > -BigRational::one());
    assert!(lower.real().upper() < -BigRational::one());
    assert!(main.imaginary().is_strictly_positive());
    assert!(lower.imaginary().is_strictly_negative());
    for w in [main, lower] {
        assert!(w.diameter().upper() < dyadic(188));
        assert!(forward(&w).encloses(&z));
    }
}

#[test]
fn log_chart_resolves_both_magnitude_extremes() {
    let p = BinaryPrecision::new(96).unwrap();
    let tiny = dyadic(14000);
    for (magnitude, k) in [(tiny.recip(), 0), (tiny, -3)] {
        let z = ComplexBall::from_rationals(&BigRational::zero(), &magnitude, p);
        let w = z.lambert_w(k).unwrap();
        let rhs = z.ln().unwrap();
        let lhs = w.add(&w.ln().unwrap());
        assert!(lhs.real().overlaps(rhs.real()));
        let lifted = rhs
            .imaginary()
            .add(&RealBall::pi(p).unwrap().mul_int(2 * k));
        assert!(lhs.imaginary().overlaps(&lifted));
        assert!(w.diameter().upper() < dyadic(92));
    }
}

#[test]
fn cut_crossings_and_cancellation_do_not_return_a_guessed_root() {
    let p = BinaryPrecision::new(96).unwrap();
    let cut = ComplexBall::new(
        RealBall::from_integer(-1, p),
        RealBall::from_bounds(-dyadic(8), dyadic(8), p).unwrap(),
    );
    for k in [0, -1] {
        assert_eq!(cut.lambert_w(k), Err(Error::NoCertificate));
    }
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    let result = symrs_core::with_cancellation(&token, || point(1, 2, p).lambert_w(4));
    assert!(matches!(result, Err(Error::Cancelled(_))));
}
