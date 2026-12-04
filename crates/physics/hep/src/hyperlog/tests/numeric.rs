use super::*;

const TOLERANCE: f64 = 1.0e-10;
const CATALAN: f64 = 0.915_965_594_177_219;

fn close(actual: Complex64, expected: Complex64) -> bool {
    (actual - expected).abs() <= TOLERANCE
}

fn value(weights: &[f64], point: Complex64) -> Complex64 {
    evaluate(weights, point)
        .expect("finite hyperlogarithm")
        .value
}

fn real_value(weights: &[f64], point: f64) -> Complex64 {
    evaluate_real(weights, point)
        .expect("finite real hyperlogarithm")
        .value
}

#[test]
fn logarithm_and_all_zero_words() {
    let point = Complex64::new(0.3, -0.7);
    assert!(close(value(&[], point), Complex64::ONE));
    assert!(close(value(&[0.0], point), point.ln()));
    assert!(close(value(&[0.0, 0.0], point), point.ln().powi(2) * 0.5));
    assert!(close(
        value(&[2.0], point),
        (Complex64::ONE - point / 2.0).ln()
    ));
}

#[test]
fn dilogarithm_constants() {
    assert!((real_value(&[0.0, 1.0], 1.0).re + ZETA2).abs() < TOLERANCE);
    assert!((real_value(&[1.0, 0.0], 1.0).re - ZETA2).abs() < TOLERANCE);
    let half = std::f64::consts::LN_2;
    let li2_half = std::f64::consts::PI * std::f64::consts::PI / 12.0 - 0.5 * half * half;
    assert!((real_value(&[0.0, 1.0], 0.5).re + li2_half).abs() < TOLERANCE);
    assert!((real_value(&[0.0, -1.0], 1.0).re - ZETA2 * 0.5).abs() < TOLERANCE);
    assert!(
        (dilog(Complex64::from_real(-1.0)).expect("Li2(-1)").value.re + ZETA2 * 0.5).abs()
            < TOLERANCE
    );
    let imaginary = value(&[0.0, 1.0], Complex64::new(0.0, 1.0));
    let expected = Complex64::new(std::f64::consts::PI * std::f64::consts::PI / 48.0, -CATALAN);
    assert!(close(imaginary, expected));
}

#[test]
fn trilogarithm_constants() {
    assert!((real_value(&[0.0, 0.0, 1.0], 1.0).re + ZETA3).abs() < TOLERANCE);
    assert!((real_value(&[0.0, 1.0, 1.0], 1.0).re - ZETA3).abs() < TOLERANCE);
    assert!((real_value(&[0.0, 0.0, -1.0], 1.0).re - 0.75 * ZETA3).abs() < TOLERANCE);
    let log_two = std::f64::consts::LN_2;
    let expected = -0.875 * ZETA3 + std::f64::consts::PI * std::f64::consts::PI / 12.0 * log_two
        - log_two.powi(3) / 6.0;
    assert!((real_value(&[0.0, 0.0, 1.0], 0.5).re - expected).abs() < TOLERANCE);
    assert!((zeta_real(2.0).expect("zeta(2)").value.re - ZETA2).abs() < TOLERANCE);
    assert!((zeta_real(3.0).expect("zeta(3)").value.re - ZETA3).abs() < TOLERANCE);
    assert!(
        (zeta_real(0.5).expect("zeta(1/2)").value.re + 1.460_354_508_809_586_8).abs() < TOLERANCE
    );
}

#[test]
fn shuffle_identity_real_and_complex() {
    for point in [Complex64::from_real(0.4), Complex64::new(0.3, 0.2)] {
        let left = (Complex64::ONE - point / 2.0).ln() * (Complex64::ONE - point / 3.0).ln();
        let right = value(&[2.0, 3.0], point) + value(&[3.0, 2.0], point);
        assert!(close(left, right));
    }
    let a = Complex64::new(2.0, 1.0);
    let b = Complex64::new(3.0, -1.0);
    let point = Complex64::new(0.3, 0.2);
    let left = (Complex64::ONE - point / a).ln() * (Complex64::ONE - point / b).ln();
    let right = evaluate_complex(&[a, b], point)
        .expect("complex letters")
        .value
        + evaluate_complex(&[b, a], point)
            .expect("complex letters")
            .value;
    assert!(close(left, right));
}

#[test]
fn trailing_zeros_satisfy_shuffle() {
    let point = Complex64::from_real(0.6);
    let left = value(&[0.0, 1.0, 0.0], point);
    let right = value(&[0.0, 1.0], point) * point.ln() - value(&[0.0, 0.0, 1.0], point) * 2.0;
    assert!(close(left, right));
    let left = value(&[1.0, 0.0, 0.0], point);
    let right = (Complex64::ONE - point).ln() * point.ln().powi(2) * 0.5
        - value(&[0.0, 1.0, 0.0], point)
        - value(&[0.0, 0.0, 1.0], point);
    assert!(close(left, right));
}

#[test]
fn interior_poles_fail_closed() {
    assert!(matches!(
        evaluate(&[1.0], Complex64::from_real(2.0)),
        Err(HyperlogError::InteriorPole { index: 0, .. })
    ));
    assert!(matches!(
        evaluate(&[0.5, 0.0], Complex64::from_real(1.0)),
        Err(HyperlogError::InteriorPole { index: 0, .. })
    ));
    assert!(matches!(
        evaluate(&[1.0, 0.0], Complex64::from_real(1.5)),
        Err(HyperlogError::InteriorPole { index: 0, .. })
    ));
    assert!(matches!(
        evaluate_complex(&[Complex64::new(0.5, 0.5)], Complex64::new(1.0, 1.0)),
        Err(HyperlogError::InteriorPole { index: 0, .. })
    ));
    assert!(close(
        evaluate(&[1.0], Complex64::ZERO)
            .expect("regular base point")
            .value,
        Complex64::ZERO
    ));
    assert!(matches!(
        evaluate(&[0.0], Complex64::ZERO),
        Err(HyperlogError::ZeroBasePoint)
    ));
    assert!(matches!(
        evaluate(&[1.0], Complex64::new(f64::NAN, 0.0)),
        Err(HyperlogError::NonFinite)
    ));
}

#[test]
fn finite_endpoint_is_integrable_and_divergence_fails() {
    assert!((real_value(&[0.0, 1.0], 1.0).im).abs() < TOLERANCE);
    let options = HyperlogOptions::new(1.0e-12, 1.0e-13, 5);
    assert!(matches!(
        evaluate_with(&[1.0, 1.0], Complex64::from_real(1.0), options),
        Err(HyperlogError::NoConvergence { .. } | HyperlogError::Singularity)
    ));
}

#[test]
fn batch_preserves_order() {
    let points: Vec<Complex64> = (0..96)
        .map(|index| Complex64::from_real(0.05 + 0.009 * index as f64))
        .collect();
    let batch = evaluate_points_parallel(&[0.0, 1.0], &points);
    assert_eq!(batch.len(), points.len());
    for (estimate, point) in batch.into_iter().zip(&points) {
        let single = evaluate(&[0.0, 1.0], *point).expect("single evaluation");
        assert!(close(
            estimate.expect("batch evaluation").value,
            single.value
        ));
    }
}

#[test]
fn estimates_are_finite_and_report_uncertainty() {
    let estimate = evaluate(&[0.0, 1.0], Complex64::from_real(0.75)).expect("finite estimate");
    assert!(estimate.is_finite());
    assert!(estimate.uncertainty > 0.0 && estimate.uncertainty < 1.0e-8);
}

#[test]
fn weight_three_endpoint_converges() {
    let estimate = evaluate_real(&[0.0, 1.0, -2.0], 1.0).expect("weight-three endpoint");
    assert!((estimate.value.re + 0.282_308_928_709_937).abs() < 1.0e-11);
    assert!(estimate.value.im.abs() < 1.0e-12);
    assert!(estimate.uncertainty < 1.0e-10);
}
