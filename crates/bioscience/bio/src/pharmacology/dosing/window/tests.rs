use symrs_algebra::high_precision::BinaryPrecision;

use super::*;

#[test]
fn bolus_bounds_the_entire_parameter_box() {
    let mut regimen = regimen(DosingRoute::IvBolus);
    regimen.amount = ball(q(1, 1), q(11, 10));
    let window = TherapeuticWindow::new(q(1, 2), q(2, 1)).unwrap();
    let WindowOutcome::Certified(bounds) = certify(&regimen, &window) else {
        panic!("expected a certificate");
    };
    assert!(bounds.trough.lower() > q(58, 100));
    assert!(bounds.trough.upper() < q(65, 100));
    assert!(bounds.peak.lower() > q(158, 100));
    assert!(bounds.peak.upper() < q(175, 100));
}

#[test]
fn bolus_finds_and_replays_a_strict_rational_counterexample_after_splitting() {
    let mut regimen = regimen(DosingRoute::IvBolus);
    regimen.amount = ball(q(1, 1), q(3, 1));
    let window = TherapeuticWindow::new(q(0, 1), q(16, 5)).unwrap();
    assert_eq!(
        certify_therapeutic_window(&regimen, &window, WindowLimits::default().with_max_boxes(1))
            .unwrap(),
        WindowOutcome::Inconclusive(WindowInconclusive::BoxLimit),
    );
    let WindowOutcome::Violated(witness) = certify(&regimen, &window) else {
        panic!("expected a violation");
    };
    assert_eq!(witness.violation, WindowViolation::PeakAboveMaximum);
    assert!(regimen.amount.contains(&witness.point.amount));
    assert!(witness.extrema.peak.lower() > *window.maximum());
    assert_eq!(
        certify(
            &witness
                .point
                .map(|value| ball(value.clone(), value.clone())),
            &window
        ),
        WindowOutcome::Violated(witness),
    );
}

#[test]
fn infusion_certificate_covers_both_endpoint_extrema_after_bisection() {
    let regimen = regimen(DosingRoute::IvInfusion {
        duration: ball(q(1, 2), q(1, 1)),
    });
    let window = TherapeuticWindow::new(q(7, 10), q(13, 10)).unwrap();
    assert_eq!(
        certify_therapeutic_window(&regimen, &window, WindowLimits::default().with_max_depth(0))
            .unwrap(),
        WindowOutcome::Inconclusive(WindowInconclusive::DepthLimit),
    );
    let WindowOutcome::Certified(bounds) = certify(&regimen, &window) else {
        panic!("expected a certificate");
    };
    assert!(bounds.trough.lower() >= *window.minimum());
    assert!(bounds.peak.upper() <= *window.maximum());
    assert!(bounds.trough.contains(&q(1, 1)));
    assert!(bounds.peak.contains(&q(1, 1)));
}

#[test]
fn oral_peak_is_interior_for_both_rate_orders_and_at_equal_rates() {
    // Tight reference brackets for `k = tau = 1`, including the equal-rate limit.
    for (absorption, trough_lo, trough_hi, peak_lo, peak_hi) in [
        (q(1, 2), 959, 961, 1020, 1022),
        (q(1, 1), 920, 922, 1040, 1044),
        (q(2, 1), 850, 852, 1080, 1084),
    ] {
        let regimen = regimen(DosingRoute::Oral {
            absorption_rate: ball(absorption.clone(), absorption),
            bioavailability: point(1),
        });
        let window = TherapeuticWindow::new(q(4, 5), q(6, 5)).unwrap();
        let WindowOutcome::Certified(bounds) = certify(&regimen, &window) else {
            panic!("expected a certificate");
        };
        assert!(
            bounds.trough.lower() > q(trough_lo, 1000),
            "{:?}",
            bounds.trough
        );
        assert!(
            bounds.trough.upper() < q(trough_hi, 1000),
            "{:?}",
            bounds.trough
        );
        assert!(bounds.peak.lower() > q(peak_lo, 1000), "{:?}", bounds.peak);
        assert!(bounds.peak.upper() < q(peak_hi, 1000), "{:?}", bounds.peak);
    }
    let crossing = regimen(DosingRoute::Oral {
        absorption_rate: ball(q(99, 100), q(101, 100)),
        bioavailability: point(1),
    });
    let window = TherapeuticWindow::new(q(4, 5), q(6, 5)).unwrap();
    assert!(matches!(
        certify(&crossing, &window),
        WindowOutcome::Certified(_)
    ));
}

#[test]
fn exact_contact_can_be_certified_and_unresolved_rounding_fails_closed() {
    let infusion = regimen(DosingRoute::IvInfusion { duration: point(1) });
    let contact = TherapeuticWindow::new(q(1, 1), q(1, 1)).unwrap();
    assert!(matches!(
        certify(&infusion, &contact),
        WindowOutcome::Certified(_)
    ));

    let coarse = BinaryPrecision::new(2).unwrap();
    let mut bolus = regimen(DosingRoute::IvBolus);
    bolus.elimination_rate = RealBall::from_rational(&q(1, 100), coarse);
    bolus.interval = RealBall::from_rational(&q(1, 1), coarse);
    let broad = TherapeuticWindow::new(q(0, 1), q(1000, 1)).unwrap();
    assert!(matches!(
        certify(&bolus, &broad),
        WindowOutcome::Inconclusive(WindowInconclusive::Arithmetic(_))
    ));
}

#[test]
fn invalid_physical_boxes_are_rejected() {
    let window = TherapeuticWindow::new(q(0, 1), q(2, 1)).unwrap();
    let invalid = regimen(DosingRoute::IvInfusion {
        duration: ball(q(1, 2), q(2, 1)),
    });
    assert!(matches!(
        certify_therapeutic_window(&invalid, &window, WindowLimits::default()),
        Err(WindowError::InvalidParameterBox(_)),
    ));
}

#[test]
fn invalid_raw_ratios_cannot_reach_interval_arithmetic() {
    let malformed = BigRational::new_raw(1.into(), 0.into());
    assert_eq!(
        TherapeuticWindow::new(q(0, 1), malformed.clone()),
        Err(WindowError::InvalidWindow)
    );
    let one = BigRational::new_raw((-2).into(), (-2).into());
    let window = TherapeuticWindow::new(one.clone(), one).unwrap();
    let mut infusion = regimen(DosingRoute::IvInfusion { duration: point(1) });
    infusion.interval = RealBall::from_rational(&malformed, BinaryPrecision::new(80).unwrap());
    assert!(matches!(
        certify_therapeutic_window(&infusion, &window, WindowLimits::default()),
        Err(WindowError::InvalidParameterBox(_))
    ));
    infusion.interval = RealBall::from_rational(
        &BigRational::new_raw(2.into(), 2.into()),
        BinaryPrecision::new(80).unwrap(),
    );
    assert!(matches!(
        certify(&infusion, &window),
        WindowOutcome::Certified(_)
    ));
}

fn certify(regimen: &DoseParameterBox, window: &TherapeuticWindow) -> WindowOutcome {
    certify_therapeutic_window(regimen, window, WindowLimits::default()).unwrap()
}

fn regimen(route: DosingRoute<RealBall>) -> DoseParameterBox {
    DoseParameterBox {
        amount: point(1),
        volume: point(1),
        elimination_rate: point(1),
        interval: point(1),
        route,
    }
}

fn point(value: i64) -> RealBall {
    ball(q(value, 1), q(value, 1))
}

fn ball(lower: BigRational, upper: BigRational) -> RealBall {
    RealBall::from_bounds(lower, upper, BinaryPrecision::new(80).unwrap()).unwrap()
}

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
