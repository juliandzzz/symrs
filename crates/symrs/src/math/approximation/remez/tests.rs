use super::*;

#[test]
fn polynomial_ripple_matches_a_known_minimax_fit() {
    let target = |x: f64| (x - 1.0).powi(2);
    let fit = remez_polynomial(target, (-1.0, 3.0), 1, RemezLimits::default()).unwrap();
    assert!((fit.evaluate(0.0).unwrap() - 2.0).abs() < 1e-12);
    assert!(fit.evaluate(4.0).is_none());
    assert!((fit.certificate().max_abs_error - 2.0).abs() < 1e-12);
    check_ripple(&fit, target, 3);
}

#[test]
fn rational_exchange_balances_true_residuals() {
    let limits = RemezLimits::default();
    let interval = (-1.0, 1.0);
    let fit = remez_rational(f64::exp, interval, 2, 1, limits).unwrap();
    check_ripple(&fit, f64::exp, 5);
    assert!(fit.certificate().denominator_lower_bound > 0.0);
    let polynomial = remez_polynomial(f64::exp, interval, 2, limits).unwrap();
    assert!(fit.certificate().max_abs_error < polynomial.certificate().max_abs_error);
    let reciprocal = |x: f64| 1.0 / (2.0 + x);
    let fit = remez_rational(reciprocal, interval, 0, 1, limits).unwrap();
    assert_eq!(
        fit.certificate().alternation,
        RemezAlternation::RoundoffLimited
    );
    assert!((fit.evaluate(0.125).unwrap() - reciprocal(0.125)).abs() < 1e-14);
    let defective = remez_rational(|_| 2.0, interval, 2, 2, limits).unwrap();
    assert_eq!(
        defective.certificate().alternation,
        RemezAlternation::RoundoffLimited
    );
}

#[test]
fn rejects_poles_between_positive_denominator_samples() {
    let grid = sample_grid((-1.0, 1.0), 5, |_| 0.0).unwrap();
    // (t - 0.04)(t - 0.06), with its constant Chebyshev coefficient normalized.
    let q = [1.0, -0.1 / 0.5024, 0.5 / 0.5024];
    assert!(grid.iter().all(|p| clenshaw(&q, p.t) > 0.0));
    assert_eq!(
        pole_free_bound(&q, &grid),
        Err(RemezError::DenominatorNotCertified)
    );
}

#[test]
fn rejects_bad_inputs_and_reports_exhausted_exchange_budget() {
    let limits = RemezLimits::default();
    let interval = (-1.0, 1.0);
    for (result, expected) in [
        (
            remez_polynomial(f64::exp, (1.0, 1.0), 0, limits),
            RemezError::InvalidInterval,
        ),
        (
            remez_rational(f64::exp, interval, usize::MAX, 1, limits),
            RemezError::DegreeLimit,
        ),
        (
            remez_polynomial(f64::exp, (1.0, 1.0_f64.next_up()), 0, limits),
            RemezError::GridResolution,
        ),
        (
            remez_polynomial(|_| f64::NAN, interval, 0, limits),
            RemezError::NonFiniteTarget { x: -1.0 },
        ),
        (
            remez_polynomial(f64::exp, interval, 3, limits.with_max_iterations(1)),
            RemezError::NonConvergence { iterations: 1 },
        ),
    ] {
        assert_eq!(result.unwrap_err(), expected);
    }
}

fn check_ripple(fit: &RemezApproximation, target: impl Fn(f64) -> f64, count: usize) {
    let certificate = fit.certificate();
    let RemezAlternation::Equioscillation(extrema) = &certificate.alternation else {
        panic!("expected a nonzero, alternating ripple");
    };
    assert_eq!(extrema.len(), count);
    assert!(
        extrema
            .windows(2)
            .all(|p| p[0].0 < p[1].0 && p[0].1.is_sign_positive() != p[1].1.is_sign_positive())
    );
    for &(x, error) in extrema {
        assert_eq!(target(x) - fit.evaluate(x).unwrap(), error);
        assert!((1.0 - error.abs() / certificate.max_abs_error).abs() <= 1e-6);
    }
}
