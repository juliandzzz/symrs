use std::collections::{BTreeMap, HashMap};

use symrs::math::{evaluate_real, high_precision::BinaryPrecision};
use symrs_core::{AlgebraicRewrite, substitute};

use super::*;
use crate::qkd::npa::tsirelson_bound;

#[test]
fn binary_entropy_has_exact_endpoints_and_guards_the_symbolic_formula() {
    let zero = Expr::integer(0);
    let one = Expr::integer(1);
    let p = Expr::symbol("p");
    assert_eq!(binary_entropy(&zero), Ok(zero.clone()));
    assert_eq!(binary_entropy(&one), Ok(zero.clone()));
    assert_eq!(binary_entropy(&rat(1, 2)), Ok(one.clone()));
    assert!(matches!(
        binary_entropy(&rat(-1, 2)),
        Err(ProtocolError::Domain { .. })
    ));
    assert!(matches!(
        binary_entropy(&rat(3, 2)),
        Err(ProtocolError::Domain { .. })
    ));

    let symbolic = binary_entropy(&p).unwrap();
    for arg in [p.clone(), one_minus(p.clone())] {
        assert!(
            symbolic
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [arg]
                ))
        );
    }
    let specialize =
        |value| binary_entropy(&substitute(&p, &HashMap::from([(p.clone(), value)])).unwrap());
    assert_eq!(specialize(one.clone()), Ok(zero.clone()));
    let guarded_zero = zero.with_domain_condition(DomainCondition::NonZero(p));
    assert_eq!(binary_entropy(&guarded_zero), Ok(guarded_zero));
    let large = Expr::symbol("x".repeat(MAX_PROTOCOL_INPUT_BYTES));
    assert!(matches!(
        binary_entropy(&large),
        Err(ProtocolError::InputSize(_))
    ));
}

#[test]
fn bb84_key_fraction_brackets_the_eleven_percent_threshold() {
    assert_eq!(bb84_key_fraction(&Expr::integer(0)), Ok(Expr::integer(1)));
    assert_eq!(bb84_key_fraction(&rat(1, 2)), Ok(Expr::integer(-1)));
    let below = evaluate_fixture(&bb84_key_fraction(&rat(11, 100)).unwrap());
    let above = evaluate_fixture(&bb84_key_fraction(&rat(1101, 10_000)).unwrap());
    assert!(below > 0.0 && above < 0.0, "{below}, {above}");
}

#[test]
fn exact_qber_thresholds_isolate_both_protocols() {
    for (model, rate, lo, hi) in [
        (
            OneWayQkd::Bb84,
            bb84_key_fraction as fn(&Expr) -> Result<Expr, ProtocolError>,
            1099,
            1101,
        ),
        (OneWayQkd::SixState, six_state_key_fraction, 1261, 1263),
    ] {
        let bits = 14;
        let interval = model.qber_threshold(bits).unwrap();
        assert_eq!(
            interval.end() - interval.start(),
            BigRational::new(1.into(), (1 << bits).into())
        );
        assert!(interval.start() > rat(lo, 10_000).as_rational().unwrap());
        assert!(interval.end() < rat(hi, 10_000).as_rational().unwrap());
        let start = Expr::from_normalized_rational(interval.start().clone());
        let end = Expr::from_normalized_rational(interval.end().clone());
        assert!(evaluate_fixture(&rate(&start).unwrap()) > 0.0);
        assert!(evaluate_fixture(&rate(&end).unwrap()) < 0.0);
    }
    assert_eq!(
        OneWayQkd::Bb84.qber_threshold(0),
        Err(ProtocolError::ThresholdPrecision(0))
    );
}

#[test]
fn six_state_key_fraction_uses_bell_entropy() {
    assert_eq!(
        six_state_bell_spectrum(&rat(1, 5)),
        Ok([rat(7, 10), rat(1, 10), rat(1, 10), rat(1, 10)])
    );
    assert_eq!(
        six_state_bell_spectrum(&rat(2, 3)),
        Ok([Expr::integer(0), rat(1, 3), rat(1, 3), rat(1, 3)])
    );
    assert_eq!(
        six_state_key_fraction(&Expr::integer(0)),
        Ok(Expr::integer(1))
    );
    assert!((evaluate_fixture(&six_state_key_fraction(&rat(1, 2)).unwrap()) + 1.0).abs() < 1e-12);
    assert!(matches!(
        six_state_key_fraction(&rat(3, 4)),
        Err(ProtocolError::Domain { .. })
    ));
}

#[test]
fn e91_has_classical_and_tsirelson_boundaries() {
    let zero = Expr::integer(0);
    let two = Expr::integer(2);
    let quantum = tsirelson_bound();
    assert_eq!(e91_key_fraction(&zero, &two), Ok(zero.clone()));
    assert_eq!(e91_key_fraction(&zero, &quantum), Ok(Expr::integer(1)));
    assert_eq!(
        e91_key_fraction(&zero, &scale(-1, 1, quantum)),
        Ok(Expr::integer(1))
    );
    let score = square_root(Expr::integer(5));
    let h = binary_entropy(&rat(1, 4)).unwrap();
    assert_eq!(
        e91_key_fraction(&rat(1, 4), &score),
        Ok(one_minus(Expr::add([h.clone(), h])))
    );
    for score in [1, 3] {
        assert!(matches!(
            e91_key_fraction(&zero, &Expr::integer(score)),
            Err(ProtocolError::Domain { .. })
        ));
    }
}

#[test]
fn ma_vacuum_weak_estimates_and_gllp_key_rate() {
    let signal = rescaled_decoy_pulse(2, rat(1, 10));
    let weak = rescaled_decoy_pulse(1, rat(1, 5));
    let decoy = VacuumWeakDecoy::new(&signal, &weak, &rat(1, 10), &rat(1, 2), &rat(6, 5)).unwrap();
    assert_eq!(
        decoy.single_photon_yield_lower().as_rational(),
        rat(3, 5).as_rational()
    );
    assert_eq!(
        decoy.single_photon_error_upper().as_rational(),
        rat(1, 12).as_rational()
    );
    let expected_gain = 1.2 * (-2.0_f64).exp();
    assert!(
        (evaluate_fixture(decoy.signal_single_photon_gain_lower()) - expected_gain).abs() < 1e-12
    );
    let expected_rate = 0.5
        * (expected_gain * (1.0 - binary_entropy_f64(1.0 / 12.0))
            - 0.5 * (-2.0_f64).exp() * 1.2 * binary_entropy_f64(0.1));
    assert!((evaluate_fixture(decoy.key_rate()) - expected_rate).abs() < 1e-12);
}

#[test]
fn ma_rejects_noninformative_exact_estimates_and_invalid_inputs() {
    let zero = Expr::integer(0);
    let one = Expr::integer(1);
    let signal = rescaled_decoy_pulse(2, zero.clone());
    let weak = rescaled_decoy_pulse(1, one.clone());
    assert!(matches!(
        VacuumWeakDecoy::new(&signal, &weak, &zero, &one, &one),
        Err(ProtocolError::Domain {
            quantity: "single-photon error upper bound",
            ..
        })
    ));
    assert!(matches!(
        VacuumWeakDecoy::new(&weak, &signal, &zero, &one, &one),
        Err(ProtocolError::Domain {
            quantity: "intensities",
            ..
        })
    ));
    let no_click = DecoyPulse::new(one.clone(), zero.clone(), zero.clone()).unwrap();
    let no_click_signal = DecoyPulse::new(Expr::integer(2), zero.clone(), zero.clone()).unwrap();
    assert!(matches!(
        VacuumWeakDecoy::new(&no_click_signal, &no_click, &zero, &one, &one),
        Err(ProtocolError::Domain {
            quantity: "single-photon yield lower bound",
            ..
        })
    ));
    assert!(matches!(
        DecoyPulse::new(Expr::integer(1), rat(2, 1), Expr::integer(0)),
        Err(ProtocolError::Domain {
            quantity: "gain",
            ..
        })
    ));
}

#[test]
fn ma_symbolic_observations_keep_finite_branch_requirements() {
    let load =
        |i, q, e| DecoyPulse::new(Expr::symbol(i), Expr::symbol(q), Expr::symbol(e)).unwrap();
    let (signal, weak) = (load("mu", "Qmu", "Emu"), load("nu", "Qnu", "Enu"));
    let result = VacuumWeakDecoy::new(
        &signal,
        &weak,
        &Expr::symbol("Y0"),
        &Expr::symbol("q"),
        &Expr::symbol("f"),
    )
    .unwrap();
    let guard = DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [difference(Expr::symbol("mu"), Expr::symbol("nu"))],
    );
    assert!(result.key_rate().domain_conditions().contains(&guard));
}

#[test]
fn gaussian_rr_homodyne_covers_pure_and_thermal_states() {
    use HomodyneQuadrature::{Momentum, Position};
    let zero = Expr::integer(0);
    let one = Expr::integer(1);
    let pure = TwoModeCovariance::new(&rat(5, 4), &rat(5, 4), &rat(3, 4), &rat(-3, 4)).unwrap();
    assert_eq!(pure.symplectic_eigenvalues(), &[one.clone(), one.clone()]);
    assert_eq!(pure.conditional_symplectic_eigenvalue(Position), &one);
    assert_eq!(pure.bob_homodyne_holevo(Position), zero);

    let two = Expr::integer(2);
    let three = Expr::integer(3);
    let thermal = TwoModeCovariance::new(&two, &three, &zero, &zero).unwrap();
    assert_eq!(thermal.symplectic_eigenvalues(), &[three, two.clone()]);
    assert_eq!(thermal.conditional_symplectic_eigenvalue(Momentum), &two);
    assert!((evaluate_fixture(&thermal.bob_homodyne_holevo(Momentum)) - 2.0).abs() < 1e-12);

    let anisotropic = TwoModeCovariance::new(&rat(5, 2), &rat(5, 2), &rat(3, 2), &zero).unwrap();
    assert_eq!(
        anisotropic.symplectic_eigenvalues(),
        &[square_root(Expr::integer(10)), square_root(rat(5, 2))]
    );
    assert_eq!(
        anisotropic.conditional_symplectic_eigenvalue(Position),
        &two
    );
    assert_eq!(
        anisotropic.conditional_symplectic_eigenvalue(Momentum),
        &rat(5, 2)
    );
    assert!(matches!(
        TwoModeCovariance::new(&one, &one, &rat(1, 2), &rat(1, 2)),
        Err(ProtocolError::Domain {
            quantity: "covariance",
            ..
        })
    ));
}

#[test]
fn gaussian_requires_real_covariance_correlations() {
    let variance = Expr::integer(2);
    let imaginary = Expr::exact_constant(symrs_core::ExactConstant::ImaginaryUnit);
    assert!(matches!(
        TwoModeCovariance::new(&variance, &variance, &imaginary, &imaginary),
        Err(ProtocolError::Domain {
            quantity: "position correlation",
            ..
        })
    ));
    let c = Expr::symbol("c");
    let covariance = TwoModeCovariance::new(&variance, &variance, &c, &c).unwrap();
    let real_c =
        DomainCondition::predicate(RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [squared(&c)]);
    assert!(
        covariance.symplectic_eigenvalues()[0]
            .domain_conditions()
            .contains(&real_c)
    );
}

fn rescaled_decoy_pulse(intensity: i32, qber: Expr) -> DecoyPulse {
    let intensity = Expr::integer(intensity);
    let gain = scale(1, 2, reciprocal(Expr::apply("exp", [intensity.clone()])));
    DecoyPulse::new(intensity, gain, qber).unwrap()
}

fn rat(numerator: i32, denominator: i32) -> Expr {
    Expr::rational(numerator, denominator).unwrap()
}

fn binary_entropy_f64(p: f64) -> f64 {
    -p * p.log2() - (1.0 - p) * (1.0 - p).log2()
}

fn evaluate_fixture(expression: &Expr) -> f64 {
    // The test fixtures satisfy all bounds exactly; the generic evaluator
    // cannot certify log(2) or exp(rational) as nonzero for negative powers.
    let algebraic = AlgebraicRewrite
        .simplify(expression, &[], 1)
        .unwrap()
        .expression;
    evaluate_real(
        &algebraic,
        &BTreeMap::new(),
        BinaryPrecision::new(80).unwrap(),
    )
    .unwrap()
    .to_f64()
    .unwrap()
}
