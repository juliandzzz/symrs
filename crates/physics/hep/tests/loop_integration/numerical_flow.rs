use std::f64::consts::{EULER_GAMMA, PI};

use num_rational::BigRational;
use symrs_algebra::RationalFunction as Rat;
use symrs_core::Symbol;
use symrs_hep::flow::amflow::{AuxiliaryMassFlow, equal_mass_bubble_seed, factorized_vacuum_seed};
use symrs_hep::flow::{
    BoundaryCache, BoundarySeed, Complex64, DifferentialEquationSystem, EvaluationOptions,
    IntegralEvaluator, LaurentSeries, ThresholdPrescription,
};
use symrs_hep::{IntegralFamily, IntegralId, SeedBounds};

#[test]
fn transport_estimates_distinguish_unknown_from_explicit_zero_seed_error() {
    let system = DifferentialEquationSystem::from_matrix(
        Symbol::new("x"),
        Symbol::new("eps"),
        vec![vec![Rat::one()]],
    )
    .unwrap();
    let evaluator = IntegralEvaluator::new(
        &system,
        EvaluationOptions {
            epsilon_order: 0,
            threads: 2,
            ..EvaluationOptions::default()
        },
    )
    .unwrap();
    let unknown = BoundarySeed::new(Complex64::ZERO, vec![series(0, &[1.0])]);
    let exact = unknown.clone().with_abs_error(0.0);
    let measured = unknown.clone().with_abs_error(1e-8);
    for point in [Complex64::ZERO, Complex64::ONE] {
        let (values, local) = evaluator.evaluate(&unknown, point).unwrap();
        assert_eq!(unknown.propagated_abs_error(&local), None);
        let (from_exact, total) = evaluator.evaluate(&exact, point).unwrap();
        assert_eq!(values, from_exact);
        assert_eq!(local, total);
        assert_eq!(exact.propagated_abs_error(&total), Some(total[0]));
        let (_, inherited) = evaluator.evaluate(&measured, point).unwrap();
        assert!(measured.propagated_abs_error(&inherited).unwrap() >= 1e-8);
        assert!(inherited[0] > local[0]);
    }
    assert_eq!(exact.propagated_abs_error(&[]), None);
    for invalid in [-1.0, f64::INFINITY, f64::NAN] {
        assert_eq!(exact.propagated_abs_error(&[invalid]), None);
        let invalid = unknown.clone().with_abs_error(invalid);
        assert!(evaluator.evaluate(&invalid, Complex64::ZERO).is_err());
        assert_eq!(invalid.propagated_abs_error(&[1.0]), None);
    }
}

#[test]
fn equal_mass_bubble_kinematic_and_auxiliary_flows_match_closed_form() {
    let rho = Symbol::new("rho");
    let epsilon = Symbol::new("eps");
    let eta = Symbol::new("eta");
    let r = Rat::variable(rho.clone());
    let e = Rat::variable(epsilon.clone());
    let family = IntegralFamily::equal_mass_bubble(rational(1), r.neg()).unwrap();
    let basis = [IntegralId::new(vec![1, 0]), IntegralId::new(vec![1, 1])];
    let bounds = SeedBounds::new(2, 1);
    let system =
        DifferentialEquationSystem::from_family(&family, &basis, rho, epsilon.clone(), bounds)
            .unwrap();
    let denominator = r.mul(&r.add(&rational(4)).unwrap()).unwrap();
    let tadpole = rational(2)
        .sub(&rational(2).mul(&e).unwrap())
        .unwrap()
        .div(&denominator)
        .unwrap();
    let bubble = e
        .mul(&r)
        .unwrap()
        .add(&rational(2))
        .unwrap()
        .neg()
        .div(&denominator)
        .unwrap();
    assert_eq!(
        system.matrix(),
        &[vec![Rat::zero(), Rat::zero()], vec![tadpole, bubble]]
    );
    assert_eq!(
        system.singular_poles().unwrap(),
        vec![(-4.0).into(), 0.0.into()]
    );

    let rho0 = Rat::from_rational(BigRational::new(1.into(), 2.into()));
    let auxiliary =
        AuxiliaryMassFlow::equal_mass_bubble(rho0, rational(1), eta, epsilon, bounds).unwrap();
    let options = EvaluationOptions {
        threads: 1,
        ..EvaluationOptions::default()
    };
    let mut maximum_seed_error = 0.0_f64;
    let evaluator = IntegralEvaluator::new(&system, options).unwrap();
    let mut maximum_bubble_error = 0.0_f64;
    for z in [8.0.into(), Complex64::new(0.0, 8.0)] {
        let asymptotic = equal_mass_bubble_seed(0.5.into(), 1.0, z, options.epsilon_order).unwrap();
        let (mut seed, estimates) = auxiliary
            .physical_boundary(&asymptotic, 0.5.into(), options)
            .unwrap();
        assert_eq!(seed.abs_error(), None);
        let measured = asymptotic.with_abs_error(1e-14);
        let (propagated, totals) = auxiliary
            .physical_boundary(&measured, 0.5.into(), options)
            .unwrap();
        assert_eq!(
            propagated.abs_error(),
            measured.propagated_abs_error(&totals)
        );
        assert!(propagated.abs_error().is_some());
        assert!(
            estimates
                .iter()
                .all(|error| error.is_finite() && *error >= 0.0)
        );
        maximum_seed_error =
            maximum_seed_error.max(error(&seed.values()[1], &bubble_reference(0.5)));
        for point in [2.0, 5.0] {
            let (values, estimates) = evaluator.evaluate(&seed, point.into()).unwrap();
            assert!(estimates.iter().all(|estimate| estimate.is_finite()));
            maximum_bubble_error =
                maximum_bubble_error.max(error(&values[1], &bubble_reference(point)));
            seed = BoundarySeed::new(point.into(), values);
        }
    }
    eprintln!(
        "max bubble seed error = {maximum_seed_error:.3e}; max transported bubble error = {maximum_bubble_error:.3e}"
    );
    assert!(maximum_seed_error < 1e-10);
    assert!(maximum_bubble_error < 1e-10);

    let singular_seed = equal_mass_bubble_seed(Complex64::ZERO, 1.0, Complex64::ZERO, 1).unwrap();
    let (values, _) = evaluator
        .evaluate_frobenius(&singular_seed, &series(0, &[0.0]), 5.0.into())
        .unwrap();
    assert!(error(&values[1], &bubble_reference(5.0)) < 1e-10);
}

#[test]
fn massless_sunrise_gamma_reference_cache_and_parallel_determinism() {
    let rho = Symbol::new("rho");
    let epsilon = Symbol::new("eps");
    let r = Rat::variable(rho.clone());
    let e = Rat::variable(epsilon.clone());
    let coefficient = Rat::one()
        .sub(&rational(2).mul(&e).unwrap())
        .unwrap()
        .div(&r)
        .unwrap();
    // The single massless sunrise master scales as (rho)^(d-3).
    let system =
        DifferentialEquationSystem::from_matrix(rho, epsilon, vec![vec![coefficient]]).unwrap();
    let source = BoundarySeed::new(0.5.into(), vec![series(-1, &sunrise_reference(0.5))]);
    let mut cache = BoundaryCache::new();
    cache.insert("massless sunrise at rho=1/2", source.clone());
    let path = std::env::temp_dir().join(format!("symrs-hep-sunrise-{}.cache", std::process::id()));
    cache.save(&path).unwrap();
    let reloaded = BoundaryCache::load(&path);
    std::fs::remove_file(&path).unwrap();
    let cache = reloaded.unwrap();
    let seed = cache.get("massless sunrise at rho=1/2").unwrap();
    assert_eq!(*seed, source);

    let destinations = [2.0.into(), 5.0.into(), 13.0.into(), 0.125.into()];
    let serial = EvaluationOptions {
        threads: 1,
        ..EvaluationOptions::default()
    };
    let parallel = EvaluationOptions {
        threads: 3,
        ..serial
    };
    let sequential = IntegralEvaluator::new(&system, serial)
        .unwrap()
        .evaluate_many(seed, &destinations)
        .unwrap();
    let concurrent = IntegralEvaluator::new(&system, parallel)
        .unwrap()
        .evaluate_many(seed, &destinations)
        .unwrap();
    assert_eq!(sequential, concurrent);
    let maximum_error = concurrent
        .iter()
        .zip(destinations)
        .map(|((values, estimates), point)| {
            assert!(estimates[0].is_finite());
            error(&values[0], &sunrise_reference(point.re))
        })
        .fold(0.0, f64::max);
    eprintln!("max transported massless sunrise error = {maximum_error:.3e}");
    assert!(maximum_error < 1e-8);
}

#[test]
fn regular_singular_boundary_uses_epsilon_dependent_exponent() {
    let rho = Symbol::new("rho");
    let epsilon = Symbol::new("eps");
    let coefficient = Rat::one()
        .add(&Rat::variable(epsilon.clone()))
        .unwrap()
        .div(&Rat::variable(rho.clone()))
        .unwrap()
        .add(&Rat::one())
        .unwrap();
    let system =
        DifferentialEquationSystem::from_matrix(rho, epsilon, vec![vec![coefficient]]).unwrap();
    let evaluator = IntegralEvaluator::new(&system, EvaluationOptions::default()).unwrap();
    let boundary = BoundarySeed::new(Complex64::ZERO, vec![series(-1, &[2.0, 3.0, 7.0])]);
    assert!(evaluator.evaluate(&boundary, 2.0.into()).is_err());
    let (values, _) = evaluator
        .evaluate_frobenius(&boundary, &series(0, &[1.0, 1.0]), 2.0.into())
        .unwrap();
    let ln = std::f64::consts::LN_2;
    assert!(
        error(
            &values[0],
            &[4.0, 6.0 + 4.0 * ln, 14.0 + 6.0 * ln + 2.0 * ln * ln]
                .map(|value| value * 2.0_f64.exp())
        ) < 1e-12
    );
}

#[test]
fn upper_detour_selects_the_rho_plus_i_zero_sheet() {
    let rho = Symbol::new("rho");
    let epsilon = Symbol::new("eps");
    let coefficient = Rat::variable(epsilon.clone())
        .div(&Rat::variable(rho.clone()))
        .unwrap();
    let system =
        DifferentialEquationSystem::from_matrix(rho, epsilon, vec![vec![coefficient]]).unwrap();
    let straight = EvaluationOptions::default();
    let upper = EvaluationOptions {
        thresholds: ThresholdPrescription::Upper,
        ..straight
    };
    let boundary = BoundarySeed::new((-1.0).into(), vec![series(0, &[1.0, 0.0])]);
    assert!(
        IntegralEvaluator::new(&system, straight)
            .unwrap()
            .evaluate(&boundary, 1.0.into())
            .is_err()
    );
    let (values, _) = IntegralEvaluator::new(&system, upper)
        .unwrap()
        .evaluate(&boundary, 1.0.into())
        .unwrap();
    assert!((values[0].coefficient(1) - Complex64::new(0.0, -PI)).norm() < 1e-13);
}

#[test]
fn moving_pole_is_expanded_at_regular_points_but_not_as_frobenius_data() {
    let rho = Symbol::new("rho");
    let epsilon = Symbol::new("eps");
    let denominator = Rat::variable(rho.clone())
        .add(&Rat::variable(epsilon.clone()))
        .unwrap();
    let coefficient = Rat::one().div(&denominator).unwrap();
    let system =
        DifferentialEquationSystem::from_matrix(rho, epsilon, vec![vec![coefficient]]).unwrap();
    let options = EvaluationOptions {
        epsilon_order: 3,
        ..EvaluationOptions::default()
    };
    let evaluator = IntegralEvaluator::new(&system, options).unwrap();
    let seed_values = vec![series(0, &[1.0, 0.0, 0.0, 0.0])];
    let boundary = BoundarySeed::new(1.0.into(), seed_values.clone());
    let (values, _) = evaluator.evaluate(&boundary, 3.0.into()).unwrap();
    for (power, expected) in [(0, 3.0), (1, -2.0), (2, 2.0), (3, -2.0)] {
        assert!((values[0].coefficient(power) - expected.into()).norm() < 1e-13);
    }
    let singular = BoundarySeed::new(Complex64::ZERO, seed_values);
    assert!(
        evaluator
            .evaluate_frobenius(&singular, &series(0, &[1.0]), 1.0.into())
            .is_err()
    );
}

#[test]
fn adaptive_tail_subdivision_also_works_without_finite_poles() {
    let rho = Symbol::new("rho");
    let epsilon = Symbol::new("eps");
    let system =
        DifferentialEquationSystem::from_matrix(rho, epsilon, vec![vec![Rat::one()]]).unwrap();
    let options = EvaluationOptions {
        series_order: 6,
        epsilon_order: 0,
        ..EvaluationOptions::default()
    };
    let boundary = BoundarySeed::new(Complex64::ZERO, vec![series(0, &[1.0])]);
    let (values, error) = IntegralEvaluator::new(&system, options)
        .unwrap()
        .evaluate(&boundary, Complex64::ONE)
        .unwrap();
    let absolute = (values[0].coefficient(0) - std::f64::consts::E.into()).norm();
    assert!(absolute < 3e-12 && error[0] > 0.0);
}

#[test]
fn factorized_two_loop_seed_matches_squared_gamma_expansion() {
    let vacuum = factorized_vacuum_seed(1.0.into(), [1, 1], 0).unwrap();
    let first = 1.0 - EULER_GAMMA;
    assert_eq!(vacuum.min_power(), -2);
    for (power, expected) in
        [-2, -1, 0]
            .into_iter()
            .zip([1.0, 2.0 * first, 2.0 * first * first + 1.0 + PI * PI / 6.0])
    {
        assert!((vacuum.coefficient(power) - expected.into()).norm() < 1e-14);
    }
}

fn bubble_reference(rho: f64) -> [f64; 3] {
    // Log moments of 1 + rho x(1-x), after y = r(2x-1). The log²
    // primitive contains Li₂ at -exp(-2 atanh(r)) and at -1.
    let r = (rho / (rho + 4.0)).sqrt();
    let t = r.atanh();
    let log_a = (rho / 4.0).ln_1p();
    let log_b = -log_a;
    let j = r * log_b - 2.0 * r + 2.0 * t;
    let li2 = dilog_series(-(-2.0 * t).exp());
    let k = -t * t + 2.0 * std::f64::consts::LN_2 * t - li2 - PI * PI / 12.0;
    let j2 = r * log_b * log_b - 4.0 * j + 4.0 * k;
    let mean_log = log_a + j / r;
    let mean_log_squared = log_a * log_a + (2.0 * log_a * j + j2) / r;
    [
        1.0,
        -EULER_GAMMA - mean_log,
        0.5 * (EULER_GAMMA * EULER_GAMMA + mean_log_squared)
            + PI * PI / 12.0
            + EULER_GAMMA * mean_log,
    ]
}

fn dilog_series(z: f64) -> f64 {
    (1..=96).rev().map(|n| z.powi(n) / f64::from(n * n)).sum()
}

fn sunrise_reference(rho: f64) -> [f64; 3] {
    // -rho^(1-2 ε) Γ(-1+2 ε) Γ(1-ε)^3 / Γ(3-3 ε),
    // by performing two successive massless one-loop integrations.
    let leading = rho / 4.0;
    let log_linear = 6.5 - 2.0 * (EULER_GAMMA + rho.ln());
    let log_quadratic = 61.0 / 8.0 - PI * PI / 6.0;
    [
        leading,
        leading * log_linear,
        leading * (log_quadratic + 0.5 * log_linear * log_linear),
    ]
}

fn error(series: &LaurentSeries, reference: &[f64]) -> f64 {
    reference
        .iter()
        .enumerate()
        .map(|(index, &expected)| (series.coefficient(index as i32 - 1) - expected.into()).norm())
        .fold(0.0, f64::max)
}

fn series(min_power: i32, values: &[f64]) -> LaurentSeries {
    LaurentSeries::new(min_power, values.iter().copied().map(Into::into).collect()).unwrap()
}

fn rational(value: i32) -> Rat {
    Rat::from_rational(BigRational::from_integer(value.into()))
}
