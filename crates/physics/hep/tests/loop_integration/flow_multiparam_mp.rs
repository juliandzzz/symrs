use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::RationalFunction as Rat;
use symrs_algebra::high_precision::{
    BinaryPrecision, HighPrecisionComplex as Complex, HighPrecisionReal as Real,
};
use symrs_core::Symbol;
use symrs_hep::flow::{
    BoundarySeed, Complex64, ComplexRational, DifferentialEquationSystem, EvaluationOptions,
    IntegralEvaluator, LaurentSeries, LogBranch, LogFrobeniusSeed, MpBoundarySeed,
    MpIntegralEvaluator, MpLaurentSeries, MpLogFrobeniusSeed, MultiParameterDifferentialEquation,
    ParameterPath, PathSegment, ThresholdPrescription,
};
use symrs_hep::ibp::{IntegralFamily, IntegralId, SeedBounds};

#[test]
fn shifted_two_by_two_jordan_mode_respects_explicit_winding() {
    let x = Symbol::new("x");
    let inverse = Rat::one().div(&Rat::variable(x.clone())).unwrap();
    let diagonal = inverse.div(&rat(2)).unwrap();
    let system = DifferentialEquationSystem::from_matrix(
        x,
        Symbol::new("eps"),
        vec![vec![diagonal.clone(), inverse], vec![Rat::zero(), diagonal]],
    )
    .unwrap();
    let options = EvaluationOptions {
        epsilon_order: 0,
        ..EvaluationOptions::default()
    };
    let evaluator = IntegralEvaluator::new(&system, options).unwrap();
    let seed = LogFrobeniusSeed::new(
        BoundarySeed::new(
            Complex64::ZERO,
            vec![series64(0, &[0.0]), series64(0, &[1.0])],
        ),
        series64(0, &[0.5]),
        LogBranch::new(-1),
    );
    let (values, _) = evaluator
        .evaluate_log_frobenius(&seed, (-2.0).into())
        .unwrap();
    let log = Complex64::new(2.0_f64.ln(), -std::f64::consts::PI);
    let square_root = Complex64::new(0.0, -std::f64::consts::SQRT_2);
    assert!((values[0].coefficient(0) - square_root * log).norm() < 3e-13);
    assert!((values[1].coefficient(0) - square_root).norm() < 3e-13);
}

#[test]
fn multiprecision_path_applies_its_segment_upper_threshold_prescription() {
    let precision = BinaryPrecision::new(192).unwrap();
    let x = Symbol::new("x");
    let eps = Symbol::new("eps");
    let coefficient = Rat::variable(eps.clone())
        .div(&Rat::variable(x.clone()))
        .unwrap();
    let system = MultiParameterDifferentialEquation::from_matrices(
        vec![x],
        eps,
        vec![vec![vec![coefficient]]],
    )
    .unwrap();
    let path = |prescription| {
        ParameterPath::linear(&[vec![(-1.0).into()], vec![1.0.into()]], &[prescription]).unwrap()
    };
    let initial = [mp_series(
        0,
        vec![Real::one(precision), Real::zero(precision)],
    )];
    let options = mp_options(1);
    assert!(
        system
            .evaluate_mp_path(
                &initial,
                &path(ThresholdPrescription::Straight),
                precision,
                options
            )
            .is_err()
    );
    let (values, _) = system
        .evaluate_mp_path(
            &initial,
            &path(ThresholdPrescription::Upper),
            precision,
            options,
        )
        .unwrap();
    let expected = Complex::new(
        Real::zero(precision),
        Real::pi(precision).unwrap().negated(),
    )
    .unwrap();
    assert_close(&values[0].coefficient(1), &expected);
}

#[test]
fn multiprecision_tail_probe_catches_a_lacunary_taylor_solution() {
    let precision = BinaryPrecision::new(192).unwrap();
    let x = Symbol::new("x");
    let coefficient = rat(40)
        .mul(&Rat::variable(x.clone()).pow(39).unwrap())
        .unwrap();
    let system =
        DifferentialEquationSystem::from_matrix(x, Symbol::new("eps"), vec![vec![coefficient]])
            .unwrap();
    let destination = real(3, 4, precision);
    let seed = MpBoundarySeed::new(
        Complex::zero(precision),
        vec![mp_series(0, vec![Real::one(precision)])],
    )
    .unwrap();
    let options = EvaluationOptions {
        series_order: 32,
        epsilon_order: 0,
        ..mp_options(1)
    };
    let evaluator = MpIntegralEvaluator::new(&system, precision, options).unwrap();
    let (values, _) = evaluator
        .evaluate(&seed, &Complex::from_real(destination.clone()))
        .unwrap();
    let expected = destination.checked_pow(&40.into()).unwrap().exp().unwrap();
    assert_close(&values[0].coefficient(0), &Complex::from_real(expected));
}

#[test]
fn canonical_two_scale_paths_agree_with_the_regulator_expansion() {
    let x = Symbol::new("x");
    let y = Symbol::new("y");
    let epsilon = Symbol::new("eps");
    let e = Rat::variable(epsilon.clone());
    let system = MultiParameterDifferentialEquation::from_matrices(
        vec![x.clone(), y.clone()],
        epsilon,
        vec![
            vec![vec![e.div(&Rat::variable(x)).unwrap()]],
            vec![vec![
                rat(2).mul(&e).unwrap().div(&Rat::variable(y)).unwrap(),
            ]],
        ],
    )
    .unwrap();
    system.verify_integrability().unwrap();
    let corner = ParameterPath::linear(
        &[point(1.0, 1.0), point(2.0, 1.0), point(2.0, 3.0)],
        &[ThresholdPrescription::Straight; 2],
    )
    .unwrap();
    let t = Rat::variable(Symbol::new("t"));
    let rational = PathSegment::rational(
        vec![
            ComplexRational::new(
                Rat::one()
                    .add(&t.div(&rat(2).sub(&t).unwrap()).unwrap())
                    .unwrap(),
                Rat::zero(),
            ),
            ComplexRational::new(
                Rat::one()
                    .add(&rat(2).mul(&t.mul(&t).unwrap()).unwrap())
                    .unwrap(),
                Rat::zero(),
            ),
        ],
        ThresholdPrescription::Straight,
    )
    .unwrap();
    let curved = ParameterPath::new(vec![rational], vec![0.0, 1.0]).unwrap();
    let options = EvaluationOptions {
        epsilon_order: 2,
        ..EvaluationOptions::default()
    };
    let boundary = [series64(0, &[1.0, 0.0, 0.0])];
    let exact = 2.0_f64.ln() + 2.0 * 3.0_f64.ln();
    for path in [corner, curved] {
        let (values, _) = system.evaluate_path(&boundary, &path, options).unwrap();
        assert!((values[0].coefficient(1) - exact.into()).norm() < 3e-13);
        assert!((values[0].coefficient(2) - (exact * exact / 2.0).into()).norm() < 3e-13);
    }
}

#[test]
fn ibp_derived_mass_and_momentum_paths_match_the_bubble_scaling_law() {
    let rho = Symbol::new("rho");
    let mass = Symbol::new("mass_squared");
    let epsilon = Symbol::new("eps");
    let family = IntegralFamily::equal_mass_bubble(
        Rat::variable(mass.clone()),
        Rat::variable(rho.clone()).neg(),
    )
    .unwrap();
    let basis = [IntegralId::new(vec![1, 0]), IntegralId::new(vec![1, 1])];
    let system = MultiParameterDifferentialEquation::from_family(
        &family,
        &basis,
        vec![rho, mass],
        epsilon,
        SeedBounds::new(2, 1),
    )
    .unwrap();
    system.verify_integrability().unwrap();
    let p = BinaryPrecision::new(192).unwrap();
    let initial: Vec<_> = bubble_reference(&real(2, 1, p))
        .iter()
        .map(|series| {
            LaurentSeries::new(
                -1,
                series
                    .coefficients()
                    .iter()
                    .map(|c| Complex64::from(c.real().to_f64().unwrap()))
                    .collect(),
            )
            .unwrap()
        })
        .collect();
    let reference = &bubble_reference(&real(5, 2, p))[1];
    let log_mass = 2.0_f64.ln();
    let finite = reference.coefficient(0).real().to_f64().unwrap();
    let linear = reference.coefficient(1).real().to_f64().unwrap();
    let expected = [
        1.0,
        finite - log_mass,
        linear - log_mass * finite + log_mass * log_mass / 2.0,
    ];
    for intermediate in [point(5.0, 1.0), point(2.0, 2.0)] {
        let path = ParameterPath::linear(
            &[point(2.0, 1.0), intermediate, point(5.0, 2.0)],
            &[ThresholdPrescription::Straight; 2],
        )
        .unwrap();
        let (values, _) = system
            .evaluate_path(&initial, &path, EvaluationOptions::default())
            .unwrap();
        for (value, expected) in values[1].coefficients().iter().zip(expected) {
            assert!((*value - expected.into()).norm() < 3e-13);
        }
    }
}

#[test]
fn multiprecision_complex_segments_keep_low_dyadic_bits_and_batch_order() {
    let p = BinaryPrecision::new(256).unwrap();
    let x = Symbol::new("x");
    let y = Symbol::new("y");
    let system = MultiParameterDifferentialEquation::from_matrices(
        vec![x.clone(), y.clone()],
        Symbol::new("eps"),
        vec![
            vec![vec![Rat::one().div(&Rat::variable(x)).unwrap()]],
            vec![vec![Rat::one().div(&Rat::variable(y)).unwrap()]],
        ],
    )
    .unwrap();
    let low_bit = |exponent: u32| {
        Real::from_rational(&BigRational::new(1.into(), BigInt::from(1) << exponent), p).unwrap()
    };
    let one = Real::one(p);
    let from = [Complex::one(p), Complex::one(p)];
    let to = [
        Complex::new(
            add(&real(5, 4, p), &low_bit(120)),
            add(&real(1, 8, p), &low_bit(135)),
        )
        .unwrap(),
        Complex::new(
            add(&one, &low_bit(125)),
            add(&real(-1, 4, p), &low_bit(133)),
        )
        .unwrap(),
    ];
    let prescription = ThresholdPrescription::Straight;
    let diag = PathSegment::linear_mp(&from, &to, prescription).unwrap();
    let on_x = [to[0].clone(), from[1].clone()];
    let on_y = [from[0].clone(), to[1].clone()];
    let via = |point: &[Complex]| {
        ParameterPath::new(
            vec![
                PathSegment::linear_mp(&from, point, prescription).unwrap(),
                PathSegment::linear_mp(point, &to, prescription).unwrap(),
            ],
            vec![0.0, 0.5, 1.0],
        )
        .unwrap()
    };
    let direct = ParameterPath::new(vec![diag], vec![0.0, 1.0]).unwrap();
    let paths = [direct.clone(), via(&on_x), via(&on_y), direct];
    let series = [mp_series(0, vec![one])];
    let options = EvaluationOptions {
        epsilon_order: 0,
        ..mp_options(1)
    };
    let serial = system
        .evaluate_mp_paths(&series, &paths, p, options)
        .unwrap();
    for size in [0, 1, 3] {
        let small = system
            .evaluate_mp_paths(
                &series,
                &paths[..size],
                p,
                EvaluationOptions {
                    threads: 4,
                    ..options
                },
            )
            .unwrap();
        assert_eq!(small, serial[..size]);
    }
    let parallel = system
        .evaluate_mp_paths(
            &series,
            &paths,
            p,
            EvaluationOptions {
                threads: 4,
                ..options
            },
        )
        .unwrap();
    assert_eq!(serial, parallel);
    let expected = to[0].checked_mul(&to[1]).unwrap();
    for (values, _) in parallel {
        assert_close(&values[0].coefficient(0), &expected);
    }
}

fn point(x: f64, y: f64) -> Vec<Complex64> {
    vec![x.into(), y.into()]
}

#[test]
fn repeated_and_integer_separated_exponents_generate_logs() {
    let x = Symbol::new("x");
    let eps = Symbol::new("eps");
    let r = Rat::variable(x.clone());
    let inv = Rat::one().div(&r).unwrap();
    let system = DifferentialEquationSystem::from_matrix(
        x.clone(),
        eps.clone(),
        vec![
            vec![Rat::zero(), inv.clone(), Rat::zero()],
            vec![Rat::zero(), Rat::zero(), inv.clone()],
            vec![Rat::zero(), Rat::zero(), Rat::zero()],
        ],
    )
    .unwrap();
    let options = EvaluationOptions {
        epsilon_order: 0,
        ..EvaluationOptions::default()
    };
    let evaluator = IntegralEvaluator::new(&system, options).unwrap();
    let germ = log_seed(&[0.0, 0.0, 1.0], LogBranch::default());
    let (values, _) = evaluator
        .evaluate_log_frobenius(&germ, (-2.0).into())
        .unwrap();
    let log = Complex64::new(2.0_f64.ln(), std::f64::consts::PI);
    assert!((values[0].coefficient(0) - log * log * 0.5).norm() < 3e-13);
    assert!((values[1].coefficient(0) - log).norm() < 3e-13);

    for gap in [1, 2] {
        let subdiagonal = if gap == 1 { Rat::one() } else { r.clone() };
        let system = DifferentialEquationSystem::from_matrix(
            x.clone(),
            eps.clone(),
            vec![
                vec![Rat::zero(), Rat::zero()],
                vec![subdiagonal, rat(gap).mul(&inv).unwrap()],
            ],
        )
        .unwrap();
        let germ = log_seed(&[1.0, 0.0], LogBranch::default());
        let evaluator = IntegralEvaluator::new(&system, options).unwrap();
        let (values, _) = evaluator.evaluate_log_frobenius(&germ, 2.0.into()).unwrap();
        let reference = 2.0_f64.powi(gap as i32) * 2.0_f64.ln();
        assert!((values[1].coefficient(0) - reference.into()).norm() < 3e-13);
    }
}

#[test]
fn physical_bubble_threshold_is_sum_of_analytic_and_fractional_modes() {
    let system = bubble_system();
    let evaluator = IntegralEvaluator::new(
        &system,
        EvaluationOptions {
            epsilon_order: 0,
            ..EvaluationOptions::default()
        },
    )
    .unwrap();
    let gamma = euler_gamma(BinaryPrecision::new(192).unwrap())
        .to_f64()
        .unwrap();
    let pi = std::f64::consts::PI;
    let at_threshold = BoundarySeed::new(
        (-4.0).into(),
        vec![
            series64(-1, &[1.0, 1.0 - gamma]),
            series64(-1, &[1.0, 2.0 - gamma]),
        ],
    );
    let analytic = LogFrobeniusSeed::new(at_threshold, series64(0, &[0.0]), LogBranch::default());
    let tail = BoundarySeed::new(
        (-4.0).into(),
        vec![series64(-1, &[0.0, 0.0]), series64(-1, &[0.0, -pi / 2.0])],
    );
    let fractional = LogFrobeniusSeed::new(tail, series64(0, &[0.5, -1.0]), LogBranch::default());
    let (analytic, _) = evaluator
        .evaluate_log_frobenius(&analytic, (-2.0).into())
        .unwrap();
    let (fractional, _) = evaluator
        .evaluate_log_frobenius(&fractional, (-2.0).into())
        .unwrap();
    let value = analytic[1].coefficient(0) + fractional[1].coefficient(0);
    assert!((value - (2.0 - gamma - pi / 2.0).into()).norm() < 3e-13);
}

#[test]
fn multiprecision_bubble_matches_gamma_and_dilogarithm() {
    let precision = BinaryPrecision::new(192).unwrap();
    let system = bubble_system();
    let start = real(2, 1, precision);
    let end = real(5, 1, precision);
    let seed =
        MpBoundarySeed::new(Complex::from_real(start.clone()), bubble_reference(&start)).unwrap();
    let evaluator = MpIntegralEvaluator::new(&system, precision, mp_options(1)).unwrap();
    let (values, _) = evaluator
        .evaluate(&seed, &Complex::from_real(end.clone()))
        .unwrap();
    assert_series(&values[1], &bubble_reference(&end)[1]);
}

#[test]
fn multiprecision_sunrise_singular_and_regular_batches_match_gamma_expansion() {
    let precision = BinaryPrecision::new(256).unwrap();
    let rho = Symbol::new("rho");
    let family = IntegralFamily::massless_sunrise(Rat::variable(rho.clone())).unwrap();
    let basis = [IntegralId::new(vec![1, 1, 1, 0, 0])];
    let system = DifferentialEquationSystem::from_family(
        &family,
        &basis,
        rho,
        Symbol::new("eps"),
        SeedBounds::new(2, 1),
    )
    .unwrap();
    let one = real(1, 1, precision);
    let seed = MpBoundarySeed::new(
        Complex::from_real(one.clone()),
        vec![sunrise_reference(&one)],
    )
    .unwrap();
    let singular = MpBoundarySeed::new(Complex::zero(precision), seed.values().to_vec()).unwrap();
    let exponent = mp_series(0, vec![one, real(-2, 1, precision)]);
    let destinations =
        [(5, 4), (3, 2), (2, 1), (3, 4)].map(|(a, b)| Complex::from_real(real(a, b, precision)));
    let serial = MpIntegralEvaluator::new(&system, precision, mp_options(1)).unwrap();
    let parallel = MpIntegralEvaluator::new(&system, precision, mp_options(4)).unwrap();
    let sequential = serial.evaluate_many(&seed, &destinations).unwrap();
    let concurrent = parallel.evaluate_many(&seed, &destinations).unwrap();
    assert_eq!(sequential, concurrent);
    for ((values, _), point) in concurrent.iter().zip(&destinations) {
        assert_series(&values[0], &sunrise_reference(point.real()));
    }
    let (started_at_pole, _) = serial
        .evaluate_frobenius(&singular, &exponent, &destinations[1])
        .unwrap();
    assert_series(
        &started_at_pole[0],
        &sunrise_reference(destinations[1].real()),
    );
}

#[test]
fn multiprecision_jordan_branch_and_newton_polishing() {
    let precision = BinaryPrecision::new(192).unwrap();
    let x = Symbol::new("x");
    let eps = Symbol::new("eps");
    let r = Rat::variable(x.clone());
    let inv = Rat::one().div(&r).unwrap();
    let system = DifferentialEquationSystem::from_matrix(
        x.clone(),
        eps.clone(),
        vec![
            vec![Rat::zero(), inv.clone(), Rat::zero()],
            vec![Rat::zero(), Rat::zero(), inv],
            vec![Rat::zero(), Rat::zero(), Rat::zero()],
        ],
    )
    .unwrap();
    let options = EvaluationOptions {
        epsilon_order: 0,
        ..mp_options(1)
    };
    let evaluator = MpIntegralEvaluator::new(&system, precision, options).unwrap();
    let seed = MpBoundarySeed::new(
        Complex::zero(precision),
        [0, 0, 1]
            .map(|c| mp_series(0, vec![real(c, 1, precision)]))
            .to_vec(),
    )
    .unwrap();
    let germ = MpLogFrobeniusSeed::new(
        seed,
        mp_series(0, vec![real(0, 1, precision)]),
        LogBranch::default(),
    )
    .unwrap();
    let target = Complex::from_real(real(-2, 1, precision));
    let (values, _) = evaluator.evaluate_log_frobenius(&germ, &target).unwrap();
    let log = Complex::new(
        real(2, 1, precision).ln().unwrap(),
        Real::pi(precision).unwrap(),
    )
    .unwrap();
    assert_close(&values[1].coefficient(0), &log);
    let expected = log
        .checked_mul(&log)
        .unwrap()
        .checked_mul(&Complex::from_real(real(1, 2, precision)))
        .unwrap();
    assert_close(&values[0].coefficient(0), &expected);

    let quadratic = r.mul(&r).unwrap().sub(&rat(2)).unwrap();
    let system = DifferentialEquationSystem::from_matrix(
        x,
        eps,
        vec![vec![Rat::one().div(&quadratic).unwrap()]],
    )
    .unwrap();
    let evaluator = MpIntegralEvaluator::new(&system, precision, options).unwrap();
    let poles = evaluator.singular_poles().unwrap();
    let sqrt_two = real(2, 1, precision).sqrt().unwrap();
    assert_eq!(poles.len(), 2);
    assert_close(&poles[0], &Complex::from_real(sqrt_two.negated()));
    assert_close(&poles[1], &Complex::from_real(sqrt_two));
}

fn bubble_system() -> DifferentialEquationSystem {
    let rho = Symbol::new("rho");
    let epsilon = Symbol::new("eps");
    let family =
        IntegralFamily::equal_mass_bubble(rat(1), Rat::variable(rho.clone()).neg()).unwrap();
    let basis = [IntegralId::new(vec![1, 0]), IntegralId::new(vec![1, 1])];
    DifferentialEquationSystem::from_family(&family, &basis, rho, epsilon, SeedBounds::new(2, 1))
        .unwrap()
}

fn log_seed(values: &[f64], branch: LogBranch) -> LogFrobeniusSeed {
    LogFrobeniusSeed::new(
        BoundarySeed::new(
            Complex64::ZERO,
            values.iter().map(|&x| series64(0, &[x])).collect(),
        ),
        series64(0, &[0.0]),
        branch,
    )
}

fn series64(min: i32, values: &[f64]) -> LaurentSeries {
    LaurentSeries::new(min, values.iter().copied().map(Into::into).collect()).unwrap()
}

fn mp_options(threads: usize) -> EvaluationOptions {
    EvaluationOptions {
        series_order: 120,
        threads,
        ..EvaluationOptions::default()
    }
}

fn mp_series(min: i32, values: Vec<Real>) -> MpLaurentSeries {
    MpLaurentSeries::new(min, values.into_iter().map(Complex::from_real).collect()).unwrap()
}

fn assert_series(actual: &MpLaurentSeries, reference: &MpLaurentSeries) {
    assert_eq!(actual.min_power(), reference.min_power());
    assert_eq!(actual.max_power(), reference.max_power());
    for (coefficient, expected) in actual.coefficients().iter().zip(reference.coefficients()) {
        assert_close(coefficient, expected);
    }
}

fn assert_close(actual: &Complex, expected: &Complex) {
    let p = actual.precision();
    let difference = actual.checked_sub(expected).unwrap();
    let discrepancy = add(&difference.real().abs(), &difference.imaginary().abs());
    let magnitude = add(&expected.real().abs(), &expected.imaginary().abs());
    let tolerance = decimal("1", 45, p);
    assert!(
        discrepancy
            .compare(&mul(&tolerance, &magnitude))
            .unwrap()
            .is_lt(),
        "difference {discrepancy}; expected {expected}"
    );
}

fn bubble_reference(rho: &Real) -> Vec<MpLaurentSeries> {
    // The Feynman-parameter log and log² moments in Γ(ε)∫₀¹(1+ρx(1−x))⁻ᵋ dx.
    let p = rho.precision();
    let one = real(1, 1, p);
    let two = real(2, 1, p);
    let four = real(4, 1, p);
    let half = real(1, 2, p);
    let r = div(rho, &add(rho, &four)).sqrt().unwrap();
    let t = mul(&half, &div(&add(&one, &r), &sub(&one, &r)).ln().unwrap());
    let log_a = add(&one, &div(rho, &four)).ln().unwrap();
    let log_b = log_a.negated();
    let j = add(&mul(&r, &log_b), &mul(&two, &sub(&t, &r)));
    let pi_over_12 = mul(&square(&Real::pi(p).unwrap()), &real(1, 12, p));
    let z = mul(&two, &t).negated().exp().unwrap().negated();
    let k = sub(
        &sub(
            &sub(&mul(&mul(&two, &two.ln().unwrap()), &t), &square(&t)),
            &dilog(&z),
        ),
        &pi_over_12,
    );
    let j2 = add(&mul(&r, &square(&log_b)), &mul(&four, &sub(&k, &j)));
    let mean_log = add(&log_a, &div(&j, &r));
    let mean_sq = add(
        &square(&log_a),
        &div(&add(&mul(&two, &mul(&log_a, &j)), &j2), &r),
    );
    let gamma = euler_gamma(p);
    let gamma2 = add(&pi_over_12, &mul(&half, &square(&gamma)));
    let bubble = mp_series(
        -1,
        vec![
            one.clone(),
            add(&gamma, &mean_log).negated(),
            add(
                &add(&gamma2, &mul(&gamma, &mean_log)),
                &mul(&half, &mean_sq),
            ),
        ],
    );
    let tadpole = mp_series(
        -1,
        vec![
            one.clone(),
            sub(&one, &gamma),
            add(&sub(&one, &gamma), &gamma2),
        ],
    );
    vec![tadpole, bubble]
}

fn sunrise_reference(rho: &Real) -> MpLaurentSeries {
    // -ρ^(1−2ε) Γ(-1+2ε) Γ(1−ε)^3 / Γ(3−3ε).
    let p = rho.precision();
    let leading = mul(rho, &real(1, 4, p));
    let first = sub(
        &real(13, 2, p),
        &mul(&real(2, 1, p), &add(&euler_gamma(p), &rho.ln().unwrap())),
    );
    let second = sub(
        &real(61, 8, p),
        &mul(&square(&Real::pi(p).unwrap()), &real(1, 6, p)),
    );
    mp_series(
        -1,
        vec![
            leading.clone(),
            mul(&leading, &first),
            mul(
                &leading,
                &add(&second, &mul(&real(1, 2, p), &square(&first))),
            ),
        ],
    )
}

fn dilog(z: &Real) -> Real {
    (1..=140).rev().fold(Real::zero(z.precision()), |sum, n| {
        mul(z, &add(&sum, &real(1, n * n, z.precision())))
    })
}

fn euler_gamma(precision: BinaryPrecision) -> Real {
    decimal(
        "57721566490153286060651209008240243104215933593992359880576723488486772677766467",
        80,
        precision,
    )
}

fn decimal(integer: &str, scale: u32, precision: BinaryPrecision) -> Real {
    let value = BigRational::new(integer.parse().unwrap(), BigInt::from(10).pow(scale));
    Real::from_rational(&value, precision).unwrap()
}

fn real(a: i64, b: i64, precision: BinaryPrecision) -> Real {
    Real::from_rational(&BigRational::new(a.into(), b.into()), precision).unwrap()
}

fn rat(n: i64) -> Rat {
    Rat::from_rational(BigRational::from_integer(n.into()))
}
fn add(a: &Real, b: &Real) -> Real {
    a.checked_add(b).unwrap()
}
fn sub(a: &Real, b: &Real) -> Real {
    a.checked_sub(b).unwrap()
}
fn mul(a: &Real, b: &Real) -> Real {
    a.checked_mul(b).unwrap()
}
fn div(a: &Real, b: &Real) -> Real {
    a.checked_div(b).unwrap()
}
fn square(a: &Real) -> Real {
    mul(a, a)
}
