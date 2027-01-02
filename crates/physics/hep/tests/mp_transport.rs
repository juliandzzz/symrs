use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Signed;
use symrs::io::parse_expr;
use symrs_algebra::RationalFunction as Rat;
use symrs_algebra::high_precision::{
    BinaryPrecision, HighPrecisionComplex as Complex, HighPrecisionReal as Real,
};
use symrs_core::Symbol;
use symrs_hep::flow::{
    DifferentialEquationSystem, EvaluationOptions, MpBoundarySeed, MpIntegralEvaluator,
    MpLaurentSeries, ThresholdPrescription,
};

// Equal-mass kite, d = 4 - 2 eps, rows ordered as in the raw eight-master system.
fn kite() -> DifferentialEquationSystem {
    let mut matrix = vec![vec![Rat::zero(); 8]; 8];
    for (row, column, entry) in [
        (1, 0, "(-1 + eps)*(-x + x^2)^-1"),
        (1, 1, "(1 - eps - eps*x)*(-x + x^2)^-1"),
        (2, 2, "(1 - 2*eps)*x^-1"),
        (2, 3, "-x^-1"),
        (3, 2, "(-2 - 6*eps^2 + 7*eps)*(-x + x^2)^-1"),
        (3, 3, "(2 - 3*eps - eps*x)*(-x + x^2)^-1"),
        (4, 1, "(-2 + 2*eps)*(-x + x^2)^-1"),
        (4, 4, "(2 - 2*eps - 2*eps*x)*(-x + x^2)^-1"),
        (5, 5, "(1 - 2*eps)*x^-1"),
        (5, 6, "-3*x^-1"),
        (6, 0, "(-2 - 2*eps^2 + 4*eps)*(9 - 10*x + x^2)^-1"),
        (
            6,
            5,
            "(6 - 21*eps - 6*x*eps^2 - 2*x + 7*eps*x + 18*eps^2)*(-10*x^2 + 9*x + x^3)^-1",
        ),
        (
            6,
            6,
            "(-18 - 10*eps*x - eps*x^2 + 10*x + 27*eps)*(-10*x^2 + 9*x + x^3)^-1",
        ),
        (
            7,
            0,
            "(1 - 2*eps + eps^2)*(-2*eps*x^2 - 1/2*x - 1/2*x^3 + eps*x + eps*x^3 + x^2)^-1",
        ),
        (7, 1, "(2 - 2*eps)*(1 - 2*x + x^2)^-1"),
        (7, 2, "(2 - 3*eps)*(x - 2*x^2 + x^3)^-1"),
        (7, 3, "(-1 - x)*(x - 2*x^2 + x^3)^-1"),
        (7, 4, "(-1 + 2*eps)*(1 - 2*x + x^2)^-1"),
        (7, 5, "(2 - 3*eps)*(x - 2*x^2 + x^3)^-1"),
        (7, 6, "(-3 - x)*(x - 2*x^2 + x^3)^-1"),
        (7, 7, "(1 - eps - eps*x - x)*(-x + x^2)^-1"),
    ] {
        matrix[row][column] = Rat::from_expr_algebraic(&parse_expr(entry).unwrap()).unwrap();
    }
    DifferentialEquationSystem::from_matrix(Symbol::new("x"), Symbol::new("eps"), matrix).unwrap()
}

fn decimal(input: &str, precision: BinaryPrecision) -> Real {
    let (a, b) = input.split_once('.').unwrap_or((input, ""));
    let n: BigInt = format!("{a}{b}").parse().unwrap();
    let d = BigInt::from(10).pow(u32::try_from(b.len()).unwrap());
    Real::from_rational(&BigRational::new(n, d), precision).unwrap()
}

// Vacuum normalization with C = 4 Cl₂(π/3) / √3 and ζ₂. Continue the
// exponent-zero mode first, then restart from the stored regular values.
fn kite_seed(system: &DifferentialEquationSystem, precision: BinaryPrecision) -> MpBoundarySeed {
    let rows = [
        ["1", "2", "3"],
        ["1", "2", "3"],
        [
            "0.5",
            "1.5",
            "5.1449340668482264364724151666460251892189499012067984377",
        ],
        [
            "0.5",
            "0.5",
            "2.1449340668482264364724151666460251892189499012067984377",
        ],
        ["1", "2", "3"],
        [
            "1.5",
            "4.5",
            "6.9841391419658116640976565666915843963568954855462156090",
        ],
        [
            "0.5",
            "0.5",
            "-0.6719536193447294453007811444361385345477015048179281303",
        ],
        [
            "0",
            "0",
            "-1.8709267911859618994299282666623904144241546132469859532",
        ],
    ];
    let values = rows.map(|row| {
        MpLaurentSeries::new(
            -2,
            row.map(|s| Complex::from_real(decimal(s, precision)))
                .to_vec(),
        )
        .unwrap()
    });
    let vacuum = MpBoundarySeed::new(Complex::zero(precision), values.to_vec()).unwrap();
    let exponent = MpLaurentSeries::new(0, vec![Complex::zero(precision)]).unwrap();
    let point = Complex::from_real(decimal("0.5", precision));
    let options = EvaluationOptions {
        series_order: 46,
        epsilon_order: 0,
        thresholds: ThresholdPrescription::Upper,
        threads: 1,
        ..EvaluationOptions::default()
    };
    let evaluator = MpIntegralEvaluator::new(system, precision, options).unwrap();
    let (values, _) = evaluator
        .evaluate_frobenius(&vacuum, &exponent, &point)
        .unwrap();
    MpBoundarySeed::new(point, values).unwrap()
}

fn transport(
    system: &DifferentialEquationSystem,
    seed: &MpBoundarySeed,
    series_order: usize,
    epsilon_order: i32,
) -> (Vec<MpLaurentSeries>, Vec<Real>) {
    let precision = seed.precision();
    let options = EvaluationOptions {
        series_order,
        epsilon_order,
        thresholds: ThresholdPrescription::Upper,
        threads: 1,
        ..EvaluationOptions::default()
    };
    let evaluator = MpIntegralEvaluator::new(system, precision, options).unwrap();
    evaluator
        .evaluate(seed, &Complex::from_real(decimal("2", precision)))
        .unwrap()
}

fn lift(seed: &MpBoundarySeed, precision: BinaryPrecision) -> MpBoundarySeed {
    let lift_real = |x: &Real| x.with_precision(precision).unwrap();
    let lift_value =
        |z: &Complex| Complex::new(lift_real(z.real()), lift_real(z.imaginary())).unwrap();
    let values = seed
        .values()
        .iter()
        .map(|series| {
            MpLaurentSeries::new(
                series.min_power(),
                series.coefficients().iter().map(lift_value).collect(),
            )
            .unwrap()
        })
        .collect();
    MpBoundarySeed::new(lift_value(seed.coordinate()), values).unwrap()
}

#[test]
fn upper_kite_transport() {
    let system = kite();
    let precision = BinaryPrecision::new(108).unwrap();
    let seed = kite_seed(&system, precision);
    // Same dyadic seed on both runs: do not conflate boundary uncertainty
    // with the continuation error. Track all 24 coefficients, not just row 0.
    let (values, errors) = transport(&system, &seed, 46, 0);
    let (reference, fine_errors) = transport(
        &system,
        &lift(&seed, BinaryPrecision::new(160).unwrap()),
        72,
        0,
    );
    let endpoint = values[7].coefficient(0);
    for (part, expected) in [
        (endpoint.real(), "-1.02051385402784324890193147752"),
        (endpoint.imaginary(), "-3.87578458503747752193453938339"),
    ] {
        assert!(
            (part.to_rational() - decimal(expected, precision).to_rational()).abs()
                < BigRational::new(1.into(), BigInt::from(10).pow(28))
        );
    }
    for (i, (coarse, fine)) in values.iter().zip(&reference).enumerate() {
        assert!(errors[i].to_f64().unwrap() < 1e-25);
        assert!(fine_errors[i].to_f64().unwrap() < 1e-40);
        for (z, w) in coarse.coefficients().iter().zip(fine.coefficients()) {
            let difference = (z.real().to_rational() - w.real().to_rational()).abs()
                + (z.imaginary().to_rational() - w.imaginary().to_rational()).abs();
            assert!(
                difference + fine_errors[i].to_rational() <= errors[i].to_rational(),
                "master {i}"
            );
        }
    }
}

#[test]
fn two_poles_and_uncertain_boundary_enclose_exact_solution() {
    // y0 is constant, y1 = y0 * integral [30/(x-1)^2 + eps/(x-3)^2]/(1-eps).
    // The primitive changes by -90 + 3/5 eps before the geometric factor.
    let f =
        Rat::from_expr_algebraic(&parse_expr("(30*(x-1)^-2 + eps*(x-3)^-2)*(1-eps)^-1").unwrap())
            .unwrap();
    let system = DifferentialEquationSystem::from_matrix(
        Symbol::new("x"),
        Symbol::new("eps"),
        vec![vec![Rat::zero(); 2], vec![f, Rat::zero()]],
    )
    .unwrap();
    for (bits, order) in [(144, 48), (192, 80)] {
        let precision = BinaryPrecision::new(bits).unwrap();
        let zero = Complex::zero(precision);
        let initial = MpLaurentSeries::new(
            -1,
            vec![Complex::one(precision), zero.clone(), zero.clone()],
        )
        .unwrap();
        let empty = MpLaurentSeries::new(-1, vec![zero; 3]).unwrap();
        let uncertainty = BigRational::new(1.into(), BigInt::from(1) << (bits - 12));
        let seed = MpBoundarySeed::new(
            Complex::from_real(decimal("0.5", precision)),
            vec![initial, empty],
        )
        .unwrap()
        .with_abs_error(Real::from_rational(&uncertainty, precision).unwrap())
        .unwrap();
        let (values, errors) = transport(&system, &seed, order, 1);
        assert!(errors[1].to_f64().unwrap() < 1e-32);
        for (power, numerator) in [(-1, -450), (0, -447), (1, -447)] {
            let z = values[1].coefficient(power);
            for sign in [-1, 1] {
                let exact = BigRational::new(numerator.into(), 5.into())
                    * (BigRational::from_integer(1.into()) + &uncertainty * BigInt::from(sign));
                let error =
                    (z.real().to_rational() - exact).abs() + z.imaginary().to_rational().abs();
                assert!(error <= errors[1].to_rational());
            }
        }
    }
}

#[test]
fn segmented_paths_preserve_independent_component_radii() {
    use symrs_hep::flow::{Complex64, MultiParameterDifferentialEquation, ParameterPath};
    let x = Symbol::new("x");
    let coefficient = Rat::one().div(&Rat::variable(x.clone())).unwrap();
    let system = MultiParameterDifferentialEquation::from_matrices(
        vec![x],
        Symbol::new("eps"),
        vec![vec![vec![Rat::zero(); 2], vec![coefficient, Rat::zero()]]],
    )
    .unwrap();
    let p = BinaryPrecision::new(144).unwrap();
    let boundary =
        [Complex::one(p), Complex::zero(p)].map(|z| MpLaurentSeries::new(0, vec![z]).unwrap());
    let options = EvaluationOptions {
        series_order: 48,
        epsilon_order: 0,
        ..EvaluationOptions::default()
    };
    for legs in [2, 8, 32] {
        let points: Vec<_> = (0..=legs)
            .map(|k| vec![Complex64::from(1.0 + k as f64 / legs as f64)])
            .collect();
        let path =
            ParameterPath::linear(&points, &vec![ThresholdPrescription::Straight; legs]).unwrap();
        let (values, errors) = system
            .evaluate_mp_path(&boundary, &path, p, options)
            .unwrap();
        assert_eq!(values[0].coefficient(0), Complex::one(p));
        assert!(errors[0].is_zero());
        let log_two = decimal(
            "0.693147180559945309417232121458176568075500134360255254120680",
            p,
        );
        let difference = values[1]
            .coefficient(0)
            .real()
            .checked_sub(&log_two)
            .unwrap()
            .abs();
        assert!(difference.compare(&errors[1]).unwrap().is_le());
        assert!(errors[1].to_f64().unwrap() < 1e-40);
    }
}
