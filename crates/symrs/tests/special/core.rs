use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI};

use num_bigint::BigInt;
use rayon::ThreadPoolBuilder;
use symrs::math::{
    BinaryPrecision, HighPrecisionReal, NumericEvaluationError, SpecialEvalError, SpecialFunction,
    erf, eval_digamma_f64, eval_elliptic_e_f64, eval_elliptic_k_f64, eval_gamma_f64,
    eval_lgamma_f64, eval_polygamma_f64, eval_special_batch_f64, eval_zeta_f64, evaluate_real,
    gamma, polylog,
};
use symrs::{Expr, Symbol};

fn relative(actual: f64, expected: f64) -> f64 {
    let error = ((actual - expected) / expected).abs();
    assert!(
        error <= 1e-12,
        "relative error {error:e}: got {actual:.17e}, expected {expected:.17e}"
    );
    error
}

// References evaluated with mpmath at 90 decimal digits and rounded to f64.
#[test]
fn gamma_and_log_abs_gamma_agree_with_references() {
    let reference = [
        (-170.75, -1.295_310_173_883_598e-308, -708.937_458_459_181_6),
        (
            -100.125,
            -4.943_127_693_619_08e-158,
            -362.210_446_425_845_53,
        ),
        (-26.75, -9.333_107_534_219_858e-28, -62.238_814_575_380_99),
        (-3.2, 0.689_056_412_005_979, -0.372_432_136_129_968_67),
        (-0.5, -3.544_907_701_811_032, 1.265_512_123_484_645_4),
        (0.001, 999.423_772_484_595_5, 6.907_178_885_383_853),
        (0.125, 7.533_941_598_797_612, 2.019_418_357_553_796_3),
        (0.5, 1.772_453_850_905_516, 0.572_364_942_924_700_1),
        (
            1.000_000_000_01,
            0.999_999_999_994_227_8,
            -5.772_157_126_523_464e-12,
        ),
        (
            1.999_999_999_99,
            0.999_999_999_995_772_2,
            -4.227_843_700_765_752e-12,
        ),
        (9.25, 69_106.226_895_089_38, 11.143_400_119_951_712),
        (143.125, 5.010_351_769_458_671e+245, 565.744_853_909_637_9),
        (171.3, 3.391_673_609_972_720_7e+307, 708.114_947_038_996_9),
    ];
    let mut max_error: f64 = 0.0;
    for (x, g, log_g) in reference {
        max_error = max_error.max(relative(eval_gamma_f64(x).unwrap(), g));
        max_error = max_error.max(relative(eval_lgamma_f64(x).unwrap(), log_g));
    }
    eprintln!("Gamma/log-Gamma maximum observed relative error: {max_error:.2e}");
}

#[test]
fn gamma_reflection_and_duplication() {
    let g = |x| eval_gamma_f64(x).unwrap();
    for x in [-8.75, -1.25, 0.2, 0.65, 1.08, 20.25] {
        relative(g(x) * g(1.0 - x), PI / (PI * x).sin());
        relative(
            g(x) * g(x + 0.5),
            2.0_f64.powf(1.0 - 2.0 * x) * PI.sqrt() * g(2.0 * x),
        );
    }
}

#[test]
fn polygamma_and_digamma_agree_with_references_and_recurrence() {
    let digamma = [
        (-53.75, 0.852_024_495_577_203_1),
        (-0.995, -199.563_995_785_716_06),
        (-0.51, -0.052_931_736_969_635_93),
        (-0.5, 0.036_489_973_978_576_52),
        (-0.001, 999.421_138_197_891_3),
        (0.03, -33.862_254_420_618_77),
        (0.5, -1.963_510_026_021_423_5),
        (1.46, -0.001_580_561_987_083_452_2),
        (1.5, 0.036_489_973_978_576_52),
        (12.0, 2.442_661_679_975_812),
        (1000000000000000.0, 34.538_776_394_910_684),
    ];
    let polygamma = [
        (1, 0.125, 65.388_133_444_988_03),
        (1, -1.875, 66.978_700_338_412_07),
        (2, -2.125, 1_022.154_143_312_76),
        (2, -3.5, -0.061_556_821_321_027_695),
        (2, -0.49, 1.107_684_539_805_855_2),
        (2, 0.5, -16.828_796_644_234_32),
        (3, 1.0, 6.493_939_402_266_829),
        (4, -4.75, -24_481.582_451_925),
        (6, 3.125, -0.294_164_259_402_629_1),
        (7, 22.0, 3.373_478_324_182_093e-7),
        (15, 12.0, 0.000_009_954_484_752_271_842),
        (16, 16.0, -1.124_758_503_924_543_1e-7),
        (17, 17.0, 4.012_295_811_404_748e-8),
        (32, 100.0, -9.610_710_756_530_362e-31),
        (128, 320.0, -8.012_296_911_734_845e-108),
        (200, 100.0, -9.125_424_691_096_223e-28),
        (10000, 3678.0, -0.632_481_640_880_149_5),
        (100000, 36787.0, -0.300_344_199_134_584_04),
        (1000000, 367879.5, -0.006_217_028_365_779_9),
        (4294967295, 1580030169.0, 0.000_018_221_204_181_776_29),
    ];
    let mut max_error: f64 = 0.0;
    for (x, value) in digamma {
        assert_eq!(eval_polygamma_f64(0, x), eval_digamma_f64(x));
        max_error = max_error.max(relative(eval_digamma_f64(x).unwrap(), value));
    }
    for (order, x, value) in polygamma {
        max_error = max_error.max(relative(eval_polygamma_f64(order, x).unwrap(), value));
    }
    eprintln!("Digamma/PolyGamma maximum observed relative error: {max_error:.2e}");
    relative(eval_polygamma_f64(1, 0.5).unwrap(), PI * PI / 2.0);
    relative(eval_polygamma_f64(1, 1.0).unwrap(), PI * PI / 6.0);
    for x in [-9.2_f64, -1.2, 0.375, 18.25] {
        relative(
            eval_polygamma_f64(2, x + 1.0).unwrap(),
            eval_polygamma_f64(2, x).unwrap() + 2.0 / x.powi(3),
        );
    }
}

#[test]
fn zeta_agrees_with_references_across_the_pole_and_trivial_zeros() {
    let reference = [
        (-240.5, -1.549_632_656_389_565_6e+277),
        (-150.25, 2.887_569_393_607_345e+142),
        (-21.5, -370.301_878_375_478_6),
        (-10.000_01, 1.893_002_354_796_288_2e-7),
        (-2.000_01, 3.044_812_824_239_867e-7),
        (-1.0, -0.083_333_333_333_333_33),
        (-0.5, -0.207_886_224_977_354_57),
        (0.0, -0.5),
        (0.333_333_333_333_333_3, -0.973_360_248_350_782_7),
        (0.999_999_999_999, -1_000_022_122_208.925_7),
        (1.000_000_000_001, 999_911_107_320.847_2),
        (2.0, 1.644_934_066_848_226_4),
        (3.0, 1.202_056_903_159_594_2),
        (9.0, 1.002_008_392_826_082_1),
        (35.0, 1.000_000_000_029_103_8),
        (53.0, 1.000_000_000_000_000_2),
    ];
    let mut max_error: f64 = 0.0;
    for (s, value) in reference {
        max_error = max_error.max(relative(eval_zeta_f64(s).unwrap(), value));
    }
    eprintln!("Zeta maximum observed relative error: {max_error:.2e}");
    for s in [-2.0, -4.0, -30.0, -1e20] {
        assert_eq!(eval_zeta_f64(s), Ok(0.0));
    }
}

#[test]
fn elliptic_agm_agrees_with_references_and_legendre_relation() {
    let reference = [
        (-1e+200, 2.316_448_036_605_244_7e-98, 1e+100),
        (-1e+30, 3.592_507_075_603_057_4e-14, 1000000000000000.0),
        (-100.0, 0.368_219_248_609_141, 10.209_260_919_814_572),
        (-2.0, 1.171_420_084_146_77, 2.184_438_142_746_201),
        (0.1, 1.612_441_348_720_219_4, 1.530_757_636_897_763_1),
        (0.5, 1.854_074_677_301_371_9, 1.350_643_881_047_675_5),
        (0.9, 2.578_092_113_348_173_3, 1.104_774_732_704_073_3),
        (
            0.999_999_999_99,
            14.050_512_331_249_584,
            1.000_000_000_067_752_5,
        ),
    ];
    let k = |m| eval_elliptic_k_f64(m).unwrap();
    let e = |m| eval_elliptic_e_f64(m).unwrap();
    let mut max_error: f64 = 0.0;
    for (m, k_ref, e_ref) in reference {
        max_error = max_error.max(relative(k(m), k_ref));
        max_error = max_error.max(relative(e(m), e_ref));
    }
    eprintln!("Elliptic K/E maximum observed relative error: {max_error:.2e}");
    assert_eq!(k(0.0), FRAC_PI_2);
    assert_eq!(e(0.0), FRAC_PI_2);
    assert_eq!(e(1.0), 1.0);
    for m in [0.02, 0.1, 0.3, 0.5, 0.75, 0.9, 0.98] {
        relative(
            k(m) * e(1.0 - m) + e(m) * k(1.0 - m) - k(m) * k(1.0 - m),
            FRAC_PI_2,
        );
    }
}

#[test]
fn kernels_distinguish_domain_pole_and_overflow() {
    use SpecialEvalError::{Domain, Overflow, Pole};
    assert_eq!(eval_gamma_f64(-1.0), Err(Pole));
    assert_eq!(eval_lgamma_f64(-0.0), Err(Pole));
    assert_eq!(eval_digamma_f64(f64::INFINITY), Err(Domain));
    assert_eq!(eval_polygamma_f64(2, -2.0), Err(Pole));
    assert_eq!(eval_zeta_f64(1.0), Err(Pole));
    assert_eq!(eval_zeta_f64(f64::NAN), Err(Domain));
    assert_eq!(eval_gamma_f64(172.0), Err(Overflow));
    assert_eq!(eval_polygamma_f64(256, -0.5), Err(Overflow));
    assert_eq!(eval_elliptic_k_f64(1.0), Err(Pole));
    assert_eq!(eval_elliptic_e_f64(1.5), Err(Domain));
}

#[test]
fn batch_preserves_alignment_including_errors_across_rayon_pool_sizes() {
    let points: Vec<_> = (0..4096).map(|i| f64::from(i - 2048) / 8.0).collect();
    let function = SpecialFunction::Zeta;
    let expected: Vec<_> = points.iter().map(|&x| function.evaluate(x)).collect();
    assert_eq!(
        eval_special_batch_f64(function, &points[..64]),
        expected[..64]
    );
    assert_eq!(eval_special_batch_f64(function, &[]), []);
    for threads in [1, 4] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        assert_eq!(
            pool.install(|| eval_special_batch_f64(function, &points)),
            expected
        );
    }
}

#[test]
fn expression_dispatch_accepts_real_heads_and_preserves_exact_guards() {
    let x = Expr::symbol("x");
    let half = Expr::rational(1, 2).unwrap();
    let precision = BinaryPrecision::new(53).unwrap();
    let binding = |value| {
        BTreeMap::from([(
            Symbol::new("x"),
            HighPrecisionReal::from_f64(value, precision).unwrap(),
        )])
    };
    let at = |expr: Expr, value| {
        evaluate_real(&expr, &binding(value), precision)
            .unwrap()
            .to_f64()
            .unwrap()
    };
    relative(at(gamma(&x).unwrap(), 0.5), PI.sqrt());
    relative(at(erf(x.clone()), 0.5), 0.520_499_877_813_046_5);
    relative(
        at(Expr::apply("BesselJ", [Expr::integer(2), x.clone()]), 4.0),
        0.364_128_145_852_072_8,
    );
    relative(
        at(Expr::apply("EllipticE", [half]), 0.0),
        1.350_643_881_047_675_5,
    );
    relative(
        at(Expr::apply("PolyGamma", [Expr::integer(1), x.clone()]), 0.5),
        PI * PI / 2.0,
    );
    relative(
        at(Expr::apply("sin", [erf(x.clone())]), 0.5),
        0.520_499_877_813_046_5_f64.sin(),
    );
    let li2 = polylog(2, x.clone()).unwrap();
    relative(at(li2.clone(), 0.5), 0.582_240_526_465_012_5);
    assert!(matches!(
        evaluate_real(&li2, &binding(-1.5), precision),
        Err(NumericEvaluationError::DomainViolation(_))
    ));
    assert!(matches!(
        evaluate_real(&gamma(&x).unwrap(), &binding(-2.0), precision),
        Err(NumericEvaluationError::DomainViolation(_))
    ));
    let raw_gamma = Expr::apply("gamma", [Expr::integer(-2)]);
    assert!(matches!(
        evaluate_real(&raw_gamma, &binding(0.0), precision),
        Err(NumericEvaluationError::SpecialFunction {
            source: SpecialEvalError::Pole,
            ..
        })
    ));
    let nonintegral_order = Expr::apply("PolyGamma", [Expr::rational(3, 2).unwrap(), x]);
    assert!(matches!(
        evaluate_real(&nonintegral_order, &binding(0.5), precision),
        Err(NumericEvaluationError::SpecialFunction {
            source: SpecialEvalError::Domain,
            ..
        })
    ));
    let malformed = Expr::apply("BesselY", [Expr::integer(1)]);
    assert!(matches!(
        evaluate_real(&malformed, &binding(0.5), precision),
        Err(NumericEvaluationError::FunctionArity {
            expected: 2,
            actual: 1,
            ..
        })
    ));
}

#[test]
fn expression_dispatch_covers_unary_special_heads_and_exact_boundaries() {
    let precision = BinaryPrecision::new(53).unwrap();
    let at = |name, args| evaluate_real(&Expr::apply(name, args), &BTreeMap::new(), precision);
    for (name, function) in [
        ("lgamma", SpecialFunction::LogAbsGamma),
        ("digamma", SpecialFunction::Digamma),
        ("trigamma", SpecialFunction::PolyGamma(1)),
        ("zeta", SpecialFunction::Zeta),
        ("Erfi", SpecialFunction::Erfi),
        ("Erfc", SpecialFunction::Erfc),
        ("EllipticK", SpecialFunction::EllipticK),
        ("ExpIntegralEi", SpecialFunction::ExpIntegralEi),
        ("SinIntegral", SpecialFunction::SinIntegral),
        ("CosIntegral", SpecialFunction::CosIntegral),
        ("FresnelS", SpecialFunction::FresnelS),
        ("FresnelC", SpecialFunction::FresnelC),
        ("Li2", SpecialFunction::Dilog),
    ] {
        let value = at(name, [Expr::rational(3, 4).unwrap()]).unwrap();
        relative(value.to_f64().unwrap(), function.evaluate(0.75).unwrap());
    }
    let denominator: BigInt = BigInt::from(1_u32) << 80;
    let beyond_one = Expr::rational(&denominator + 1, denominator).unwrap();
    for name in ["EllipticK", "EllipticE", "Li2"] {
        assert!(matches!(
            at(name, [beyond_one.clone()]),
            Err(NumericEvaluationError::SpecialFunction {
                source: SpecialEvalError::Domain,
                ..
            })
        ));
    }
}

#[test]
fn binary64_special_heads_do_not_silently_downgrade_precision() {
    let precision = BinaryPrecision::new(128).unwrap();
    let binary64_only = Expr::apply("FresnelS", [Expr::integer(1)]);
    assert!(matches!(
        evaluate_real(&binary64_only, &BTreeMap::new(), precision),
        Err(NumericEvaluationError::SpecialFunctionPrecision { requested: 128, .. })
    ));
    let erf2 = Expr::apply("Erf", [Expr::integer(2)]);
    let erf2_val = evaluate_real(&erf2, &BTreeMap::new(), precision).unwrap();
    assert_eq!(erf2_val.precision(), precision);
    relative(erf2_val.to_f64().unwrap(), 0.995_322_265_018_952_7);
    let pi = Expr::apply("Pi", []);
    let observed = evaluate_real(&pi, &BTreeMap::new(), precision).unwrap();
    assert_eq!(observed.precision(), precision);
    assert_eq!(observed.to_f64(), Some(PI));
    let exact_trigamma = symrs::math::polygamma(1, Expr::integer(1)).unwrap();
    let value = evaluate_real(&exact_trigamma, &BTreeMap::new(), precision).unwrap();
    relative(value.to_f64().unwrap(), PI * PI / 6.0);
}
