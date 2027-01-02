use symrs::math::{
    SpecialEvalError, eval_cos_integral_f64, eval_dilog_f64, eval_erf_f64, eval_erfc_f64,
    eval_erfi_f64, eval_exp_integral_ei_f64, eval_fresnel_c_f64, eval_fresnel_s_f64,
    eval_sin_integral_f64,
};

use std::f64::consts::PI;

type Kernel = fn(f64) -> Result<f64, SpecialEvalError>;

fn reference_values(name: &str, kernel: Kernel, cases: &[(f64, f64)]) {
    for &(x, expected) in cases {
        let actual = kernel(x).unwrap();
        let relative = ((actual - expected) / expected).abs();
        assert!(relative <= 1e-12, "{name}({x}): {actual:e} != {expected:e}");
    }
}

// References from 90-digit mpmath, evaluated at the exact binary64 inputs.
#[test]
fn gaussian_integrals_match_reference_values_across_regimes() {
    reference_values(
        "erf",
        eval_erf_f64,
        &[
            (0.125, 0.140_316_204_801_333_8),
            (1.0, 0.842_700_792_949_714_9),
            (1.000_001, 0.842_701_208_056_797_2),
            (-2.0, -0.995_322_265_018_952_7),
            (5.0, 0.999_999_999_998_462_6),
        ],
    );
    reference_values(
        "erfc",
        eval_erfc_f64,
        &[
            (0.5, 0.479_500_122_186_953_5),
            (1.0, 0.157_299_207_050_285_13),
            (1.000_001, 0.157_298_791_943_202_84),
            (2.0, 0.004_677_734_981_047_266),
            (8.0, 1.122_429_717_298_292_6e-29),
            (15.123, 1.759_816_049_965_864_8e-101),
            (26.0, 5.663_192_408_856_143e-296),
        ],
    );
    reference_values(
        "erfi",
        eval_erfi_f64,
        &[
            (0.125, 0.141_785_474_130_265_38),
            (2.0, 18.564_802_414_575_553),
            (7.999_999, 4.432_379_390_441_905_6e26),
            (8.0, 4.432_449_746_002_335e26),
            (26.7, 8.499_867_261_268_985e307),
        ],
    );
}

#[test]
fn real_exponential_integral_matches_reference_values() {
    reference_values(
        "Ei",
        eval_exp_integral_ei_f64,
        &[
            (-50.0, -3.783_264_029_550_459e-24),
            (-10.0, -4.156_968_929_685_325e-6),
            (-1.0, -0.219_383_934_395_520_29),
            (-0.999_999, -0.219_384_302_275_329_35),
            (0.125, -1.373_208_524_942_983_3),
            (0.372_507_410_781_366_6, -5.119_698_936_555_685e-17),
            (0.372_507_410_781_366_7, 1.650_864_314_689_701_2e-16),
            (0.5, 0.454_219_904_863_173_6),
            (5.0, 40.185_275_355_803_18),
            (39.999_999, 6_039_712_378_982_454.0),
            (40.0, 6_039_718_263_611_242.0),
            (716.0, 1.260_502_910_604_089_3e308),
        ],
    );
}

#[test]
fn sine_and_cosine_integrals_match_reference_values() {
    reference_values(
        "Si",
        eval_sin_integral_f64,
        &[
            (0.125, 0.124_891_543_904_672_25),
            (3.999_999, 1.758_203_328_149_618_8),
            (4.0, 1.758_203_138_949_053_1),
            (10.0, 1.658_347_594_218_874_1),
            (100.0, 1.562_225_466_889_056_3),
            (10_000.0, 1.570_891_545_385_962),
        ],
    );
    reference_values(
        "Ci",
        eval_cos_integral_f64,
        &[
            (0.125, -1.506_129_584_529_639_6),
            (3.999_999, -0.140_981_534_475_910_14),
            (4.0, -0.140_981_697_886_930_4),
            (10.0, -0.045_456_433_004_455_37),
            (100.0, -0.005_148_825_142_610_492),
            (10_000.0, -3.055_191_672_448_521_5e-5),
        ],
    );
    // Relative error is ill-conditioned near Ci zeros: bound absolute error there.
    let ci_near_zero = eval_cos_integral_f64(0.616_505_485_620_716_2).unwrap();
    assert!((ci_near_zero - (-9.121_512_798_937_272e-17)).abs() <= 4.0 * f64::EPSILON);
}

#[test]
fn fresnel_integrals_match_references_and_preserve_large_phase() {
    reference_values(
        "S",
        eval_fresnel_s_f64,
        &[
            (0.125, 0.001_022_609_856_621_743),
            (1.0, 0.438_259_147_390_354_76),
            (1.499_999, 0.697_505_342_763_348_5),
            (1.5, 0.697_504_960_082_093_1),
            (3.0, 0.496_312_998_967_375),
            (10.0, 0.468_169_978_584_882_24),
        ],
    );
    reference_values(
        "C",
        eval_fresnel_c_f64,
        &[
            (0.125, 0.124_992_470_299_411_1),
            (1.0, 0.779_893_400_376_822_9),
            (1.499_999, 0.445_262_099_920_255_6),
            (1.5, 0.445_261_176_039_821_5),
            (3.0, 0.605_720_789_297_685_6),
            (10.0, 0.499_898_694_205_515_75),
        ],
    );
    for (x, expected_s, expected_c) in [
        (
            12_345.678_9,
            0.499_981_714_114_563_1_f64,
            0.499_981_823_237_588_44_f64,
        ),
        (
            1_234_567.890_123,
            0.500_000_096_583_155_3,
            0.499_999_760_942_425_54,
        ),
        (1_073_741_824.0, 0.499_999_999_703_550_8, 0.5),
        (
            1_099_511_627_776.125,
            0.499_999_999_999_710_56,
            0.500_000_000_000_007_1,
        ),
    ] {
        let s = eval_fresnel_s_f64(x).unwrap();
        let c = eval_fresnel_c_f64(x).unwrap();
        assert!(
            s.to_bits().abs_diff(expected_s.to_bits()) <= 2,
            "S({x}) = {s}"
        );
        assert!(
            c.to_bits().abs_diff(expected_c.to_bits()) <= 2,
            "C({x}) = {c}"
        );
    }
}

#[test]
fn dilogarithm_matches_real_branch_references() {
    reference_values(
        "Li₂",
        eval_dilog_f64,
        &[
            (-1e300, -238_587.059_905_594_77),
            (-2.0, -1.436_746_366_883_680_8),
            (-1.0, -0.822_467_033_424_113_2),
            (-0.125, -0.121_296_628_722_726_48),
            (0.125, 0.129_139_860_109_953_4),
            (0.5, 0.582_240_526_465_012_5),
            (0.99, 1.588_625_448_076_375_3),
            (0.999_999_999_999_999_9, 1.644_934_066_848_222_2),
            (1.0, 1.644_934_066_848_226_4),
        ],
    );
}

#[test]
fn parity_complement_and_reflection_identities_hold() {
    let odd: [Kernel; 5] = [
        eval_erf_f64,
        eval_erfi_f64,
        eval_fresnel_c_f64,
        eval_fresnel_s_f64,
        eval_sin_integral_f64,
    ];
    for f in odd {
        assert_eq!(f(-0.0).unwrap().to_bits(), (-0.0_f64).to_bits());
        for x in [0.125, 0.75, 4.0, 8.0] {
            assert!((f(-x).unwrap() + f(x).unwrap()).abs() <= f64::EPSILON);
        }
    }
    for x in [-8.0, -1.125, -0.125, 0.0, 0.125, 1.125, 8.0] {
        let erf = eval_erf_f64(x).unwrap();
        let erfc = eval_erfc_f64(x).unwrap();
        assert!((erf + erfc - 1.0).abs() <= 2.0 * f64::EPSILON);
    }
    for x in [0.001_f64, 0.3, 0.5, 0.75, 0.999] {
        let li = eval_dilog_f64(x).unwrap() + eval_dilog_f64(1.0 - x).unwrap();
        let expected = PI * PI / 6.0 - x.ln() * (-x).ln_1p();
        assert!((li - expected).abs() <= 8.0 * f64::EPSILON);
    }
}

#[test]
fn poles_domain_errors_overflow_and_finite_limits_are_distinct() {
    let kernels: [Kernel; 9] = [
        eval_erf_f64,
        eval_erfc_f64,
        eval_erfi_f64,
        eval_exp_integral_ei_f64,
        eval_sin_integral_f64,
        eval_cos_integral_f64,
        eval_fresnel_s_f64,
        eval_fresnel_c_f64,
        eval_dilog_f64,
    ];
    for f in kernels {
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(f(x), Err(SpecialEvalError::Domain)));
        }
    }
    for x in [0.0, -0.0] {
        assert!(matches!(
            eval_exp_integral_ei_f64(x),
            Err(SpecialEvalError::Pole)
        ));
        assert!(matches!(
            eval_cos_integral_f64(x),
            Err(SpecialEvalError::Pole)
        ));
    }
    assert!(matches!(
        eval_cos_integral_f64(-1.0),
        Err(SpecialEvalError::Domain)
    ));
    assert!(matches!(
        eval_dilog_f64(1.000_000_000_000_000_2),
        Err(SpecialEvalError::Domain)
    ));
    for x in [-27.0, -26.72, 26.72, 27.0, f64::MAX] {
        assert!(matches!(eval_erfi_f64(x), Err(SpecialEvalError::Overflow)));
    }
    for x in [717.0, 720.0, f64::MAX] {
        assert!(matches!(
            eval_exp_integral_ei_f64(x),
            Err(SpecialEvalError::Overflow)
        ));
    }
    let erfc_tail = eval_erfc_f64(27.0).unwrap();
    assert!(erfc_tail.is_subnormal());
    assert!(erfc_tail.to_bits().abs_diff(5.237_05e-319_f64.to_bits()) <= 1);
    assert_eq!(eval_erfc_f64(28.0).unwrap().to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        eval_exp_integral_ei_f64(-f64::MAX).unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(
        eval_fresnel_s_f64(f64::MAX).unwrap().to_bits(),
        0.5_f64.to_bits()
    );
    assert_eq!(
        eval_fresnel_c_f64(-f64::MAX).unwrap().to_bits(),
        (-0.5_f64).to_bits()
    );
}
