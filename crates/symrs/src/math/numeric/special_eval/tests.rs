use super::{SpecialEvalError, eval_exp_integral_e_f64, eval_product_log_f64};

#[test]
fn product_log_resolves_the_branch_point_and_avoids_overflow() {
    let below_branch = -0.367_879_441_171_442_33_f64;
    assert_eq!(
        eval_product_log_f64(below_branch),
        Err(SpecialEvalError::Domain)
    );
    assert_eq!(
        eval_product_log_f64(f64::INFINITY),
        Err(SpecialEvalError::Domain)
    );
    assert_eq!(
        eval_product_log_f64(-0.0).unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(
        eval_product_log_f64(f64::from_bits(1)).unwrap().to_bits(),
        1
    );

    // Reference values use exact binary64 inputs and 90-digit mpmath evaluation.
    for (x, expected) in [
        (below_branch.next_up(), -0.999_999_984_695_745_9),
        (-0.36787, -0.992_852_729_821_527_7),
        (-0.25, -0.357_402_956_181_388_9),
        (1.0, 0.567_143_290_409_783_8),
        (1e100, 224.843_106_445_118_5),
        (f64::MAX, 703.227_033_104_770_2),
    ] {
        let value = eval_product_log_f64(x).unwrap();
        assert!(
            (value / expected - 1.0).abs() <= 4.0 * f64::EPSILON,
            "W({x})={value}"
        );
    }
}

#[test]
fn product_log_stays_on_the_principal_branch_throughout_the_iteration_ranges() {
    let start = (-0.367_879_441_171_442_33_f64).next_up();
    for i in 0..=4096 {
        let x = start + (1.0 - start) * (f64::from(i) / 4096.0);
        let w = eval_product_log_f64(x).unwrap_or_else(|err| panic!("W({x}): {err}"));
        assert!(w >= -1.0, "W({x})={w}");
        assert!(
            (w * w.exp() / x - 1.0).abs() <= 8.0 * f64::EPSILON,
            "W({x})={w}"
        );
    }
}

#[test]
fn exponential_integral_is_accurate_across_order_and_argument_regimes() {
    // 90-digit mpmath expint; at the maximum order, use quadrature after
    // substituting t = exp(s/(n-1)) in the defining integral.
    for (order, x, expected) in [
        (0, 3.0, 0.016_595_689_455_954_65),
        (1, 1e-300, 690.198_312_233_312_2),
        (1, 0.5, 0.559_773_594_776_160_8),
        (1, 1.0, 0.219_383_934_395_520_29),
        (1, 10.0, 4.156_968_929_685_325e-6),
        (2, 0.5, 0.326_643_862_324_553),
        (15, 0.999, 0.024_436_446_457_150_023),
        (16, 1e-30, 0.066_666_666_666_666_67),
        (16, 0.999, 0.022_922_366_306_864_67),
        (100, 0.125, 0.008_902_754_721_747_855),
        (u32::MAX, 0.5, 1.412_189_239_460_187_4e-10),
    ] {
        let value = eval_exp_integral_e_f64(order, x).unwrap();
        assert!(
            (value / expected - 1.0).abs() <= 8.0 * f64::EPSILON,
            "E_{order}({x})={value}"
        );
    }
    assert_eq!(eval_exp_integral_e_f64(1, 735.0).unwrap().to_bits(), 17);
    assert_eq!(eval_exp_integral_e_f64(1, f64::MAX).unwrap().to_bits(), 0);
}

#[test]
fn exponential_integral_distinguishes_domain_pole_and_overflow() {
    assert_eq!(eval_exp_integral_e_f64(0, 0.0), Err(SpecialEvalError::Pole));
    assert_eq!(
        eval_exp_integral_e_f64(1, -0.0),
        Err(SpecialEvalError::Pole)
    );
    assert_eq!(eval_exp_integral_e_f64(3, 0.0), Ok(0.5));
    assert_eq!(
        eval_exp_integral_e_f64(1, f64::NAN),
        Err(SpecialEvalError::Domain)
    );
    assert_eq!(
        eval_exp_integral_e_f64(2, -1.0),
        Err(SpecialEvalError::Domain)
    );
    assert_eq!(
        eval_exp_integral_e_f64(0, f64::from_bits(1)),
        Err(SpecialEvalError::Overflow)
    );
}
