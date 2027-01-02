use std::f64::consts::FRAC_2_PI;

use symrs::math::{
    SpecialEvalError, eval_bessel_i_f64, eval_bessel_j_f64, eval_bessel_k_f64, eval_bessel_y_f64,
};

fn assert_relative(actual: f64, expected: f64, n: i32, x: f64) {
    assert!(
        (actual / expected - 1.0).abs() <= 1e-12,
        "({n}, {x}): {actual:e} != {expected:e}"
    );
}

#[test]
fn matches_independent_references_across_regime_boundaries() {
    // mpmath 1.4.1 at 75 decimal digits, rounded to binary64.
    let cases = [
        (
            0,
            0.125,
            [
                0.9960975630419852,
                -1.3896806251438405,
                1.0039100663533544,
                2.20786908674497,
            ],
        ),
        (
            1,
            1.999999999,
            [
                0.576724807821345,
                -0.10703243210482948,
                1.5906368531530621,
                0.13986588200034925,
            ],
        ),
        (
            2,
            2.000000001,
            [
                0.3528340288395285,
                -0.617408103680307,
                0.6889484486004267,
                0.2537597541724302,
            ],
        ),
        (
            3,
            4.0,
            [
                0.43017147387562193,
                -0.182022115953485,
                3.337275778420344,
                0.029884924416755672,
            ],
        ),
        (
            12,
            11.8,
            [
                0.18016951641816129,
                -0.36715875906471507,
                43.83747235726633,
                0.0006774888372305094,
            ],
        ),
        (
            0,
            23.999999999,
            [
                -0.05623027432089735,
                -0.152834028744528,
                2168619086.118428,
                9.608818790640115e-12,
            ],
        ),
        (
            1,
            24.0,
            [
                -0.15403806518312121,
                0.05305977612120217,
                2122947893.2873137,
                9.806998930441144e-12,
            ],
        ),
        (
            5,
            25.0,
            [
                -0.06600799539842299,
                -0.14705799311372267,
                3472466208.7419167,
                5.648592136528414e-12,
            ],
        ),
        (
            100,
            70.0,
            [
                6.198245214164049e-10,
                -7192614.197609867,
                27.017219102595394,
                0.00015161193930722305,
            ],
        ),
        (
            100,
            100.0,
            [
                0.09636667329586156,
                -0.1669214114175765,
                4.641534941616199e21,
                7.617129630494086e-25,
            ],
        ),
        (
            256,
            256.0,
            [
                0.07044591484139548,
                -0.12201787358223086,
                3.650727728285783e57,
                3.782990808903622e-61,
            ],
        ),
        (
            1000,
            997.0,
            [
                0.032762388191944165,
                -0.09970049884517508,
                3.903954996385933e227,
                9.069881734659656e-232,
            ],
        ),
    ];
    let functions = [
        eval_bessel_j_f64,
        eval_bessel_y_f64,
        eval_bessel_i_f64,
        eval_bessel_k_f64,
    ];
    for (n, x, expected) in cases {
        for (eval, expected) in functions.into_iter().zip(expected) {
            assert_relative(eval(n, x).unwrap(), expected, n, x);
        }
    }
    assert!(eval_bessel_j_f64(0, 2.404825557695773).unwrap().abs() < 5e-16);
    assert!(eval_bessel_y_f64(0, 0.8935769662791675).unwrap().abs() < 5e-16);
}

#[test]
fn preserves_values_through_intermediate_growth_and_underflow() {
    assert_relative(
        eval_bessel_j_f64(500, 100.0).unwrap(),
        1.6616492023458117e-287,
        500,
        100.0,
    );
    assert_relative(
        eval_bessel_i_f64(2000, 985.0).unwrap(),
        2.870104075026975e-300,
        2000,
        985.0,
    );
    assert_relative(
        eval_bessel_k_f64(2000, 985.0).unwrap(),
        7.814196496463033e295,
        2000,
        985.0,
    );
    assert_relative(
        eval_bessel_i_f64(0, 713.0).unwrap(),
        6.705128263670996e307,
        0,
        713.0,
    );
    assert_relative(
        eval_bessel_j_f64(10000, 10000.0).unwrap(),
        0.020762165277200786,
        10000,
        10000.0,
    );
    assert_relative(
        eval_bessel_y_f64(10000, 10000.0).unwrap(),
        -0.03596112951561017,
        10000,
        10000.0,
    );
    // mpmath with 400 digits resolves the true phase of the binary64 input.
    assert_relative(
        eval_bessel_j_f64(17, 1e200).unwrap(),
        -7.949547116811557e-101,
        17,
        1e200,
    );
    assert_relative(
        eval_bessel_y_f64(17, 1e200).unwrap(),
        -6.83138254199836e-102,
        17,
        1e200,
    );
    assert_eq!(eval_bessel_k_f64(0, 742.0), Ok(f64::from_bits(1)));
    assert_eq!(eval_bessel_k_f64(0, 745.0), Ok(0.0));
    assert_eq!(eval_bessel_j_f64(2000, 985.0), Ok(0.0));
    let three_subnormal_units = f64::from_bits(3);
    assert_eq!(
        eval_bessel_j_f64(1, three_subnormal_units),
        Ok(f64::from_bits(1))
    );
    assert_eq!(
        eval_bessel_i_f64(1, three_subnormal_units),
        Ok(f64::from_bits(2))
    );
    assert_eq!(
        eval_bessel_i_f64(1, f64::from_bits(1)),
        Ok(f64::from_bits(1))
    );
}

#[test]
fn satisfies_adjacent_order_recurrences_and_wronskians() {
    for (n, x) in [
        (1, 0.75),
        (5, 4.0),
        (12, 11.8),
        (31, 35.0),
        (100, 70.0),
        (250, 250.0),
    ] {
        let coefficient = 2.0 * f64::from(n) / x;
        let [j_prev, j, j_next] = [n - 1, n, n + 1].map(|n| eval_bessel_j_f64(n, x).unwrap());
        let [y_prev, y, y_next] = [n - 1, n, n + 1].map(|n| eval_bessel_y_f64(n, x).unwrap());
        let [i_prev, i, i_next] = [n - 1, n, n + 1].map(|n| eval_bessel_i_f64(n, x).unwrap());
        let [k_prev, k, k_next] = [n - 1, n, n + 1].map(|n| eval_bessel_k_f64(n, x).unwrap());
        assert_relative(j_prev + j_next, coefficient * j, n, x);
        assert_relative(y_prev + y_next, coefficient * y, n, x);
        assert_relative(i_prev - i_next, coefficient * i, n, x);
        assert_relative(k_next - k_prev, coefficient * k, n, x);
        assert_relative(j_next * y - j * y_next, FRAC_2_PI / x, n, x);
        assert_relative(i_next * k + i * k_next, 1.0 / x, n, x);
    }
}

#[test]
fn respects_integer_parities_and_origin_values() {
    for n in [2, 3, 7, 24] {
        let x = 4.25;
        let parity = if n % 2 == 0 { 1.0 } else { -1.0 };
        let j = eval_bessel_j_f64(n, x).unwrap();
        assert_eq!(eval_bessel_j_f64(-n, x), Ok(parity * j));
        assert_eq!(eval_bessel_j_f64(n, -x), Ok(parity * j));
        assert_eq!(eval_bessel_j_f64(-n, -x), Ok(j));
        let y = eval_bessel_y_f64(n, x).unwrap();
        assert_eq!(eval_bessel_y_f64(-n, x), Ok(parity * y));
        let i = eval_bessel_i_f64(n, x).unwrap();
        assert_eq!(eval_bessel_i_f64(-n, x), Ok(i));
        assert_eq!(eval_bessel_i_f64(-n, -x), Ok(parity * i));
        assert_eq!(eval_bessel_k_f64(-n, x), eval_bessel_k_f64(n, x));
    }
    assert_eq!(eval_bessel_j_f64(0, 0.0), Ok(1.0));
    assert_eq!(eval_bessel_i_f64(0, -0.0), Ok(1.0));
    assert_eq!(
        eval_bessel_j_f64(1, -0.0).unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(
        eval_bessel_i_f64(-3, -0.0).unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(eval_bessel_j_f64(i32::MIN, 1.0), Ok(0.0));
    assert_eq!(eval_bessel_i_f64(i32::MIN, 1.0), Ok(0.0));
}

#[test]
fn reports_real_domain_poles_overflow_and_work_limits() {
    use SpecialEvalError::{Domain, NoConvergence, Overflow, Pole};
    for eval in [
        eval_bessel_j_f64,
        eval_bessel_y_f64,
        eval_bessel_i_f64,
        eval_bessel_k_f64,
    ] {
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(eval(0, x), Err(Domain));
        }
    }
    for eval in [eval_bessel_y_f64, eval_bessel_k_f64] {
        assert_eq!(eval(0, -1.0), Err(Domain));
        assert_eq!(eval(0, 0.0), Err(Pole));
        assert_eq!(eval(1, -0.0), Err(Pole));
        assert_eq!(eval(1, f64::from_bits(1)), Err(Overflow));
        assert!(eval(0, f64::from_bits(1)).unwrap().is_finite());
        assert_eq!(eval(i32::MIN, 1.0), Err(Overflow));
    }
    assert_eq!(eval_bessel_i_f64(0, 714.0), Err(Overflow));
    assert_eq!(eval_bessel_i_f64(i32::MIN, f64::MAX), Err(Overflow));
    assert_eq!(eval_bessel_k_f64(i32::MIN, f64::MAX), Ok(0.0));
    assert_eq!(eval_bessel_j_f64(10001, 10001.0), Err(NoConvergence));
    assert_eq!(eval_bessel_y_f64(10001, 10001.0), Err(NoConvergence));
    assert_eq!(eval_bessel_i_f64(12000, 8000.0), Err(NoConvergence));
    assert_eq!(eval_bessel_k_f64(12000, 8000.0), Err(NoConvergence));
}
