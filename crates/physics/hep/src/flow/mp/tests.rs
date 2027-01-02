//! End-to-end enclosures for matrix Laurent transport and singular matching.

use num_rational::BigRational;
use symrs::io::parse_expr;
use symrs_algebra::RationalFunction as Rat;
use symrs_algebra::ball::{ComplexBall, RealBall};
use symrs_core::Symbol;

use super::*;
use crate::flow::ThresholdPrescription;

fn evaluator(size: usize, entries: &[(usize, usize, &str)]) -> MpIntegralEvaluator {
    with_thresholds(size, entries, ThresholdPrescription::Straight)
}

fn with_thresholds(
    size: usize,
    entries: &[(usize, usize, &str)],
    thresholds: ThresholdPrescription,
) -> MpIntegralEvaluator {
    let mut matrix = vec![vec![Rat::zero(); size]; size];
    for &(i, j, entry) in entries {
        matrix[i][j] = Rat::from_expr_algebraic(&parse_expr(entry).unwrap()).unwrap();
    }
    let system =
        DifferentialEquationSystem::from_matrix(Symbol::new("x"), Symbol::new("eps"), matrix)
            .unwrap();
    let options = EvaluationOptions {
        epsilon_order: 2,
        series_order: 42,
        thresholds,
        ..EvaluationOptions::default()
    };
    MpIntegralEvaluator::new(&system, BinaryPrecision::new(96).unwrap(), options).unwrap()
}

fn point(x: f64) -> Complex {
    Complex::from_real(Real::from_f64(x, BinaryPrecision::new(96).unwrap()).unwrap())
}

fn scalar(x: i64) -> BigRational {
    BigRational::from_integer(x.into())
}

fn tight(value: &ComplexBall) {
    let tolerance = BigRational::new(1.into(), 1.into()) / (num_bigint::BigInt::from(1) << 72usize);
    assert!(
        value.real().width() < tolerance && value.imaginary().width() < tolerance,
        "{value:?}"
    );
}

#[test]
fn regular_transition_composes_uncertain_matrix_jets() {
    let e = evaluator(2, &[(0, 1, "eps")]);
    let mut initial = e.fundamental_matrix(&point(0.), &point(1.)).unwrap();
    assert!(initial[1][0][1].contains(&scalar(1), &scalar(0)));
    initial[1][1][0] =
        ComplexBall::from_real(RealBall::from_bounds(scalar(2), scalar(3), e.precision()).unwrap());
    let out = e.evaluate_matrix(&initial, &point(1.), &point(3.)).unwrap();
    assert!(out[1][0][1].contains(&scalar(3), &scalar(0)));
    for bound in [4, 6] {
        assert!(out[2][0][0].contains(&scalar(bound), &scalar(0)));
    }
    tight(&out[2][1][1]);
    assert!(
        e.evaluate_matrix(&initial[..1], &point(1.), &point(3.))
            .is_err()
    );
    initial[1][1].pop();
    assert!(e.evaluate_matrix(&initial, &point(1.), &point(3.)).is_err());
}

#[test]
fn noncommuting_gauge_encloses_entire_singular_germ() {
    // H = I + x/(1-x) E21, R = E12/(1-eps). H exp(R log x)
    // has infinitely many Taylor coefficients and is not exp(R log x) H.
    let e = evaluator(
        2,
        &[
            (0, 0, "-1*((1-x)*(1-eps))^-1"),
            (0, 1, "(x*(1-eps))^-1"),
            (1, 0, "(1-eps-x)*((1-x)^2*(1-eps))^-1"),
            (1, 1, "((1-x)*(1-eps))^-1"),
        ],
    );
    let out = e
        .evaluate_frobenius_matrix(&point(0.), &point(0.5), LogBranch::default())
        .unwrap();
    let log = RealBall::from_rational(&scalar(2), BinaryPrecision::new(160).unwrap())
        .ln()
        .unwrap()
        .neg();
    for (p, block) in out.iter().enumerate() {
        for (i, row) in block.iter().enumerate() {
            assert!(row[0].contains(&scalar(i64::from(p == 0)), &scalar(0)));
            let shift =
                RealBall::from_rational(&scalar(i64::from(i == 1 && p == 0)), log.precision());
            assert!(row[1].real().encloses(&log.add(&shift)));
            assert!(row[1].imaginary().contains_zero());
            tight(&row[0]);
            tight(&row[1]);
        }
    }
}

#[test]
fn connection_matches_at_ordinary_points_and_uses_upper_cut() {
    let e = evaluator(1, &[(0, 0, "eps*x^-1+eps*(x-1)^-1")]);
    let pi = RealBall::pi(BinaryPrecision::new(160).unwrap()).unwrap();
    for matching in [0.25, 0.5] {
        let connection = e
            .connection_matrix(&point(0.), &point(1.), &point(matching))
            .unwrap();
        assert!(connection[0][0][0].contains(&scalar(1), &scalar(0)));
        assert!(connection[1][0][0].imaginary().encloses(&pi.neg()));
        let quadratic = pi
            .mul(&pi)
            .div(&RealBall::from_rational(&scalar(-2), pi.precision()))
            .unwrap();
        assert!(connection[2][0][0].real().encloses(&quadratic));
        for value in connection.iter().flatten().flatten() {
            tight(value);
        }
    }
    let lower = e
        .evaluate_frobenius_matrix(&point(1.), &point(0.5), LogBranch::new(-1))
        .unwrap();
    assert!(lower[1][0][0].imaginary().encloses(&pi.neg()));
}

#[test]
fn degree_three_resonance_generates_jordan_logs_on_the_selected_sheet() {
    // y0 = 1, y1 = x^3 log(x), y2 = x^3 log(x)^2/2.
    let e = evaluator(
        3,
        &[
            (1, 0, "x^2"),
            (1, 1, "3*x^-1"),
            (2, 1, "x^-1"),
            (2, 2, "3*x^-1"),
        ],
    );
    let pi = RealBall::pi(BinaryPrecision::new(160).unwrap()).unwrap();
    let frame = e
        .evaluate_frobenius_matrix(&point(0.), &point(-1.), LogBranch::new(-1))
        .unwrap();
    assert!(frame[0][1][0].imaginary().encloses(&pi));
    assert!(
        frame[0][2][0].real().encloses(
            &pi.mul(&pi)
                .div(&RealBall::from_rational(&scalar(2), pi.precision()))
                .unwrap()
        )
    );
    assert!(frame[0][2][1].imaginary().encloses(&pi));
    for entry in frame.iter().flatten().flatten() {
        tight(entry);
    }
}

#[test]
fn degree_three_resonance_respects_a_dense_change_of_basis() {
    // Conjugate diag(0,3/x) + x² E21 by [[1,1],[1,-1]]. The log coefficient
    // lies in a non-coordinate kernel of 3 - ad(R).
    let e = evaluator(
        2,
        &[
            (0, 0, "(3*x^-1+x^2)*2^-1"),
            (0, 1, "(-3*x^-1+x^2)*2^-1"),
            (1, 0, "(-3*x^-1-x^2)*2^-1"),
            (1, 1, "(3*x^-1-x^2)*2^-1"),
        ],
    );
    let frame = e
        .evaluate_frobenius_matrix(&point(0.), &point(0.5), LogBranch::default())
        .unwrap();
    let bits = BinaryPrecision::new(160).unwrap();
    let integer = |n| RealBall::from_rational(&scalar(n), bits);
    let log = integer(2).ln().unwrap().neg();
    for (i, row) in frame[0].iter().enumerate() {
        for (j, entry) in row.iter().enumerate() {
            let constant = integer(if i == j { 9 } else { 7 });
            let signed = if i == 0 { log.clone() } else { log.neg() };
            let expected = constant.add(&signed).div(&integer(16)).unwrap();
            assert!(entry.real().encloses(&expected));
            assert!(entry.imaginary().contains_zero());
            tight(entry);
        }
    }
}

#[test]
fn resonant_frame_propagates_log_derivatives_and_regulator_orders() {
    // y1 = x^3 (exp(eps log x)-1) / (eps (1-x)) for unit first seed.
    let e = evaluator(
        2,
        &[(1, 0, "x^2*(1-x)^-1"), (1, 1, "(3+eps)*x^-1+(1-x)^-1")],
    );
    let frame = e
        .evaluate_frobenius_matrix(&point(0.), &point(0.5), LogBranch::default())
        .unwrap();
    let bits = BinaryPrecision::new(160).unwrap();
    let log = RealBall::from_rational(&scalar(2), bits)
        .ln()
        .unwrap()
        .neg();
    let mut expected = RealBall::from_rational(&(scalar(1) / scalar(4)), bits);
    for (p, block) in frame.iter().enumerate() {
        expected = expected
            .mul(&log)
            .div(&RealBall::from_rational(&scalar(p as i64 + 1), bits))
            .unwrap();
        assert!(block[1][0].real().encloses(&expected));
        tight(&block[1][0]);
    }
}

#[test]
fn unobstructed_integer_shift_uses_zero_free_constant() {
    let e = evaluator(2, &[(0, 0, "x^-1")]);
    let frame = e
        .evaluate_frobenius_matrix(&point(0.), &point(1.), LogBranch::default())
        .unwrap();
    assert!(frame[0][0][0].contains(&scalar(1), &scalar(0)));
    assert!(frame[0][0][1].contains(&scalar(0), &scalar(0)));
}

#[test]
fn cannot_certify_irregularity_or_a_moving_pole() {
    for entry in ["x^-2", "(x+eps)^-1"] {
        let e = evaluator(2, &[(0, 0, entry)]);
        assert!(
            e.evaluate_frobenius_matrix(&point(0.), &point(1.), LogBranch::default())
                .is_err()
        );
    }
    let e = evaluator(1, &[(0, 0, "(3*x-1)^-1")]);
    let q = Real::from_rational(&(scalar(1) / scalar(3)), e.precision()).unwrap();
    assert!(
        e.evaluate_frobenius_matrix(&Complex::from_real(q), &point(1.), LogBranch::default())
            .is_err()
    );
}

#[test]
fn upper_detour_and_nonnilpotent_frame_select_the_same_sheet() {
    let entries = [(0, 0, "1/2*x^-1"), (0, 1, "x^-1"), (1, 1, "1/2*x^-1")];
    let e = evaluator(2, &entries);
    assert!(e.fundamental_matrix(&point(1.), &point(-1.)).is_err());
    let frame = e
        .evaluate_frobenius_matrix(&point(0.), &point(-1.), LogBranch::default())
        .unwrap();
    let principal = &frame[0];
    let pi = RealBall::pi(BinaryPrecision::new(160).unwrap()).unwrap();
    assert!(principal[0][0].contains(&scalar(0), &scalar(1)));
    assert!(principal[0][1].real().encloses(&pi.neg()));
    let e = with_thresholds(2, &entries, ThresholdPrescription::Upper);
    let upper = e.fundamental_matrix(&point(1.), &point(-1.)).unwrap();
    for (a, b) in upper
        .iter()
        .flatten()
        .flatten()
        .zip(frame.iter().flatten().flatten())
    {
        tight(a);
        tight(b);
        assert!(a.overlaps(b));
    }
}

#[test]
fn scalar_residue_offsets_do_not_limit_the_commutator_tail() {
    let e = evaluator(2, &[(0, 0, "100*x^-1"), (1, 1, "100*x^-1"), (0, 1, "1")]);
    let frame = e
        .evaluate_frobenius_matrix(&point(0.), &point(1.), LogBranch::default())
        .unwrap();
    assert!(frame[0][0][1].contains(&scalar(1), &scalar(0)));
    tight(&frame[0][0][1]);
}

#[test]
fn eight_master_kite_matches_at_a_regular_point() {
    // Rational frame ordered as three tadpole/bubble, two logarithmic,
    // two sunrise and one kite modes. The residue at x=1 has R₀² ≠ 0.
    let e = evaluator(
        8,
        &[
            (1, 0, "eps*(x*(x-1))^-1"),
            (1, 1, "eps*(x^-1-2*(x-1)^-1)"),
            (2, 1, "2*eps*(x*(x-1))^-1"),
            (2, 2, "2*eps*(x^-1-2*(x-1)^-1)"),
            (3, 4, "x^-1"),
            (4, 3, "-2*eps^2*(x-1)^-1"),
            (4, 4, "eps*(x^-1-4*(x-1)^-1)"),
            (5, 6, "(x*(x-1)*(x-9))^-1"),
            (6, 0, "6*eps^2"),
            (6, 5, "3-x-eps*(3*x-5)-2*eps^2*(x+1)"),
            (6, 6, "-eps*(3*x^2-10*x-9)*(x*(x-1)*(x-9))^-1"),
            (7, 0, "-1/2*(x-2)*(x*(x-1))^-1"),
            (7, 1, "2*x^-1"),
            (7, 2, "-x^-1"),
            (7, 3, "(x-1)^-1"),
            (7, 5, "1/6*(x-9)*(x-1)^-1"),
            (7, 7, "eps*(x^-1-2*(x-1)^-1)"),
        ],
    );
    let c = e
        .connection_matrix(&point(0.), &point(1.), &point(0.5))
        .unwrap();
    for entry in c.iter().flatten().flatten() {
        tight(entry);
    }
    let pi = RealBall::pi(BinaryPrecision::new(160).unwrap()).unwrap();
    let zeta2 = pi
        .mul(&pi)
        .div(&RealBall::from_rational(&scalar(6), pi.precision()))
        .unwrap();
    assert!(c[0][7][3].imaginary().encloses(&pi.neg()));
    assert!(c[0][7][4].real().encloses(&zeta2));
    assert!(c[0][5][5].imaginary().is_strictly_positive());
    for (i, row) in c[0].iter().take(5).enumerate() {
        for (j, value) in row.iter().take(5).enumerate() {
            assert!(value.contains(&scalar(i64::from(i == j)), &scalar(0)));
        }
    }
}

fn rational(n: i64, d: i64) -> GaussianRational {
    GaussianRational::from_rational(BigRational::new(n.into(), d.into())).unwrap()
}

#[test]
fn rational_pole_and_endpoint_remain_exact_beyond_the_working_grid() {
    // H = I + 2^64 z E12 and R = eps E12. Rounding z to the working
    // grid would change the off-diagonal by much more than the output ulp.
    let e = evaluator(2, &[(0, 1, "2^64 + 36*eps*(36*x-1)^-1")]);
    let start = rational(1, 36);
    let end = rational(1, 10);
    let jet = e
        .evaluate_frobenius_matrix_exact(&start, &end, LogBranch::default())
        .unwrap();
    let delta = scalar(13) / scalar(180);
    let expected = &delta * (num_bigint::BigInt::from(1) << 64usize);
    assert!(jet[0][0][1].contains(&expected, &scalar(0)));
    assert!(jet[0][0][1].real().width() < scalar(2).pow(-86));
    let log = RealBall::from_rational(&delta, BinaryPrecision::new(160).unwrap())
        .ln()
        .unwrap();
    assert!(jet[1][0][1].real().encloses(&log));
    // Both rationals round to the pole on the planning grid; the latter
    // also rounds to zero on the finer coefficient grid after translation.
    for bits in [145, 190] {
        let wrong = start.clone() + GaussianRational::from_rational(scalar(2).pow(-bits)).unwrap();
        let result = e.evaluate_frobenius_matrix_exact(&wrong, &end, LogBranch::default());
        assert!(
            matches!(result, Err(FlowError::InvalidInput(message)) if message.contains("exact pole"))
        );
    }
}

#[test]
fn conjugate_rational_poles_have_distinct_unit_normalizations() {
    // A=P'/P for P=(x-1/3)^2+1/25; the normalized solution at c is P(x)/P'(c).
    let e = evaluator(1, &[(0, 0, "(450*x-150)*(225*x^2-150*x+34)^-1")]);
    for sign in [-1, 1] {
        let pole = GaussianRational::new(scalar(1) / scalar(3), scalar(sign) / scalar(5)).unwrap();
        let end = pole.clone() + rational(1, 7);
        let frame = e
            .evaluate_frobenius_matrix_exact(&pole, &end, LogBranch::default())
            .unwrap();
        assert!(
            frame[0][0][0].contains(&(scalar(1) / scalar(7)), &(scalar(-5 * sign) / scalar(98)))
        );
        tight(&frame[0][0][0]);
    }
}

#[test]
fn rational_matching_respects_the_log_sheet_and_rejects_moving_poles() {
    let start = rational(0, 1);
    let end = rational(1, 36);
    let e = evaluator(1, &[(0, 0, "eps*x^-1 + 36*eps*(36*x-1)^-1")]);
    let pi = RealBall::pi(BinaryPrecision::new(160).unwrap()).unwrap();
    for (sign, expected) in [(1, pi.neg()), (-1, pi)] {
        let matching =
            GaussianRational::new(scalar(1) / scalar(100), scalar(sign) / scalar(100)).unwrap();
        let jet = e.connection_matrix_exact(&start, &end, &matching).unwrap();
        assert!(jet[1][0][0].imaginary().encloses(&expected));
        assert!(jet[1][0][0].real().contains_zero());
        tight(&jet[1][0][0]);
    }
    for entry in ["(36*x-1+eps^4)^-1", "(36*x-1)^-2"] {
        let e = evaluator(1, &[(0, 0, entry)]);
        assert!(
            matches!(e.evaluate_frobenius_matrix_exact(&end, &start, LogBranch::default()),
            Err(FlowError::InvalidInput(message)) if message.contains("regulator-independent") || message.contains("simple pole"))
        );
    }
}

#[test]
fn short_first_step_keeps_the_lower_ray_on_the_lower_sheet() {
    // The pole at 1 limits the first step to <0.4. The imaginary part
    // then rounds to zero, but the intended ray still approaches from below.
    let e = evaluator(2, &[(0, 1, "36*(36*x-1)^-1 + (x-1)^-1")]);
    let start = rational(1, 36);
    let end = start.clone() + GaussianRational::new(scalar(-3), -scalar(2).pow(-136)).unwrap();
    let frame = e
        .evaluate_frobenius_matrix_exact(&start, &end, LogBranch::default())
        .unwrap();
    let pi = RealBall::pi(BinaryPrecision::new(160).unwrap()).unwrap();
    assert!(frame[0][0][1].imaginary().encloses(&pi.neg()));
}

#[test]
fn shifted_polynomial_tail_survives_the_frobenius_window() {
    // The nilpotent analytic factor alone contributes x^45 - (1/3)^45.
    let e = evaluator(2, &[(0, 1, "45*x^44 + 3*eps*(3*x-1)^-1")]);
    let frame = e
        .evaluate_frobenius_matrix_exact(&rational(1, 3), &rational(2, 3), LogBranch::default())
        .unwrap();
    let difference = (scalar(2).pow(45) - scalar(1)) / scalar(3).pow(45);
    assert!(frame[0][0][1].contains(&difference, &scalar(0)));
    tight(&frame[0][0][1]);
}

fn determinant(matrix: &[Vec<ComplexBall>]) -> ComplexBall {
    let mut a = matrix.to_vec();
    let mut det = ComplexBall::one(a[0][0].precision());
    for i in 0..a.len() {
        let pivot = (i..a.len()).find(|&j| !a[j][i].contains_zero()).unwrap();
        if i != pivot {
            a.swap(i, pivot);
            det = det.neg();
        }
        let (row, rest) = a[i..].split_first_mut().unwrap();
        det = det.mul(&row[i]);
        for other in rest {
            let factor = other[i].div(&row[i]).unwrap();
            for (dst, src) in other[i + 1..].iter_mut().zip(&row[i + 1..]) {
                *dst = dst.sub(&factor.mul(src));
            }
        }
    }
    det
}

fn cy4_system() -> DifferentialEquationSystem {
    // Euler companion for the constant terms of ((sum t_i)(sum 1/t_i))^n, i=1..6.
    let mut matrix = vec![vec![Rat::zero(); 5]; 5];
    for (i, row) in matrix.iter_mut().take(4).enumerate() {
        row[i + 1] = Rat::from_expr_algebraic(&parse_expr("x^-1").unwrap()).unwrap();
    }
    for (item, numerator) in matrix[4].iter_mut().zip([
        "6-1020*x+13824*x^2",
        "40-4628*x+50688*x^2",
        "112-8548*x+72576*x^2",
        "168-8076*x+50688*x^2",
        "140-3920*x+17280*x^2",
    ]) {
        let expr = format!("({numerator})*((1-4*x)*(1-16*x)*(1-36*x))^-1");
        *item = Rat::from_expr_algebraic(&parse_expr(&expr).unwrap()).unwrap();
    }
    DifferentialEquationSystem::from_matrix(Symbol::new("x"), Symbol::new("eps"), matrix).unwrap()
}

#[test]
fn cy4_euler_companion_matches_without_rescaling() {
    let system = cy4_system();
    let origin = GaussianRational::zero();
    for (bits, order, d, m, digits) in [
        (96, 64, 36, 100, 15),
        (192, 96, 36, 100, 44),
        (384, 160, 4, 9, 37),
        (512, 216, 4, 9, 76),
    ] {
        let options = EvaluationOptions {
            epsilon_order: 0,
            series_order: order,
            ..EvaluationOptions::default()
        };
        let e = MpIntegralEvaluator::new(&system, BinaryPrecision::new(bits).unwrap(), options)
            .unwrap();
        let matching =
            GaussianRational::new(scalar(1) / scalar(m), scalar(-1) / scalar(m)).unwrap();
        let result = e
            .connection_matrix_exact(&origin, &rational(1, d), &matching)
            .unwrap();
        let width = result[0]
            .iter()
            .flatten()
            .flat_map(|z| [z.real().width(), z.imaginary().width()])
            .max()
            .unwrap();
        assert!(width < scalar(10).pow(-digits), "{bits} bits: {width}");
        // Liouville: tr A = -(5/2) P'/P for P=(1-4x)(1-16x)(1-36x).
        // Unit normalization at c therefore gives (det C)^2 = P'(c)^(-5).
        let derivative = if d == 36 {
            scalar(-160) / scalar(9)
        } else {
            scalar(-96)
        };
        let wronskian = determinant(&result[0]).square();
        assert!(wronskian.contains(&derivative.pow(-5), &scalar(0)));
    }
}

#[test]
fn cy5_euler_companion_matches_across_degree_three_resonance() {
    // Seven-variable multinomial squares: transform the seventh symmetric
    // power of θ² - x by multiplying coefficient n by (n!)².
    let mut matrix = vec![vec![Rat::zero(); 6]; 6];
    for (i, row) in matrix.iter_mut().take(5).enumerate() {
        row[i + 1] = Rat::from_expr_algebraic(&parse_expr("x^-1").unwrap()).unwrap();
    }
    for (item, numerator) in matrix[5].iter_mut().zip([
        "7-3213*x+124040*x^2-396900*x^3",
        "54-16698*x+527112*x^2-1455300*x^3",
        "180-36789*x+919770*x^2-2127825*x^3",
        "336-44232*x+844776*x^2-1587600*x^3",
        "378-30798*x+431406*x^2-639450*x^3",
        "252-11844*x+116244*x^2-132300*x^3",
    ]) {
        let expr = format!("({numerator})*((1-x)*(1-9*x)*(1-25*x)*(1-49*x))^-1");
        *item = Rat::from_expr_algebraic(&parse_expr(&expr).unwrap()).unwrap();
    }
    let system =
        DifferentialEquationSystem::from_matrix(Symbol::new("x"), Symbol::new("eps"), matrix)
            .unwrap();
    let options = EvaluationOptions {
        epsilon_order: 0,
        series_order: 64,
        ..EvaluationOptions::default()
    };
    let e = MpIntegralEvaluator::new(&system, BinaryPrecision::new(96).unwrap(), options).unwrap();
    let result = e
        .connection_matrix_exact(
            &GaussianRational::zero(),
            &rational(1, 49),
            &rational(1, 100),
        )
        .unwrap();
    // Liouville: tr A = -3 P′/P, so det C = P′(1/49)^(-3).
    let derivative = scalar(-48 * 40 * 24) / scalar(49 * 49);
    let det = determinant(&result[0]);
    assert!(det.contains(&derivative.pow(-3), &scalar(0)));
    assert!(det.real().width() < scalar(10).pow(-12));
}
