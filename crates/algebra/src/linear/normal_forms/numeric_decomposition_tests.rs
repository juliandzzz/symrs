use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::ToPrimitive;
use symrs_core::{Expr, ExprView, int};

use super::*;

#[test]
fn exact_schur_distinguishes_real_and_complex_blocks() {
    let a = rational_square([1, 0, 2, 1]);
    let schur = exact_real_schur_2x2(&a).unwrap();
    assert!(!schur.has_complex_pair);
    assert_eq!(schur.q.as_slice(), &[int(0), int(-1), int(1), int(0)]);
    assert_eq!(schur.t.as_slice(), &[int(1), int(-2), int(0), int(1)]);

    let a = rational_square([1, -2, 3, 0]);
    let schur = exact_real_schur_2x2(&a).unwrap();
    assert!(schur.has_complex_pair);
    assert_eq!(schur.q.as_slice(), &[int(1), int(0), int(0), int(1)]);
    assert_eq!(schur.t.as_slice(), &[int(1), int(-2), int(3), int(0)]);

    let a = rational_square([0, 1, 2, 0]);
    let schur = exact_real_schur_2x2(&a).unwrap();
    assert!(!schur.has_complex_pair);
    assert_eq!(schur.t[(1, 0)], int(0));
    assert_eq!(schur.t[(0, 1)], int(-1));
    assert_eq!(
        schur.t[(0, 0)],
        Expr::mul([
            Expr::from(BigRational::new(1.into(), 2.into())),
            Expr::pow_rational(int(8), BigRational::new(1.into(), 2.into())).unwrap(),
        ]),
    );
    let q = approximate(&schur.q);
    let t = approximate(&schur.t);
    assert_reconstruction(&approximate_rationals(&a), &q, &t, &q.transpose());
}

#[test]
fn exact_schur_sign_test_does_not_round_tiny_complex_pair() {
    let tiny = BigRational::new(1.into(), BigInt::from(1) << 1500);
    let one = BigRational::from_integer(1.into());
    let a = DenseMatrix::new(2, 2, vec![one.clone(), -tiny.clone(), tiny, one]).unwrap();
    assert!(exact_real_schur_2x2(&a).unwrap().has_complex_pair);
}

#[test]
fn exact_svd_covers_degenerate_and_irrational_cases() {
    for (entries, sigma) in [
        ([0, 0, 0, 0], [int(0), int(0)]),
        ([3, 4, 0, 0], [int(5), int(0)]),
        ([-2, 0, 0, 2], [int(2), int(2)]),
        ([0, 3, -2, 0], [int(3), int(2)]),
    ] {
        let a = rational_square(entries);
        let svd = exact_svd_2x2(&a).unwrap();
        assert_eq!(svd.singular_values, sigma);
        assert_exact_svd_approximately(&a, &svd);
    }

    let a = rational_square([1, 2, 3, -1]);
    let svd = exact_svd_2x2(&a).unwrap();
    assert!(matches!(
        svd.singular_values[0].view(),
        ExprView::RationalPow { .. }
    ));
    assert_exact_svd_approximately(&a, &svd);
}

#[test]
fn schur_reconstructs_dense_inputs_and_keeps_real_block_structure() {
    let mut state = 349_u64;
    for n in 2..12 {
        for _ in 0..6 {
            let a = DenseMatrix::from_fn(n, n, |_, _| next_sample(&mut state)).unwrap();
            let schur = real_schur(&a, DecompositionOptions::default()).unwrap();
            assert!(schur.accuracy.relative_residual < 1e-13);
            assert!(schur.accuracy.orthogonality_error < 1e-13);
            assert_reconstruction(&a, &schur.q, &schur.t, &schur.q.transpose());
            assert_quasi_triangular(&schur.t);
        }
    }
}

#[test]
fn schur_handles_complex_pairs_defective_blocks_and_extreme_input_scales() {
    for scale in [1.0, 1e-300, 1e300] {
        let a = DenseMatrix::new(
            4,
            4,
            [
                0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
            ]
            .map(|value| scale * value)
            .to_vec(),
        )
        .unwrap();
        let schur = real_schur(&a, DecompositionOptions::default()).unwrap();
        assert_quasi_triangular(&schur.t);
        let scaled = DenseMatrix::from_fn(4, 4, |i, j| schur.t[(i, j)] / scale).unwrap();
        assert_eq!((1..4).filter(|&i| scaled[(i, i - 1)] != 0.0).count(), 1);
        for i in 1..4 {
            if scaled[(i, i - 1)] != 0.0 {
                assert!((scaled[(i, i - 1)] * scaled[(i - 1, i)] + 1.0).abs() < 1e-12);
            }
        }
    }
    let defective = DenseMatrix::new(2, 2, vec![1.0, 0.0, 2.0, 1.0]).unwrap();
    let schur = real_schur(&defective, DecompositionOptions::default()).unwrap();
    assert_eq!(schur.t.as_slice(), &[1.0, -2.0, 0.0, 1.0]);
}

#[test]
fn thin_svd_reconstructs_wide_tall_and_rank_deficient_inputs() {
    let mut state = 23_u64;
    for (m, n) in [(5, 5), (11, 4), (4, 12), (1, 25), (25, 1), (10, 10)] {
        let a = DenseMatrix::from_fn(m, n, |_, _| next_sample(&mut state)).unwrap();
        assert_numeric_svd(&a);
    }
    let rank_one = DenseMatrix::new(
        4,
        3,
        vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0, 4.0, 8.0, 12.0],
    )
    .unwrap();
    let svd = assert_numeric_svd(&rank_one);
    assert!((svd.singular_values[0] - 420.0_f64.sqrt()).abs() < 1e-13);
    assert!(svd.singular_values[1] < 1e-13);
    assert!(svd.singular_values[2] < 1e-13);
    assert_numeric_svd(&rank_one.transpose());
    let zero = DenseMatrix::new(4, 3, vec![0.0; 12]).unwrap();
    assert_eq!(assert_numeric_svd(&zero).singular_values, [0.0; 3]);
}

#[test]
fn thin_svd_preserves_resolvable_small_values_and_rejects_unrepresentable_results() {
    let diagonal = DenseMatrix::new(2, 2, vec![1.0, 0.0, 0.0, 1e-200]).unwrap();
    assert_eq!(assert_numeric_svd(&diagonal).singular_values, [1.0, 1e-200]);
    for x in [1e-310, 1e300] {
        let tall = DenseMatrix::new(2, 1, vec![3.0 * x, 4.0 * x]).unwrap();
        let svd = thin_svd(&tall, DecompositionOptions::default()).unwrap();
        assert!((svd.singular_values[0] / x - 5.0).abs() < 1e-12);
    }
    let large = DenseMatrix::new(2, 1, vec![f64::MAX; 2]).unwrap();
    assert_eq!(
        thin_svd(&large, DecompositionOptions::default()),
        Err(NumericDecompositionError::NonFiniteFactor)
    );
    let minimum = f64::from_bits(1);
    let small = DenseMatrix::new(2, 1, vec![minimum; 2]).unwrap();
    assert!(matches!(
        thin_svd(&small, DecompositionOptions::default()),
        Err(NumericDecompositionError::AccuracyNotMet { .. })
    ));
}

#[test]
fn tiny_blocks_next_to_unit_entries_keep_orthonormal_directions() {
    let tiny = f64::from_bits(1);
    let a = DenseMatrix::new(3, 3, vec![1.0, 0.0, 0.0, 0.0, 0.0, tiny, 0.0, tiny, 0.0]).unwrap();
    let schur = real_schur(&a, DecompositionOptions::default()).unwrap();
    assert!(schur.accuracy.orthogonality_error < 1e-14);
    assert_eq!(schur.t[(2, 1)], 0.0);

    let a = DenseMatrix::new(3, 2, vec![1.0, 0.0, 0.0, tiny, 0.0, tiny]).unwrap();
    let svd = assert_numeric_svd(&a);
    assert_eq!(svd.singular_values, [1.0, tiny]);
}

#[test]
fn checks_shapes_nonfinite_inputs_iteration_limits_and_accuracy() {
    let default = DecompositionOptions::default();
    let empty = DenseMatrix::new(0, 0, vec![]).unwrap();
    assert_eq!(real_schur(&empty, default).unwrap().t, empty);
    for (m, n) in [(0, 5), (5, 0)] {
        let empty = DenseMatrix::new(m, n, vec![]).unwrap();
        let svd = thin_svd(&empty, default).unwrap();
        assert_eq!((svd.u.rows(), svd.u.cols()), (m, 0));
        assert_eq!((svd.v_t.rows(), svd.v_t.cols()), (0, n));
        assert_eq!(
            real_schur(&empty, default),
            Err(NumericDecompositionError::NotSquare { rows: m, cols: n })
        );
    }
    let rank_one = DenseMatrix::new(1, 1, vec![-3.0]).unwrap();
    assert_eq!(real_schur(&rank_one, default).unwrap().t, rank_one);
    let bad = DenseMatrix::new(1, 1, vec![f64::NAN]).unwrap();
    assert_eq!(
        real_schur(&bad, default),
        Err(NumericDecompositionError::NonFiniteInput { row: 0, col: 0 })
    );
    let bad = DenseMatrix::new(1, 2, vec![0.0, f64::INFINITY]).unwrap();
    assert_eq!(
        thin_svd(&bad, default),
        Err(NumericDecompositionError::NonFiniteInput { row: 0, col: 1 })
    );
    assert_eq!(
        thin_svd(&empty, default.with_residual_tolerance(f64::NAN)),
        Err(NumericDecompositionError::InvalidTolerance)
    );
    assert_eq!(
        real_schur(&empty, default.with_orthogonality_tolerance(-1.0)),
        Err(NumericDecompositionError::InvalidTolerance)
    );

    let a = DenseMatrix::new(3, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0, 8.0, 3.0]).unwrap();
    let no_steps = default.with_max_iterations(0);
    assert_eq!(
        real_schur(&a, no_steps),
        Err(NumericDecompositionError::NonConvergence { limit: 0 })
    );
    assert_eq!(
        thin_svd(&a, no_steps),
        Err(NumericDecompositionError::NonConvergence { limit: 0 })
    );
    assert!(matches!(
        real_schur(&a, default.with_residual_tolerance(0.0)),
        Err(NumericDecompositionError::AccuracyNotMet { .. })
    ));
    assert!(matches!(
        thin_svd(&a, default.with_orthogonality_tolerance(0.0)),
        Err(NumericDecompositionError::AccuracyNotMet { .. })
    ));

    let a = DenseMatrix::new(0, 2, vec![]).unwrap();
    assert_eq!(
        exact_svd_2x2(&a),
        Err(ExactDecompositionError::NotTwoByTwo { rows: 0, cols: 2 })
    );
    assert_eq!(
        exact_real_schur_2x2(&a),
        Err(ExactDecompositionError::NotTwoByTwo { rows: 0, cols: 2 })
    );
}

fn assert_numeric_svd(a: &DenseMatrix<f64>) -> ThinSvd {
    let svd = thin_svd(a, DecompositionOptions::default()).unwrap();
    let k = a.rows().min(a.cols());
    assert_eq!((svd.u.rows(), svd.u.cols()), (a.rows(), k));
    assert_eq!((svd.v_t.rows(), svd.v_t.cols()), (k, a.cols()));
    assert!(svd.accuracy.relative_residual < 1e-13);
    assert!(svd.accuracy.orthogonality_error < 1e-13);
    assert!(svd.singular_values.iter().all(|&s| s >= 0.0));
    assert!(svd.singular_values.windows(2).all(|s| s[0] >= s[1]));
    assert_reconstruction(a, &svd.u, &diagonal(&svd.singular_values), &svd.v_t);
    svd
}

fn assert_exact_svd_approximately(a: &DenseMatrix<BigRational>, svd: &ExactSvd) {
    let u = approximate(&svd.u);
    let v_t = approximate(&svd.v_t);
    let sigma = svd.singular_values.each_ref().map(approximate_expr);
    assert!(sigma[0] >= sigma[1] && sigma[1] >= 0.0);
    assert!(orthogonality_error(&u) < 1e-13);
    assert!(orthogonality_error(&v_t.transpose()) < 1e-13);
    assert_reconstruction(&approximate_rationals(a), &u, &diagonal(&sigma), &v_t);
}

fn assert_reconstruction(
    original: &DenseMatrix<f64>,
    left: &DenseMatrix<f64>,
    center: &DenseMatrix<f64>,
    right: &DenseMatrix<f64>,
) {
    let product = left.multiply(center).unwrap().multiply(right).unwrap();
    let relative_residual = original
        .as_slice()
        .iter()
        .zip(product.as_slice())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt()
        / original
            .as_slice()
            .iter()
            .map(|a| a.powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1.0);
    assert!(relative_residual < 1e-13, "residual = {relative_residual}");
}

fn assert_quasi_triangular(t: &DenseMatrix<f64>) {
    let mut previous_block = false;
    for row in 1..t.rows() {
        for col in 0..row - 1 {
            assert_eq!(t[(row, col)], 0.0);
        }
        let block = t[(row, row - 1)] != 0.0;
        assert!(!(block && previous_block));
        if block {
            let half_diff = (t[(row, row)] - t[(row - 1, row - 1)]) * 0.5;
            let a = t[(row - 1, row)];
            let b = t[(row, row - 1)];
            assert_ne!(a.is_sign_negative(), b.is_sign_negative());
            assert!(half_diff.abs() < a.abs().sqrt() * b.abs().sqrt());
        }
        previous_block = block;
    }
}

fn diagonal(values: &[f64]) -> DenseMatrix<f64> {
    DenseMatrix::from_fn(values.len(), values.len(), |i, j| {
        if i == j { values[i] } else { 0.0 }
    })
    .unwrap()
}

fn rational_square(values: [i64; 4]) -> DenseMatrix<BigRational> {
    DenseMatrix::new(
        2,
        2,
        values
            .into_iter()
            .map(|x| BigRational::from_integer(x.into()))
            .collect(),
    )
    .unwrap()
}

fn approximate_rationals(a: &DenseMatrix<BigRational>) -> DenseMatrix<f64> {
    DenseMatrix::from_fn(a.rows(), a.cols(), |i, j| a[(i, j)].to_f64().unwrap()).unwrap()
}

fn approximate(a: &DenseMatrix<Expr>) -> DenseMatrix<f64> {
    DenseMatrix::from_fn(a.rows(), a.cols(), |i, j| approximate_expr(&a[(i, j)])).unwrap()
}

fn approximate_expr(expr: &Expr) -> f64 {
    match expr.view() {
        ExprView::Rational(value) => value.to_f64().unwrap(),
        ExprView::Add(terms) => terms.iter().map(approximate_expr).sum(),
        ExprView::Mul(factors) => factors.iter().map(approximate_expr).product(),
        ExprView::Pow { base, exponent } => approximate_expr(base).powi(exponent.to_i32().unwrap()),
        ExprView::RationalPow { base, exponent } => {
            approximate_expr(base).powf(exponent.to_f64().unwrap())
        }
        _ => panic!("expected a closed radical expression, got {expr}"),
    }
}

fn next_sample(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    f64::from((*state >> 32) as i32) / f64::from(i32::MAX)
}
