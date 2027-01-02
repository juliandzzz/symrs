use std::time::{Duration, Instant};

use super::*;
use crate::linear::{DenseMatrix, dense_modular as dense};
use symrs_core::{CancellationToken, with_cancellation, with_timeout};

fn q(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn first_prime() -> BigInt {
    BigInt::from(large_prime_fields(1).next().unwrap().characteristic())
}

#[test]
fn carries_and_misleading_early_reconstructions() {
    let p = first_prime();
    let a = SparseIntegerMatrix::from_triplets(
        3,
        3,
        [
            (0, 0, 7.into()),
            (0, 1, (-4).into()),
            (1, 1, 3.into()),
            (2, 0, &p + 2_u8),
            (2, 2, 17.into()),
        ],
    )
    .unwrap();
    // The true first coordinate differs from 1 by a multiple of p^5.
    let x = BigInt::one() - p.pow(5);
    let rhs = [&x * 7 - 8, 6.into(), (&p + 2_u8) * &x + 1];
    assert_eq!(
        solve_integer(&a, &rhs).unwrap().unwrap(),
        [BigRational::from_integer(x), q(2, 1), q(1, 17),]
    );
}

#[test]
fn modular_inconsistency_rank_loss_and_prefix_pivot_loss_are_only_proposals() {
    let p = first_prime();
    let bad = SparseIntegerMatrix::from_triplets(1, 1, [(0, 0, p.clone())]).unwrap();
    let x = solve_integer(&bad, &[1.into()]).unwrap().unwrap();
    assert_eq!(x, [BigRational::new(1.into(), p.clone())]);
    assert!(nullspace_integer(&bad).unwrap().is_empty());
    let shifted =
        SparseIntegerMatrix::from_triplets(1, 2, [(0, 0, p.clone()), (0, 1, 1.into())]).unwrap();
    assert_eq!(
        nullspace_integer(&shifted).unwrap(),
        [vec![BigRational::new((-1).into(), p), q(1, 1)]]
    );
}

#[test]
fn inconsistency_hidden_by_several_digits_requires_a_dual_witness() {
    let p = first_prime();
    let a = SparseIntegerMatrix::from_triplets(
        3,
        2,
        [
            (0, 0, 3.into()),
            (1, 1, 5.into()),
            (2, 0, 6.into()),
            (2, 1, (-5).into()),
        ],
    )
    .unwrap();
    assert_eq!(
        solve_integer(&a, &[1.into(), 2.into(), 0.into()])
            .unwrap()
            .unwrap(),
        [q(1, 3), q(2, 5)]
    );
    assert_eq!(
        solve_integer(&a, &[1.into(), 2.into(), p.pow(4)]).unwrap(),
        None
    );
}

#[test]
fn row_denominators_include_rhs_duplicates_and_nonunits_at_the_image_prime() {
    let p = first_prime();
    let c = BigRational::new(2.into(), p.clone());
    let entries = [
        (0, 0, q(1, 3)),
        (0, 0, q(1, 6)),
        (0, 1, q(1, 7)),
        (1, 1, c.clone()),
        (1, 2, q(3, 5)),
        (1, 0, q(2, 3)),
        (1, 0, q(-2, 3)),
    ];
    let x = solve_rational(2, 3, entries.clone(), &[q(1, 2), c.clone()])
        .unwrap()
        .unwrap();
    assert_eq!(&x[0] * q(1, 2) + &x[1] * q(1, 7), q(1, 2));
    assert_eq!(&x[1] * &c + &x[2] * q(3, 5), c);
    assert_eq!(
        nullspace_rational(2, 3, entries).unwrap(),
        [vec![
            BigRational::new(3 * &p, 35.into()),
            BigRational::new(-3 * &p, 10.into()),
            q(1, 1),
        ]]
    );
}

#[test]
fn sparse_rationals_match_dense_rank_kernel_and_solutions() {
    let mut state = 17_u64;
    let mut sample = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let n = i64::try_from((state >> 32) % 17).unwrap() - 8;
        let d = i64::try_from(state % 11).unwrap() + 1;
        if state >> 63 == 0 { q(0, 1) } else { q(n, d) }
    };
    for m in 0..=9 {
        for n in 0..=10 {
            let a = DenseMatrix::new(m, n, (0..m * n).map(|_| sample()).collect()).unwrap();
            let b: Vec<_> = (0..m).map(|_| sample()).collect();
            let entries = || {
                a.as_slice()
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| !v.is_zero())
                    .map(|(k, v)| (k / n, k % n, v.clone()))
            };
            let kernel = nullspace_rational(m, n, entries()).unwrap();
            assert_eq!(
                kernel,
                dense::nullspace_rational(&a).unwrap().unwrap(),
                "{m}×{n}"
            );
            let solution = solve_rational(m, n, entries(), &b).unwrap();
            let augmented = DenseMatrix::from_fn(m, n + 1, |i, j| {
                if j == n {
                    b[i].clone()
                } else {
                    a[(i, j)].clone()
                }
            })
            .unwrap();
            let profile = dense::rref_rational(&augmented).unwrap().unwrap();
            assert_eq!(solution.is_none(), profile.pivots.contains(&n), "{m}×{n}");
            if let Some(x) = solution {
                let vector = DenseMatrix::new(n, 1, x).unwrap();
                assert_eq!(a.multiply(&vector).unwrap().as_slice(), b);
                if m == n && kernel.is_empty() {
                    let rhs = DenseMatrix::new(m, 1, b).unwrap();
                    assert_eq!(dense::solve_rational(&a, &rhs).unwrap().unwrap(), vector);
                }
            }
        }
    }
}

#[test]
fn malformed_shapes_denominators_and_oversize_outputs_are_not_inconsistency() {
    let bad = BigRational::new_raw(1.into(), 0.into());
    assert_eq!(
        solve_rational(1, 1, [], std::slice::from_ref(&bad)),
        Err(DixonError::ZeroDenominator)
    );
    assert_eq!(
        nullspace_rational(1, 1, [(0, 0, bad)]),
        Err(DixonError::ZeroDenominator)
    );
    assert!(matches!(
        solve_rational(1, 1, [], &[]),
        Err(DixonError::RightHandSide { .. })
    ));
    assert!(matches!(
        nullspace_rational(2, 1, [(0, 1, q(0, 1))]),
        Err(DixonError::Matrix(NormalFormError::SparseIndex { .. }))
    ));
    let wide = SparseIntegerMatrix::from_triplets(0, usize::MAX, []).unwrap();
    assert_eq!(solve_integer(&wide, &[]), Err(DixonError::Storage));
    assert_eq!(nullspace_integer(&wide), Err(DixonError::Storage));
    let empty = SparseIntegerMatrix::from_triplets(0, usize::MAX.isqrt(), []).unwrap();
    assert_eq!(nullspace_integer(&empty), Err(DixonError::Storage));
}

#[test]
fn cancellation_is_distinct_from_no_solution() {
    let token = CancellationToken::new();
    let matrix = network(128, true);
    let cancelled = DixonError::from(Cancelled::requested());
    with_cancellation(&token, || {
        let entries = (0..128).map(|i| {
            if i == 64 {
                token.cancel();
            }
            (i, i, q(1, 3))
        });
        assert_eq!(nullspace_rational(128, 128, entries), Err(cancelled));
        assert_eq!(solve_integer(&matrix, &vec![1.into(); 128]), Err(cancelled));
    });
    assert!(with_timeout(Duration::ZERO, || nullspace_integer(&matrix)).is_err());
}

fn network(n: usize, broad: bool) -> SparseIntegerMatrix {
    let entries = (0..n).flat_map(|i| {
        let neighbors = [
            (i + 1) % n,
            (i + n - 1) % n,
            (17 * i + 53) % n,
            (23 * i + 91) % n,
        ];
        std::iter::once((i, i, BigInt::from(11 + i % 13))).chain(
            neighbors
                .into_iter()
                .take(if broad { 4 } else { 2 })
                .map(move |j| (i, j, (-1).into())),
        )
    });
    SparseIntegerMatrix::from_triplets(n, n, entries).unwrap()
}

fn network_rhs(matrix: &SparseIntegerMatrix, shift: usize) -> (Vec<BigInt>, Vec<BigRational>) {
    let n = matrix.shape().0;
    let values: Vec<_> = (0..n)
        .map(|i| (BigInt::from(i % 23) - 11_u8) << shift)
        .collect();
    let mut rhs = vec![BigInt::zero(); n];
    for (i, j, a) in matrix.triplets() {
        rhs[i] += a * &values[j];
    }
    (
        rhs,
        values.into_iter().map(BigRational::from_integer).collect(),
    )
}

#[test]
fn multi_digit_banded_and_broad_sparse_solves() {
    for (n, broad) in [(4096, false), (256, true)] {
        let a = network(n, broad);
        let (rhs, expected) = network_rhs(&a, 83);
        assert_eq!(solve_integer(&a, &rhs).unwrap().unwrap(), expected);
    }
}

fn chain(n: usize, d: &BigInt) -> SparseIntegerMatrix {
    let entries = (0..n).flat_map(|i| {
        let coefficient = if i + 1 == n { d.clone() } else { 1.into() };
        [(i, i, coefficient), (i, i + 1, (-1).into())]
    });
    SparseIntegerMatrix::from_triplets(n, n + 1, entries).unwrap()
}

#[test]
fn multi_digit_kernel_with_thousands_of_constraints() {
    let n = 4096;
    let d = (BigInt::one() << 137_usize) + 77_u8;
    let a = chain(n, &d);
    let basis = nullspace_integer(&a).unwrap();
    assert_eq!(basis.len(), 1);
    let value = BigRational::new(1.into(), d);
    assert!(basis[0][..n].iter().all(|x| *x == value));
    assert_eq!(basis[0][n], q(1, 1));
}

#[test]
fn singular_high_fill_image_cannot_certify_an_inconsistent_rhs() {
    let n = 256;
    let source = network(n, true);
    let terms = source
        .triplets()
        .filter(|(i, _, _)| *i + 1 < n)
        .map(|(i, j, a)| (i, j, a.clone()));
    let matrix = SparseIntegerMatrix::from_triplets(n, n, terms).unwrap();
    let mut rhs = vec![BigInt::zero(); n];
    rhs[n - 1] = BigInt::one();
    assert_eq!(solve_integer(&matrix, &rhs).unwrap(), None);
}

#[test]
fn singular_square_chain_fixes_free_coordinates_across_digits() {
    let n = 4096;
    let source = chain(n, &BigInt::one());
    let terms = source.triplets().map(|(i, j, a)| (i, j, a.clone()));
    let matrix = SparseIntegerMatrix::from_triplets(n + 1, n + 1, terms).unwrap();
    let mut rhs = vec![(BigInt::one() << 130_usize) - 1_u8; n];
    rhs.push(BigInt::zero());
    let solution = solve_integer(&matrix, &rhs).unwrap().unwrap();
    for (pair, b) in solution.windows(2).zip(&rhs) {
        assert_eq!(&pair[0] - &pair[1], BigRational::from_integer(b.clone()));
    }
}

fn dense_matrix(matrix: &SparseIntegerMatrix) -> DenseMatrix<BigInt> {
    let (m, n) = matrix.shape();
    let mut a = DenseMatrix::from_fn(m, n, |_, _| BigInt::zero()).unwrap();
    for (i, j, value) in matrix.triplets() {
        a[(i, j)] = value.clone();
    }
    a
}

#[test]
#[ignore = "sparse/dense comparative timings"]
fn sparse_dixon_scaling() {
    for n in [8, 64, 144, 256] {
        for broad in [false, true] {
            let a = network(n, broad);
            let (rhs, expected) = network_rhs(&a, 83);
            let full = dense_matrix(&a);
            let b = DenseMatrix::new(n, 1, rhs.clone()).unwrap();
            let start = Instant::now();
            let sparse = solve_integer(&a, &rhs).unwrap().unwrap();
            let first = start.elapsed();
            let start = Instant::now();
            let exact = dense::solve_integer(&full, &b).unwrap().unwrap();
            let second = start.elapsed();
            assert_eq!(sparse, expected);
            assert_eq!(sparse, exact.as_slice());
            eprintln!("solve {n}, broad={broad}: sparse={first:?}, dense={second:?}");
        }
        let a = chain(n, &((BigInt::one() << 137_usize) + 77_u8));
        let full = dense_matrix(&a);
        let start = Instant::now();
        let basis = nullspace_integer(&a).unwrap();
        let first = start.elapsed();
        let start = Instant::now();
        let expected = dense::nullspace_integer(&full).unwrap().unwrap();
        let second = start.elapsed();
        assert_eq!(basis, expected);
        eprintln!("kernel {n}×{}: sparse={first:?}, dense={second:?}", n + 1);
    }
}
