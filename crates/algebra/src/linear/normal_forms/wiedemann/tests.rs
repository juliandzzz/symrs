//! Differential and scaling tests for the finite-sequence and black-box interfaces.

use super::{block_wiedemann_solve, minimal_matrix_generator};
use crate::Zp64;
use crate::linear::sparse_zp64::SparseMatrixZp64;
use crate::linear::{DenseMatrix, MatrixField};
use crate::modular::ff_kernel::splitmix64;
use symrs_core::Cancelled;

// For each possible degree d, leading coefficients that admit a recurrence
// form the projection of the block Hankel kernel onto its final b coordinates.
// Their dimension is b - (rank H - rank H_without_last_block).
fn assert_minimal(field: Zp64, s: &DenseMatrix<u64>) {
    let b = s.rows();
    let len = s.cols() / b;
    let f = minimal_matrix_generator(field, s).unwrap().unwrap();
    let degrees: Vec<_> = (0..b)
        .map(|j| {
            f.iter()
                .rposition(|block| (0..b).any(|i| block[(i, j)] != 0))
                .unwrap()
        })
        .collect();
    let leads = DenseMatrix::from_fn(b, b, |i, j| f[degrees[j]][(i, j)]).unwrap();
    assert_eq!(field.rank(&leads).unwrap(), b);
    for (col, &d) in degrees.iter().enumerate() {
        for t in 0..len - d {
            for i in 0..b {
                let mut value = 0;
                for (k, block) in f[..=d].iter().enumerate() {
                    for j in 0..b {
                        value =
                            field.add(value, field.mul(s[(i, (t + k) * b + j)], block[(j, col)]));
                    }
                }
                assert_eq!(value, 0, "{s:?}: column {col}, shift {t}");
            }
        }
    }
    for d in 0..=len {
        let rank = |cols| {
            let hankel =
                DenseMatrix::from_fn((len - d) * b, cols, |i, j| s[(i % b, (i / b) * b + j)])
                    .unwrap();
            field.rank(&hankel).unwrap()
        };
        let admissible = b + rank(d * b) - rank((d + 1) * b);
        assert_eq!(
            degrees.iter().filter(|&&r| r <= d).count(),
            admissible,
            "{s:?}, degree {d}"
        );
    }
}

#[test]
fn binary_block_recurrences_attain_every_hankel_degree_bound() {
    let field = Zp64::new(2).unwrap();
    for bits in 0..4096_u64 {
        let s = DenseMatrix::from_fn(2, 6, |i, j| bits >> (6 * i + j) & 1).unwrap();
        assert_minimal(field, &s);
    }
}

#[test]
fn one_matrix_step_couples_two_distinct_scalar_sequences() {
    // S_k = T^k, T = [[0, 1], [1, 0]]. Each entry alternates (scalar
    // degree two), but the block recurrence F₀ = -T F₁ has degree one.
    let field = Zp64::new(101).unwrap();
    let s = DenseMatrix::from_fn(2, 12, |i, j| u64::from((i + j / 2) % 2 == j % 2)).unwrap();
    let f = minimal_matrix_generator(field, &s).unwrap().unwrap();
    assert_eq!(f.len(), 2);
    assert_eq!(field.rank(&f[1]).unwrap(), 2);
    for i in 0..2 {
        for j in 0..2 {
            assert_eq!(f[0][(i, j)], field.neg(f[1][(1 - i, j)]));
        }
    }
}

#[test]
fn mixed_degrees_include_constant_and_nilpotent_directions() {
    let field = Zp64::new(101).unwrap();
    let s = DenseMatrix::from_fn(3, 24, |i, j| match (i, j % 3) {
        (1, 1) => u64::from(j / 3 == 1),
        (2, 1) | (2, 2) => field.pow(7, (j / 3) as u64),
        _ => 0,
    })
    .unwrap();
    assert_minimal(field, &s);
    let f = minimal_matrix_generator(field, &s).unwrap().unwrap();
    assert_eq!(f.len(), 3);
}

#[test]
fn black_box_solves_nondivisible_nonsymmetric_systems() {
    let field = Zp64::new(1_000_000_007).unwrap();
    for n in [1, 7, 23, 64, 115] {
        // One nontrivial Jordan block; a vector with only its first entry
        // nonzero is an eigenvector, not a generic Krylov seed.
        let apply = |x: &[u64], y: &mut [u64]| {
            for (i, dst) in y.iter_mut().enumerate() {
                *dst = field.add(field.mul(5, x[i]), x.get(i + 1).copied().unwrap_or(0));
            }
        };
        for block_size in [1, 2, 3, 7] {
            for last_nonzero in [false, true] {
                let mut expected = vec![0; n];
                expected[0] = 23;
                if last_nonzero {
                    expected[n - 1] = 89;
                }
                let mut rhs = vec![0; n];
                apply(&expected, &mut rhs);
                rhs[0] += field.characteristic();
                let actual = block_wiedemann_solve(field, &rhs, block_size, 42, apply).unwrap();
                assert_eq!(
                    actual.as_ref(),
                    Some(&expected),
                    "n={n} b={block_size} last_nonzero={last_nonzero}"
                );
            }
        }
    }
}

#[test]
fn general_block_profiles_agree_with_dense_kernel_dimensions() {
    let mut seed = 120;
    for p in [2, 3, 101, 18_446_744_073_709_551_557] {
        let field = Zp64::new(p).unwrap();
        for width in 1..=4 {
            for len in 0..=9 {
                let sequence = DenseMatrix::from_fn(width, width * len, |_, _| {
                    field.normalize(splitmix64(&mut seed))
                })
                .unwrap();
                assert_minimal(field, &sequence);
            }
        }
    }
}

#[test]
fn invalid_generator_shapes_and_unreduced_residues_are_rejected() {
    let field = Zp64::new(7).unwrap();
    for sequence in [
        DenseMatrix::new(0, 0, vec![]).unwrap(),
        DenseMatrix::new(usize::MAX, 0, vec![]).unwrap(),
        DenseMatrix::new(2, 3, vec![0; 6]).unwrap(),
        DenseMatrix::new(1, 1, vec![7]).unwrap(),
    ] {
        assert_eq!(minimal_matrix_generator(field, &sequence), Ok(None));
    }
}

#[test]
fn binary_trials_never_certify_a_false_solution() {
    let field = Zp64::new(2).unwrap();
    for mask in 0..16_u64 {
        let entries = (0..4).map(|pos| (pos / 2, pos % 2, (mask >> pos) & 1_u64));
        let matrix = SparseMatrixZp64::from_triplets(field, 2, 2, entries).unwrap();
        let nonsingular = matrix.try_rank().unwrap() == 2;
        for rhs in [[0, 0], [1, 0], [0, 1], [1, 1]] {
            let exact = matrix.solve(&rhs);
            let mut verified = false;
            for seed in 0..16 {
                let trial = || {
                    block_wiedemann_solve(field, &rhs, 2, seed, |x, y| matrix.apply(x, y)).unwrap()
                };
                let candidate = trial();
                assert_eq!(candidate, trial());
                if let Some(x) = candidate {
                    let mut y = [0; 2];
                    matrix.apply(&x, &mut y);
                    assert_eq!(y, rhs);
                    assert!(exact.is_some());
                    verified = true;
                }
            }
            if nonsingular {
                assert!(
                    verified,
                    "unrecovered nonsingular matrix {mask}, rhs {rhs:?}"
                );
            }
        }
    }
}

#[test]
fn empty_zero_and_inconsistent_right_hand_sides() {
    let field = Zp64::new(97).unwrap();
    let zero = |_: &[u64], y: &mut [u64]| y.fill(0);
    assert_eq!(
        block_wiedemann_solve(field, &[], 1, 1, zero),
        Ok(Some(vec![]))
    );
    assert_eq!(
        block_wiedemann_solve(field, &[97, 194], usize::MAX, 3, zero),
        Ok(Some(vec![0, 0]))
    );
    assert_eq!(block_wiedemann_solve(field, &[1, 2], 0, 9, zero), Ok(None));
    assert_eq!(block_wiedemann_solve(field, &[1, 0], 2, 5, zero), Ok(None));
}

#[test]
fn cancellation_reaches_the_operator_and_the_generator() {
    let field = Zp64::new(101).unwrap();
    for rhs in [[0; 32], [1; 32]] {
        let token = symrs_core::CancellationToken::new();
        symrs_core::with_cancellation(&token, || {
            let result = block_wiedemann_solve(field, &rhs, 2, 1, |x, y| {
                y.copy_from_slice(x);
                token.cancel();
            });
            assert_eq!(result, Err(Cancelled::requested()));
            let s = DenseMatrix::new(1, 1, vec![1]).unwrap();
            assert_eq!(
                minimal_matrix_generator(field, &s),
                Err(Cancelled::requested())
            );
        });
    }
}

fn sparse_case(field: Zp64, n: usize) -> (SparseMatrixZp64, Vec<u64>, Vec<u64>) {
    let mut seed = 10;
    let entries = (0..7 * n).map(|index| {
        let i = index / 7;
        let j = if index % 7 == 0 {
            i
        } else {
            (splitmix64(&mut seed) % n as u64) as usize
        };
        (i, j, splitmix64(&mut seed))
    });
    let a = SparseMatrixZp64::from_triplets(field, n, n, entries).unwrap();
    let x = (0..n)
        .map(|_| field.normalize(splitmix64(&mut seed)))
        .collect::<Vec<_>>();
    let mut rhs = vec![0; n];
    a.apply(&x, &mut rhs);
    (a, rhs, x)
}

#[test]
fn sparse_full_width_matvecs_recover_known_solutions_across_sizes() {
    let field = Zp64::new(18_446_744_073_709_551_557).unwrap();
    for n in [64, 128, 256, 512, 1024] {
        let (matrix, rhs, expected) = sparse_case(field, n);
        if n <= 256 {
            assert_eq!(matrix.solve(&rhs).as_ref(), Some(&expected));
        }
        let calls = std::cell::Cell::new(0);
        let result = block_wiedemann_solve(field, &rhs, 4, 17, |x, y| {
            calls.set(calls.get() + 1);
            matrix.apply(x, y);
        })
        .unwrap();
        assert_eq!(result, Some(expected));
        // Generic degree n/4: replay one combined vector, not four streams.
        assert!(calls.get() <= 2 * n + n / 4);
    }
}
