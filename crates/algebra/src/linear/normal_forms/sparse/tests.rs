//! Differential and scaling checks for sparse Smith invariants.

use std::time::Instant;

use num_traits::One;

use super::*;
use crate::linear::normal_forms::{DenseMatrix, integer_smith_form};
use crate::modular::ff_kernel::splitmix64;

#[test]
fn rectangular_integer_and_local_factors_match_dense_transforms() {
    let mut seed = 0x8765_4321;
    for rows in 0..=6 {
        for cols in 0..=6 {
            for scale in [1, 2, 9] {
                let a = DenseMatrix::from_fn(rows, cols, |_, _| {
                    let sample = splitmix64(&mut seed) % 17;
                    if sample < 6 {
                        BigInt::ZERO
                    } else {
                        (BigInt::from(sample) - 11) * scale
                    }
                })
                .unwrap();
                let matrix = sparse(&a);
                let expected = reference(&a);
                assert_eq!(matrix.smith_factors().unwrap(), expected, "{a:?}");
                for (p, exponent) in [(2, 2), (3, 5), (5, 3)] {
                    let field = Zp64::new(p).unwrap();
                    let mut counts = vec![0; exponent + 1];
                    for mut factor in expected.iter().cloned() {
                        let mut v = 0;
                        while v < exponent && field.reduce_bigint(&factor) == 0 {
                            factor /= p;
                            v += 1;
                        }
                        counts[v] += 1;
                    }
                    counts[exponent] += rows.min(cols) - expected.len();
                    assert_eq!(
                        matrix.smith_multiplicities(field, exponent).unwrap(),
                        counts,
                        "{a:?} at {p}"
                    );
                }
            }
        }
    }
}

#[test]
fn valence_screen_may_have_excess_primes_and_nonword_pivots() {
    let huge = (BigInt::one() << 137usize) + 1;
    for pivot in [BigInt::from(6), huge] {
        let a = DenseMatrix::new(
            3,
            4,
            vec![
                pivot.clone(),
                10.into(),
                15.into(),
                21.into(),
                0.into(),
                &pivot * 4,
                12.into(),
                10.into(),
                0.into(),
                0.into(),
                &pivot * 5,
                9.into(),
            ],
        )
        .unwrap();
        assert_eq!(sparse(&a).smith_factors().unwrap(), reference(&a));
    }
}

#[test]
fn carry_safe_lifts_recover_exact_power_and_zero_layers() {
    let p = 18_446_744_073_709_551_557_u64;
    let field = Zp64::new(p).unwrap();
    let unit = BigInt::from(p - 1);
    for depth in [1_u32, 2, 4, 7] {
        // det = (p-1)^2 * p^depth and both B and C have nontrivial lifts.
        let square = &unit * &unit;
        let a = DenseMatrix::new(
            2,
            2,
            vec![
                unit.clone(),
                2.into(),
                square,
                &unit * (BigInt::from(p).pow(depth) + 2),
            ],
        )
        .unwrap();
        let mut counts = vec![0; depth as usize + 2];
        counts[0] = 1;
        counts[depth as usize] = 1;
        assert_eq!(
            sparse(&a)
                .smith_multiplicities(field, depth as usize + 1)
                .unwrap(),
            counts
        );
    }
}

#[test]
fn sparse_width_and_duplicate_entries_survive_field_projection() {
    let last = usize::MAX - 1;
    let matrix = SparseIntegerMatrix::from_triplets(
        3,
        usize::MAX,
        [
            (2, last, 17.into()),
            (0, 3, 2.into()),
            (2, last, (-5).into()),
            (1, 4, 9.into()),
            (1, 4, (-9).into()),
        ],
    )
    .unwrap();
    assert_eq!(matrix.row(1), Some([].as_slice()));
    assert_eq!(matrix.smith_factors().unwrap(), [2.into(), 12.into()]);
    let f = Zp64::new(5).unwrap();
    let (mut rows, mut columns) = matrix.modular_image(f).unwrap().try_pivot_minor().unwrap();
    rows.sort_unstable();
    columns.sort_unstable();
    assert_eq!(rows, [0, 2]);
    assert_eq!(columns, [3, last]);
    assert_eq!(
        matrix
            .smith_multiplicities(Zp64::new(2).unwrap(), 3)
            .unwrap(),
        [0, 1, 1, 1]
    );
    assert_eq!(matrix.smith_multiplicities(f, 0).unwrap(), [3]);
    assert!(matches!(
        matrix.smith_multiplicities(f, usize::MAX),
        Err(NormalFormError::Shape(_))
    ));
    assert!(matches!(
        SparseIntegerMatrix::from_triplets(1, 1, [(1, 0, BigInt::ZERO)]),
        Err(NormalFormError::SparseIndex { .. })
    ));
}

#[test]
fn explicit_limits_and_cancellation_stop_sparse_reduction() {
    let matrix = incidence(20);
    let limits = NormalFormLimits::unbounded();
    assert!(matches!(
        matrix.smith_factors_with_limits(limits.with_max_operations(0)),
        Err(NormalFormError::Operations { .. })
    ));
    assert!(matches!(
        matrix.smith_factors_with_limits(limits.with_max_matrix_entries(38)),
        Err(NormalFormError::MatrixEntries { .. })
    ));
    assert!(matches!(
        matrix.smith_factors_with_limits(limits.with_max_coefficient_bits(1)),
        Err(NormalFormError::CoefficientBits { .. })
    ));
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        assert!(matches!(
            matrix.smith_factors(),
            Err(NormalFormError::Cancelled(_))
        ));
        assert!(matches!(
            matrix.smith_multiplicities(Zp64::new(2).unwrap(), 2),
            Err(NormalFormError::Cancelled(_))
        ));
    });
}

#[test]
fn high_fill_pivot_block_lifts_at_full_rank_minus_one() {
    // A is integrally equivalent to diag(B, p^3): subtract a row and a
    // column of B to hide the extra diagonal entry. The sparse random
    // pattern is fixed, and B is proved nonsingular modulo p independently.
    let p = 65_537u64;
    let field = Zp64::new(p).unwrap();
    let n = 256;
    let mut seed = 10;
    let mut core = Vec::new();
    for i in 0..n {
        for k in 0..7 {
            let j = if k == 0 {
                i
            } else {
                (splitmix64(&mut seed) % n as u64) as usize
            };
            let v = BigInt::from(splitmix64(&mut seed) % (p - 1) + 1);
            core.push((i, j, v));
        }
    }
    let b = SparseIntegerMatrix::from_triplets(n, n, core).unwrap();
    let image = b.modular_image(field).unwrap();
    assert!(image.prefers_krylov().unwrap());
    assert_eq!(image.try_rank().unwrap(), n);
    let mut entries = vec![(n, n, BigInt::from(p).pow(3))];
    for (i, j, v) in b.triplets() {
        entries.push((i, j, v.clone()));
        if i == 0 {
            entries.push((n, j, -v));
        }
        if j == 0 {
            entries.push((i, n, -v));
        }
        if i == 0 && j == 0 {
            entries.push((n, n, v.clone()));
        }
    }
    let a = SparseIntegerMatrix::from_triplets(n + 1, n + 1, entries).unwrap();
    assert_eq!(a.smith_multiplicities(field, 2).unwrap(), [n, 0, 1]);
    assert_eq!(a.smith_multiplicities(field, 4).unwrap(), [n, 0, 0, 1, 0]);
}

#[test]
fn high_valence_vertex_does_not_require_a_dense_transform() {
    for n in [64, 256, 1024] {
        let entries = (0..n).flat_map(|i| [(0, i, BigInt::one()), (i + 1, i, (-1).into())]);
        let star = SparseIntegerMatrix::from_triplets(n + 1, n, entries).unwrap();
        let start = Instant::now();
        assert_eq!(star.smith_factors().unwrap(), vec![BigInt::one(); n]);
        eprintln!("star n={n}: {:?}", start.elapsed());
    }
}

#[test]
fn mixed_diagonal_orders_sort_each_prime_valuation_independently() {
    let mut seed = 12;
    for n in (1..=35).chain([127, 128, 129, 997]) {
        let mut entries = vec![BigInt::one(); n];
        let mut expected = entries.clone();
        for p in [2, 3, 5, 11] {
            let mut powers: Vec<_> = (0..n)
                .map(|_| BigInt::from(p).pow((splitmix64(&mut seed) % 8) as u32))
                .collect();
            for (v, power) in entries.iter_mut().zip(&powers) {
                *v *= power;
            }
            powers.sort_unstable();
            for (v, power) in expected.iter_mut().zip(powers) {
                *v *= power;
            }
        }
        let diagonal = entries.into_iter().enumerate().map(|(i, v)| (i, i, v));
        let matrix = SparseIntegerMatrix::from_triplets(n, n, diagonal).unwrap();
        assert_eq!(matrix.smith_factors().unwrap(), expected);
    }
}

#[test]
fn disconnected_torsion_uses_component_local_lifts_and_global_divisibility() {
    for pairs in [4, 64, 512] {
        // Each pair contributes Z/8 and Z/9, globally one Z/72.
        let blocks = (0..2 * pairs).flat_map(|i| {
            let d = if i % 2 == 0 { 8 } else { 9 };
            let j = 2 * i;
            [
                (j, j, 2.into()),
                (j, j + 1, 3.into()),
                (j + 1, j, 2.into()),
                (j + 1, j + 1, (3 + d).into()),
                (j + 1, j + 4 * pairs, d.into()),
            ]
        });
        let a = SparseIntegerMatrix::from_triplets(4 * pairs, 8 * pairs, blocks).unwrap();
        // The extra column generates the same second-row subgroup as
        // subtracting the first row; the leading entries have gcd 1.
        let factors = a.smith_factors().unwrap();
        assert_eq!(factors.len(), 4 * pairs);
        assert!(factors[..3 * pairs].iter().all(One::is_one));
        assert!(factors[3 * pairs..].iter().all(|d| d == &BigInt::from(72)));
        assert_eq!(
            a.smith_multiplicities(Zp64::new(2).unwrap(), 4).unwrap(),
            [3 * pairs, 0, 0, pairs, 0]
        );
    }
}

#[test]
fn connected_cyclic_operator_requires_a_nontrivial_divided_schur_solve() {
    // A=2I-5P for one n-cycle P. A maximal proper minor is a unit at 3,
    // while v₃(5ⁿ-2ⁿ)=1+v₃(n). Every tested n has v₃(n)=2.
    let field = Zp64::new(3).unwrap();
    for n in [36, 72, 144] {
        let entries = (0..n).flat_map(|i| [(i, i, 2.into()), (i, (i + 1) % n, (-5).into())]);
        let matrix = SparseIntegerMatrix::from_triplets(n, n, entries).unwrap();
        let start = Instant::now();
        assert_eq!(
            matrix.smith_multiplicities(field, 2).unwrap(),
            [n - 1, 0, 1]
        );
        let p2 = start.elapsed();
        let start = Instant::now();
        assert_eq!(
            matrix.smith_multiplicities(field, 4).unwrap(),
            [n - 1, 0, 0, 1, 0]
        );
        eprintln!("cyclic n={n}: mod 9 {p2:?}, mod 81 {:?}", start.elapsed());
    }
}

#[test]
fn markowitz_incidence_scales_without_basis_transforms() {
    for n in [64, 128, 256, 1024, 4096, 8192] {
        let matrix = incidence(n);
        let start = Instant::now();
        let factors = matrix
            .smith_factors_with_limits(NormalFormLimits::unbounded().with_max_matrix_entries(2 * n))
            .unwrap();
        let sparse_time = start.elapsed();
        assert_eq!(factors.len(), n);
        assert!(factors[..n - 1].iter().all(One::is_one));
        assert_eq!(factors[n - 1], BigInt::from(2));
        if n <= 256 {
            let mut dense = DenseMatrix::from_fn(n, n, |_, _| BigInt::ZERO).unwrap();
            for (i, j, v) in matrix.triplets() {
                dense[(i, j)] = v.clone();
            }
            let start = Instant::now();
            assert_eq!(reference(&dense), factors);
            eprintln!(
                "incidence n={n}: dense {:?}, sparse {sparse_time:?}",
                start.elapsed()
            );
        } else {
            eprintln!("incidence n={n}: sparse {sparse_time:?}");
        }
    }
}

fn incidence(n: usize) -> SparseIntegerMatrix {
    let path = (0..n - 1).flat_map(|i| [(i, i, BigInt::one()), (i, i + 1, (-1).into())]);
    SparseIntegerMatrix::from_triplets(n, n, path.chain([(n - 1, 0, 2.into())])).unwrap()
}

fn reference(a: &DenseMatrix<BigInt>) -> Vec<BigInt> {
    let (d, _, _) = integer_smith_form(a).unwrap();
    (0..d.rows().min(d.cols()))
        .map(|i| d[(i, i)].clone())
        .filter(|v| !v.is_zero())
        .collect()
}

fn sparse(a: &DenseMatrix<BigInt>) -> SparseIntegerMatrix {
    let entries = (0..a.rows()).flat_map(|i| (0..a.cols()).map(move |j| (i, j, a[(i, j)].clone())));
    SparseIntegerMatrix::from_triplets(a.rows(), a.cols(), entries).unwrap()
}
