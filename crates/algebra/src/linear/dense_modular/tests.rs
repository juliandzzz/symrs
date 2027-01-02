use super::*;

#[test]
fn dense_signed_determinants_cover_row_swaps_and_multilimb_coefficients() {
    // dI + J has eigenvalues d (n-1 times) and d+n.
    let d = -(BigInt::one() << 70_usize) - 45_u32;
    for n in [7, 37, 71] {
        let expected = d.pow(n as u32 - 1) * (&d + n);
        for swap in [false, true] {
            let a = DenseMatrix::from_fn(n, n, |i, j| {
                let row = if swap && i < 2 { 1 - i } else { i };
                if row == j { &d + 1_u8 } else { BigInt::one() }
            })
            .unwrap();
            let det = determinant(&a).unwrap().unwrap();
            assert_eq!(if swap { -det } else { det }, expected);
        }
    }
}

#[test]
fn rref_replaces_bad_pivots_and_rejects_premature_reconstruction() {
    // The first prime loses the first pivot but not the rank. Even when
    // a fraction fits the early images it must hold in every original row.
    let p = BigInt::from(image_fields(3).next().unwrap().characteristic());
    let large = (BigInt::one() << 180_usize) + 1_u8;
    let a = DenseMatrix::new(
        3,
        4,
        vec![
            p.clone(),
            1.into(),
            1.into(),
            0.into(),
            0.into(),
            0.into(),
            1.into(),
            large.clone(),
            p.clone(),
            1.into(),
            2.into(),
            large.clone(),
        ],
    )
    .unwrap();
    let reduced = rref(&a).unwrap().unwrap();
    assert_eq!(reduced.pivots, vec![0, 2]);
    let mut actual = vec![vec![BigRational::zero(); 4]; 3];
    for (i, j, x) in reduced.entries {
        actual[i][j] = x;
    }
    assert_eq!(actual[0][1], BigRational::new(1.into(), p.clone()));
    assert_eq!(actual[0][3], BigRational::new(-&large, p));
    assert_eq!(actual[1][3], BigRational::from_integer(large));
    assert!(actual[2].iter().all(Zero::is_zero));
}

#[test]
fn rank_loss_does_not_certify_an_incomplete_row_space() {
    let zero = DenseMatrix::from_fn(4, 5, |_, _| BigInt::zero()).unwrap();
    let reduced = rref(&zero).unwrap().unwrap();
    assert!(reduced.pivots.is_empty() && reduced.entries.is_empty());
    let p = BigInt::from(image_fields(4).next().unwrap().characteristic());
    let a =
        DenseMatrix::from_fn(4, 4, |i, j| if i == j { p.clone() } else { BigInt::zero() }).unwrap();
    assert_eq!(rref(&a).unwrap().unwrap().pivots, [0, 1, 2, 3]);
    assert_eq!(determinant(&a).unwrap(), Some(p.pow(4)));
}

fn random_matrix(n: usize, m: usize) -> DenseMatrix<BigInt> {
    let mut seed = 0xdead_beef_cafe_babe_u64;
    DenseMatrix::from_fn(n, m, |_, _| {
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut v = (seed ^ (seed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        v ^= v >> 31;
        let magnitude = BigInt::from(100_000_000 + v % 900_000_000);
        if v >> 63 == 0 { magnitude } else { -magnitude }
    })
    .unwrap()
}

#[test]
fn wide_rref_reduces_shared_factors_and_canonicalizes_zeros() {
    let d = ((BigInt::one() << 127_usize) - 1_u8) * 30_u8;
    let nums = [0, 6, -10, 15, 1];
    let n = nums.len();
    let a = DenseMatrix::from_fn(n, n + 1, |i, j| {
        if i == j {
            d.clone()
        } else if j == n {
            BigInt::from(nums[i])
        } else {
            BigInt::zero()
        }
    })
    .unwrap();
    let r = rref(&a).unwrap().unwrap();
    assert_eq!(r.pivots, (0..n).collect::<Vec<_>>());
    let free: Vec<_> = r.entries.into_iter().filter(|(_, j, _)| *j == n).collect();
    assert_eq!(free.len(), n - 1);
    for (i, _, x) in free {
        assert_eq!(
            x.into_raw(),
            BigRational::new(nums[i].into(), d.clone()).into_raw()
        );
    }
}

#[test]
fn nine_digit_full_column_rank_gives_identity_even_with_extra_rows() {
    for rows in [71, 79] {
        let a = random_matrix(rows, 71);
        let reduced = rref(&a).unwrap().unwrap();
        assert_eq!(reduced.pivots, (0..71).collect::<Vec<_>>());
        assert_eq!(reduced.entries.len(), 71);
        for (i, entry) in reduced.entries.into_iter().enumerate() {
            assert_eq!(entry, (i, i, BigRational::one()));
        }
    }
}

#[test]
fn nine_digit_wide_rref_satisfies_every_original_equation() {
    for (m, n, rank) in [(71, 80, 71), (70, 75, 69)] {
        let mut a = random_matrix(m, n);
        if m > rank {
            for j in 0..n {
                a[(1, j)] = a[(0, j)].clone();
            }
        }
        let reduced = rref(&a).unwrap().unwrap();
        assert_eq!(reduced.pivots, (0..rank).collect::<Vec<_>>());
        let mut columns = vec![vec![BigRational::zero(); rank]; n];
        for (i, j, x) in reduced.entries {
            assert!(!x.is_zero() && columns[j][i].is_zero());
            columns[j][i] = x;
        }
        for (j, column) in columns.iter().enumerate() {
            if j < rank {
                for (i, x) in column.iter().enumerate() {
                    assert_eq!(x, &BigRational::from_integer(BigInt::from(i == j)));
                }
                continue;
            }
            // Clear each returned column independently, then check A_P X = A_F.
            let d = column
                .iter()
                .fold(BigInt::one(), |d, x| crate::integer_lcm(&d, x.denom()));
            let scaled: Vec<_> = column
                .iter()
                .map(|x| x.numer() * (&d / x.denom()))
                .collect();
            for row in a.as_slice().chunks_exact(n) {
                let dot: BigInt = row.iter().zip(&scaled).map(|(x, y)| x * y).sum();
                assert_eq!(dot, &row[j] * &d);
            }
        }
    }
}

#[test]
fn large_unimodular_update_preserves_the_known_determinant() {
    let n = 300;
    let diagonal: Vec<_> = image_fields(n)
        .skip(1)
        .take(n)
        .map(|field| BigInt::from(field.characteristic()))
        .collect();
    // A = (I + 1 vᵀ) D, with vᵀ1 = 0, followed by one row swap.
    let mut a = DenseMatrix::from_fn(n, n, |i, j| {
        let v = if j % 2 == 0 { 1 } else { -1 };
        &diagonal[j] * (v + i32::from(i == j))
    })
    .unwrap();
    a.swap_rows(0, 1);
    assert_eq!(
        determinant(&a).unwrap(),
        Some(-diagonal.iter().product::<BigInt>())
    );
}

#[test]
#[ignore = "release scaling measurements"]
fn dense_scaling() {
    use std::{hint::black_box, time::Instant};
    eprintln!("rayon threads: {}", rayon::current_num_threads());
    for n in [71, 200, 300, 377, 437] {
        let a = random_matrix(n, n);
        let start = Instant::now();
        let d = black_box(determinant(&a).unwrap().unwrap());
        eprintln!(
            "det {n}: {:?}, bits={}, mod101={}",
            start.elapsed(),
            d.bits(),
            d % 101_u32
        );
    }
    for (n, m) in [(71, 71), (70, 75), (71, 80), (71, 72), (100, 120)] {
        let a = random_matrix(n, m);
        let start = Instant::now();
        let r = black_box(rref(&a).unwrap().unwrap());
        eprintln!(
            "rref {n}x{m}: {:?}, pivots={}, entries={}",
            start.elapsed(),
            r.pivots.len(),
            r.entries.len()
        );
        if m > n {
            let left = DenseMatrix::from_fn(n, n, |i, j| a[(i, j)].clone()).unwrap();
            let b = DenseMatrix::from_fn(n, m - n, |i, j| a[(i, n + j)].clone()).unwrap();
            let start = Instant::now();
            let x = black_box(solve_integer(&left, &b).unwrap().unwrap());
            eprintln!("solve {n}x{n} with {} RHS: {:?}", m - n, start.elapsed());
            assert_eq!(r.pivots, (0..n).collect::<Vec<_>>());
            for (i, j, c) in r.entries {
                if j >= n {
                    assert_eq!(x[(i, j - n)], c);
                }
            }
        }
    }
}

fn bareiss(mut a: DenseMatrix<BigInt>) -> BigInt {
    let n = a.rows();
    let mut previous = BigInt::one();
    let mut sign = BigInt::one();
    for k in 0..n {
        let Some(pivot) = (k..n).find(|&r| !a[(r, k)].is_zero()) else {
            return BigInt::zero();
        };
        if pivot != k {
            a.swap_rows(k, pivot);
            sign = -sign;
        }
        for i in k + 1..n {
            for j in k + 1..n {
                a[(i, j)] = (&a[(k, k)] * &a[(i, j)] - &a[(i, k)] * &a[(k, j)]) / &previous;
            }
        }
        previous = a[(k, k)].clone();
    }
    sign * previous
}

#[test]
fn blocked_determinants_match_fraction_free_elimination() {
    for n in [0, 1, 7, 31, 47, 48, 65] {
        let mut a = random_matrix(n, n);
        if n > 1 {
            a[(0, 0)] = BigInt::zero();
        }
        let expected = bareiss(a.clone());
        assert_eq!(determinant(&a).unwrap(), Some(expected.clone()));
        if n >= 48 {
            let bound = hadamard::refined_bound(&a).unwrap().unwrap();
            assert!(&expected * &expected <= bound);
            let image = Echelon::compute(&a, image_fields(n).next().unwrap()).unwrap();
            let d = determinant_divisor(&a, &image).unwrap();
            assert!((&expected % &d).is_zero());
            assert_eq!(
                determinant_crt(&a, &bound, &d, None).unwrap(),
                Some(expected)
            );
        }
    }
}

#[test]
fn inverse_including_full_width_and_bad_primes() {
    let n = 67;
    let mut a = random_matrix(n, n);
    a[(0, 0)] = BigInt::zero();
    for p in [
        image_fields(n).next().unwrap().characteristic(),
        1_000_000_007,
        18_446_744_073_709_551_557,
    ] {
        let f = Zp64::new(p).unwrap();
        let inv = invert_mod_p(&a, f).unwrap().unwrap();
        for i in 0..n {
            for j in 0..n {
                let dot = (0..n).fold(0, |acc, k| {
                    f.add(acc, f.mul(f.reduce_bigint(&a[(i, k)]), inv[(k, j)]))
                });
                assert_eq!(dot, u64::from(i == j));
            }
        }
    }
    let f = image_fields(n).next().unwrap();
    let bad = DenseMatrix::from_fn(n, n, |i, j| {
        if i != j {
            BigInt::zero()
        } else if i == 0 {
            BigInt::from(f.characteristic())
        } else {
            BigInt::one()
        }
    })
    .unwrap();
    assert!(invert_mod_p(&bad, f).unwrap().is_none());
    let b = DenseMatrix::from_fn(n, 2, |i, j| BigInt::from(i + j + 1)).unwrap();
    let x = solve_integer(&bad, &b).unwrap().unwrap();
    assert_eq!(
        x[(0, 1)],
        BigRational::new(2.into(), f.characteristic().into())
    );
    assert_eq!(determinant(&bad).unwrap(), Some(f.characteristic().into()));
    let divisor = BigInt::from(f.characteristic());
    assert_eq!(
        determinant_crt(&bad, &(&divisor * &divisor), &divisor, None).unwrap(),
        Some(divisor)
    );
}

#[test]
fn interleaved_free_columns_and_bad_basis_are_certified_on_all_rows() {
    let n = 53;
    let p = BigInt::from(image_fields(n).next().unwrap().characteristic());
    // The first modular image loses the leading pivot and, separately,
    // the final independent row. Both errors must be rejected.
    for rank_loss in [true, false] {
        let a = DenseMatrix::from_fn(n + 3, n + 5, |i, j| {
            let row = (i + 17) % (n + 1);
            match (row, j) {
                (0, 0) => p.clone(),
                (0, 1) => 1.into(),
                (r, c) if r == n && c == n + 4 && rank_loss => p.clone(),
                (r, c) if r > 0 && r < n && c == r + 2 => 2.into(),
                (r, c) if r > 0 && r < n && c == n + 2 => (-3).into(),
                _ => BigInt::zero(),
            }
        })
        .unwrap();
        let mut expected = vec![0];
        expected.extend(3..n + 2);
        if rank_loss {
            expected.push(n + 4);
        }
        let r = rref(&a).unwrap().unwrap();
        assert_eq!(r.pivots, expected);
        assert!(
            r.entries
                .contains(&(0, 1, BigRational::new(1.into(), p.clone())))
        );
        let basis = nullspace_integer(&a).unwrap().unwrap();
        assert_eq!(basis.len(), a.cols() - expected.len());
        for v in basis {
            for row in a.as_slice().chunks(a.cols()) {
                let dot: BigRational = v.iter().zip(row).map(|(x, y)| x * y).sum();
                assert!(dot.is_zero());
            }
        }
    }
}

#[test]
fn singular_modular_images_and_singular_solutions_are_distinct() {
    let n = 49;
    let a = DenseMatrix::from_fn(n, n, |i, j| {
        BigInt::from((i + 1) % n == j || (i == 0 && j == 0))
    })
    .unwrap();
    let mut singular = a.clone();
    for j in 0..n {
        singular[(0, j)] = singular[(1, j)].clone();
    }
    assert_eq!(determinant(&singular).unwrap(), Some(BigInt::zero()));
    assert_eq!(inverse_integer(&singular).unwrap(), None);
    let empty = DenseMatrix::new(n, 0, vec![]).unwrap();
    assert_eq!(solve_integer(&singular, &empty).unwrap(), None);
    assert_eq!(solve_integer(&a, &empty).unwrap().unwrap().cols(), 0);
    let inv = inverse_integer(&a).unwrap().unwrap();
    let q =
        DenseMatrix::from_fn(n, n, |i, j| BigRational::from_integer(a[(i, j)].clone())).unwrap();
    let id =
        DenseMatrix::from_fn(n, n, |i, j| BigRational::from_integer(BigInt::from(i == j))).unwrap();
    assert_eq!(q.multiply(&inv).unwrap(), id);
}

#[test]
fn multilimb_solutions_and_joint_row_clearing_match_exact_field() {
    use crate::linear::exact_field;
    let h = (BigInt::one() << 1025_usize) + 7;
    let q = |x: i64, y: i64| BigRational::new(x.into(), y.into());
    let a = DenseMatrix::new(
        2,
        2,
        vec![q(0, 1), q(-2, 3), BigRational::new(h, 13.into()), q(1, 7)],
    )
    .unwrap();
    let b = DenseMatrix::new(2, 2, vec![q(1, 11), q(4, 5), q(-1, 17), q(5, 2)]).unwrap();
    assert_eq!(
        solve_rational(&a, &b).unwrap(),
        exact_field::solve(&a, &b).unwrap()
    );
    assert_eq!(
        inverse_rational(&a).unwrap(),
        exact_field::inverse(&a).unwrap()
    );
    assert_eq!(
        determinant_rational(&a).unwrap(),
        exact_field::determinant(&a).unwrap()
    );
    let wide = DenseMatrix::new(
        2,
        3,
        vec![q(1, 7), q(1, 5), q(-7, 3), q(1, 3), q(1, 2), q(1, 7)],
    )
    .unwrap();
    let r = rref_rational(&wide).unwrap().unwrap();
    let direct = exact_field::rref(&wide).unwrap();
    assert_eq!(r.pivots, direct.pivots);
    for (i, j, x) in r.entries {
        assert_eq!(x, direct.matrix[(i, j)]);
    }
    assert_eq!(
        nullspace_rational(&wide).unwrap().unwrap(),
        exact_field::nullspace(&wide).unwrap()
    );
    assert_eq!(determinant_rational(&wide).unwrap(), None);
    let raw = DenseMatrix::new(1, 1, vec![BigRational::new_raw(1.into(), 0.into())]).unwrap();
    assert_eq!(inverse_rational(&raw).unwrap(), None);
}

#[test]
fn empty_shapes_and_cancellation_are_preserved() {
    use symrs_core::{CancellationToken, with_cancellation};
    let a = DenseMatrix::new(0, 0, vec![]).unwrap();
    let b = DenseMatrix::new(0, 3, vec![]).unwrap();
    assert_eq!(solve_integer(&a, &b).unwrap().unwrap().cols(), 3);
    assert_eq!(nullspace_integer(&b).unwrap().unwrap().len(), 3);
    assert_eq!(inverse_integer(&b).unwrap(), None);
    let too_wide = DenseMatrix::new(0, usize::MAX, vec![]).unwrap();
    assert_eq!(nullspace_integer(&too_wide).unwrap(), None);
    assert_eq!(determinant(&b).unwrap(), None);
    let token = CancellationToken::new();
    token.cancel();
    with_cancellation(&token, || {
        assert!(solve_integer(&a, &b).is_err());
        assert!(determinant(&a).is_err());
        assert!(rref(&a).is_err());
        let q = DenseMatrix::<BigRational>::new(0, 0, vec![]).unwrap();
        assert!(super::super::exact_field::rref(&q).is_err());
    });
}

#[test]
fn denominator_grows_after_parallel_prefix() {
    let n = 129;
    let large = (BigInt::one() << 600_usize) + BigInt::from(13);
    let a = DenseMatrix::from_fn(n, n, |i, j| {
        if i != j {
            return BigInt::zero();
        }
        match i {
            0 => 2.into(),
            9 => 3.into(),
            17 => 7.into(),
            128 => large.clone(),
            _ => 1.into(),
        }
    })
    .unwrap();
    let b = DenseMatrix::from_fn(n, 1, |_, _| BigInt::one()).unwrap();
    let x = solve_integer(&a, &b).unwrap().unwrap();
    for i in 0..n {
        assert_eq!(x[(i, 0)], BigRational::new(1.into(), a[(i, i)].clone()));
    }
}

#[test]
fn refined_bound_needs_just_one_image_on_dense_data() {
    let n = 129;
    let a = random_matrix(n, n);
    let field = image_fields(n).next().unwrap();
    let image = Echelon::compute(&a, field).unwrap();
    let d = determinant_divisor(&a, &image).unwrap();
    let improved = hadamard::refined_bound(&a).unwrap().unwrap();
    assert!((&d * field.characteristic()).pow(2) > (&improved << 2_usize));
    let full = squared_bound(&a, None).unwrap();
    assert_eq!(
        determinant(&a).unwrap(),
        determinant_crt(&a, &full, &BigInt::one(), None).unwrap()
    );
}

#[test]
fn rational_dispatch_preserves_modular_certification_failure() {
    use crate::RationalField;
    use crate::linear::exact_field::{FieldError, MatrixField, UncertifiedRational};
    let invalid = DenseMatrix::new(1, 1, vec![BigRational::new_raw(1.into(), 0.into())]).unwrap();
    assert_eq!(
        RationalField.rref(&invalid),
        Err(FieldError::Arithmetic(UncertifiedRational))
    );
    assert_eq!(
        RationalField.rank(&invalid),
        Err(FieldError::Arithmetic(UncertifiedRational))
    );
    assert_eq!(
        RationalField.determinant(&invalid),
        Err(FieldError::Arithmetic(UncertifiedRational))
    );
}

#[test]
fn native_pluq_matches_field_elimination_across_panels_and_moduli() {
    use crate::linear::exact_field::{self, MatrixField};
    for (n, p) in [(7, 2), (64, 65537), (131, 16_777_213), (65, WIDE)] {
        let f = Zp64::new(p).unwrap();
        let mut state = 0x4267_0136_9d24_7ec7_u64;
        let mut random = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            f.normalize(state)
        };
        let a = DenseMatrix::from_fn(n, n, |_, _| random()).unwrap();
        let b = DenseMatrix::from_fn(n, 67, |_, _| random()).unwrap();
        let image = Echelon::compute_residues(a.as_slice(), n, n, f).unwrap();
        let expected = exact_field::solve_with(&f, &a, &b).unwrap();
        if n >= 64 {
            assert!(expected.is_some());
        }
        assert_eq!(image.solve(&b).unwrap(), expected);
        assert_eq!(f.solve(&a, &b).unwrap(), expected);
        assert_eq!(
            image.determinant(),
            exact_field::determinant_with(&f, &a).unwrap()
        );
        assert_eq!(
            f.inverse(&a).unwrap(),
            exact_field::inverse_with(&f, &a).unwrap()
        );
        assert_eq!(
            image.into_rref().unwrap(),
            exact_field::rref_with(&f, a.clone()).unwrap()
        );
        // Force skipped and dependent columns in multiple panels, a row
        // swap, an incomplete trailing panel and nonzero inconsistent RHS.
        let wide = DenseMatrix::from_fn(n + 3, n + 13, |i, j| {
            if j >= n {
                return b[(i % n, j - n)];
            }
            if i == 0 || i > n || j % 13 == 0 {
                return 0;
            }
            a[(i - 1, if j == 34 { 1 } else { j })]
        })
        .unwrap();
        let reduced = exact_field::rref_with(&f, wide.clone()).unwrap();
        assert_eq!(f.rank(&wide).unwrap(), reduced.pivots.len());
        assert_eq!(f.rref(&wide).unwrap(), reduced);
        assert_eq!(
            f.nullspace(&wide).unwrap(),
            exact_field::nullspace_with(&f, &wide).unwrap()
        );
        assert_eq!(
            f.rref_augmented(wide.clone(), n).unwrap(),
            exact_field::rref_augmented_with(&f, wide, n).unwrap()
        );
    }
}

#[test]
fn residue_boundary_checks_lengths_reduces_and_preserves_empty_shapes() {
    use crate::linear::exact_field::{FieldError, MatrixField};
    let f = Zp64::new(7).unwrap();
    assert!(matches!(
        Echelon::compute_residues(&[0], 2, 2, f),
        Err(FieldError::Shape(_))
    ));
    assert!(matches!(
        Echelon::compute_residues(&[], usize::MAX, 2, f),
        Err(FieldError::Shape(_))
    ));
    let image = Echelon::compute_residues(&[7, 8, 10, 14], 2, 2, f).unwrap();
    assert_eq!(image.pivot_rows(), [1, 0]);
    assert_eq!(image.pivot_columns(), [0, 1]);
    assert_eq!(image.determinant(), Some(4));
    let y = DenseMatrix::new(2, 1, vec![20, 10]).unwrap();
    assert_eq!(image.solve(&y).unwrap().unwrap().as_slice(), [1, 6]);
    let singular = DenseMatrix::new(2, 2, vec![1, 2, 2, 4]).unwrap();
    assert_eq!(f.inverse(&singular).unwrap(), None);
    assert_eq!(f.solve(&singular, &y).unwrap(), None);
    assert_eq!(f.determinant(&singular).unwrap(), Some(0));
    assert_eq!(f.determinant(&y).unwrap(), None);
    let empty = DenseMatrix::new(0, 0, vec![]).unwrap();
    assert_eq!(f.inverse(&empty).unwrap(), Some(empty.clone()));
    assert_eq!(f.determinant(&empty).unwrap(), Some(1));
    for (r, c) in [(0, 5), (0, usize::MAX), (usize::MAX, 0)] {
        let a = DenseMatrix::new(r, c, vec![]).unwrap();
        assert_eq!(f.rref(&a).unwrap().matrix, a);
    }
    let huge = DenseMatrix::new(0, usize::MAX, vec![]).unwrap();
    assert!(f.nullspace(&huge).is_err());
}

#[test]
fn blocked_residues_honor_meter_and_cancellation_during_factor_and_solve() {
    use crate::linear::exact_field::FieldError;
    let f = Zp64::new(65537).unwrap();
    let a = DenseMatrix::from_fn(64, 64, |i, j| 1 + u64::from(i == j)).unwrap();
    let mut work = 0;
    let result = Echelon::compute_residues_metered(a.as_slice(), 64, 64, f, &mut |n| {
        work += n;
        if work > 5000 {
            Err(Cancelled::timeout())
        } else {
            Ok(())
        }
    });
    assert!(matches!(result, Err(FieldError::Cancelled(e)) if e.is_timeout()));
    let image = Echelon::compute_residues(a.as_slice(), 64, 64, f).unwrap();
    let mut stop = |_| Err(Cancelled::requested());
    assert!(image.solve_metered(&a, &mut stop).is_err());
    assert!(image.into_rref_metered(&mut stop).is_err());
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        assert!(determinant_mod_p_residues(&a, f).is_err());
        assert!(rref_mod_p_residues(&a, f).is_err());
        assert!(nullspace_mod_p_residues(&a, f).is_err());
    });
}

pub(super) fn residues(rows: usize, cols: usize, field: Zp64, mut seed: u64) -> DenseMatrix<u64> {
    DenseMatrix::from_fn(rows, cols, |_, _| {
        field.normalize(crate::modular::ff_kernel::splitmix64(&mut seed))
    })
    .unwrap()
}

pub(super) const LARGE: u64 = 4_611_686_018_427_387_847;
pub(super) const WIDE: u64 = 18_446_744_073_709_551_557;

#[test]
fn dixon_lifts_mixed_precision_batches_without_narrowing_full_width_digits() {
    let n = 35;
    let a = DenseMatrix::from_fn(n, n, |i, j| {
        let row = (i + 1) % n;
        BigInt::from(if j == row { -3 } else { 0 })
    })
    .unwrap();
    for p in [16_777_213, LARGE, WIDE] {
        let field = Zp64::new(p).unwrap();
        let inverse = invert_mod_p(&a, field).unwrap().unwrap().into_entries();
        for shift in [56, 179] {
            let rhs = DenseMatrix::from_fn(n, n + 2, |i, j| {
                let c = BigInt::from((i + 1) * (j + 1));
                if j % 3 == 0 {
                    c
                } else {
                    (BigInt::one() << shift) - c
                }
            })
            .unwrap();
            let solution = dixon::lift(&a, &rhs, inverse.clone(), field)
                .unwrap()
                .unwrap();
            assert_eq!(solution.len(), rhs.cols());
            for (j, column) in solution.into_iter().enumerate() {
                let expected =
                    (0..n).map(|i| BigRational::new(-&rhs[((i + n - 1) % n, j)], 3.into()));
                assert!(column.fractions().eq(expected));
            }
        }
    }
}

#[test]
fn dixon_recovers_a_dense_block_of_known_rational_solutions() {
    // A/3 = 2 I + J; column j of (A/3) X is twice the column plus its sum.
    let n = 129;
    let x = |i: usize, j: usize| ((i * 43 + j * 7) % 29) as i64 - 14;
    let a = DenseMatrix::from_fn(n, n, |i, j| BigInt::from(if i == j { 9 } else { 3 })).unwrap();
    let sums: Vec<i64> = (0..n).map(|j| (0..n).map(|i| x(i, j)).sum()).collect();
    let b = DenseMatrix::from_fn(n, n, |i, j| BigInt::from(2 * x(i, j) + sums[j])).unwrap();
    let solved = solve_integer(&a, &b).unwrap().unwrap();
    for i in 0..n {
        for j in 0..n {
            assert_eq!(solved[(i, j)], BigRational::new(x(i, j).into(), 3.into()));
        }
    }
}

#[test]
fn failed_dixon_certificate_stops_at_the_proven_bound() {
    let a = DenseMatrix::new(1, 1, vec![BigInt::one()]).unwrap();
    let wrong_inverse = vec![0];
    assert!(
        dixon::lift(&a, &a, wrong_inverse, Zp64::new(7).unwrap())
            .unwrap()
            .is_none()
    );
}
