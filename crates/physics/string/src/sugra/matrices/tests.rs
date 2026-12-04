use super::*;

#[test]
fn d10_chiral_blocks_are_symmetric_and_satisfy_clifford_relations() {
    let matrices = d10_sigma_matrices();
    for sigma in matrices.sigma().iter().chain(matrices.sigma_tilde()) {
        assert_symmetric(&sigma.map(|row| row.map(i32::from)));
    }
    let upper = matrices.sigma().map(|m| m.map(|row| row.map(i32::from)));
    let lower = matrices
        .sigma_tilde()
        .map(|m| m.map(|row| row.map(i32::from)));
    for (a, sigma_a) in upper.iter().enumerate() {
        for (b, sigma_b) in upper.iter().enumerate() {
            assert_clifford_pair(
                a,
                b,
                &multiply(sigma_a, &lower[b]),
                &multiply(sigma_b, &lower[a]),
            );
            assert_clifford_pair(
                a,
                b,
                &multiply(&lower[a], sigma_b),
                &multiply(&lower[b], sigma_a),
            );
        }
    }
}

#[test]
fn d11_majorana_clifford_and_bilinear_symmetries_hold() {
    let matrices = d11_majorana_matrices();
    let charge = matrices.charge_conjugation().map(|row| row.map(i32::from));
    let gamma = matrices.gamma().map(|m| m.map(|row| row.map(i32::from)));
    for (i, row) in charge.iter().enumerate() {
        for (j, &entry) in row.iter().enumerate() {
            assert_eq!(entry, -charge[j][i], "C at ({i},{j})");
        }
    }
    let vectors = gamma.each_ref().map(|g| multiply(&charge, g));
    for (a, gamma_a) in gamma.iter().enumerate() {
        assert_symmetric(&vectors[a]);
        for (b, gamma_b) in gamma.iter().enumerate().skip(a) {
            assert_clifford_pair(
                a,
                b,
                &multiply(gamma_a, gamma_b),
                &multiply(gamma_b, gamma_a),
            );
            let forward = multiply(&vectors[a], gamma_b);
            let reverse = multiply(&vectors[b], gamma_a);
            assert_symmetric::<32>(&from_fn(|i| from_fn(|j| forward[i][j] - reverse[i][j])));
        }
    }
}

#[test]
fn d10_fundamental_fierz_identity_holds() {
    assert_eq!(verify_d10_fundamental_fierz(), Ok(()));
}

#[test]
fn d11_m2_fierz_identity_holds() {
    assert_eq!(verify_d11_m2_fierz(), Ok(()));
}

#[test]
fn pure_spinor_quadrics_equal_the_matrix_bilinears() {
    let lambda = [-3, 5, 2, -1, 7, 0, 4, 12, 9, -5, 3, 3, -6, -2, 1, 2];
    let quadrics = d10_pure_spinor_quadrics();
    for (quadric, sigma) in quadrics.iter().zip(d10_sigma_matrices().sigma()) {
        let mut direct = 0;
        for (i, row) in sigma.iter().enumerate() {
            for (j, &coefficient) in row.iter().enumerate() {
                direct += lambda[i] * i32::from(coefficient) * lambda[j];
            }
        }
        let sparse = quadric
            .iter()
            .map(|&([i, j], c)| lambda[i] * i32::from(c) * lambda[j])
            .sum::<i32>();
        assert_eq!(sparse, direct);
    }
}

#[test]
fn pure_spinor_hilbert_coefficients_and_syzygies_are_certified() {
    let checked = verify_d10_pure_spinor_hilbert()
        .expect("matrix-derived ranks should agree with Weyl dimensions");
    assert_eq!(checked.hilbert_dimensions(), [1, 16, 126, 672]);
    assert_eq!(checked.quadratic_relations(), 10);
    assert_eq!(checked.cubic_syzygies(), 16);
    for (offset, expected) in [2772u32, 9504, 28314].into_iter().enumerate() {
        assert_eq!(
            d10_pure_spinor_hilbert_dimension(offset + 4),
            BigUint::from(expected)
        );
    }
    let previous = usize::MAX - 1;
    let n = BigUint::from(previous);
    assert_eq!(
        d10_pure_spinor_hilbert_dimension(usize::MAX) * (&n + 1u32) * (&n + 3u32),
        d10_pure_spinor_hilbert_dimension(previous) * (&n + 6u32) * (&n + 8u32),
    );
}

#[test]
fn d10_hilbert_series_has_the_pure_spinor_numerator_and_pole_order() {
    let (numerator, power) = d10_pure_spinor_hilbert_series();
    assert_eq!(numerator, [1, 5, 5, 1].map(BigInt::from));
    assert_eq!(power, 11);
}

fn assert_symmetric<const N: usize>(matrix: &[[i32; N]; N]) {
    for (i, row) in matrix.iter().enumerate() {
        for (j, &entry) in row.iter().enumerate() {
            assert_eq!(entry, matrix[j][i], "at ({i},{j})");
        }
    }
}

fn assert_clifford_pair<const N: usize>(
    a: usize,
    b: usize,
    forward: &[[i32; N]; N],
    reverse: &[[i32; N]; N],
) {
    for (i, row) in forward.iter().enumerate() {
        for (j, &entry) in row.iter().enumerate() {
            let expected = if a == b && i == j {
                if a == 0 { -2 } else { 2 }
            } else {
                0
            };
            assert_eq!(
                entry + reverse[i][j],
                expected,
                "Clifford pair ({a},{b}) at ({i},{j})"
            );
        }
    }
}

fn multiply<const N: usize>(left: &[[i32; N]; N], right: &[[i32; N]; N]) -> [[i32; N]; N] {
    from_fn(|i| from_fn(|j| (0..N).map(|k| left[i][k] * right[k][j]).sum()))
}
