use super::*;

#[test]
fn jaynes_cummings_blocks_have_the_symbolic_dispersive_shift() {
    let delta = Expr::symbol("Delta");
    let g = Expr::symbol("g");
    for n in [0, 3] {
        let g_n = &g * if n == 0 { 1 } else { 2 };
        let v =
            SymbolicExprMatrix::from_triplets(2, 2, [(0, 1, g_n.clone()), (1, 0, g_n)]).unwrap();
        let sw = schrieffer_wolff(
            &[delta.clone(), Expr::integer(0)],
            &v,
            &[0, 1],
            Default::default(),
        )
        .unwrap();
        let chi = (g.pow_i64(2).unwrap() * (n + 1)).div(&delta).unwrap();
        assert_eq!(sw.effective()[2].entry(0, 0).unwrap(), chi);
        assert_eq!(sw.effective()[2].entry(1, 1).unwrap(), -chi);
        assert_eq!(sw.effective()[3].stored_entries(), 0);
        assert_eq!(sw.generators()[1].stored_entries(), 0);
        assert_eq!(
            sw.domain_conditions(),
            delta.pow_i64(-1).unwrap().domain_conditions()
        );
    }
}

#[test]
fn half_filled_hubbard_has_the_symbolic_superexchange_gap() {
    let u = Expr::symbol("U");
    let t = Expr::symbol("t");
    let z = Expr::integer(0);
    // The doubles are the first block; each couples to the spin singlet only.
    let v = SymbolicExprMatrix::from_rows(vec![
        vec![z.clone(), z.clone(), -&t, t.clone()],
        vec![z.clone(), z.clone(), -&t, t.clone()],
        vec![-&t, -&t, z.clone(), z.clone()],
        vec![t.clone(), t.clone(), z.clone(), z.clone()],
    ])
    .unwrap();
    let sw = schrieffer_wolff(
        &[u.clone(), u.clone(), z.clone(), z],
        &v,
        &[1, 1, 0, 0],
        Default::default(),
    )
    .unwrap();
    let h2 = &sw.effective()[2];
    let exchange = (t.pow_i64(2).unwrap() * 4).div(&u).unwrap();
    let d = h2.entry(2, 2).unwrap();
    let x = h2.entry(2, 3).unwrap();
    assert_eq!(d, h2.entry(3, 3).unwrap());
    assert_eq!(x, h2.entry(3, 2).unwrap());
    assert!((&d + &x).is_zero());
    assert_eq!(&x - &d, exchange);
    assert_eq!(sw.effective()[3].stored_entries(), 0);
}

#[test]
fn generators_cancel_off_block_terms_and_cubic_matches_direct_exponentials() {
    let energies = [0, 2, 5].map(Expr::integer);
    let v = ints([[2, 1, 2], [1, 0, 3], [2, 3, -1]]);
    let sw = schrieffer_wolff(&energies, &v, &[0, 2, 1], Default::default()).unwrap();
    let [s1, s2] = sw.generators();
    for s in [s1, s2] {
        assert_eq!(s.transpose().unwrap(), scaled(s, -1, 1));
        for i in 0..3 {
            assert!(s.entry(i, i).unwrap().is_zero());
        }
    }
    let one = SymbolicExprMatrix::identity(3).unwrap();
    let s1_square = s1.mul(s1).unwrap();
    let s1_cube = s1_square.mul(s1).unwrap();
    let mixed = s1.mul(s2).unwrap().add(&s2.mul(s1).unwrap()).unwrap();
    let exp_plus = [
        one.clone(),
        s1.clone(),
        s2.add(&scaled(&s1_square, 1, 2)).unwrap(),
        scaled(&mixed, 1, 2).add(&scaled(&s1_cube, 1, 6)).unwrap(),
    ];
    let exp_minus = [
        one,
        scaled(s1, -1, 1),
        scaled(s2, -1, 1).add(&scaled(&s1_square, 1, 2)).unwrap(),
        scaled(&mixed, 1, 2).add(&scaled(&s1_cube, -1, 6)).unwrap(),
    ];
    let h = [ints([[0, 0, 0], [0, 2, 0], [0, 0, 5]]), v];
    for n in 0..=3 {
        let mut coefficient = SymbolicExprMatrix::zeros(3, 3).unwrap();
        for (i, left) in exp_plus.iter().enumerate().take(n + 1) {
            for (j, middle) in h.iter().enumerate().take(n + 1 - i) {
                coefficient = coefficient
                    .add(
                        &left
                            .mul(middle)
                            .unwrap()
                            .mul(&exp_minus[n - i - j])
                            .unwrap(),
                    )
                    .unwrap();
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                if n < 3 || i == j {
                    assert_eq!(
                        coefficient.entry(i, j).unwrap(),
                        sw.effective()[n].entry(i, j).unwrap()
                    );
                }
            }
        }
    }
    assert_ne!(sw.effective()[3].stored_entries(), 0);
}

#[test]
fn zero_cross_block_gap_is_an_error_but_in_block_degeneracy_is_valid() {
    let x = Expr::symbol("shared_energy");
    let energies = [x.clone(), x];
    let v = ints([[0, 1], [1, 1]]);
    let limits = SymbolicMatrixLimits::default();
    assert_eq!(
        schrieffer_wolff(&energies, &v, &[0, 1], limits),
        Err(SchriefferWolffError::ResonantBlocks { row: 0, column: 1 })
    );
    assert_eq!(
        schrieffer_wolff(&energies, &v, &[0], limits),
        Err(SchriefferWolffError::DimensionMismatch)
    );
    let sw = schrieffer_wolff(&energies, &v, &[0, 0], limits).unwrap();
    assert_eq!(sw.effective()[1], v);
    assert!(sw.generators().iter().all(|s| s.stored_entries() == 0));
}

#[test]
fn global_source_and_gap_obligations_survive_zero_perturbation() {
    let delta = Expr::symbol("Delta");
    let restricted = Expr::symbol("restricted");
    let zero = Expr::integer(0);
    let guarded_zero = zero.div(&restricted).unwrap();
    let v = SymbolicExprMatrix::from_triplets(2, 2, [(0, 1, guarded_zero)]).unwrap();
    let sw = schrieffer_wolff(&[delta.clone(), zero], &v, &[1, 0], Default::default()).unwrap();
    assert_eq!(sw.domain_conditions().len(), 2);
    for parameter in [delta, restricted] {
        let reciprocal = parameter.pow_i64(-1).unwrap();
        assert!(
            sw.domain_conditions()
                .contains(&reciprocal.domain_conditions()[0])
        );
    }
    assert!(
        sw.effective()[1..]
            .iter()
            .all(|coefficient| coefficient.stored_entries() == 0)
    );
}

fn ints<const N: usize>(data: [[i64; N]; N]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(
        data.into_iter()
            .map(|row| row.into_iter().map(Expr::integer).collect())
            .collect(),
    )
    .unwrap()
}

fn scaled(matrix: &SymbolicExprMatrix, numerator: i64, denominator: i64) -> SymbolicExprMatrix {
    let q = Expr::rational(numerator, denominator).unwrap();
    SymbolicExprMatrix::from_triplets(
        matrix.rows(),
        matrix.columns(),
        matrix.iter_stored().map(|(i, j, x)| (i, j, x * &q)),
    )
    .unwrap()
}
