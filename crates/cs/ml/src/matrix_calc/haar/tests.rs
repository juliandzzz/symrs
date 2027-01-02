use symrs::{DomainCondition, ExactConstant, SymbolicExprMatrix, substitute};

use super::*;

#[test]
fn symbolic_orthogonal_quartics_agree_with_fixed_qft_moments() {
    let dimension = Expr::symbol("N");
    for code in 0..256 {
        let factors = std::array::from_fn::<_, 4, _>(|offset| {
            let bits = code >> (2 * offset);
            ((bits >> 1) & 1, bits & 1)
        });
        let formula = orthogonal_frame_moment(&dimension, &factors).unwrap();
        for n in [2, 3] {
            let fixed = orthogonal_frame_moment(&Expr::integer(n), &factors).unwrap();
            assert_eq!(
                specialize(&formula, &dimension, n).as_rational(),
                fixed.as_rational()
            );
        }
    }
    let repeated = orthogonal_frame_moment(&dimension, &[(0, 0); 4]).unwrap();
    assert_eq!(
        specialize(&repeated, &dimension, 1).as_rational(),
        q(1, 1).as_rational()
    );
    let crossed = [(0, 0), (1, 1), (0, 1), (1, 0)];
    assert_eq!(
        orthogonal_frame_moment(&Expr::integer(3), &crossed).unwrap(),
        q(-1, 30)
    );
}

#[test]
fn unitary_moments_preserve_phases_and_low_rank() {
    let dimension = Expr::symbol("N");
    let entries = [(0, 0), (1, 1)];
    let conjugates = [(0, 1), (1, 0)];
    let crossed = unitary_frame_moment(&dimension, &entries, &conjugates).unwrap();
    assert_eq!(
        specialize(&crossed, &dimension, 3).as_rational(),
        q(-1, 24).as_rational()
    );
    assert_eq!(
        unitary_frame_moment(&Expr::integer(3), &entries, &conjugates).unwrap(),
        q(-1, 24)
    );
    assert_eq!(
        unitary_frame_moment(&Expr::integer(1), &[(0, 0); 2], &[(0, 0); 2]).unwrap(),
        q(1, 1)
    );
    assert!(
        unitary_frame_moment(&Expr::integer(3), &entries, &[])
            .unwrap()
            .is_zero()
    );
    assert!(matches!(
        unitary_frame_moment(&Expr::integer(1), &entries, &[]),
        Err(HaarError::Lattice(LatticeError::IndexOutOfBounds { .. }))
    ));
}

#[test]
fn projector_sandwich_keeps_rank_bounds_on_symbolic_extents() {
    let m = Expr::symbol("m");
    let rank = Expr::symbol("r");
    let factor = haar_projector_sandwich_coefficient(&m, &Expr::integer(5), &rank).unwrap();
    assert!(
        factor
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_NONNEGATIVE_DOMAIN_PREDICATE,
                [&m - &rank],
            ))
    );
    assert_eq!(
        specialize(&specialize(&factor, &m, 4), &rank, 2).as_rational(),
        q(3, 10).as_rational()
    );
    assert_eq!(
        haar_projector_sandwich_coefficient(&q(4, 1), &q(5, 1), &q(4, 1)).unwrap(),
        q(0, 1)
    );
    assert!(matches!(
        haar_projector_sandwich_coefficient(&q(4, 1), &q(5, 1), &q(6, 1)),
        Err(HaarError::InvalidRank)
    ));
    assert!(matches!(
        haar_projector_sandwich_coefficient(&q(4, 1), &q(5, 1), &q(1, 2)),
        Err(HaarError::InvalidRank)
    ));
}

#[test]
fn skew_coefficient_sums_only_unordered_pairs() {
    let rows = Expr::integer(4);
    let cols = Expr::integer(5);
    let distinct = [1, 2, 4].map(Expr::integer);
    assert_eq!(
        haar_skew_sylvester_coefficient(&rows, &cols, &distinct).unwrap(),
        q(7, 100)
    );
    let equal = [2, 2, 2].map(Expr::integer);
    assert_eq!(
        haar_skew_sylvester_coefficient(&rows, &cols, &equal).unwrap(),
        q(3, 40)
    );
    assert!(
        haar_skew_sylvester_coefficient(&rows, &cols, &distinct[..1])
            .unwrap()
            .is_zero()
    );
    let zero_pair = [0, 0].map(Expr::integer);
    assert!(matches!(
        haar_skew_sylvester_coefficient(&rows, &cols, &zero_pair),
        Err(HaarError::SingularSkewPair(0, 1))
    ));
}

#[test]
fn stein_differentiates_only_corresponding_matrix_entries() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let coordinates = SymbolicExprMatrix::from_rows(vec![vec![x.clone(), y.clone()]]).unwrap();
    let field =
        SymbolicExprMatrix::from_rows(vec![vec![Expr::pow(x.clone(), 3).unwrap() + &y, &x * &y]])
            .unwrap();
    let result = gaussian_stein_integrand(&coordinates, &field, &Expr::integer(2)).unwrap();
    let expected = Expr::integer(2) * (Expr::integer(3) * Expr::pow(x.clone(), 2).unwrap() + &x);
    assert_eq!(result, expected);
    assert!(matches!(
        gaussian_stein_integrand(&coordinates, &field, &x),
        Err(HaarError::DependentVariance)
    ));
}

#[test]
fn square_gaussian_efficiency_is_exact() {
    assert_eq!(
        gaussian_quarter_circle_efficiency(),
        q(9, 64) * Expr::pow(symrs::pi(), 2).unwrap(),
    );
}

#[test]
fn symmetric_haar_helpers_match_direct_orthogonal_frame_moment_contractions() {
    let basis_matrices = |m: usize| {
        let identity: Vec<(usize, usize, Expr)> =
            (0..m).map(|k| (k, k, Expr::integer(1))).collect();
        let sym0 = vec![(0, 1, Expr::integer(1)), (1, 0, Expr::integer(1))];
        let skew = vec![(0, 1, Expr::integer(1)), (1, 0, Expr::integer(-1))];
        (identity, sym0, skew)
    };
    let mom2 = |m: usize, e0: (usize, usize), e1: (usize, usize)| {
        orthogonal_frame_moment(&Expr::integer(m), &[e0, e1]).unwrap()
    };
    let mom4 =
        |m: usize, e: [(usize, usize); 4]| orthogonal_frame_moment(&Expr::integer(m), &e).unwrap();
    let sandwich_entry = |m: usize, r: usize, g: &[(usize, usize, Expr)], i: usize, j: usize| {
        let mut total = Expr::integer(0);
        for (k, l, g_kl) in g {
            if *k == i && *l == j {
                total += g_kl;
            }
            if *l == j {
                for a in 0..r {
                    total -= mom2(m, (i, a), (*k, a)) * g_kl;
                }
            }
            if *k == i {
                for b in 0..r {
                    total -= g_kl * mom2(m, (*l, b), (j, b));
                }
            }
            for a in 0..r {
                for b in 0..r {
                    total += mom4(m, [(i, a), (*k, a), (*l, b), (j, b)]) * g_kl;
                }
            }
        }
        total
    };
    let cross_entry =
        |m: usize, r: usize, ell: &[Expr], g: &[(usize, usize, Expr)], i: usize, j: usize| {
            let mut total = Expr::integer(0);
            for (a, sv) in ell.iter().enumerate() {
                let inv_sv = Expr::pow(sv.clone(), -1).unwrap();
                let mut term = Expr::integer(0);
                for (k, l, g_kl) in g {
                    // (I - UU^T) G u_a u_a^T
                    if *k == i {
                        term += g_kl * mom2(m, (*l, a), (j, a));
                    }
                    for b in 0..r {
                        term -= mom4(m, [(i, b), (*k, b), (*l, a), (j, a)]) * g_kl;
                    }
                    // u_a u_a^T G (I - UU^T)
                    if *l == j {
                        term += mom2(m, (i, a), (*k, a)) * g_kl;
                    }
                    for b in 0..r {
                        term -= mom4(m, [(i, a), (*k, a), (*l, b), (j, b)]) * g_kl;
                    }
                }
                total += term * inv_sv;
            }
            total
        };
    let skew_entry = |m: usize, ell: &[Expr], g: &[(usize, usize, Expr)], i: usize, j: usize| {
        let mut total = Expr::integer(0);
        for (a, la) in ell.iter().enumerate() {
            for (b, lb) in ell.iter().enumerate() {
                if a == b {
                    continue;
                }
                let inv_sum = Expr::pow(la + lb, -1).unwrap();
                let mut term = Expr::integer(0);
                for (k, l, g_kl) in g {
                    let diff = mom4(m, [(i, a), (*k, a), (*l, b), (j, b)])
                        - mom4(m, [(i, a), (*k, b), (*l, a), (j, b)]);
                    term += diff * g_kl;
                }
                total += term * inv_sum;
            }
        }
        total
    };

    for (m, r) in [
        (2, 1),
        (2, 2),
        (3, 0),
        (3, 1),
        (3, 2),
        (4, 1),
        (4, 2),
        (5, 2),
        (5, 3),
    ] {
        let (id, sym0, skew) = basis_matrices(m);
        let (dimension, rank) = (Expr::integer(m), Expr::integer(r));
        let ell: Vec<_> = (0..r).map(|k| Expr::integer(2 * k + 3)).collect();
        let (p_tr, p_sym0, p_skew) =
            haar_symmetric_projector_sandwich_eigenvalues(&dimension, &rank).unwrap();
        let (c_tr, c_sym0, c_skew) =
            haar_symmetric_projector_cross_eigenvalues(&dimension, &rank, &ell).unwrap();
        let (s_tr, s_sym0, s_skew) =
            haar_symmetric_skew_sylvester_eigenvalues(&dimension, &ell).unwrap();
        for (g, projector, cross, sylvester) in [
            (id, p_tr, c_tr, s_tr),
            (sym0, p_sym0, c_sym0, s_sym0),
            (skew, p_skew, c_skew, s_skew),
        ] {
            for i in 0..m {
                for j in 0..m {
                    let entry = g
                        .iter()
                        .find(|(k, l, _)| (i, j) == (*k, *l))
                        .map_or_else(|| Expr::integer(0), |(_, _, value)| value.clone());
                    assert_eq!(sandwich_entry(m, r, &g, i, j), &projector * &entry);
                    assert_eq!(cross_entry(m, r, &ell, &g, i, j), &cross * &entry);
                    assert_eq!(skew_entry(m, &ell, &g, i, j), &sylvester * &entry);
                }
            }
        }
    }
}

#[test]
fn symmetric_haar_helpers_preserve_symbolic_conditions_and_reject_invalid_inputs() {
    let m = Expr::symbol("m");
    let r = Expr::symbol("r");
    let (lam_tr, lam_sym0, lam_skew) =
        haar_symmetric_projector_sandwich_eigenvalues(&m, &r).unwrap();
    for eig in [&lam_tr, &lam_sym0, &lam_skew] {
        assert!(
            eig.domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_NONNEGATIVE_DOMAIN_PREDICATE,
                    [&m - Expr::integer(2)],
                ))
        );
        assert!(
            eig.domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_NONNEGATIVE_DOMAIN_PREDICATE,
                    [&m - &r],
                ))
        );
    }
    assert_eq!(
        specialize(&specialize(&lam_sym0, &m, 4), &r, 2).as_rational(),
        q(5, 18).as_rational()
    );
    assert_eq!(
        haar_symmetric_projector_sandwich_eigenvalues(&q(4, 1), &q(0, 1)).unwrap(),
        (q(1, 1), q(1, 1), q(1, 1))
    );
    assert_eq!(
        haar_symmetric_projector_sandwich_eigenvalues(&q(4, 1), &q(4, 1)).unwrap(),
        (q(0, 1), q(0, 1), q(0, 1))
    );
    assert!(matches!(
        haar_symmetric_projector_sandwich_eigenvalues(&q(1, 1), &q(0, 1)),
        Err(HaarError::InvalidSymmetricDimension)
    ));
    assert!(matches!(
        haar_symmetric_projector_sandwich_eigenvalues(&q(3, 1), &q(4, 1)),
        Err(HaarError::InvalidRank)
    ));
    assert!(matches!(
        haar_symmetric_projector_cross_eigenvalues(&q(4, 1), &q(1, 1), &[q(1, 1), q(2, 1)]),
        Err(HaarError::InvalidRank)
    ));
    assert!(matches!(
        haar_symmetric_projector_cross_eigenvalues(&q(4, 1), &q(2, 1), &[q(0, 1), q(2, 1)]),
        Err(HaarError::NonPositiveSingularValue(0))
    ));
    assert!(matches!(
        haar_symmetric_skew_sylvester_eigenvalues(&q(1, 1), &[q(1, 1)]),
        Err(HaarError::InvalidSymmetricDimension)
    ));
    let lambda = Expr::symbol("lambda");
    let (cross_trace, _, _) =
        haar_symmetric_projector_cross_eigenvalues(&m, &r, std::slice::from_ref(&lambda)).unwrap();
    assert!(cross_trace.is_zero());
    assert!(
        cross_trace
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [lambda.clone()],
            ))
    );
    let (skew_trace, _, _) =
        haar_symmetric_skew_sylvester_eigenvalues(&m, &[lambda.clone(), Expr::integer(1)]).unwrap();
    assert!(skew_trace.is_zero());
    assert!(
        skew_trace
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [lambda + Expr::integer(1)],
            ))
    );
}

#[test]
fn hermitian_haar_helpers_match_direct_unitary_frame_moment_contractions() {
    let i_unit = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let basis_matrices = |m: usize| {
        let identity: Vec<(usize, usize, Expr, Expr)> = (0..m)
            .map(|k| (k, k, Expr::integer(1), Expr::integer(1)))
            .collect();
        let i_identity: Vec<(usize, usize, Expr, Expr)> =
            (0..m).map(|k| (k, k, i_unit.clone(), -&i_unit)).collect();
        let e01 = vec![(0, 1, Expr::integer(1), Expr::integer(1))];
        let skew_real = vec![
            (0, 1, Expr::integer(1), Expr::integer(1)),
            (1, 0, Expr::integer(-1), Expr::integer(-1)),
        ];
        let skew_imag_offdiag = vec![
            (0, 1, i_unit.clone(), -&i_unit),
            (1, 0, i_unit.clone(), -&i_unit),
        ];
        let skew_imag_diag = vec![
            (0, 0, i_unit.clone(), -&i_unit),
            (1, 1, -&i_unit, i_unit.clone()),
        ];
        let herm_offdiag = vec![
            (0, 1, Expr::integer(1), Expr::integer(1)),
            (1, 0, Expr::integer(1), Expr::integer(1)),
        ];
        (
            identity,
            i_identity,
            e01,
            skew_real,
            skew_imag_offdiag,
            skew_imag_diag,
            herm_offdiag,
        )
    };
    let umom2 = |m: usize, e: (usize, usize), c: (usize, usize)| {
        unitary_frame_moment(&Expr::integer(m), &[e], &[c]).unwrap()
    };
    let umom4 = |m: usize, e: [(usize, usize); 2], c: [(usize, usize); 2]| {
        unitary_frame_moment(&Expr::integer(m), &e, &c).unwrap()
    };
    let sandwich_entry =
        |m: usize, r: usize, g: &[(usize, usize, Expr, Expr)], i: usize, j: usize| {
            let mut total = Expr::integer(0);
            for (k, l, g_kl, _) in g {
                if *k == i && *l == j {
                    total += g_kl;
                }
                if *l == j {
                    for a in 0..r {
                        total -= umom2(m, (i, a), (*k, a)) * g_kl;
                    }
                }
                if *k == i {
                    for b in 0..r {
                        total -= g_kl * umom2(m, (*l, b), (j, b));
                    }
                }
                for a in 0..r {
                    for b in 0..r {
                        total += umom4(m, [(i, a), (*l, b)], [(*k, a), (j, b)]) * g_kl;
                    }
                }
            }
            total
        };
    let cross_entry =
        |m: usize, r: usize, ell: &[Expr], g: &[(usize, usize, Expr, Expr)], i: usize, j: usize| {
            let mut total = Expr::integer(0);
            for (a, sv) in ell.iter().enumerate() {
                let inv_sv = Expr::pow(sv.clone(), -1).unwrap();
                let mut term = Expr::integer(0);
                for (k, l, g_kl, _) in g {
                    // (I - UU†) G u_a u_a†
                    if *k == i {
                        term += g_kl * umom2(m, (*l, a), (j, a));
                    }
                    for b in 0..r {
                        term -= umom4(m, [(i, b), (*l, a)], [(*k, b), (j, a)]) * g_kl;
                    }
                    // u_a u_a† G (I - UU†)
                    if *l == j {
                        term += umom2(m, (i, a), (*k, a)) * g_kl;
                    }
                    for b in 0..r {
                        term -= umom4(m, [(i, a), (*l, b)], [(*k, a), (j, b)]) * g_kl;
                    }
                }
                total += term * inv_sv;
            }
            total
        };
    let skew_entry =
        |m: usize, ell: &[Expr], g: &[(usize, usize, Expr, Expr)], i: usize, j: usize| {
            let mut total = Expr::integer(0);
            for (a, la) in ell.iter().enumerate() {
                for (b, lb) in ell.iter().enumerate() {
                    if a == b {
                        continue;
                    }
                    let inv_sum = Expr::pow(la + lb, -1).unwrap();
                    let mut term = Expr::integer(0);
                    for (k, l, g_kl, g_kl_conj) in g {
                        // U_{ia} (H_{ab} - H_{ba}^*) U_{jb}^* where H = U† G U
                        term += umom4(m, [(i, a), (*l, b)], [(*k, a), (j, b)]) * g_kl;
                        term -= umom4(m, [(i, a), (*k, b)], [(*l, a), (j, b)]) * g_kl_conj;
                    }
                    total += term * inv_sum;
                }
            }
            total
        };
    let entry_of = |g: &[(usize, usize, Expr, Expr)], i: usize, j: usize| {
        g.iter()
            .find(|(k, l, _, _)| (i, j) == (*k, *l))
            .map_or_else(|| Expr::integer(0), |(_, _, value, _)| value.clone())
    };
    let skew_part_entry = |g: &[(usize, usize, Expr, Expr)], i: usize, j: usize| {
        let g_ij = entry_of(g, i, j);
        let g_ji_conj = g
            .iter()
            .find(|(k, l, _, _)| (j, i) == (*k, *l))
            .map_or_else(|| Expr::integer(0), |(_, _, _, conj)| conj.clone());
        q(1, 2) * (g_ij - g_ji_conj)
    };

    for (m, r) in [
        (2, 0),
        (2, 1),
        (2, 2),
        (3, 0),
        (3, 1),
        (3, 2),
        (3, 3),
        (4, 0),
        (4, 1),
        (4, 2),
        (4, 4),
        (5, 0),
        (5, 1),
        (5, 2),
        (5, 5),
    ] {
        let (id, i_id, e01, skew_real, skew_imag_offdiag, skew_imag_diag, herm_offdiag) =
            basis_matrices(m);
        let (dimension, rank) = (Expr::integer(m), Expr::integer(r));
        let ell: Vec<_> = (0..r).map(|k| Expr::integer(2 * k + 3)).collect();
        let (p_tr, p_sl) =
            haar_hermitian_projector_sandwich_eigenvalues(&dimension, &rank).unwrap();
        let (c_tr, c_sl) =
            haar_hermitian_projector_cross_eigenvalues(&dimension, &rank, &ell).unwrap();
        let (s_tr, s_sl) = haar_hermitian_skew_sylvester_eigenvalues(&dimension, &ell).unwrap();
        for (g, projector, cross, sylvester, is_skew_part) in [
            (&id, &p_tr, &c_tr, &s_tr, false),
            (&i_id, &p_tr, &c_tr, &s_tr, false),
            (&e01, &p_sl, &c_sl, &s_sl, true),
            (&skew_real, &p_sl, &c_sl, &s_sl, false),
            (&skew_imag_offdiag, &p_sl, &c_sl, &s_sl, false),
            (&skew_imag_diag, &p_sl, &c_sl, &s_sl, false),
            (&herm_offdiag, &p_sl, &c_sl, &s_sl, true),
        ] {
            for i in 0..m {
                for j in 0..m {
                    let entry = entry_of(g, i, j);
                    assert_eq!(sandwich_entry(m, r, g, i, j), projector * &entry);
                    assert_eq!(cross_entry(m, r, &ell, g, i, j), cross * &entry);
                    let skew_target = if is_skew_part {
                        sylvester * skew_part_entry(g, i, j)
                    } else {
                        sylvester * &entry
                    };
                    assert_eq!(skew_entry(m, &ell, g, i, j), skew_target);
                }
            }
        }
        if r >= 2 {
            let partial_ell = &ell[..r - 1];
            let (pc_tr, pc_sl) =
                haar_hermitian_projector_cross_eigenvalues(&dimension, &rank, partial_ell).unwrap();
            for (g, cross) in [(&id, &pc_tr), (&e01, &pc_sl)] {
                for i in 0..m {
                    for j in 0..m {
                        let entry = entry_of(g, i, j);
                        assert_eq!(cross_entry(m, r, partial_ell, g, i, j), cross * &entry);
                    }
                }
            }
        }
    }
}

#[test]
fn hermitian_haar_helpers_preserve_symbolic_conditions_and_reject_invalid_inputs() {
    let m = Expr::symbol("m");
    let r = Expr::symbol("r");
    let (lam_tr, lam_sl) = haar_hermitian_projector_sandwich_eigenvalues(&m, &r).unwrap();
    for eig in [&lam_tr, &lam_sl] {
        assert!(
            eig.domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_NONNEGATIVE_DOMAIN_PREDICATE,
                    [&m - Expr::integer(2)],
                ))
        );
        assert!(
            eig.domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_NONNEGATIVE_DOMAIN_PREDICATE,
                    [&m - &r],
                ))
        );
    }
    assert_eq!(
        specialize(&specialize(&lam_tr, &m, 4), &r, 2).as_rational(),
        q(1, 2).as_rational()
    );
    assert_eq!(
        specialize(&specialize(&lam_sl, &m, 4), &r, 2).as_rational(),
        q(7, 30).as_rational()
    );
    assert_eq!(
        haar_hermitian_projector_sandwich_eigenvalues(&q(4, 1), &q(0, 1)).unwrap(),
        (q(1, 1), q(1, 1))
    );
    assert_eq!(
        haar_hermitian_projector_sandwich_eigenvalues(&q(4, 1), &q(4, 1)).unwrap(),
        (q(0, 1), q(0, 1))
    );
    assert_eq!(
        haar_hermitian_projector_cross_eigenvalues(&q(4, 1), &q(2, 1), &[q(3, 1), q(5, 1)])
            .unwrap(),
        (q(0, 1), q(32, 225))
    );
    assert_eq!(
        haar_hermitian_skew_sylvester_eigenvalues(&q(4, 1), &[q(3, 1), q(5, 1)]).unwrap(),
        (q(0, 1), q(1, 30))
    );
    assert!(matches!(
        haar_hermitian_projector_sandwich_eigenvalues(&q(1, 1), &q(0, 1)),
        Err(HaarError::InvalidSymmetricDimension)
    ));
    assert!(matches!(
        haar_hermitian_projector_sandwich_eigenvalues(&q(3, 1), &q(4, 1)),
        Err(HaarError::InvalidRank)
    ));
    assert!(matches!(
        haar_hermitian_projector_cross_eigenvalues(&q(4, 1), &q(1, 1), &[q(1, 1), q(2, 1)]),
        Err(HaarError::InvalidRank)
    ));
    assert!(matches!(
        haar_hermitian_projector_cross_eigenvalues(&q(4, 1), &q(2, 1), &[q(0, 1), q(2, 1)]),
        Err(HaarError::NonPositiveSingularValue(0))
    ));
    assert!(matches!(
        haar_hermitian_skew_sylvester_eigenvalues(&q(1, 1), &[q(1, 1)]),
        Err(HaarError::InvalidSymmetricDimension)
    ));
    assert!(matches!(
        haar_hermitian_skew_sylvester_eigenvalues(&q(4, 1), &[q(-1, 1), q(2, 1)]),
        Err(HaarError::InvalidSingularValue(0))
    ));
    assert!(matches!(
        haar_hermitian_skew_sylvester_eigenvalues(&q(4, 1), &[q(0, 1), q(0, 1)]),
        Err(HaarError::SingularSkewPair(0, 1))
    ));
    let lambda = Expr::symbol("lambda");
    let (cross_trace, cross_sl) =
        haar_hermitian_projector_cross_eigenvalues(&m, &r, std::slice::from_ref(&lambda)).unwrap();
    assert!(cross_trace.is_zero());
    for eig in [&cross_trace, &cross_sl] {
        assert!(
            eig.domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [lambda.clone()],
                ))
        );
        assert!(
            eig.domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_NONNEGATIVE_DOMAIN_PREDICATE,
                    [&m - Expr::integer(2)],
                ))
        );
    }
    let (skew_trace, skew_sl) =
        haar_hermitian_skew_sylvester_eigenvalues(&m, &[lambda.clone(), Expr::integer(1)]).unwrap();
    assert!(skew_trace.is_zero());
    for eig in [&skew_trace, &skew_sl] {
        assert!(
            eig.domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [&lambda + Expr::integer(1)],
                ))
        );
    }
    let (single_tr, single_sl) =
        haar_hermitian_skew_sylvester_eigenvalues(&m, std::slice::from_ref(&lambda)).unwrap();
    assert!(single_tr.is_zero() && single_sl.is_zero());
    assert!(
        single_sl
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_NONNEGATIVE_DOMAIN_PREDICATE,
                [&m - Expr::integer(2)],
            ))
    );
}

fn specialize(expression: &Expr, parameter: &Expr, value: i64) -> Expr {
    substitute(
        expression,
        &[(parameter.clone(), Expr::integer(value))]
            .into_iter()
            .collect(),
    )
    .unwrap()
}

fn q(n: i64, d: i64) -> Expr {
    Expr::rational(n, d).unwrap()
}
