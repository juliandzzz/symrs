use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::UniPolynomial;

use super::*;

fn q_poly(coefficients: &[i64]) -> UniPolynomial {
    UniPolynomial::from_coefficients(
        coefficients
            .iter()
            .map(|&c| BigRational::from_integer(c.into())),
    )
}

#[test]
fn finite_diagrams_have_expected_poincare_orders_and_degrees() {
    for (kind, order, degree) in [
        (CoxeterType::A(0), 1_i64, 0),
        (CoxeterType::A(3), 24, 6),
        (CoxeterType::B(3), 48, 9),
        (CoxeterType::D(4), 192, 12),
        (CoxeterType::E6, 51_840, 36),
        (CoxeterType::E7, 2_903_040, 63),
        (CoxeterType::E8, 696_729_600, 120),
        (CoxeterType::F4, 1152, 24),
        (CoxeterType::H3, 120, 15),
        (CoxeterType::H4, 14_400, 60),
        (CoxeterType::I2(7), 14, 7),
    ] {
        let group = CoxeterGroup::of_type(kind).unwrap();
        let polynomial = group.poincare_polynomial().unwrap();
        assert_eq!(polynomial.degree(), Some(degree), "{kind:?}");
        assert_eq!(
            polynomial.evaluate(&BigRational::from_integer(1.into())),
            BigRational::from_integer(order.into()),
            "{kind:?}"
        );
    }
}

#[test]
fn matrices_validate_and_cartan_distinguishes_finite_from_affine() {
    assert!(matches!(
        CoxeterMatrix::new(vec![vec![1, 3], vec![2, 1]]),
        Err(CoxeterError::CoxeterEntry { .. })
    ));
    assert!(matches!(
        CoxeterMatrix::from_cartan(&[[2, 0], [-1, 2]]),
        Err(CoxeterError::CartanEntry { .. })
    ));
    let finite = CoxeterGroup::from_cartan(&[[2, -2, 0], [-1, 2, -1], [0, -1, 2]]).unwrap();
    assert_eq!(
        finite.matrix(),
        &CoxeterMatrix::of_type(CoxeterType::B(3)).unwrap()
    );
    let affine = CoxeterGroup::from_cartan(&[[2, -4], [-1, 2]]).unwrap();
    assert_eq!(
        affine.matrix(),
        &CoxeterMatrix::of_type(CoxeterType::AffineA(1)).unwrap()
    );
    assert_eq!(
        affine.poincare_polynomial(),
        Err(CoxeterError::RequiresFiniteGroup)
    );
    assert_eq!(affine.element(&[0, 1, 0, 1, 0, 1]).unwrap().length(), 6);
    assert_eq!(
        affine.poincare_truncation(6).unwrap(),
        q_poly(&[1, 2, 2, 2, 2, 2, 2])
    );
    let affine_a2 = CoxeterGroup::of_type(CoxeterType::AffineA(2)).unwrap();
    assert_eq!(
        affine_a2.poincare_truncation(4).unwrap(),
        q_poly(&[1, 3, 6, 9, 12])
    );
    let affine_c2 = CoxeterGroup::from_cartan(&[[2, -1, 0], [-2, 2, -2], [0, -1, 2]]).unwrap();
    assert_eq!(
        affine_c2.poincare_truncation(4).unwrap(),
        q_poly(&[1, 3, 5, 8, 11])
    );
    assert_eq!(
        finite.root_sign(&affine.identity(), 0),
        Err(CoxeterError::DifferentSystem)
    );
    assert_eq!(
        finite.element(&[3]),
        Err(CoxeterError::GeneratorIndex { index: 3, rank: 3 })
    );
}

#[test]
fn cancellation_during_hecke_expansion_discards_partial_terms() {
    let group = CoxeterGroup::of_type(CoxeterType::A(2)).unwrap();
    let algebra = HeckeAlgebra::new(&group);
    let token = crate::CancellationToken::new();
    let terms = (0..3).map(|i| {
        if i == 1 {
            token.cancel();
        }
        (group.identity(), LaurentPolynomial::monomial(i, 1))
    });
    let result = crate::with_cancellation(&token, || algebra.element(terms));
    assert_eq!(
        result,
        Err(CoxeterError::Cancelled(crate::Cancelled::requested()))
    );
}

#[test]
fn limits_bound_enumeration_hecke_and_kl_without_hidden_lookahead() {
    assert!(matches!(
        CoxeterGroup::of_type(CoxeterType::A(usize::MAX)),
        Err(CoxeterError::RankLimitExceeded { .. })
    ));
    assert!(matches!(
        CoxeterGroup::of_type(CoxeterType::E8)
            .unwrap()
            .with_limits(CoxeterLimits::unbounded().with_max_elements(1_000_000))
            .elements(),
        Err(CoxeterError::ElementLimitExceeded { maximum: 1_000_000 })
    ));
    let group = CoxeterGroup::of_type(CoxeterType::AffineA(1))
        .unwrap()
        .with_limits(CoxeterLimits::default().with_max_elements(3));
    let limit_error = CoxeterError::ElementLimitExceeded { maximum: 3 };
    assert_eq!(group.elements_up_to_length(1).unwrap().len(), 3);
    assert_eq!(group.poincare_truncation(1).unwrap(), q_poly(&[1, 2]));
    assert_eq!(group.elements_up_to_length(2), Err(limit_error.clone()));
    let w = group.element(&[0, 1, 0, 1, 0, 1, 0, 1]).unwrap();
    assert_eq!(
        group.bruhat_interval(&group.identity(), &w),
        Err(limit_error.clone())
    );
    let algebra = HeckeAlgebra::new(&group);
    assert_eq!(
        algebra.bar(&algebra.basis(&w).unwrap()),
        Err(limit_error.clone())
    );
    assert_eq!(
        KazhdanLusztig::new(&group).canonical_basis(&w),
        Err(limit_error)
    );
}

#[test]
fn distinct_diagram_components_do_not_share_a_common_cyclotomic_order() {
    let mut rows = vec![vec![2; 6]; 6];
    for (i, row) in rows.iter_mut().enumerate() {
        row[i] = 1;
    }
    for (i, m) in [13, 17, 19].into_iter().enumerate() {
        rows[2 * i][2 * i + 1] = m;
        rows[2 * i + 1][2 * i] = m;
    }
    let group = CoxeterGroup::new(CoxeterMatrix::new(rows).unwrap()).unwrap();
    assert_eq!(
        group.element(&[0, 2, 4, 1, 3, 5]).unwrap(),
        group.element(&[0, 1, 2, 3, 4, 5]).unwrap()
    );
    assert_eq!(group.poincare_polynomial().unwrap().degree(), Some(49));
}

#[test]
fn tits_representation_resolves_all_small_dihedral_braids() {
    for m in 2..=13 {
        let group = CoxeterGroup::of_type(CoxeterType::I2(m)).unwrap();
        let left: Vec<_> = (0..m).map(|k| k % 2).collect();
        let right: Vec<_> = (0..m).map(|k| 1 - k % 2).collect();
        let longest = group.element(&left).unwrap();
        assert_eq!(longest, group.element(&right).unwrap(), "m={m}");
        assert_eq!(longest.length(), m, "m={m}");
        assert_eq!(group.right_descents(&longest).unwrap(), [0, 1]);
        assert_eq!(group.left_descents(&longest).unwrap(), [0, 1]);
        assert_eq!(
            group.multiply(&longest, &longest).unwrap(),
            group.identity()
        );
    }
    let b3 = CoxeterGroup::of_type(CoxeterType::B(3)).unwrap();
    let word = b3.element(&[0, 1, 2]).unwrap();
    assert_eq!(b3.left_descents(&word).unwrap(), [0]);
    assert_eq!(b3.right_descents(&word).unwrap(), [2]);
    assert_eq!(b3.root_sign(&word, 2).unwrap(), RootSign::Negative);
    assert_eq!(b3.root_sign(&word, 1).unwrap(), RootSign::Positive);
    assert_eq!(
        b3.multiply(&word, &b3.inverse(&word).unwrap()).unwrap(),
        b3.identity()
    );
    let mixed = CoxeterGroup::new(
        CoxeterMatrix::new(vec![vec![1, 4, 2], vec![4, 1, 5], vec![2, 5, 1]]).unwrap(),
    )
    .unwrap();
    assert_eq!(
        mixed.element(&[0, 1, 0, 1, 2, 1, 2, 1]).unwrap(),
        mixed.element(&[1, 0, 1, 0, 2, 1, 2, 1]).unwrap()
    );
    assert_eq!(
        mixed.element(&[0, 1, 2, 1, 2, 1]).unwrap(),
        mixed.element(&[0, 2, 1, 2, 1, 2]).unwrap()
    );
}

#[test]
fn bruhat_matches_literal_subwords_and_growth_in_s4() {
    let group = CoxeterGroup::of_type(CoxeterType::A(3)).unwrap();
    let elements = group.elements().unwrap();
    assert_eq!(elements.len(), 24);
    assert_eq!(
        group.poincare_truncation(6).unwrap(),
        group.poincare_polynomial().unwrap()
    );
    for upper in &elements {
        let brute: BTreeSet<_> = (0..(1 << upper.length()))
            .map(|mask| {
                let word: Vec<_> = upper
                    .reduced_word()
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &s)| (mask & (1 << i) != 0).then_some(s))
                    .collect();
                group.element(&word).unwrap()
            })
            .collect();
        assert_eq!(
            group
                .bruhat_interval(&group.identity(), upper)
                .unwrap()
                .into_iter()
                .collect::<BTreeSet<_>>(),
            brute
        );
        for lower in &elements {
            assert_eq!(
                group.bruhat_leq(lower, upper).unwrap(),
                brute.contains(lower)
            );
        }
    }
}

#[test]
fn hecke_quadratic_braid_bar_and_r_polynomials() {
    for kind in [CoxeterType::A(2), CoxeterType::B(3)] {
        let group = CoxeterGroup::of_type(kind).unwrap();
        let e = group.identity();
        let s = group.generator(0).unwrap();
        let t = group.generator(1).unwrap();
        let algebra = HeckeAlgebra::new(&group);
        let ts = algebra.basis(&s).unwrap();
        let tt = algebra.basis(&t).unwrap();
        let delta =
            LaurentPolynomial::from_terms([(1.into(), 1.into()), ((-1).into(), (-1).into())]);
        let square = algebra
            .element([
                (e.clone(), LaurentPolynomial::monomial(0, 1)),
                (s.clone(), delta),
            ])
            .unwrap();
        assert_eq!(algebra.multiply(&ts, &ts).unwrap(), square);
        assert_eq!(
            algebra.multiply(&ts, &algebra.bar(&ts).unwrap()).unwrap(),
            algebra.one()
        );
        let m = group.matrix().rows()[0][1];
        let braid = |a, b| {
            (0..m).fold(algebra.one(), |value, i| {
                algebra
                    .multiply(&value, if i % 2 == 0 { a } else { b })
                    .unwrap()
            })
        };
        let left = braid(&ts, &tt);
        assert_eq!(left, braid(&tt, &ts));
        assert_eq!(algebra.bar(&algebra.bar(&left).unwrap()).unwrap(), left);
        let w = group
            .element(&(0..m).map(|i| i % 2).collect::<Vec<_>>())
            .unwrap();
        assert_eq!(algebra.r_polynomial(&e, &s).unwrap(), q_poly(&[-1, 1]));
        assert_eq!(algebra.r_polynomial(&s, &t).unwrap(), q_poly(&[]));
        let expected = if m == 3 {
            [-1, 2, -2, 1].as_slice()
        } else {
            [1, -2, 2, -2, 1].as_slice()
        };
        assert_eq!(algebra.r_polynomial(&e, &w).unwrap(), q_poly(expected));
    }
    let extreme = LaurentPolynomial::monomial(BigInt::from(i64::MAX) + 1u8, 3);
    assert_eq!(
        extreme.multiply(&extreme.bar()),
        LaurentPolynomial::monomial(0, 9)
    );
}

#[test]
fn kazhdan_lusztig_s3_s4_and_b3() {
    let s4 = CoxeterGroup::of_type(CoxeterType::A(3)).unwrap();
    let mut kl = KazhdanLusztig::new(&s4);
    let singular = s4.element(&[1, 0, 2, 1]).unwrap();
    assert_eq!(
        kl.polynomial(&s4.identity(), &singular).unwrap(),
        q_poly(&[1, 1])
    );
    let lower = s4.element(&[0, 2]).unwrap();
    let upper = s4.element(&[0, 1, 2, 1, 0]).unwrap();
    assert_eq!(kl.polynomial(&lower, &upper).unwrap(), q_poly(&[1, 1]));

    let b3 = CoxeterGroup::of_type(CoxeterType::B(3)).unwrap();
    let mut kl_b3 = KazhdanLusztig::new(&b3);
    let b3_word = b3.element(&[1, 0, 2, 1]).unwrap();
    assert_eq!(
        kl_b3.polynomial(&b3.identity(), &b3_word).unwrap(),
        q_poly(&[1, 1])
    );

    for kind in [CoxeterType::A(2), CoxeterType::A(3), CoxeterType::B(3)] {
        let group = CoxeterGroup::of_type(kind).unwrap();
        let algebra = HeckeAlgebra::new(&group);
        let mut kl = KazhdanLusztig::new(&group);
        let elements = group.elements().unwrap();
        let longest = elements.last().unwrap();
        assert_eq!(
            kl.polynomial(&group.identity(), longest).unwrap(),
            q_poly(&[1])
        );
        for w in &elements {
            let c = kl.canonical_basis(w).unwrap();
            assert_eq!(algebra.bar(c).unwrap(), *c);
            assert_eq!(c.coefficient(w), Some(&LaurentPolynomial::monomial(0, 1)));
            for (x, coefficient) in c.terms().filter(|(x, _)| *x != w) {
                assert!(group.bruhat_leq(x, w).unwrap());
                assert!(coefficient.terms().all(|(p, _)| *p < BigInt::from(0)));
            }
            if kind == CoxeterType::A(2) {
                for x in group.bruhat_interval(&group.identity(), w).unwrap() {
                    assert_eq!(kl.polynomial(&x, w).unwrap(), q_poly(&[1]));
                }
            }
        }
    }
}
