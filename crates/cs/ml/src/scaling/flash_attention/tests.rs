use num_bigint::BigInt;

use super::*;

#[test]
fn arbitrary_partitions_match_dense_coefficients_with_ties_and_cancellation() {
    let logits = [
        Some(q(1, 3)),
        Some(q(-1, 6)),
        Some(q(5, 6)),
        Some(q(5, 6)),
        None,
        Some(q(1, 3)),
    ];
    let values = [
        vec![q(1, 2), q(0, 1), q(2, 1)],
        vec![q(7, 1), q(-1, 3), q(0, 1)],
        vec![q(3, 1), q(1, 2), q(9, 1)],
        vec![q(-3, 1), q(1, 2), q(-9, 1)],
        vec![q(100, 1), q(200, 1), q(300, 1)],
        vec![q(3, 2), q(-4, 1), q(-2, 1)],
    ];
    let t = Expr::symbol(WEIGHT_VARIABLE);
    let square = Expr::pow(t.clone(), 2).unwrap();
    let expected_denominator = Expr::add([
        Expr::integer(2),
        Expr::mul([Expr::integer(2), t.clone()]),
        square.clone(),
    ]);
    let expected_numerators = [
        Expr::add([
            Expr::mul([Expr::integer(2), t.clone()]),
            Expr::mul([Expr::integer(7), square.clone()]),
        ]),
        Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-4), t]),
            Expr::mul([Expr::rational(-1, 3).unwrap(), square]),
        ]),
        Expr::integer(0),
    ];
    let partitions: &[&[&[usize]]] = &[
        &[&[1], &[5, 0], &[2, 3], &[4]],
        &[&[4], &[3, 2], &[0, 5], &[1]],
        &[&[], &[0, 3, 4], &[5, 1, 2], &[]],
        &[&[4, 1, 2, 0, 5, 3]],
    ];

    for tiles in partitions {
        let certificate = verify_tiled_attention(&logits, &values, tiles)
            .unwrap()
            .unwrap();
        assert_eq!(certificate.maximum(), &q(5, 6));
        assert_eq!(certificate.exponential_step(), &q(1, 2));
        assert_eq!(
            certificate.polynomial_ratio(),
            (&expected_numerators[..], &expected_denominator)
        );
    }
}

#[test]
fn common_exact_shift_changes_only_the_maximum() {
    let logits = [Some(q(-2, 3)), None, Some(q(1, 5)), Some(q(1, 5))];
    let shift = BigRational::new(BigInt::one() << 200usize, BigInt::from(97));
    let shifted_logits = logits
        .clone()
        .map(|logit| logit.map(|logit| logit + &shift));
    let values = [vec![q(2, 3)], vec![q(0, 1)], vec![q(1, 11)], vec![q(2, 7)]];
    let before = verify_tiled_attention(&logits, &values, &[&[0], &[3, 1], &[2]])
        .unwrap()
        .unwrap();
    let after = verify_tiled_attention(&shifted_logits, &values, &[&[2, 0], &[1, 3]])
        .unwrap()
        .unwrap();

    assert_eq!(after.maximum(), &(before.maximum() + shift));
    assert_eq!(before.exponential_step(), &q(13, 15));
    assert_eq!(after.exponential_step(), before.exponential_step());
    assert_eq!(after.polynomial_ratio(), before.polynomial_ratio());
}

#[test]
fn equal_logits_count_every_visible_row_at_degree_zero() {
    let logits = [Some(q(-3, 2)), Some(q(-3, 2)), Some(q(-3, 2))];
    let values = [vec![q(1, 2)], vec![q(1, 3)], vec![q(-1, 6)]];
    let proof = verify_tiled_attention(&logits, &values, &[&[1, 2], &[0]])
        .unwrap()
        .unwrap();
    let (numerator, denominator) = proof.polynomial_ratio();
    assert_eq!(proof.exponential_step(), &BigRational::one());
    assert_eq!(denominator, &Expr::integer(3));
    assert_eq!(numerator, &[Expr::rational(2, 3).unwrap()]);
}

#[test]
fn empty_and_all_masked_queries_have_no_normalized_value() {
    assert_eq!(verify_tiled_attention(&[], &[], &[]), Ok(None));
    let uninspected = BigRational::new_raw(1.into(), 0.into());
    let values = [vec![uninspected.clone()], vec![uninspected]];
    assert_eq!(
        verify_tiled_attention(&[None, None], &values, &[&[], &[1], &[0], &[]]),
        Ok(None)
    );
    assert_eq!(
        verify_tiled_attention(&[None, None], &values, &[&[1]]),
        Err(FlashAttentionError::MissingIndex { index: 0 })
    );
}

#[test]
fn zero_width_visible_values_still_have_a_positive_denominator() {
    let proof = verify_tiled_attention(&[Some(q(3, 4))], &[vec![]], &[&[0]])
        .unwrap()
        .unwrap();
    let (numerator, denominator) = proof.polynomial_ratio();
    assert!(numerator.is_empty());
    assert_eq!(denominator, &Expr::integer(1));
}

#[test]
fn partition_must_cover_every_index_exactly_once() {
    let logits = [Some(q(1, 1)), None];
    let values = [vec![], vec![]];
    assert_eq!(
        verify_tiled_attention(&logits, &values, &[&[0, 1], &[1]]),
        Err(FlashAttentionError::RepeatedIndex { index: 1 })
    );
    assert_eq!(
        verify_tiled_attention(&logits, &values, &[&[0, 0], &[1]]),
        Err(FlashAttentionError::RepeatedIndex { index: 0 })
    );
    assert_eq!(
        verify_tiled_attention(&logits, &values, &[&[0, 2]]),
        Err(FlashAttentionError::IndexOutOfBounds { index: 2, len: 2 })
    );
    assert_eq!(
        verify_tiled_attention(&logits, &values, &[&[0]]),
        Err(FlashAttentionError::MissingIndex { index: 1 })
    );
}

#[test]
fn row_shape_and_visible_rational_payloads_are_checked() {
    let logits = [Some(q(1, 1)), None];
    assert_eq!(
        verify_tiled_attention(&logits, &[vec![]], &[&[0, 1]]),
        Err(FlashAttentionError::ValueCount {
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(
        verify_tiled_attention(&logits, &[vec![q(1, 1)], vec![]], &[&[0, 1]]),
        Err(FlashAttentionError::ValueWidth {
            index: 1,
            expected: 1,
            actual: 0
        })
    );
    let invalid = BigRational::new_raw(1.into(), 0.into());
    assert_eq!(
        verify_tiled_attention(&[Some(invalid.clone())], &[vec![]], &[&[0]]),
        Err(FlashAttentionError::InvalidLogit { index: 0 })
    );
    assert_eq!(
        verify_tiled_attention(&[Some(q(1, 1))], &[vec![invalid]], &[&[0]]),
        Err(FlashAttentionError::InvalidValue {
            index: 0,
            coordinate: 0
        })
    );
    let proof = verify_tiled_attention(
        &[Some(BigRational::new_raw((-6).into(), (-4).into()))],
        &[vec![BigRational::new_raw(6.into(), (-4).into())]],
        &[&[0]],
    )
    .unwrap()
    .unwrap();
    assert_eq!(proof.maximum(), &q(3, 2));
    assert_eq!(
        proof.polynomial_ratio().0,
        &[Expr::rational(-3, 2).unwrap()]
    );
}

#[test]
fn sparse_degree_boundary_is_supported_and_overflow_is_reported() {
    let largest = BigRational::from_integer(u32::MAX.into());
    let logits = [Some(q(0, 1)), Some(q(1, 1)), Some(largest.clone())];
    let values = [vec![], vec![], vec![]];
    let proof = verify_tiled_attention(&logits, &values, &[&[0, 1], &[2]])
        .unwrap()
        .unwrap();
    let denominator = Polynomial::from_expr(proof.polynomial_ratio().1).unwrap();
    let terms = denominator
        .terms()
        .map(|(degrees, coefficient)| (degrees[0], coefficient.clone()));
    assert!(terms.eq([0, u32::MAX - 1, u32::MAX].map(|degree| (degree, q(1, 1)))));

    let logits = [Some(q(0, 1)), Some(q(1, 1)), Some(largest + q(1, 1))];
    let partitions: &[&[&[usize]]] = &[&[&[0, 1], &[2]], &[&[0, 2], &[1]]];
    for tiles in partitions {
        assert_eq!(
            verify_tiled_attention(&logits, &values, tiles),
            Err(FlashAttentionError::Polynomial(
                PolynomialError::ExponentOverflow
            ))
        );
    }
}

#[test]
fn dense_checker_rejects_wrong_weights_missing_support_and_unrelated_symbols() {
    let row = normalize_row(
        &[Some(q(0, 1)), Some(q(1, 1))],
        &[vec![q(2, 1)], vec![q(3, 1)]],
    )
    .unwrap();
    let t = Expr::symbol(WEIGHT_VARIABLE);
    let correct_denominator = Expr::add([Expr::integer(1), t.clone()]);
    let correct_numerator = Expr::add([Expr::integer(3), Expr::mul([Expr::integer(2), t])]);
    let check = |denominator, numerator| {
        verify_dense(
            &row,
            Some(OnlineState {
                maximum: q(1, 1),
                denominator,
                numerator: vec![numerator],
            }),
            q(1, 1),
        )
    };
    assert_eq!(
        check(Expr::integer(2), correct_numerator),
        Err(FlashAttentionError::DenominatorMismatch)
    );
    assert_eq!(
        check(correct_denominator.clone(), Expr::integer(3)),
        Err(FlashAttentionError::NumeratorMismatch { coordinate: 0 })
    );
    assert_eq!(
        check(
            correct_denominator,
            Expr::add([
                Expr::integer(3),
                Expr::mul([Expr::integer(2), Expr::symbol("not_the_exponential")]),
            ]),
        ),
        Err(FlashAttentionError::NumeratorMismatch { coordinate: 0 })
    );
}

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
