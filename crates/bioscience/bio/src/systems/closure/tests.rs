use symrs_core::{DomainCondition, expand};

use super::*;

#[test]
fn fourth_cumulant_matches_univariate_partition_polynomial() {
    let actual = moment_to_cumulant(&[4], |powers| Some(raw(powers))).unwrap();
    let (a, b, c, d) = (raw(&[1]), raw(&[2]), raw(&[3]), raw(&[4]));
    let expected = Expr::add([
        d,
        term(-4, [a.clone(), c]),
        term(-3, [pow(&b, 2)]),
        term(12, [pow(&a, 2), b]),
        term(-6, [pow(&a, 4)]),
    ]);
    assert_polynomial(&actual, &expected);
}

#[test]
fn fourth_cumulant_counts_repeated_mixed_indices_by_occurrence() {
    let powers = powers_from_indices(2, &[1, 0, 0, 1]).unwrap();
    assert_eq!(powers, [2, 2]);
    let actual = moment_to_cumulant(&powers, |powers| Some(raw(powers))).unwrap();
    let (a, b) = (raw(&[1, 0]), raw(&[0, 1]));
    let (xx, xy, yy) = (raw(&[2, 0]), raw(&[1, 1]), raw(&[0, 2]));
    let expected = Expr::add([
        raw(&[2, 2]),
        term(-2, [a.clone(), raw(&[1, 2])]),
        term(-2, [b.clone(), raw(&[2, 1])]),
        term(-1, [xx.clone(), yy.clone()]),
        term(-2, [pow(&xy, 2)]),
        term(2, [xx, pow(&b, 2)]),
        term(2, [yy, pow(&a, 2)]),
        term(8, [a.clone(), b.clone(), xy]),
        term(-6, [pow(&a, 2), pow(&b, 2)]),
    ]);
    assert_polynomial(&actual, &expected);
}

#[test]
fn third_order_closure_reconstructs_through_multiple_omitted_orders() {
    let mut requested = Vec::new();
    let closure = zero_high_cumulant(&[5], 3, |powers| {
        requested.push(powers[0]);
        (1..=3).contains(&powers[0]).then(|| raw(powers))
    })
    .unwrap();
    let (a, b, c) = (raw(&[1]), raw(&[2]), raw(&[3]));
    let expected = Expr::add([
        term(10, [b.clone(), c]),
        term(-15, [a.clone(), pow(&b, 2)]),
        term(6, [pow(&a, 5)]),
    ]);
    assert_eq!(requested, [1, 2, 3]);
    assert_eq!(closure.retained_order(), 3);
    assert_polynomial(closure.estimate(), &expected);
}

#[test]
fn gaussian_mixed_fourth_moment_matches_noncentered_wick_formula() {
    let closure = zero_high_cumulant(&[2, 2], 2, |powers| {
        (powers.iter().sum::<u32>() <= 2).then(|| raw(powers))
    })
    .unwrap();
    let (a, b) = (raw(&[1, 0]), raw(&[0, 1]));
    let (v, w, c) = (
        Expr::add([raw(&[2, 0]), term(-1, [pow(&a, 2)])]),
        Expr::add([raw(&[0, 2]), term(-1, [pow(&b, 2)])]),
        Expr::add([raw(&[1, 1]), term(-1, [a.clone(), b.clone()])]),
    );
    let expected = Expr::add([
        term(1, [pow(&a, 2), pow(&b, 2)]),
        term(1, [v.clone(), pow(&b, 2)]),
        term(1, [w.clone(), pow(&a, 2)]),
        term(4, [a, b, c.clone()]),
        term(1, [v, w]),
        term(2, [pow(&c, 2)]),
    ]);
    assert_eq!(closure.retained_order(), 2);
    assert_polynomial(closure.estimate(), &expected);
}

#[test]
fn gaussian_mixed_sixth_moment_counts_both_pairing_types() {
    let closure = zero_high_cumulant(&[4, 2], 2, |powers| match powers {
        [1, 0] | [0, 1] => Some(Expr::integer(0)),
        [2, 0] | [1, 1] | [0, 2] => Some(raw(powers)),
        _ => None,
    })
    .unwrap();
    let (v, w, c) = (raw(&[2, 0]), raw(&[0, 2]), raw(&[1, 1]));
    // The Y occurrences are paired with each other (3 pairings) or with
    // two distinct X occurrences (4×3 pairings).
    let expected = Expr::add([term(3, [pow(&v, 2), w]), term(12, [v, pow(&c, 2)])]);
    assert_polynomial(closure.estimate(), &expected);
}

#[test]
fn gaussian_moment_uses_integer_coefficients_beyond_machine_word() {
    let closure = zero_high_cumulant(&[36], 2, |powers| match powers {
        [1] => Some(Expr::integer(0)),
        [2] => Some(Expr::integer(1)),
        _ => None,
    })
    .unwrap();
    assert_eq!(
        closure.estimate(),
        &Expr::integer(221_643_095_476_699_771_875_u128), // 35!!
    );
}

#[test]
fn cancellation_preserves_the_domain_of_supplied_moments() {
    let condition = DomainCondition::NonZero(Expr::symbol("closure_domain"));
    let guarded_zero = Expr::integer(0).with_domain_condition(condition);
    let lookup = |powers: &[u32]| {
        Some(if powers == [1] {
            guarded_zero.clone()
        } else {
            Expr::integer(0)
        })
    };
    assert_eq!(moment_to_cumulant(&[3], lookup).unwrap(), guarded_zero);
    assert_eq!(
        zero_high_cumulant(&[4], 2, lookup).unwrap().estimate(),
        &guarded_zero,
    );
}

#[test]
fn order_zero_and_retained_moments_do_not_reconstruct() {
    assert_eq!(
        moment_to_cumulant(&[], |_| unreachable!()).unwrap(),
        Expr::integer(0),
    );
    assert_eq!(
        zero_high_cumulant(&[0, 0], 0, |_| unreachable!())
            .unwrap()
            .estimate(),
        &Expr::integer(1),
    );
    assert_eq!(
        zero_high_cumulant(&[300, 0], 0, |_| unreachable!())
            .unwrap()
            .estimate(),
        &Expr::integer(0),
    );
    let closure = zero_high_cumulant(&[300, 0], 300, |powers| {
        assert_eq!(powers, [300, 0]);
        Some(raw(powers))
    })
    .unwrap();
    assert_eq!(closure.estimate(), &raw(&[300, 0]));
}

#[test]
fn rejects_missing_input_and_out_of_bound_indices() {
    assert_eq!(
        powers_from_indices(2, &[0, 2]),
        Err(ClosureError::InvalidCoordinate {
            coordinate: 2,
            dimension: 2,
        }),
    );
    let missing = ClosureError::MissingMoment { powers: vec![1] };
    assert_eq!(moment_to_cumulant(&[2], |_| None), Err(missing.clone()));
    assert_eq!(zero_high_cumulant(&[4], 2, |_| None), Err(missing));
    let oversized = ClosureError::SubindexLimit { limit: 256 };
    assert_eq!(
        moment_to_cumulant(&[16, 16], |_| unreachable!()),
        Err(oversized.clone()),
    );
    assert_eq!(
        zero_high_cumulant(&[u32::MAX, u32::MAX], 2, |_| unreachable!()),
        Err(oversized),
    );
}

fn raw(powers: &[u32]) -> Expr {
    Expr::apply(
        "closure_test_moment",
        powers.iter().copied().map(Expr::integer),
    )
}

fn pow(base: &Expr, degree: u32) -> Expr {
    Expr::pow(base.clone(), degree).unwrap()
}

fn term<const N: usize>(coefficient: i32, factors: [Expr; N]) -> Expr {
    Expr::mul(std::iter::once(Expr::integer(coefficient)).chain(factors))
}

fn assert_polynomial(actual: &Expr, expected: &Expr) {
    assert_eq!(expand(actual).unwrap(), expand(expected).unwrap());
}
