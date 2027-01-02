use super::*;
use crate::matrix_calc::{Dimension, MatrixAttributes, MatrixVar, Shape};
use num_rational::BigRational;
use symrs::Expr;

#[test]
fn shared_positive_dag_is_not_cut_off_after_8192_visits() {
    let mut expression = MatrixExpr::identity(Dimension::named("n"));
    for _ in 0..20 {
        expression = expression.plus(&expression).unwrap();
    }
    let certificate = prove_psd(&expression).unwrap().unwrap();
    assert_eq!(certificate.rule(), OrderRule::Sum);
    let result = symrs::with_timeout(std::time::Duration::ZERO, || prove_psd(&expression));
    assert_eq!(result.unwrap_err(), symrs::Cancelled::timeout());
}

#[test]
fn gram_and_rank_rules_do_not_assume_full_rank() -> Result<(), symrs::Cancelled> {
    let x = matrix("X", "m", "n", MatrixAttributes::default());
    let orthonormal = matrix(
        "U",
        "m",
        "n",
        MatrixAttributes::default().with_orthonormal(true),
    );
    let x_gram = x.transpose().matmul(&x).unwrap();
    assert_eq!(prove_psd(&x_gram)?.unwrap().rule(), OrderRule::Gram);
    assert!(prove_pd(&x_gram)?.is_none());
    assert!(prove_pd(&orthonormal.transpose().matmul(&orthonormal).unwrap())?.is_some());
    assert!(prove_pd(&orthonormal.matmul(&orthonormal.transpose()).unwrap())?.is_none());
    Ok(())
}

#[test]
fn rank_update_inverse_square_root_order_uses_spd_power_composition() -> Result<(), symrs::Cancelled>
{
    let a = matrix("A", "n", "n", MatrixAttributes::default().with_spd(true));
    let x = matrix("X", "n", "k", MatrixAttributes::default());
    let a2 = a.matrix_power(Expr::integer(2)).unwrap();
    let s = x.matmul(&x.transpose()).unwrap().plus(&a2).unwrap();
    let inverse_root = s.matrix_power(Expr::rational(-1, 2).unwrap()).unwrap();
    let inverse_a = a.inverse().unwrap();
    let found = prove_loewner(&inverse_root, &inverse_a, &[])?.unwrap();
    assert_eq!(found.rule(), OrderRule::PowerComposition);
    assert_eq!(found.premises()[1].rule(), OrderRule::OperatorAntitone);
    assert!(prove_loewner(&inverse_a, &inverse_root, &[])?.is_none());
    Ok(())
}

#[test]
fn signed_differences_and_congruences_use_the_same_order() -> Result<(), symrs::Cancelled> {
    let a = matrix("A", "m", "m", MatrixAttributes::default().with_psd(true));
    let b = matrix("B", "m", "m", MatrixAttributes::default().with_psd(true));
    let x = matrix("X", "m", "n", MatrixAttributes::default());
    let congruence = |value: &MatrixExpr| x.transpose().matmul(value).unwrap().matmul(&x).unwrap();
    let lo = congruence(&a);
    let hi = congruence(&b);
    assert!(prove_psd(&lo)?.is_some());
    assert!(prove_pd(&lo)?.is_none());
    let found = prove_loewner(&lo, &hi, &[(a, b)])?.unwrap();
    assert_eq!(found.rule(), OrderRule::Congruence);
    let perturbed = lo.plus(&x.transpose().matmul(&x).unwrap()).unwrap();
    assert!(prove_psd(&perturbed.minus(&lo).unwrap())?.is_some());
    Ok(())
}

#[test]
fn schur_requires_a_definite_pivot_and_transposed_off_diagonal() -> Result<(), symrs::Cancelled> {
    let pivot = matrix("A", "m", "m", MatrixAttributes::default().with_spd(true));
    let b = matrix("B", "m", "n", MatrixAttributes::default());
    let c = matrix("C", "n", "m", MatrixAttributes::default());
    let quadratic = b
        .transpose()
        .matmul(&pivot.inverse().unwrap().matmul(&b).unwrap())
        .unwrap();
    let identity = MatrixExpr::identity(Dimension::named("n"));
    let d = quadratic.plus(&identity).unwrap();
    let block = |off_diag, d| {
        MatrixExpr::block(vec![vec![pivot.clone(), b.clone()], vec![off_diag, d]]).unwrap()
    };
    assert_eq!(
        prove_pd(&block(b.transpose(), d))?.unwrap().rule(),
        OrderRule::SchurComplement
    );
    assert_eq!(
        prove_psd(&block(b.transpose(), quadratic.clone()))?
            .unwrap()
            .rule(),
        OrderRule::SchurComplement
    );
    assert!(prove_pd(&block(b.transpose(), quadratic.clone()))?.is_none());
    assert!(prove_psd(&block(c, quadratic))?.is_none());
    let missing_pivot = matrix("S", "m", "m", MatrixAttributes::default().with_psd(true));
    let block = MatrixExpr::block(vec![
        vec![missing_pivot, b.clone()],
        vec![b.transpose(), identity],
    ])
    .unwrap();
    assert!(prove_psd(&block)?.is_none());
    Ok(())
}

#[test]
fn operator_domains_do_not_treat_scalar_monotonicity_as_operator_monotonicity()
-> Result<(), symrs::Cancelled> {
    let a = matrix("A", "n", "n", MatrixAttributes::default().with_spd(true));
    let b = matrix("B", "n", "n", MatrixAttributes::default());
    let assumptions = [(a.clone(), b.clone())];
    let c = matrix("C", "n", "n", MatrixAttributes::default().with_psd(true));
    let half = BigRational::new(1.into(), 2.into());
    let square = OperatorFunction::Power(BigRational::from_integer(2.into()));
    let square_root = OperatorFunction::Power(half.clone());
    assert!(prove_operator_order(&square, &a, &b, &assumptions)?.is_none());
    assert_eq!(
        prove_operator_order(&OperatorFunction::Log, &a, &b, &assumptions)?
            .unwrap()
            .0,
        MonotoneDirection::Increasing
    );
    assert_eq!(
        prove_operator_order(&OperatorFunction::NegativeInverse, &a, &b, &assumptions)?
            .unwrap()
            .0,
        MonotoneDirection::Increasing
    );
    assert_eq!(
        prove_operator_jensen(&square, &a, &c, &half)?.unwrap().0,
        JensenDirection::Convex
    );
    assert_eq!(
        prove_operator_jensen(&square_root, &a, &c, &half)?
            .unwrap()
            .0,
        JensenDirection::Concave
    );
    assert!(prove_operator_jensen(&OperatorFunction::Log, &a, &c, &half)?.is_none());
    assert!(prove_operator_jensen(&square_root, &a, &c, &-half)?.is_none());
    Ok(())
}

#[test]
fn identity_powers_and_inverses_normalize_in_loewner_proofs() -> Result<(), symrs::Cancelled> {
    let x = matrix("X", "m", "n", MatrixAttributes::default());
    let im = MatrixExpr::identity(Dimension::named("m"));
    let gram_plus_id = x.matmul(&x.transpose()).unwrap().plus(&im).unwrap();
    let inv_sqrt = gram_plus_id
        .matrix_power(Expr::rational(-1, 2).unwrap())
        .unwrap();
    let sqrt = gram_plus_id
        .matrix_power(Expr::rational(1, 2).unwrap())
        .unwrap();
    let inv_im = im.inverse().unwrap();

    assert!(prove_loewner(&inv_sqrt, &im, &[])?.is_some());
    assert!(prove_loewner(&inv_sqrt, &inv_im, &[])?.is_some());
    assert!(prove_loewner(&im, &sqrt, &[])?.is_some());
    assert!(prove_loewner(&inv_im, &sqrt, &[])?.is_some());
    assert_eq!(
        prove_loewner(
            &im.matrix_power(Expr::integer(3)).unwrap(),
            &im.matrix_power(Expr::integer(-2)).unwrap(),
            &[],
        )?
        .unwrap()
        .rule(),
        OrderRule::Reflexivity
    );
    assert!(prove_loewner(&sqrt, &im, &[])?.is_none());
    assert!(prove_loewner(&im, &inv_sqrt, &[])?.is_none());
    Ok(())
}

fn matrix(name: &str, m: &str, n: &str, attributes: MatrixAttributes) -> MatrixExpr {
    MatrixExpr::variable_with_attributes(
        MatrixVar::new(name, Shape::new(Dimension::named(m), Dimension::named(n))),
        attributes,
    )
    .unwrap()
}
