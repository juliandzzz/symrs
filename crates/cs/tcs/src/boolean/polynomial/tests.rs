use super::*;
use crate::boolean::{BooleanFunction, symmetrize};
use symrs_core::{Expr, sym};

#[test]
fn monomial_layer_means_match_direct_cube_averages() {
    let limits = TcsLimits::default();
    let x = sym("x");
    let y = sym("y");
    let p = Polynomial::from_expr(&Expr::add([
        Expr::mul([x.clone(), x, y.clone()]),
        Expr::mul([Expr::integer(3), y]),
    ]))
    .unwrap();
    let direct = symmetrize_polynomial(&p, 5, &limits).unwrap();
    let xs = (0..32)
        .map(|point| {
            let x = point & 1;
            let y = (point >> 1) & 1;
            BigRational::from_integer((x * y + 3 * y).into())
        })
        .collect();
    let table = BooleanFunction::from_rational_values(xs, &limits).unwrap();
    assert_eq!(direct, symmetrize(&table, &limits).unwrap());
    assert_eq!(
        direct.binomial_coefficients(),
        &[
            BigRational::zero(),
            BigRational::new(3.into(), 5.into()),
            BigRational::new(1.into(), 10.into())
        ]
    );
    assert!(symmetrize_polynomial(&p, 1, &limits).is_err());
}

#[test]
fn a_sparse_term_does_not_allocate_the_cube() {
    let p = Polynomial::from_expr(&sym("x")).unwrap();
    let limits = TcsLimits {
        max_states: 2,
        max_work: 4,
        ..Default::default()
    };
    let q = symmetrize_polynomial(&p, usize::MAX, &limits).unwrap();
    assert_eq!(
        q.binomial_coefficients()[1],
        BigRational::new(1.into(), usize::MAX.into())
    );
}
