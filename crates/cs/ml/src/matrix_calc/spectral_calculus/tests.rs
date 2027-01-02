use std::num::NonZeroUsize;

use symrs::math::REAL_POSITIVE_DOMAIN_PREDICATE;
use symrs::{DomainCondition, Expr, SymbolicExprMatrix as Matrix};

use super::{LinearSuperoperator, hard_clip_frechet, singular_spectral_frechet};
use crate::matrix_calc::{
    Dimension, MatrixAttributes, MatrixBindings, MatrixExpr, MatrixVar, Shape,
};

#[test]
fn hard_clip_above_threshold_solves_the_exact_skew_sylvester_equation() {
    let basis = Matrix::identity(3).unwrap();
    let singular_values = [20, 80, 155].map(Expr::integer);
    let direction = exact([[11, 5, -2], [1, 7, 9], [4, -3, 6]]);
    let omega = hard_clip_frechet(
        &basis,
        &singular_values,
        &basis,
        &direction,
        &Expr::integer(5),
    )
    .unwrap();
    let sigma = exact([[20, 0, 0], [0, 80, 0], [0, 0, 155]]);
    let residual = sigma
        .mul(&omega)
        .unwrap()
        .add(&omega.mul(&sigma).unwrap())
        .unwrap();
    assert_eq!(residual, exact([[0, 20, -30], [-20, 0, 60], [30, -60, 0]]));
    assert_eq!(omega[(0, 1)], Expr::rational(1, 5).unwrap());
    assert_eq!(omega[(1, 0)], Expr::rational(-1, 5).unwrap());
}

#[test]
fn repeated_modes_agree_with_the_cubic_product_rule() {
    let basis = Matrix::identity(2).unwrap();
    let direction = exact([[1, 3], [5, 7]]);
    let derivative = singular_spectral_frechet(
        &basis,
        &[2; 2].map(Expr::integer),
        &basis,
        &direction,
        &[8; 2].map(Expr::integer),
        &[12; 2].map(Expr::integer),
        None,
    )
    .unwrap();
    assert_eq!(derivative, exact([[12, 44], [52, 84]]));
}

#[test]
fn symbolic_clipped_modes_need_no_spurious_distinctness_condition() {
    let basis = Matrix::identity(2).unwrap();
    let direction = exact([[0, 7], [2, 0]]);
    let singular_values = [Expr::symbol("sigma1"), Expr::symbol("sigma2")];
    let derivative = singular_spectral_frechet(
        &basis,
        &singular_values,
        &basis,
        &direction,
        &[Expr::integer(3), Expr::integer(3)],
        &[Expr::integer(0), Expr::integer(0)],
        None,
    )
    .unwrap();
    let sum = Expr::add(singular_values.clone());
    let expected = Expr::mul([Expr::integer(15), Expr::pow(sum.clone(), -1).unwrap()]);
    assert_eq!(derivative[(0, 1)], expected);
    assert_eq!(derivative[(1, 0)], Expr::mul([Expr::integer(-1), expected]));
    let conditions = derivative.domain_conditions();
    for sigma in singular_values {
        assert!(conditions.contains(&DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [sigma]
        )));
    }
    assert_eq!(conditions.len(), 3);
    assert!(conditions.contains(&DomainCondition::NonZero(sum)));
}

#[test]
fn unknown_singular_collision_retains_distinctness_guard_even_for_zero_direction() {
    let basis = Matrix::identity(2).unwrap();
    let s = Expr::symbol("s");
    let t = Expr::symbol("t");
    let derivative = singular_spectral_frechet(
        &basis,
        &[s.clone(), t.clone()],
        &basis,
        &Matrix::zeros(2, 2).unwrap(),
        &[Expr::integer(2), Expr::integer(3)],
        &[Expr::integer(0), Expr::integer(0)],
        None,
    )
    .unwrap();
    let difference = Expr::add([s, Expr::mul([Expr::integer(-1), t])]);
    assert_eq!(derivative.stored_entries(), 0);
    assert!(
        derivative
            .domain_conditions()
            .contains(&DomainCondition::NonZero(difference))
    );
}

#[test]
fn complement_superoperator_is_an_orthogonal_projection_on_rectangular_matrices() {
    let m = Dimension::named("m");
    let n = Dimension::named("n");
    let row_var = MatrixVar::new("P", Shape::square(m.clone()));
    let col_var = MatrixVar::new("Q", Shape::square(n.clone()));
    let direction_var = MatrixVar::new("E", Shape::new(m, n));
    let attrs = MatrixAttributes::default().with_projector(true);
    let p = MatrixExpr::variable_with_attributes(row_var.clone(), attrs).unwrap();
    let q = MatrixExpr::variable_with_attributes(col_var.clone(), attrs).unwrap();
    let e = MatrixExpr::variable(direction_var.clone());
    let projection = LinearSuperoperator::orthogonal_complement_projector(&p, &q).unwrap();
    let projected = projection.apply(&e).unwrap();
    let twice = projection.compose(&projection).unwrap().apply(&e).unwrap();
    let mut bindings = MatrixBindings::default();
    bindings.define_dimension("m", NonZeroUsize::new(2).unwrap());
    bindings.define_dimension("n", NonZeroUsize::new(3).unwrap());
    bindings.bind(row_var, exact([[1, 0], [0, 0]])).unwrap();
    bindings
        .bind(col_var, exact([[0, 0, 0], [0, 1, 0], [0, 0, 0]]))
        .unwrap();
    bindings
        .bind(direction_var, exact([[1, 2, 3], [4, 5, 6]]))
        .unwrap();

    assert!(projection.is_certified_orthogonal_projector());
    assert!(
        projection
            .adjoint()
            .apply(&e)
            .unwrap()
            .same_expression(&projected)
    );
    assert_eq!(
        bindings.evaluate(&projected).unwrap(),
        exact([[0, 0, 0], [4, 0, 6]])
    );
    assert_eq!(
        bindings.evaluate(&twice).unwrap(),
        bindings.evaluate(&projected).unwrap()
    );
    let quadratic = bindings.evaluate(&e.inner(&projected).unwrap()).unwrap();
    assert_eq!(quadratic, exact([[52]]));
    assert_eq!(
        quadratic,
        bindings
            .evaluate(&projected.frobenius_norm_squared())
            .unwrap()
    );
    assert!(LinearSuperoperator::orthogonal_complement_projector(&e, &q).is_err());
}

fn exact<const R: usize, const C: usize>(entries: [[i64; C]; R]) -> Matrix {
    Matrix::from_rows(
        entries
            .into_iter()
            .map(|row| row.into_iter().map(Expr::integer).collect())
            .collect(),
    )
    .unwrap()
}
