use std::num::NonZeroUsize;

use symrs::{Expr, SymbolicExprMatrix};

use super::*;

#[test]
fn named_shapes_check_noncommutative_products_without_concrete_sizes() {
    let (m, n, k) = (
        Dimension::named("m"),
        Dimension::named("n"),
        Dimension::named("k"),
    );
    let a = MatrixExpr::variable(MatrixVar::new("A", Shape::new(m.clone(), n.clone())));
    let b = MatrixExpr::variable(MatrixVar::new("B", Shape::new(n.clone(), k.clone())));
    assert_eq!(
        a.matmul(&b).unwrap().shape(),
        &Shape::new(m.clone(), k.clone())
    );
    assert!(matches!(b.matmul(&a), Err(MatrixCalcError::ShapeMismatch)));
    assert!(matches!(a.trace(), Err(MatrixCalcError::ShapeMismatch)));
    assert_eq!(
        a.kronecker(&b).shape(),
        &Shape::new(n.product(&m), k.product(&n))
    );
}

#[test]
fn nonsymmetric_logdet_frechet_and_adjoint_use_opposite_transposes() {
    let shape = Shape::square(dim(2));
    let x = MatrixVar::new("X", shape.clone());
    let h = MatrixVar::new("H", shape);
    let matrix = MatrixExpr::variable(x.clone());
    let direction = MatrixExpr::variable(h.clone());
    let objective = matrix.logdet().unwrap();
    let mut bindings = MatrixBindings::default();
    bindings
        .bind(x.clone(), integer_matrix([[2, 1], [0, 3]]))
        .unwrap();
    bindings.bind(h, integer_matrix([[1, 4], [6, -1]])).unwrap();
    let directional = bindings
        .evaluate(&objective.frechet(&x, &direction).unwrap())
        .unwrap();
    let gradient = bindings.evaluate(&objective.gradient(&x).unwrap()).unwrap();
    assert_eq!(
        directional.entry(0, 0).unwrap().without_conditions(),
        Expr::rational(-5, 6).unwrap()
    );
    assert_eq!(
        gradient.entry(0, 0).unwrap().without_conditions(),
        Expr::rational(1, 2).unwrap()
    );
    assert_eq!(
        gradient.entry(0, 1).unwrap().without_conditions(),
        Expr::integer(0)
    );
    assert_eq!(
        gradient.entry(1, 0).unwrap().without_conditions(),
        Expr::rational(-1, 6).unwrap()
    );
    assert_eq!(
        gradient.entry(1, 1).unwrap().without_conditions(),
        Expr::rational(1, 3).unwrap()
    );
    let inverse_tangent = bindings
        .evaluate(&matrix.inverse().unwrap().frechet(&x, &direction).unwrap())
        .unwrap();
    let sandwich = bindings
        .evaluate(&matrix)
        .unwrap()
        .mul(&inverse_tangent)
        .unwrap()
        .mul(&bindings.evaluate(&matrix).unwrap())
        .unwrap();
    assert_eq!(sandwich, integer_matrix([[-1, -4], [-6, 1]]));
}

#[test]
fn rectangular_kronecker_adjoints_close_under_further_differentiation() {
    let a = MatrixVar::new("a", Shape::new(dim(2), dim(1)));
    let b = MatrixVar::new("b", Shape::new(dim(1), dim(2)));
    let c = MatrixVar::new("c", Shape::square(dim(2)));
    let seed = MatrixExpr::variable(c.clone());
    let k = MatrixExpr::variable(a.clone()).kronecker(&MatrixExpr::variable(b.clone()));
    let mut env = MatrixBindings::default();
    env.bind(a.clone(), integer_matrix([[2], [3]])).unwrap();
    env.bind(b.clone(), integer_matrix([[5, 7]])).unwrap();
    env.bind(c.clone(), integer_matrix([[1, 2], [4, 8]]))
        .unwrap();
    assert_eq!(
        env.evaluate(&k).unwrap(),
        integer_matrix([[10, 14], [15, 21]])
    );
    let ga = k.pullback(&a, &seed).unwrap();
    let gb = k.pullback(&b, &seed).unwrap();
    assert_eq!(env.evaluate(&ga).unwrap(), integer_matrix([[19], [76]]));
    assert_eq!(env.evaluate(&gb).unwrap(), integer_matrix([[14, 28]]));
    let a_ones = MatrixExpr::fill(a.shape.clone(), Expr::integer(1));
    let b_ones = MatrixExpr::fill(b.shape.clone(), Expr::integer(1));
    assert_eq!(
        env.evaluate(&ga.pullback(&c, &a_ones).unwrap()).unwrap(),
        integer_matrix([[5, 7], [5, 7]])
    );
    assert_eq!(
        env.evaluate(&gb.pullback(&c, &b_ones).unwrap()).unwrap(),
        integer_matrix([[2, 2], [3, 3]])
    );
    assert_eq!(
        env.evaluate(&ga.pullback(&b, &a_ones).unwrap()).unwrap(),
        integer_matrix([[5, 10]])
    );
    assert_eq!(
        env.evaluate(&gb.pullback(&a, &b_ones).unwrap()).unwrap(),
        integer_matrix([[3], [12]])
    );
}

#[test]
fn normalized_rows_have_the_expected_null_directions() {
    let x = MatrixVar::new("x", Shape::new(dim(1), dim(2)));
    let real = MatrixExpr::variable(x.clone());
    let common_shift = MatrixExpr::fill(x.shape.clone(), Expr::integer(1));
    let mut env = MatrixBindings::default();
    env.bind(x.clone(), integer_matrix([[1, -1]])).unwrap();
    let centered = real.layer_norm(Expr::integer(0));
    assert_eq!(env.evaluate(&centered).unwrap(), integer_matrix([[1, -1]]));
    let shifted = centered.frechet(&x, &common_shift).unwrap();
    assert_eq!(env.evaluate(&shifted).unwrap(), integer_matrix([[0, 0]]));
    let rescaling = real.rms_norm(Expr::integer(0)).frechet(&x, &real).unwrap();
    assert_eq!(env.evaluate(&rescaling).unwrap(), integer_matrix([[0, 0]]));
}

#[test]
fn shared_nodes_and_distinct_occurrences_of_a_variable_accumulate() {
    let x = MatrixVar::new("x", Shape::scalar());
    let a = MatrixExpr::variable(x.clone());
    let b = MatrixExpr::variable(x.clone());
    let square = a.hadamard(&b).unwrap();
    let objective = square.plus(&square).unwrap().plus(&a).unwrap();
    let mut env = MatrixBindings::default();
    env.bind(x.clone(), integer_matrix([[3]])).unwrap();
    assert_eq!(
        env.evaluate(&objective.gradient(&x).unwrap()).unwrap(),
        integer_matrix([[13]])
    );
}

#[test]
fn tensor_contracts_noncontiguous_axes_and_transposes_their_cotangents() {
    let a = MatrixVar::new("A", Shape::new(dim(2), dim(6)));
    let w = MatrixVar::new("W", Shape::square(dim(2)));
    let v = MatrixVar::new("v", Shape::new(dim(3), dim(1)));
    let tensor = TensorExpr::from_matrix(
        vec![dim(2), dim(3), dim(2)],
        MatrixExpr::variable(a.clone()),
    )
    .unwrap();
    let weights =
        TensorExpr::from_matrix(vec![dim(2), dim(2)], MatrixExpr::variable(w.clone())).unwrap();
    let sum = tensor.contract(&weights, &[(2, 0), (0, 1)]).unwrap();
    assert_eq!(sum.axes(), &[dim(3)]);
    assert!(matches!(
        tensor.unfold(&[0, 2, 2], 1),
        Err(MatrixCalcError::AxisOrder)
    ));
    assert!(matches!(
        tensor.contract(&weights, &[(0, 1), (2, 1)]),
        Err(MatrixCalcError::AxisContraction)
    ));
    let mut env = MatrixBindings::default();
    env.bind(
        a.clone(),
        integer_matrix([[0, 1, 10, 11, 20, 21], [100, 101, 110, 111, 120, 121]]),
    )
    .unwrap();
    env.bind(w, integer_matrix([[1, 2], [3, 4]])).unwrap();
    env.bind(v.clone(), integer_matrix([[11], [7], [-1]]))
        .unwrap();
    assert_eq!(
        env.evaluate(sum.matrix()).unwrap(),
        integer_matrix([[607], [707], [807]])
    );
    let g = sum.matrix().pullback(&a, &MatrixExpr::variable(v)).unwrap();
    assert_eq!(
        env.evaluate(&g).unwrap(),
        integer_matrix([[11, 33, 7, 21, -1, -3], [22, 44, 14, 28, -2, -4]])
    );
    let h = MatrixExpr::fill(a.shape.clone(), Expr::integer(1));
    assert_eq!(
        env.evaluate(&sum.matrix().frechet(&a, &h).unwrap())
            .unwrap(),
        integer_matrix([[10], [10], [10]])
    );
}

#[test]
fn outer_and_full_contractions_include_rank_zero() {
    let a = TensorExpr::from_matrix(
        vec![dim(3)],
        MatrixExpr::fill(Shape::new(dim(1), dim(3)), Expr::integer(2)),
    )
    .unwrap();
    let dot = a.contract(&a, &[(0, 0)]).unwrap();
    assert!(dot.axes().is_empty());
    let out = dot.contract(&a, &[]).unwrap();
    assert_eq!(
        MatrixBindings::default().evaluate(out.matrix()).unwrap(),
        integer_matrix([[24, 24, 24]])
    );
}

#[test]
fn matrix_power_validates_raw_exponents_before_differentiating() {
    use num_rational::BigRational;
    let var = MatrixVar::new("x", Shape::scalar());
    let x = MatrixExpr::variable(var.clone());
    assert!(matches!(
        x.elementwise(ScalarMap::Power(BigRational::new_raw(1.into(), 0.into()))),
        Err(MatrixCalcError::Scalar(symrs::ExprError::ZeroDenominator))
    ));
    let y = x
        .elementwise(ScalarMap::Power(BigRational::new_raw(
            (-4).into(),
            (-2).into(),
        )))
        .unwrap();
    let mut env = MatrixBindings::default();
    env.bind(var.clone(), integer_matrix([[5]])).unwrap();
    assert_eq!(
        env.evaluate(&y.gradient(&var).unwrap()).unwrap(),
        integer_matrix([[10]])
    );
}

fn dim(size: usize) -> Dimension {
    Dimension::known(NonZeroUsize::new(size).unwrap())
}

fn integer_matrix<const R: usize, const C: usize>(rows: [[i64; C]; R]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(
        rows.into_iter()
            .map(|row| row.into_iter().map(Expr::integer).collect())
            .collect(),
    )
    .unwrap()
}
