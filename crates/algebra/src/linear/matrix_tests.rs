use num_rational::BigRational;

use super::*;
use crate::Symbol;

fn scalar(value: i64) -> RationalFunction {
    RationalFunction::from_rational(BigRational::from_integer(value.into()))
}

fn variable(name: &str) -> RationalFunction {
    RationalFunction::variable(Symbol::new(name))
}

fn matrix(rows: Vec<Vec<RationalFunction>>) -> RationalFunctionMatrix {
    RationalFunctionMatrix::from_rows(rows).expect("rectangular test matrix")
}

#[test]
fn rectangular_arithmetic_and_transpose_preserve_shapes() {
    let left = matrix(vec![
        vec![scalar(1), scalar(2), scalar(3)],
        vec![scalar(4), scalar(5), scalar(6)],
    ]);
    let right = matrix(vec![
        vec![scalar(7), scalar(8)],
        vec![scalar(9), scalar(10)],
        vec![scalar(11), scalar(12)],
    ]);
    let product = matrix(vec![
        vec![scalar(58), scalar(64)],
        vec![scalar(139), scalar(154)],
    ]);
    assert_eq!(left.mul(&right).expect("compatible product"), product);
    assert_eq!(
        left.sub(&left).expect("equal-shape difference"),
        RationalFunctionMatrix::zeros(2, 3).expect("zero matrix")
    );
    assert_eq!(
        left.transpose().expect("transpose"),
        matrix(vec![
            vec![scalar(1), scalar(4)],
            vec![scalar(2), scalar(5)],
            vec![scalar(3), scalar(6)],
        ])
    );
    assert_eq!(left.get(1, 2), Some(&scalar(6)));
    assert_eq!(left.get(2, 0), None);
    assert!(matches!(
        left.add(&right),
        Err(RationalFunctionMatrixError::ShapeMismatch { .. })
    ));
}

#[test]
fn empty_matrix_shapes_are_explicit_and_safe() {
    let zero_by_three = RationalFunctionMatrix::zeros(0, 3).expect("empty shape");
    assert_eq!(
        zero_by_three.transpose().expect("transpose").shape(),
        (3, 0)
    );
    let three_by_zero = RationalFunctionMatrix::zeros(3, 0).expect("empty shape");
    assert_eq!(
        zero_by_three
            .mul(&RationalFunctionMatrix::zeros(3, 2).expect("right factor"))
            .expect("empty product")
            .shape(),
        (0, 2)
    );
    assert_eq!(
        three_by_zero
            .mul(&RationalFunctionMatrix::zeros(0, 2).expect("right factor"))
            .expect("zero inner dimension")
            .entries(),
        vec![RationalFunction::zero(); 6]
    );
    assert_eq!(
        RationalFunctionMatrix::zeros(0, 0)
            .expect("empty square")
            .determinant()
            .expect("empty determinant"),
        RationalFunction::one()
    );
}

#[test]
fn construction_errors_and_field_rank_are_explicit() {
    assert_eq!(
        RationalFunctionMatrix::new(1, 2, vec![scalar(1)]),
        Err(RationalFunctionMatrixError::EntryCountMismatch {
            rows: 1,
            columns: 2,
            expected: 2,
            actual: 1,
        })
    );
    assert_eq!(
        RationalFunctionMatrix::from_rows(vec![vec![scalar(1), scalar(2)], vec![scalar(3)],]),
        Err(RationalFunctionMatrixError::RaggedRows {
            row: 1,
            expected: 2,
            actual: 1,
        })
    );
    assert_eq!(
        RationalFunctionMatrix::new(usize::MAX, 2, Vec::new()),
        Err(RationalFunctionMatrixError::DimensionOverflow {
            rows: usize::MAX,
            columns: 2,
        })
    );

    let x = variable("x");
    let symbolic = matrix(vec![
        vec![x, RationalFunction::zero()],
        vec![RationalFunction::zero(), RationalFunction::zero()],
    ]);
    assert_eq!(symbolic.rank().expect("rank over Q(x)"), 1);
    assert_eq!(
        RationalFunctionMatrix::zeros(0, 3)
            .expect("empty equations")
            .nullspace_basis()
            .expect("every vector is null"),
        RationalFunctionMatrix::identity(3).expect("identity basis")
    );
}

#[test]
fn determinant_algorithms_cover_polynomial_and_field_entries() {
    let x = variable("x");
    let x_squared = x.mul(&x).expect("polynomial product");
    let x_cubed = x_squared.mul(&x).expect("polynomial product");
    let expected = x_cubed
        .sub(&x.mul(&scalar(6)).expect("polynomial product"))
        .expect("polynomial difference")
        .add(&scalar(4))
        .expect("polynomial sum");
    let polynomial_matrix = matrix(vec![
        vec![x.clone(), scalar(1), scalar(2)],
        vec![scalar(1), x.clone(), scalar(1)],
        vec![scalar(2), scalar(1), x.clone()],
    ]);
    assert_eq!(
        polynomial_matrix
            .determinant_bareiss()
            .expect("Bareiss determinant"),
        expected
    );
    assert_eq!(
        polynomial_matrix
            .determinant_field()
            .expect("field determinant"),
        expected
    );
    assert_eq!(
        polynomial_matrix
            .determinant()
            .expect("dispatched determinant"),
        expected
    );

    let pivoting_matrix = matrix(vec![
        vec![RationalFunction::zero(), x.clone()],
        vec![scalar(1), scalar(1)],
    ]);
    assert_eq!(
        pivoting_matrix.determinant().expect("row pivoting"),
        x.neg()
    );

    let reciprocal_x = scalar(1).div(&x).expect("nonzero variable");
    let field_matrix = matrix(vec![
        vec![reciprocal_x.clone(), scalar(1)],
        vec![scalar(1), scalar(2)],
    ]);
    let expected_field_det = scalar(2)
        .div(&x)
        .expect("nonzero variable")
        .sub(&scalar(1))
        .expect("field difference");
    assert_eq!(
        field_matrix.determinant().expect("field determinant"),
        expected_field_det
    );
    assert_eq!(
        matrix(vec![vec![scalar(1), scalar(2)], vec![scalar(2), scalar(4)]])
            .determinant()
            .expect("singular determinant"),
        RationalFunction::zero()
    );
}

#[test]
fn exact_solves_inverse_rank_and_nullspace_use_field_semantics() {
    let x = variable("x");
    let coefficients = matrix(vec![vec![x.clone(), scalar(1)], vec![scalar(1), x.clone()]]);
    let identity = RationalFunctionMatrix::identity(2).expect("identity");
    let inverse = coefficients.inverse().expect("nonsingular matrix");
    assert_eq!(
        coefficients.mul(&inverse).expect("matrix product"),
        identity
    );
    assert_eq!(
        coefficients.solve(&identity).expect("multiple RHS"),
        inverse
    );

    let pivoting = matrix(vec![
        vec![RationalFunction::zero(), scalar(1)],
        vec![x.clone(), scalar(1)],
    ]);
    let rhs = matrix(vec![vec![scalar(1)], vec![scalar(2)]]);
    let pivoting_solution = pivoting.solve(&rhs).expect("Bareiss row pivoting");
    assert_eq!(pivoting.mul(&pivoting_solution).expect("verify solve"), rhs);

    let reciprocal_x = scalar(1).div(&x).expect("nonzero variable");
    let field_coefficients = matrix(vec![
        vec![reciprocal_x, scalar(1)],
        vec![scalar(1), scalar(2)],
    ]);
    let field_inverse = field_coefficients
        .inverse()
        .expect("genuine rational-function entries");
    assert_eq!(
        field_coefficients
            .mul(&field_inverse)
            .expect("verify field inverse"),
        identity
    );

    let rectangular = matrix(vec![
        vec![scalar(1), x.clone(), RationalFunction::zero()],
        vec![
            RationalFunction::zero(),
            RationalFunction::zero(),
            scalar(1),
        ],
    ]);
    assert_eq!(rectangular.rank().expect("field rank"), 2);
    let nullspace = rectangular.nullspace_basis().expect("nullspace basis");
    assert_eq!(nullspace.shape(), (3, 1));
    assert_eq!(
        nullspace.entries(),
        &[x.neg(), scalar(1), RationalFunction::zero()]
    );
    assert_eq!(
        rectangular.mul(&nullspace).expect("nullspace residual"),
        RationalFunctionMatrix::zeros(2, 1).expect("zero residual")
    );

    let singular = matrix(vec![vec![scalar(1), scalar(2)], vec![scalar(2), scalar(4)]]);
    assert_eq!(
        singular.solve(&identity),
        Err(RationalFunctionMatrixError::Singular)
    );
    assert!(matches!(
        rectangular.determinant(),
        Err(RationalFunctionMatrixError::NotSquare { .. })
    ));
}

#[test]
fn rational_function_matrix_supports_tuple_index_and_iter_rows() {
    let x = variable("x");
    let m = matrix(vec![vec![scalar(1), x.clone()], vec![scalar(2), scalar(3)]]);
    assert_eq!(m[(0, 0)], scalar(1));
    assert_eq!(m[(0, 1)], x);
    assert_eq!(m[(1, 0)], scalar(2));
    assert_eq!(m[(1, 1)], scalar(3));
    let rows: Vec<&[RationalFunction]> = m.iter_rows().collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0], &[scalar(1), x]);
    assert_eq!(rows[1], &[scalar(2), scalar(3)]);
}
