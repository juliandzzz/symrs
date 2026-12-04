use super::*;
use crate::{Polynomial, Symbol};
use num_bigint::BigInt;
use num_traits::Zero;

fn symbol(name: &str) -> Expr {
    Expr::symbol(name)
}

fn matrix(rows: Vec<Vec<Expr>>) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(rows).expect("rectangular symbolic matrix")
}

fn polynomial(expression: &Expr) -> Polynomial {
    Polynomial::from_expr(expression).expect("polynomial expression")
}

fn assert_polynomial_matrix_eq(left: &SymbolicExprMatrix, right: &SymbolicExprMatrix) {
    assert_eq!(left.shape(), right.shape());
    for row in 0..left.rows() {
        for column in 0..left.columns() {
            assert_eq!(
                polynomial(&left.entry(row, column).expect("left entry")),
                polynomial(&right.entry(row, column).expect("right entry")),
                "entry ({row}, {column})"
            );
        }
    }
    assert_eq!(left.domain_conditions(), right.domain_conditions());
}

#[test]
fn sparse_triplets_canonicalize_entries_and_keep_domain_restrictions() {
    let x = symbol("x");
    let inverse = Expr::pow(x.clone(), BigInt::from(-1)).expect("symbol inverse");
    let restricted_zero = Expr::mul([Expr::integer(0), inverse]);
    assert!(restricted_zero.as_rational().is_some_and(Zero::is_zero));
    assert!(!restricted_zero.domain_conditions().is_empty());

    let value = SymbolicExprMatrix::from_triplets(
        2,
        3,
        vec![
            (0, 1, symbol("y")),
            (0, 1, Expr::mul([Expr::integer(-1), symbol("y")])),
            (1, 2, restricted_zero),
        ],
    )
    .expect("sparse matrix");
    assert_eq!(value.shape(), (2, 3));
    assert_eq!(value.stored_entries(), 0);
    assert_eq!(value.get(0, 1), None);
    assert_eq!(value.entry(0, 1).expect("implicit zero"), Expr::integer(0));
    assert_eq!(value.domain_conditions().len(), 1);
    assert_eq!(
        value
            .add(&SymbolicExprMatrix::zeros(2, 3).expect("zero matrix"))
            .expect("addition")
            .domain_conditions(),
        value.domain_conditions()
    );
}

#[test]
fn sparse_add_multiply_power_and_transpose_obey_matrix_laws() {
    let (a, b, c, d, e, f, g, h, i) = (
        symbol("a"),
        symbol("b"),
        symbol("c"),
        symbol("d"),
        symbol("e"),
        symbol("f"),
        symbol("g"),
        symbol("h"),
        symbol("i"),
    );
    let left = matrix(vec![vec![a, b], vec![c, d]]);
    let middle = matrix(vec![vec![e, f], vec![g, h]]);
    let right = matrix(vec![vec![symbol("i"), symbol("j")], vec![symbol("k"), i]]);

    let left_assoc = left.mul(&middle).expect("AB").mul(&right).expect("(AB)C");
    let right_assoc = left.mul(&middle.mul(&right).expect("BC")).expect("A(BC)");
    assert_polynomial_matrix_eq(&left_assoc, &right_assoc);

    let sum = left.add(&middle).expect("equal-shape sum");
    assert_eq!(
        sum.transpose().expect("transpose sum"),
        left.transpose()
            .expect("transpose left")
            .add(&middle.transpose().expect("transpose middle"))
            .expect("sum of transposes")
    );
    assert_eq!(
        left.transpose()
            .expect("first transpose")
            .transpose()
            .expect("second transpose"),
        left
    );
    assert_eq!(
        left.mul(&middle)
            .expect("product")
            .transpose()
            .expect("transpose product"),
        middle
            .transpose()
            .expect("transpose right factor")
            .mul(&left.transpose().expect("transpose left factor"))
            .expect("reverse product")
    );

    let identity = SymbolicExprMatrix::identity(2).expect("identity");
    assert_eq!(left.mul(&identity).expect("right identity"), left);
    assert_eq!(left.pow(0).expect("zero power"), identity);
    assert_eq!(left.pow(1).expect("first power"), left);
    assert_eq!(
        left.pow(2).expect("square power"),
        left.mul(&left).expect("square product")
    );
    assert_polynomial_matrix_eq(
        &left.pow(3).expect("cube power"),
        &left
            .mul(&left)
            .expect("square product")
            .mul(&left)
            .expect("cube product"),
    );
    assert_eq!(left.pow(-1), Err(SymbolicMatrixError::NegativeExponent));
}

#[test]
fn exact_symbolic_two_and_three_by_three_determinants() {
    let a = symbol("a");
    let b = symbol("b");
    let c = symbol("c");
    let d = symbol("d");
    let two = matrix(vec![vec![a.clone(), b.clone()], vec![c.clone(), d.clone()]]);
    let expected_two = Expr::add([
        Expr::mul([a.clone(), d.clone()]),
        Expr::mul([Expr::integer(-1), b.clone(), c.clone()]),
    ]);
    assert_eq!(
        polynomial(&two.determinant().expect("2x2 determinant")),
        polynomial(&expected_two)
    );

    let e = symbol("e");
    let f = symbol("f");
    let g = symbol("g");
    let h = symbol("h");
    let i = symbol("i");
    let three = matrix(vec![
        vec![a.clone(), b.clone(), c.clone()],
        vec![d.clone(), e.clone(), f.clone()],
        vec![g.clone(), h.clone(), i.clone()],
    ]);
    let expected_three = Expr::add([
        Expr::mul([a.clone(), e.clone(), i.clone()]),
        Expr::mul([b.clone(), f.clone(), g.clone()]),
        Expr::mul([c.clone(), d.clone(), h.clone()]),
        Expr::mul([Expr::integer(-1), c.clone(), e.clone(), g.clone()]),
        Expr::mul([Expr::integer(-1), b.clone(), d.clone(), i.clone()]),
        Expr::mul([Expr::integer(-1), a.clone(), f.clone(), h.clone()]),
    ]);
    assert_eq!(
        polynomial(&three.determinant().expect("3x3 determinant")),
        polynomial(&expected_three)
    );

    let product = two
        .mul(&matrix(vec![
            vec![symbol("u"), symbol("v")],
            vec![symbol("w"), symbol("z")],
        ]))
        .expect("matrix product");
    let det_product = product.determinant().expect("determinant of product");
    let product_dets = Expr::mul([
        two.determinant().expect("left determinant"),
        matrix(vec![
            vec![symbol("u"), symbol("v")],
            vec![symbol("w"), symbol("z")],
        ])
        .determinant()
        .expect("right determinant"),
    ]);
    assert_eq!(polynomial(&det_product), polynomial(&product_dets));
}

#[test]
fn characteristic_polynomial_is_exact_and_uses_a_fresh_variable() {
    let a = symbol("a");
    let b = symbol("b");
    let c = symbol("c");
    let d = symbol("d");
    let value = matrix(vec![vec![a.clone(), b.clone()], vec![c.clone(), d.clone()]]);
    let lambda = Symbol::new("lambda");
    let polynomial_value = value
        .characteristic_polynomial(&lambda)
        .expect("characteristic polynomial");
    let lambda_expr = Expr::symbol("lambda");
    let expected = Expr::add([
        Expr::pow(lambda_expr.clone(), 2).expect("square"),
        Expr::mul([
            Expr::integer(-1),
            Expr::add([a.clone(), d.clone()]),
            lambda_expr,
        ]),
        Expr::mul([Expr::integer(-1), b, c]),
        Expr::mul([a, d]),
    ]);
    assert_eq!(polynomial(&polynomial_value), polynomial(&expected));
    assert!(matches!(
        value.characteristic_polynomial(&Symbol::new("a")),
        Err(SymbolicMatrixError::CharacteristicVariableConflict(name)) if name == "a"
    ));
}

#[test]
fn determinant_and_characteristic_outputs_obey_polynomial_term_limit() {
    let default_limits = SymbolicMatrixLimits::default();
    let empty_default =
        SymbolicExprMatrix::zeros_with_limits(0, 0, default_limits).expect("empty matrix");
    assert_eq!(
        empty_default
            .determinant_with_limits(default_limits)
            .unwrap(),
        Expr::integer(1)
    );
    let lambda = Symbol::new("lambda");
    assert_eq!(
        empty_default
            .characteristic_polynomial_with_limits(&lambda, default_limits)
            .unwrap(),
        Expr::integer(1)
    );

    let zero_term_limit = SymbolicMatrixLimits {
        max_polynomial_terms: 0,
        ..default_limits
    };
    let empty_zero_limit =
        SymbolicExprMatrix::zeros_with_limits(0, 0, zero_term_limit).expect("empty matrix");
    assert!(matches!(
        empty_zero_limit.determinant_with_limits(zero_term_limit),
        Err(SymbolicMatrixError::ResourceLimit {
            resource: SymbolicMatrixResource::PolynomialTerms,
            limit: 0
        })
    ));
    assert!(matches!(
        empty_zero_limit.characteristic_polynomial_with_limits(&lambda, zero_term_limit),
        Err(SymbolicMatrixError::ResourceLimit {
            resource: SymbolicMatrixResource::PolynomialTerms,
            limit: 0
        })
    ));

    let zero =
        SymbolicExprMatrix::zeros_with_limits(1, 1, zero_term_limit).expect("1x1 zero matrix");
    assert_eq!(
        zero.determinant_with_limits(zero_term_limit).unwrap(),
        Expr::integer(0)
    );
    let constant = SymbolicExprMatrix::from_triplets_with_limits(
        1,
        1,
        [(0, 0, Expr::integer(7))],
        zero_term_limit,
    )
    .expect("1x1 constant matrix");
    assert!(matches!(
        constant.determinant_with_limits(zero_term_limit),
        Err(SymbolicMatrixError::ResourceLimit {
            resource: SymbolicMatrixResource::PolynomialTerms,
            limit: 0
        })
    ));
    assert_eq!(
        constant.determinant_with_limits(default_limits).unwrap(),
        Expr::integer(7)
    );
}

#[test]
fn dimensions_shapes_and_resource_limits_fail_explicitly() {
    assert!(matches!(
        SymbolicExprMatrix::from_rows(vec![vec![symbol("x"), symbol("y")], vec![symbol("z")]]),
        Err(SymbolicMatrixError::RaggedRows { row: 1, .. })
    ));
    assert!(matches!(
        SymbolicExprMatrix::from_triplets(1, 1, [(1, 0, symbol("x"))]),
        Err(SymbolicMatrixError::EntryOutOfBounds { .. })
    ));
    assert!(matches!(
        SymbolicExprMatrix::zeros(0, 513),
        Err(SymbolicMatrixError::ResourceLimit {
            resource: SymbolicMatrixResource::Columns,
            ..
        })
    ));
    let rectangular = SymbolicExprMatrix::zeros(2, 3).expect("rectangular zero");
    assert!(matches!(
        rectangular.determinant(),
        Err(SymbolicMatrixError::NotSquare { .. })
    ));
    assert!(matches!(
        rectangular.add(&SymbolicExprMatrix::zeros(3, 2).expect("other shape")),
        Err(SymbolicMatrixError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        rectangular.mul(&SymbolicExprMatrix::zeros(2, 1).expect("incompatible")),
        Err(SymbolicMatrixError::MultiplicationShapeMismatch { .. })
    ));
    let too_large_for_det = SymbolicExprMatrix::zeros(7, 7).expect("bounded matrix size");
    assert!(matches!(
        too_large_for_det.determinant(),
        Err(SymbolicMatrixError::ResourceLimit {
            resource: SymbolicMatrixResource::DeterminantDimension,
            limit: 6
        })
    ));
    let limits = SymbolicMatrixLimits {
        max_nonzero_entries: 1,
        ..SymbolicMatrixLimits::default()
    };
    assert!(matches!(
        SymbolicExprMatrix::from_triplets_with_limits(
            1,
            2,
            [(0, 0, symbol("x")), (0, 1, symbol("y"))],
            limits
        ),
        Err(SymbolicMatrixError::ResourceLimit {
            resource: SymbolicMatrixResource::MatrixEntries,
            limit: 1
        })
    ));
    let limits = SymbolicMatrixLimits {
        max_scalar_operations: 0,
        ..SymbolicMatrixLimits::default()
    };
    assert!(matches!(
        matrix(vec![vec![symbol("x")]]).mul_with_limits(&matrix(vec![vec![symbol("y")]]), limits),
        Err(SymbolicMatrixError::ResourceLimit {
            resource: SymbolicMatrixResource::ScalarOperations,
            limit: 0
        })
    ));
    let limits = SymbolicMatrixLimits {
        max_polynomial_terms: 2,
        ..SymbolicMatrixLimits::default()
    };
    let wide_sum =
        Expr::add((0..4).map(|index| Expr::pow(symbol("x"), index).expect("nonnegative power")));
    let one_by_one = matrix(vec![vec![wide_sum]]);
    assert!(matches!(
        one_by_one.determinant_with_limits(limits),
        Err(SymbolicMatrixError::ResourceLimit {
            resource: SymbolicMatrixResource::PolynomialTerms,
            limit: 2
        })
    ));
}

#[test]
fn small_inverse_clears_rational_rows_without_creating_domain_holes() {
    let x = symbol("x");
    let one = Expr::integer(1);
    let reciprocal = Expr::pow(x.clone(), -1).unwrap();
    let a = matrix(vec![
        vec![Expr::add([one.clone(), reciprocal.clone()]), reciprocal],
        vec![one.clone(), one],
    ]);
    let inverse = a.inverse().unwrap();
    assert_eq!(inverse.domain_conditions(), &[DomainCondition::NonZero(x)]);
    assert_rational_identity(&a.mul(&inverse).unwrap());
    assert_rational_identity(&inverse.mul(&a).unwrap());
}

#[test]
fn small_inverse_checks_polynomial_work_and_output_limits() {
    let x = symbol("x");
    let one = Expr::integer(1);
    let zero = Expr::integer(0);
    let a = matrix(vec![
        vec![x.clone(), one.clone(), zero.clone(), zero.clone()],
        vec![zero.clone(), x.clone(), one.clone(), zero.clone()],
        vec![zero.clone(), zero.clone(), x.clone(), one.clone()],
        vec![one, zero.clone(), zero, x.clone()],
    ]);
    let inverse = a.inverse().unwrap();
    let det = Expr::add([Expr::pow(x, 4).unwrap(), Expr::integer(-1)]);
    assert_eq!(
        inverse.domain_conditions(),
        &[DomainCondition::NonZero(det)]
    );
    assert_rational_identity(&a.mul(&inverse).unwrap());
    assert_rational_identity(&inverse.mul(&a).unwrap());

    let limits = SymbolicMatrixLimits::default();
    for (limits, resource, limit) in [
        (
            SymbolicMatrixLimits {
                max_scalar_operations: 0,
                ..limits
            },
            SymbolicMatrixResource::ScalarOperations,
            0,
        ),
        (
            SymbolicMatrixLimits {
                max_polynomial_operations: 0,
                ..limits
            },
            SymbolicMatrixResource::PolynomialOperations,
            0,
        ),
        (
            SymbolicMatrixLimits {
                max_polynomial_terms: 1,
                ..limits
            },
            SymbolicMatrixResource::PolynomialTerms,
            1,
        ),
        (
            SymbolicMatrixLimits {
                max_nonzero_entries: 8,
                ..limits
            },
            SymbolicMatrixResource::MatrixEntries,
            8,
        ),
        (
            SymbolicMatrixLimits {
                max_domain_conditions: 0,
                ..limits
            },
            SymbolicMatrixResource::DomainConditions,
            0,
        ),
        (
            SymbolicMatrixLimits {
                max_expression_nodes: 1,
                ..limits
            },
            SymbolicMatrixResource::ExpressionNodes,
            1,
        ),
    ] {
        assert_eq!(
            a.inverse_with_limits(limits),
            Err(resource_limit(resource, limit))
        );
    }
}

fn assert_rational_identity(product: &SymbolicExprMatrix) {
    assert_eq!(product.rows(), product.columns());
    for row in 0..product.rows() {
        for column in 0..product.columns() {
            let actual =
                RationalFunction::from_expr_algebraic(&product.entry(row, column).unwrap())
                    .unwrap();
            let expected = if row == column {
                RationalFunction::one()
            } else {
                RationalFunction::zero()
            };
            assert_eq!(actual, expected, "entry ({row}, {column})");
        }
    }
}

#[test]
fn sympy_probe_values() {
    let x = symbol("x");
    let y = symbol("y");
    let two = matrix(vec![
        vec![x.clone(), y.clone()],
        vec![Expr::integer(1), Expr::integer(2)],
    ]);
    let three = matrix(vec![
        vec![x.clone(), y.clone(), Expr::integer(1)],
        vec![Expr::integer(1), x.clone(), y.clone()],
        vec![y.clone(), Expr::integer(1), x],
    ]);
    let lambda = Symbol::new("lambda");
    println!(
        "SYMPY_PROBE\tdet2\t{}",
        two.determinant().expect("2x2 probe")
    );
    println!(
        "SYMPY_PROBE\tdet3\t{}",
        three.determinant().expect("3x3 probe")
    );
    println!(
        "SYMPY_PROBE\tchar2\t{}",
        two.characteristic_polynomial(&lambda)
            .expect("characteristic probe")
    );
}

#[test]
fn symbolic_expr_matrix_supports_tuple_index_and_display() {
    let x = symbol("x");
    let m = matrix(vec![
        vec![x.clone(), Expr::integer(0)],
        vec![Expr::integer(0), Expr::integer(2)],
    ]);
    assert_eq!(m[(0, 0)], x);
    assert_eq!(m[(0, 1)], Expr::integer(0));
    assert_eq!(m[(1, 1)], Expr::integer(2));
    assert_eq!(m.to_string(), "[[x, 0], [0, 2]]");
}
