use super::*;
use crate::{Polynomial, Symbol};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::extension::{AlgebraicExtension, AlgebraicRoot, ComplexAlgebraicRoot};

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
    let default_limits = SymbolicMatrixLimits::default();
    let order = default_limits.max_determinant_dimension + 1;
    let too_large_for_det = SymbolicExprMatrix::zeros(order, order).expect("bounded matrix size");
    assert!(matches!(
        too_large_for_det.determinant(),
        Err(SymbolicMatrixError::ResourceLimit {
            resource: SymbolicMatrixResource::DeterminantDimension,
            limit,
        }) if limit == default_limits.max_determinant_dimension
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

#[test]
fn characteristic_polynomial_retains_rational_entry_domains() {
    let x = symbol("x");
    let inverse = Expr::pow(x.clone(), -1).unwrap();
    let a = matrix(vec![vec![inverse]]);
    let t = Symbol::new("t");
    let characteristic = a.characteristic_polynomial(&t).unwrap();
    assert_eq!(
        characteristic.domain_conditions(),
        &[DomainCondition::NonZero(x)]
    );
    assert_eq!(
        characteristic,
        matrix(vec![vec![Expr::add([
            symbol("t"),
            Expr::mul([Expr::integer(-1), Expr::pow(symbol("x"), -1).unwrap()])
        ])]])
        .determinant()
        .unwrap(),
    );
}

#[test]
fn symbolic_tridiagonal_determinant_has_no_pivot_guards() {
    let a = symbol("a");
    let matrix = SymbolicExprMatrix::from_triplets(
        7,
        7,
        (0usize..7).flat_map(|i| {
            (i.saturating_sub(1)..=(i + 1).min(6)).map({
                let a = a.clone();
                move |j| (i, j, if i == j { a.clone() } else { Expr::integer(1) })
            })
        }),
    )
    .unwrap();
    let determinant = matrix.determinant().unwrap();
    assert!(determinant.domain_conditions().is_empty());
    let expected = Expr::add(
        [(7, 1), (5, -6), (3, 10), (1, -4)].map(|(power, coefficient)| {
            Expr::mul([
                Expr::integer(coefficient),
                Expr::pow(a.clone(), power).unwrap(),
            ])
        }),
    );
    assert_eq!(polynomial(&determinant), polynomial(&expected));
}

#[test]
fn nullspace_prefers_a_constant_pivot_without_reordering_rref() {
    let a = symbol("a");
    let row = matrix(vec![vec![a.clone(), Expr::integer(1)]]);
    assert_eq!(row.rref().unwrap().pivot_columns(), &[0]);
    let basis = row.nullspace().unwrap();
    assert_eq!(basis.len(), 1);
    let vector = &basis[0];
    assert!(vector.domain_conditions().is_empty());
    assert_eq!(vector[(0, 0)], Expr::integer(1));
    assert_eq!(vector[(1, 0)], Expr::mul([Expr::integer(-1), a]));
    assert_eq!(row.mul(vector).unwrap().stored_entries(), 0);
}

#[test]
fn inverse_in_a_quadratic_field() {
    let sqrt_two = sqrt_two();
    let a = matrix(vec![
        vec![sqrt_two.clone(), Expr::integer(1)],
        vec![Expr::integer(1), sqrt_two.clone()],
    ]);
    let inv = a.inverse().unwrap();
    assert!(inv.domain_conditions().is_empty());
    assert_eq!(
        inv,
        matrix(vec![
            vec![sqrt_two.clone(), Expr::integer(-1)],
            vec![Expr::integer(-1), sqrt_two.clone()]
        ])
    );
    assert_rational_identity(&a.mul(&inv).unwrap());
    assert_eq!(
        matrix(vec![
            vec![sqrt_two.clone(), sqrt_two.clone()],
            vec![sqrt_two.clone(), sqrt_two]
        ])
        .inverse(),
        Err(SymbolicMatrixError::Singular)
    );
}

#[test]
fn quintic_companion_spectrum_has_all_five_indexed_roots() {
    let a = SymbolicExprMatrix::from_triplets(
        5,
        5,
        (0..4)
            .map(|row| (row, row + 1, Expr::integer(1)))
            .chain([(4, 0, Expr::integer(1)), (4, 1, Expr::integer(1))]),
    )
    .unwrap();
    let spectrum = a.eigenvalues(&Symbol::new("lambda")).unwrap();
    let coefficients = [-1, -1, 0, 0, 0, 1].map(|n| BigRational::from_integer(n.into()));
    let real = AlgebraicRoot::new(coefficients.clone(), 0)
        .unwrap()
        .to_expr();
    let expected = std::iter::once(real)
        .chain((0..4).map(|index| {
            ComplexAlgebraicRoot::new(coefficients.clone(), index)
                .unwrap()
                .to_expr()
        }))
        .collect::<BTreeSet<_>>();
    assert_eq!(spectrum.len(), 5);
    assert!(spectrum.iter().all(|(_, multiplicity)| *multiplicity == 1));
    assert_eq!(
        spectrum
            .into_iter()
            .map(|(root, _)| root)
            .collect::<BTreeSet<_>>(),
        expected
    );
}

#[test]
fn jordan_adjoins_a_quadratic_root_with_an_explicit_collision_guard() {
    let a = symbol("a");
    let m = matrix(vec![
        vec![Expr::integer(0), a.clone()],
        vec![Expr::integer(1), Expr::integer(0)],
    ]);
    let (p, j) = m.jordan_form().unwrap();
    assert_eq!(p.domain_conditions(), j.domain_conditions());
    let [DomainCondition::NonZero(guard)] = p.domain_conditions() else {
        panic!("expected one discriminant guard");
    };
    assert_eq!(
        polynomial(guard),
        polynomial(&Expr::mul([Expr::integer(4), a.clone()]))
    );
    assert_eq!(j.stored_entries(), 2);
    assert_eq!(p[(0, 0)], j[(0, 0)]);
    assert_eq!(p[(0, 1)], j[(1, 1)]);
    assert_eq!(p[(1, 0)], Expr::integer(1));
    assert_eq!(p[(1, 1)], Expr::integer(1));
    let substitutions = std::collections::HashMap::from([(Symbol::new("a"), Expr::integer(2))]);
    let specialize = |matrix: &SymbolicExprMatrix| {
        matrix
            .try_map_entries(|entry| {
                Ok(symrs_core::traversal::substitute_symbols(
                    entry,
                    &substitutions,
                    |name, args| match (name, args.as_slice()) {
                        ("principal_power", [base, exponent]) => Expr::pow_rational(
                            base.clone(),
                            exponent.as_rational().unwrap().clone(),
                        ),
                        _ => Ok(Expr::apply(name, args)),
                    },
                )
                .map_err(RationalFunctionError::from)?)
            })
            .unwrap()
    };
    let (m, p, j) = (specialize(&m), specialize(&p), specialize(&j));
    let (mp, pj) = (m.mul(&p).unwrap(), p.mul(&j).unwrap());
    assert_eq!(mp.entries, pj.entries);
    let nilpotent = matrix(vec![
        vec![Expr::integer(0), Expr::integer(0)],
        vec![Expr::integer(1), Expr::integer(0)],
    ]);
    let (_, block) = nilpotent.jordan_form().unwrap();
    assert_eq!(block[(0, 1)], Expr::integer(1));
}

#[test]
fn exponential_uses_a_regular_divided_difference_at_a_collision() {
    let a = symbol("a");
    let t = Symbol::new("t");
    let m = matrix(vec![
        vec![a.clone(), Expr::integer(1)],
        vec![Expr::integer(0), Expr::integer(0)],
    ]);
    let exponential = m.matrix_exp(Some(&t)).unwrap();
    assert!(exponential.domain_conditions().is_empty());
    let at_collision = crate::substitute(
        &exponential[(0, 1)],
        &std::collections::HashMap::from([(a, Expr::integer(0))]),
    )
    .unwrap();
    let regular_origin = Expr::apply("HypergeometricPFQ", [1, 1, 1, 2, 0].map(Expr::integer));
    assert_eq!(at_collision, Expr::mul([symbol("t"), regular_origin]));
    assert_eq!(exponential[(1, 1)], Expr::integer(1));
}

#[test]
fn cholesky_proves_a_strictly_positive_real_quadratic() {
    let x = symbol("a");
    let square = Expr::pow(x.clone(), 2).unwrap();
    let positive = Expr::add([square.clone(), x.clone(), Expr::integer(1)]);
    let a = matrix(vec![vec![positive]]);
    let factor = a.cholesky_decomposition().unwrap();
    let product = factor.mul(&factor.transpose().unwrap()).unwrap();
    assert_eq!(
        polynomial(&product[(0, 0)].without_conditions()),
        polynomial(&a[(0, 0)])
    );
    for pivot in [square.clone(), Expr::add([square, x, Expr::integer(-1)])] {
        assert!(matrix(vec![vec![pivot]]).cholesky_decomposition().is_err());
    }
}

#[test]
fn defective_eigenspace_has_geometric_multiplicity_one() {
    let a = matrix(vec![
        vec![Expr::integer(2), Expr::integer(1)],
        vec![Expr::integer(0), Expr::integer(2)],
    ]);
    let spaces = a.eigenvectors().unwrap();
    assert_eq!(
        spaces,
        vec![(
            Expr::integer(2),
            2,
            vec![matrix(vec![vec![Expr::integer(1)], vec![Expr::integer(0)]])]
        )]
    );
}

#[test]
fn thin_exact_svd_reconstructs_rank_one_matrix() {
    let a = matrix(vec![
        vec![Expr::integer(1), Expr::integer(1)],
        vec![Expr::integer(0), Expr::integer(0)],
    ]);
    let (u, s, v) = a.singular_value_decomposition().unwrap();
    assert_eq!((u.shape(), s.shape(), v.shape()), ((2, 1), (1, 1), (2, 1)));
    assert_eq!(s[(0, 0)], sqrt_two());
    let field = AlgebraicExtension::new(
        [-2, 0, 1].map(|n| BigRational::from_integer(n.into())),
        sqrt_two(),
    )
    .unwrap();
    let check = |actual: &SymbolicExprMatrix, expected: &SymbolicExprMatrix| {
        assert_eq!(actual.shape(), expected.shape());
        for row in 0..actual.rows() {
            for col in 0..actual.columns() {
                assert_eq!(
                    field.from_expr(&actual[(row, col)]).unwrap(),
                    field.from_expr(&expected[(row, col)]).unwrap()
                );
            }
        }
    };
    let vt = v.transpose().unwrap();
    check(&u.mul(&s).unwrap().mul(&vt).unwrap(), &a);
    let one = SymbolicExprMatrix::identity(1).unwrap();
    check(&u.transpose().unwrap().mul(&u).unwrap(), &one);
    check(&vt.mul(&v).unwrap(), &one);
    let (u, s, v) = SymbolicExprMatrix::zeros(2, 3)
        .unwrap()
        .singular_value_decomposition()
        .unwrap();
    assert_eq!((u.shape(), s.shape(), v.shape()), ((2, 0), (0, 0), (3, 0)));
}

#[test]
fn unipotent_logarithm_terminates_and_rejects_nonunipotent_input() {
    let block = matrix(vec![
        vec![Expr::integer(1), Expr::integer(1)],
        vec![Expr::integer(0), Expr::integer(1)],
    ]);
    let logarithm = block.matrix_log().unwrap();
    assert_eq!(
        logarithm,
        matrix(vec![
            vec![Expr::integer(0), Expr::integer(1)],
            vec![Expr::integer(0), Expr::integer(0)]
        ])
    );
    assert_eq!(logarithm.matrix_exp(None).unwrap(), block);
    let cubic = matrix(
        vec![vec![1, 1, 0], vec![0, 1, 1], vec![0, 0, 1]]
            .into_iter()
            .map(|r| r.into_iter().map(Expr::integer).collect())
            .collect(),
    );
    let log = cubic.matrix_log().unwrap();
    assert_eq!(
        log[(0, 2)],
        Expr::from_normalized_rational(BigRational::new((-1).into(), 2.into()))
    );
    assert_eq!(
        matrix(vec![vec![Expr::integer(2)]]).matrix_log(),
        Err(SymbolicMatrixError::MatrixLogNotUnipotent)
    );
}

fn sqrt_two() -> Expr {
    Expr::pow_rational(Expr::integer(2), BigRational::new(1.into(), 2.into())).unwrap()
}
