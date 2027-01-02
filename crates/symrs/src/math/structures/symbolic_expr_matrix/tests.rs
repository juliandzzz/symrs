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
    assert_eq!(left.pow(-1), left.inverse());
    assert_eq!(identity.pow(i64::MIN).unwrap(), identity);
    assert_eq!(
        SymbolicExprMatrix::zeros(2, 2).unwrap().pow(-2),
        Err(SymbolicMatrixError::Singular)
    );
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
        SymbolicExprMatrix::zeros_with_limits(
            0,
            4_097,
            SymbolicMatrixLimits::default().with_max_columns(4_096)
        ),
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
fn large_sparse_shapes_keep_independent_entry_and_order_limits() {
    let limits = SymbolicMatrixLimits::default();
    let identity = SymbolicExprMatrix::identity(4_096).unwrap();
    let rows = SymbolicExprMatrix::from_triplets(
        4_096,
        4_096,
        (0..100_001).map(|i| (i / 4_096, i % 4_096, Expr::integer(1))),
    )
    .unwrap();
    assert_eq!(rows.stored_entries(), 100_001);
    assert_eq!(rows[(24, 1_696)], Expr::integer(1));
    assert_eq!(identity.transpose().unwrap(), identity);
    assert!(matches!(
        rows.transpose_with_limits(limits.with_max_nonzero_entries(100_000)),
        Err(SymbolicMatrixError::ResourceLimit {
            resource: SymbolicMatrixResource::MatrixEntries,
            limit: 100_000
        })
    ));
    assert!(matches!(
        identity.determinant_with_limits(limits.with_max_determinant_dimension(256)),
        Err(SymbolicMatrixError::ResourceLimit {
            resource: SymbolicMatrixResource::DeterminantDimension,
            limit: 256,
        })
    ));
}

#[test]
fn dense_storage_overflow_is_not_an_unbounded_cell_count() {
    assert_eq!(
        check_dense_cells::<Expr>(usize::MAX, 2, SymbolicMatrixLimits::unbounded()),
        Err(SymbolicMatrixError::DimensionOverflow {
            rows: usize::MAX,
            columns: 2
        })
    );
}

#[test]
fn unbounded_matrices_reject_oversized_workspaces_before_allocation() {
    let limits = SymbolicMatrixLimits::unbounded();
    #[cfg(target_pointer_width = "64")]
    assert!(matches!(
        SymbolicExprMatrix::zeros_with_limits(1 << 34, 1, limits),
        Err(SymbolicMatrixError::DimensionOverflow { .. })
    ));
    assert!(matches!(
        check_dense_cells::<RationalFunction>(65_536, 32_768, limits),
        Err(SymbolicMatrixError::DimensionOverflow { .. })
    ));
    let wide = SymbolicExprMatrix::zeros_with_limits(0, 16_384, limits).unwrap();
    assert!(matches!(
        wide.nullspace_with_limits(limits),
        Err(SymbolicMatrixError::DimensionOverflow { .. })
    ));
}

#[test]
fn order_17_symbolic_cycle_has_no_pivot_restrictions() {
    let n = 17;
    let weight = symbol("w");
    let cycle = SymbolicExprMatrix::from_triplets(
        n,
        n,
        (0..n - 1)
            .map(|r| (r, r + 1, Expr::integer(1)))
            .chain([(n - 1, 0, weight.clone())]),
    )
    .unwrap();
    let t = Symbol::new("t");
    let expected = Expr::add([
        Expr::pow(symbol("t"), n).unwrap(),
        Expr::mul([Expr::integer(-1), weight.clone()]),
    ]);
    assert_eq!(cycle.determinant().unwrap(), weight);
    assert_eq!(cycle.characteristic_polynomial(&t).unwrap(), expected);
    let limits = SymbolicMatrixLimits::default().with_max_determinant_dimension(16);
    assert!(matches!(
        cycle.characteristic_polynomial_with_limits(&t, limits),
        Err(SymbolicMatrixError::ResourceLimit {
            resource: SymbolicMatrixResource::DeterminantDimension,
            limit: 16,
        })
    ));
}

#[test]
fn dense_modular_determinant_tracks_swaps_singularity_and_work_limits() {
    let n = 20;
    // J - Id has determinant -(n-1). A zero leading entry requires a row swap.
    let mut rows: Vec<Vec<_>> = (0..n)
        .map(|r| (0..n).map(|c| Expr::integer(i32::from(c != r))).collect())
        .collect();
    let original = matrix(rows.clone());
    assert_eq!(original.determinant().unwrap(), Expr::integer(-19));
    let limits = SymbolicMatrixLimits::default().with_max_scalar_operations(50);
    assert!(matches!(
        original.determinant_with_limits(limits),
        Err(SymbolicMatrixError::ResourceLimit {
            resource: SymbolicMatrixResource::ScalarOperations,
            limit: 50,
        })
    ));
    rows.swap(0, 1);
    assert_eq!(
        matrix(rows.clone()).determinant().unwrap(),
        Expr::integer(19)
    );
    rows[2] = rows[1].clone();
    assert_eq!(matrix(rows).determinant().unwrap(), Expr::integer(0));
}

#[test]
fn dense_row_scales_preserve_source_domain_and_pivot_order() {
    let t = symbol("t");
    let nonzero = DomainCondition::NonZero(t);
    let entries = (0..9)
        .map(|i| {
            (0..9)
                .map(|j| {
                    Expr::from_normalized_rational(BigRational::new(
                        BigInt::from(if i == j { 2 } else { 1 }),
                        BigInt::from(i + 1),
                    ))
                    .with_domain_condition(nonzero.clone())
                })
                .collect()
        })
        .collect();
    let a = matrix(entries);
    let reduced = a.rref().unwrap();
    assert_eq!(reduced.domain_conditions(), std::slice::from_ref(&nonzero));
    assert_eq!(reduced.pivot_columns(), (0..9).collect::<Vec<_>>());
    let determinant = Expr::from_normalized_rational(BigRational::new(10.into(), 362880.into()));
    assert_eq!(
        a.determinant().unwrap(),
        determinant.with_domain_condition(nonzero)
    );
}

#[test]
fn dense_rational_systems_preserve_guards_and_free_column_order() {
    let a_guard = DomainCondition::NonZero(symbol("a"));
    let b_guard = DomainCondition::NonZero(symbol("b"));
    let half = Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()));
    let mut rows = vec![vec![half.clone().with_domain_condition(a_guard.clone()); 5]; 5];
    for (i, row) in rows.iter_mut().enumerate() {
        row[i] = Expr::integer(1);
    }
    let a = matrix(rows);
    let inverse = a.inverse().unwrap();
    assert_eq!(inverse.domain_conditions(), std::slice::from_ref(&a_guard));
    assert_rational_identity(&a.mul(&inverse).unwrap());
    let rhs = matrix(vec![
        vec![
            half.clone().with_domain_condition(b_guard.clone()),
            Expr::integer(0)
        ];
        5
    ]);
    let solution = a.solve(&rhs).unwrap();
    let sixth = Expr::from_normalized_rational(BigRational::new(1.into(), 6.into()));
    assert_eq!(solution.shape(), (5, 2));
    for i in 0..5 {
        assert_eq!(solution[(i, 0)], sixth);
        assert_eq!(solution[(i, 1)], Expr::integer(0));
    }
    assert_eq!(solution.domain_conditions().len(), 2);
    assert!(solution.domain_conditions().contains(&b_guard));
    assert!(solution.domain_conditions().contains(&a_guard));

    let singular = matrix(vec![
        vec![half.with_domain_condition(a_guard.clone()); 5];
        5
    ]);
    let basis = singular.nullspace().unwrap();
    assert_eq!(basis.len(), 4);
    for (i, vector) in basis.iter().enumerate() {
        assert_eq!(vector.domain_conditions(), std::slice::from_ref(&a_guard));
        assert_eq!(vector[(0, 0)], Expr::integer(-1));
        assert_eq!(vector[(i + 1, 0)], Expr::integer(1));
        assert_eq!(singular.mul(vector).unwrap().stored_entries, 0);
    }
    assert_eq!(singular.inverse(), Err(SymbolicMatrixError::Singular));
    assert_eq!(
        singular.solve(&rhs),
        Err(SymbolicMatrixError::Underdetermined)
    );
    assert_eq!(singular.solve(&a), Err(SymbolicMatrixError::Inconsistent));
}

#[test]
fn rectangular_rational_dispatch_certifies_rank_solutions_and_sparse_crossover() {
    let limits = SymbolicMatrixLimits::unbounded();
    for (m, n, fill) in [(40usize, 50usize, 20usize), (70, 75, 40)] {
        // The leading square block is strictly diagonally dominant.
        let a = SymbolicExprMatrix::from_triplets(
            m,
            n,
            (0..m).flat_map(|i| {
                (0..n).filter_map(move |j| {
                    if i == j {
                        Some((i, j, Expr::integer(n)))
                    } else if (i * 13 + j * 37) % 100 < fill {
                        Some((i, j, Expr::rational(1, 2).unwrap()))
                    } else {
                        None
                    }
                })
            }),
        )
        .unwrap();
        assert!(a.stored_entries() * 8 >= m * n && a.stored_entries() * 2 < m * n);
        assert!(a.dense_rref(None, limits).unwrap().is_some());
        assert_eq!(a.rank().unwrap(), m);
        assert_eq!(
            a.rref().unwrap().pivot_columns(),
            (0..m).collect::<Vec<_>>()
        );
        let basis = a.nullspace().unwrap();
        assert_eq!(basis.len(), n - m);
        assert_eq!(a.mul(&basis[0]).unwrap().stored_entries(), 0);
        let b = SymbolicExprMatrix::zeros(m, 1).unwrap();
        assert_eq!(a.solve(&b), Err(SymbolicMatrixError::Underdetermined));
        let tall = a.transpose().unwrap();
        let x = SymbolicExprMatrix::from_triplets(
            m,
            2,
            [(0, 0, Expr::integer(1)), (m - 1, 1, Expr::integer(-1))],
        )
        .unwrap();
        let rhs = tall.mul(&x).unwrap();
        assert_eq!(tall.solve(&rhs).unwrap(), x);
        let incompatible =
            SymbolicExprMatrix::from_triplets(n, 1, [(n - 1, 0, Expr::integer(1))]).unwrap();
        assert_eq!(
            tall.solve(&incompatible),
            Err(SymbolicMatrixError::Inconsistent)
        );
    }
    let n = 1_000usize;
    let band = SymbolicExprMatrix::from_triplets(
        n,
        n,
        (0..n).flat_map(|i| {
            (i.saturating_sub(1)..=(i + 1).min(n - 1))
                .map(move |j| (i, j, Expr::integer(if i == j { 2 } else { -1 })))
        }),
    )
    .unwrap();
    assert!(band.dense_rref(None, limits).unwrap().is_none());
}

#[test]
fn dense_orders_20_and_32_match_rank_one_shift_spectrum() {
    for (n, denominator) in [(20usize, 2), (32, 1)] {
        let q = |v: usize| {
            Expr::from_normalized_rational(BigRational::new(v.into(), denominator.into()))
        };
        let a = matrix(
            (0..n)
                .map(|i| (0..n).map(|j| q(if i == j { 3 } else { 1 })).collect())
                .collect(),
        );
        // (2 Id + J)/d has one simple eigenvalue (n+2)/d; 2/d has multiplicity n-1.
        let t = Symbol::new("t");
        let shift = |root| Expr::add([symbol("t"), Expr::mul([Expr::integer(-1), q(root)])]);
        let expected = Expr::mul([Expr::pow(shift(2), n - 1).unwrap(), shift(n + 2)]);
        let charpoly = a.characteristic_polynomial(&t).unwrap();
        assert_eq!(polynomial(&charpoly), polynomial(&expected));
        let determinant = Expr::mul([Expr::pow(q(2), n - 1).unwrap(), q(n + 2)]);
        assert_eq!(a.determinant().unwrap(), determinant);
        let limits = SymbolicMatrixLimits::default().with_max_polynomial_operations(64);
        assert!(matches!(
            a.characteristic_polynomial_with_limits(&t, limits),
            Err(SymbolicMatrixError::ResourceLimit {
                resource: SymbolicMatrixResource::PolynomialOperations,
                limit: 64,
            })
        ));
    }
}

#[test]
fn order_64_identity_has_full_characteristic_and_bounded_terms() {
    let identity = SymbolicExprMatrix::identity(64).unwrap();
    let t = Symbol::new("t");
    let expected = Expr::pow(Expr::add([symbol("t"), Expr::integer(-1)]), 64).unwrap();
    assert_eq!(identity.determinant().unwrap(), Expr::integer(1));
    assert_eq!(
        polynomial(&identity.characteristic_polynomial(&t).unwrap()),
        polynomial(&expected)
    );
    let tight = SymbolicMatrixLimits::default().with_max_polynomial_terms(64);
    assert!(matches!(
        identity.characteristic_polynomial_with_limits(&t, tight),
        Err(SymbolicMatrixError::ResourceLimit {
            resource: SymbolicMatrixResource::PolynomialTerms,
            limit: 64,
        })
    ));
}

#[test]
fn hermitian_symbolic_block_reduces_i_squared_in_all_invariants() {
    let (f, x, y) = (symbol("f"), symbol("x"), symbol("y"));
    let iy = Expr::mul([Expr::apply("I", []), y.clone()]);
    let neg = |v| Expr::mul([Expr::integer(-1), v]);
    let h = matrix(vec![
        vec![f.clone(), Expr::add([x.clone(), iy.clone()])],
        vec![Expr::add([x.clone(), neg(iy.clone())]), f.clone()],
    ]);
    let square = |v| Expr::pow(v, 2).unwrap();
    let det = Expr::add([square(f.clone()), neg(square(x.clone())), neg(square(y))]);
    assert_eq!(h.determinant().unwrap(), det);
    let adj = h.adjugate().unwrap();
    assert_eq!(
        adj,
        matrix(vec![
            vec![f.clone(), Expr::add([neg(x.clone()), neg(iy.clone())])],
            vec![Expr::add([neg(x), iy]), f.clone()],
        ])
    );
    assert_eq!(adj.determinant().unwrap(), det);
    let t = symbol("__matrix_lambda_0");
    let expected = Expr::add([
        square(t.clone()),
        Expr::mul([Expr::integer(-2), f, t.clone()]),
        det,
    ]);
    assert_eq!(
        h.characteristic_polynomial(t.as_symbol().unwrap()).unwrap(),
        expected
    );
}

#[test]
fn gaussian_elimination_reduces_before_pivot_selection() {
    let i = Expr::apply("I", []);
    let minus_i = Expr::mul([Expr::integer(-1), i.clone()]);
    let h = matrix(vec![
        vec![Expr::integer(2), i.clone()],
        vec![minus_i.clone(), Expr::integer(2)],
    ]);
    let id = SymbolicExprMatrix::identity(2).unwrap();
    assert_eq!(h.determinant().unwrap(), Expr::integer(3));
    let inverse = h.inverse().unwrap();
    assert!(inverse.domain_conditions().is_empty());
    assert_eq!(h.mul(&inverse).unwrap(), id);
    assert_eq!(h.solve(&id).unwrap(), inverse);
    let singular = matrix(vec![
        vec![i.clone(), Expr::integer(1)],
        vec![Expr::integer(-1), i.clone()],
    ]);
    assert_eq!(singular.rank().unwrap(), 1);
    let reduced = singular.rref().unwrap();
    assert_eq!(reduced.pivot_columns(), &[0]);
    assert_eq!(reduced.matrix()[(0, 1)], minus_i);
    assert!(reduced.domain_conditions().is_empty());
    let basis = singular.nullspace().unwrap();
    assert_eq!(
        basis,
        [matrix(vec![vec![i.clone()], vec![Expr::integer(1)]])]
    );
    assert_eq!(singular.inverse(), Err(SymbolicMatrixError::Singular));
    assert_eq!(singular.solve(&id), Err(SymbolicMatrixError::Inconsistent));
    assert_eq!(
        singular.solve(&singular),
        Err(SymbolicMatrixError::Underdetermined)
    );

    // The second leading minor vanishes only after imposing I² = -1.
    let swap = matrix(vec![
        vec![Expr::integer(1), i.clone(), Expr::integer(0)],
        vec![i, Expr::integer(-1), Expr::integer(1)],
        vec![Expr::integer(0), Expr::integer(1), Expr::integer(1)],
    ]);
    assert_eq!(
        swap.mul(&swap.inverse().unwrap()).unwrap(),
        SymbolicExprMatrix::identity(3).unwrap()
    );
}

#[test]
fn gaussian_elimination_keeps_complex_parameter_poles_and_avoids_name_capture() {
    let i = Expr::apply("I", []);
    let x = symbol("x");
    let d = Expr::add([x.clone(), i.clone()]);
    let coefficient = matrix(vec![vec![d.clone()]]);
    let inv = coefficient.inverse().unwrap();
    assert_eq!(
        inv.domain_conditions(),
        &[DomainCondition::NonZero(d.clone())]
    );
    assert_eq!(inv[(0, 0)], Expr::pow(d.clone(), -1).unwrap());
    assert_eq!(
        coefficient.rref().unwrap().domain_conditions(),
        inv.domain_conditions()
    );
    let temporary = symbol("__matrix_lambda_0");
    let rhs = matrix(vec![vec![Expr::mul([d.clone(), temporary.clone()])]]);
    let solved = coefficient.solve(&rhs).unwrap();
    assert_eq!(solved[(0, 0)], temporary);
    assert_eq!(solved.domain_conditions(), inv.domain_conditions());
    let row = matrix(vec![vec![x.clone(), i.clone()]]);
    let kernel = row.nullspace().unwrap();
    assert_eq!(kernel[0][(0, 0)], Expr::integer(1));
    assert_eq!(kernel[0][(1, 0)], Expr::mul([i.clone(), x]));
    assert!(kernel[0].domain_conditions().is_empty());
    let real = matrix(vec![vec![Expr::integer(1)]]);
    let imaginary = matrix(vec![vec![i]]);
    assert_eq!(real.solve(&imaginary).unwrap(), imaginary);
}

#[test]
fn structured_univariate_nullspace_certifies_rank_and_all_rows() {
    let u = symbol("u");
    for n in [12, 24, 44] {
        let ratio = Expr::pow(Expr::add([u.clone(), Expr::integer(1)]), -1).unwrap();
        let mut rows = Vec::new();
        for index in 0..n + 6 {
            let mut row = vec![Expr::integer(0); n + 1];
            let j = index % n;
            row[j] = Expr::integer(2);
            row[(j + 1) % n] = Expr::integer(-1);
            row[n] = ratio.clone();
            rows.push(row);
        }
        let a = matrix(rows);
        let basis = a.nullspace().unwrap();
        assert_eq!(basis.len(), 1);
        assert_eq!(basis[0].domain_conditions(), a.domain_conditions());
        assert_eq!(basis[0][(n, 0)], Expr::integer(1));
        for row in 0..n {
            assert_eq!(
                basis[0][(row, 0)],
                Expr::mul([Expr::integer(-1), ratio.clone()])
            );
        }
        assert_eq!(a.mul(&basis[0]).unwrap().stored_entries(), 0);
    }
}

#[test]
fn modular_nullspace_retains_guard_even_when_the_basis_is_constant() {
    let x = symbol("x");
    let a = SymbolicExprMatrix::from_triplets(
        12,
        13,
        (0..12).flat_map(|i| {
            let c = if i == 0 { x.clone() } else { Expr::integer(1) };
            [
                (i, i, c.clone()),
                (i, 12, Expr::mul([Expr::integer(3), c.clone()])),
                (i, (i + 1) % 12, Expr::mul([Expr::integer(2), c])),
            ]
        }),
    )
    .unwrap();
    let basis = a.nullspace().unwrap();
    assert_eq!(basis.len(), 1);
    assert!(!basis[0].domain_conditions().is_empty());
    assert!(
        a.mul(&basis[0])
            .unwrap()
            .iter_stored()
            .all(|(_, _, e)| RationalFunction::from_expr_algebraic(e).unwrap().is_zero())
    );
}

#[test]
fn gaussian_denominators_retain_only_the_source_pole() {
    let i = Expr::apply("I", []);
    let x = symbol("x");
    let plus = Expr::add([x.clone(), i.clone()]);
    let reciprocal = Expr::pow(plus, -1).unwrap();
    let a = matrix(vec![
        vec![reciprocal.clone(), Expr::integer(0)],
        vec![Expr::integer(0), i.clone()],
    ]);
    let det = a.determinant().unwrap();
    assert_eq!(det, Expr::mul([i.clone(), reciprocal.clone()]));
    assert_eq!(det.domain_conditions(), reciprocal.domain_conditions());
    let inverse_i = Expr::pow(i.clone(), -1).unwrap();
    let b = matrix(vec![vec![inverse_i.clone()]]);
    assert_eq!(
        b.determinant().unwrap().without_conditions(),
        Expr::mul([Expr::integer(-1), i])
    );
    assert_eq!(
        b.determinant().unwrap().domain_conditions(),
        inverse_i.domain_conditions()
    );
}

#[test]
fn complex_minors_and_singular_specialization_preserve_source_domain() {
    let i = Expr::apply("I", []);
    let pole = Expr::pow(symbol("x"), -1).unwrap();
    let h = matrix(vec![
        vec![i.clone(), Expr::integer(1), Expr::integer(0)],
        vec![Expr::integer(-1), i.clone(), Expr::integer(0)],
        vec![Expr::integer(0), Expr::integer(0), pole.clone()],
    ]);
    let guard = DomainCondition::NonZero(symbol("x"));
    assert_eq!(
        h.determinant().unwrap(),
        Expr::integer(0).with_domain_condition(guard.clone())
    );
    let adj = h.adjugate().unwrap();
    assert_eq!(adj[(2, 2)], Expr::integer(0));
    assert_eq!(adj[(0, 0)], Expr::mul([i.clone(), pole]));
    assert_eq!(adj.domain_conditions(), &[guard]);
    let symbol_i = symbol("I");
    let mixed = matrix(vec![
        vec![i.clone(), symbol_i.clone()],
        vec![symbol_i.clone(), i],
    ]);
    assert_eq!(
        mixed.determinant().unwrap(),
        Expr::add([
            Expr::integer(-1),
            Expr::mul([Expr::integer(-1), Expr::pow(symbol_i, 2).unwrap()])
        ])
    );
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

#[test]
fn multivariate_inverse_avoids_intermediate_term_swell() {
    for (n, arity) in [(6, 4), (8, 3)] {
        let off = [symbol("x"), symbol("y"), symbol("z")];
        let a = matrix(
            (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| {
                            if i == j {
                                Expr::add([symbol("w"), Expr::integer(i as i64 + 1)])
                            } else {
                                off[(i + j) % (arity - 1)].clone()
                            }
                        })
                        .collect()
                })
                .collect(),
        );
        let start = std::time::Instant::now();
        let determinant = a.determinant().unwrap();
        eprintln!("{n}x{n} determinant: {:?}", start.elapsed());
        assert!(determinant.domain_conditions().is_empty());
        assert_eq!(a.rank(), Ok(n));
        let start = std::time::Instant::now();
        let inverse = a.inverse().unwrap();
        eprintln!("{n}x{n}, {arity} variables inverse: {:?}", start.elapsed());
        let guard = DomainCondition::NonZero(determinant);
        assert!(inverse.domain_conditions().contains(&guard));
        assert_rational_identity(&a.mul(&inverse).unwrap());
        let start = std::time::Instant::now();
        let identity = a.solve(&a).unwrap();
        eprintln!("{n}x{n} solve: {:?}", start.elapsed());
        assert_eq!(identity.domain_conditions(), &[guard]);
        assert_rational_identity(&identity);
    }
}

#[test]
fn multivariate_inverse_checks_final_term_entry_and_guard_limits() {
    let a = SymbolicExprMatrix::from_triplets(
        5,
        5,
        (0..5).flat_map(|i| [(i, i, symbol("x")), (i, (i + 1) % 5, symbol("y"))]),
    )
    .unwrap();
    let defaults = SymbolicMatrixLimits::default();
    for (limits, resource, limit) in [
        (
            SymbolicMatrixLimits {
                max_polynomial_terms: 1,
                ..defaults
            },
            SymbolicMatrixResource::PolynomialTerms,
            1,
        ),
        (
            SymbolicMatrixLimits {
                max_nonzero_entries: 10,
                ..defaults
            },
            SymbolicMatrixResource::MatrixEntries,
            10,
        ),
        (
            SymbolicMatrixLimits {
                max_domain_conditions: 0,
                ..defaults
            },
            SymbolicMatrixResource::DomainConditions,
            0,
        ),
        (
            SymbolicMatrixLimits {
                max_expression_nodes: 1,
                ..defaults
            },
            SymbolicMatrixResource::ExpressionNodes,
            1,
        ),
        (
            SymbolicMatrixLimits {
                max_scalar_operations: 0,
                ..defaults
            },
            SymbolicMatrixResource::ScalarOperations,
            0,
        ),
        (
            SymbolicMatrixLimits {
                max_polynomial_operations: 0,
                ..defaults
            },
            SymbolicMatrixResource::PolynomialOperations,
            0,
        ),
    ] {
        assert_eq!(
            a.inverse_with_limits(limits),
            Err(resource_limit(resource, limit))
        );
    }
    let tight = SymbolicMatrixLimits {
        max_polynomial_terms: 2,
        ..defaults
    };
    assert_rational_identity(&a.mul(&a.inverse_with_limits(tight).unwrap()).unwrap());
}

#[test]
fn modular_solve_preserves_poles_canceled_factors_and_failure_kinds() {
    let x = symbol("x");
    let y = symbol("y");
    let z = symbol("z");
    let pole = Expr::pow(x.clone(), -1).unwrap();
    let mut diagonal = vec![
        pole,
        y.clone(),
        x.clone(),
        Expr::integer(1),
        Expr::integer(1),
    ];
    let diag = |entries: &[Expr]| {
        SymbolicExprMatrix::from_triplets(
            5,
            5,
            entries.iter().enumerate().map(|(i, v)| (i, i, v.clone())),
        )
        .unwrap()
    };
    let a = diag(&diagonal);
    let b = SymbolicExprMatrix::from_triplets(5, 1, [(0, 0, Expr::pow(z.clone(), -1).unwrap())])
        .unwrap();
    let result = a.solve(&b).unwrap();
    for parameter in [x, y, z] {
        assert!(
            result
                .domain_conditions()
                .contains(&DomainCondition::NonZero(parameter))
        );
    }
    diagonal[4] = Expr::integer(0);
    let singular = diag(&diagonal);
    assert_eq!(singular.inverse(), Err(SymbolicMatrixError::Singular));
    assert_eq!(
        singular.solve(&b),
        Err(SymbolicMatrixError::Underdetermined)
    );
    assert_eq!(singular.solve(&a), Err(SymbolicMatrixError::Inconsistent));
    assert_eq!(singular.rank(), Ok(4));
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
fn symbolic_expr_matrix_supports_tuple_index() {
    let x = symbol("x");
    let m = matrix(vec![
        vec![x.clone(), Expr::integer(0)],
        vec![Expr::integer(0), Expr::integer(2)],
    ]);
    assert_eq!(m[(0, 0)], x);
    assert_eq!(m[(0, 1)], Expr::integer(0));
    assert_eq!(m[(1, 1)], Expr::integer(2));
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

fn algebraic_entries() -> [Expr; 4] {
    [
        sqrt_two(),
        Expr::apply("sqrt", [Expr::integer(3)]),
        Expr::pow_rational(Expr::integer(2), BigRational::new(1.into(), 3.into())).unwrap(),
        Expr::apply("I", []),
    ]
}

fn assert_algebraic_matrix_eq(left: &SymbolicExprMatrix, right: &SymbolicExprMatrix) {
    assert_eq!(left.shape(), right.shape());
    let mut work = left
        .field_work(Some(right), None, SymbolicMatrixLimits::unbounded())
        .unwrap();
    for r in 0..left.rows() {
        for c in 0..left.columns() {
            let delta = &left[(r, c)] - &right[(r, c)];
            assert!(work.parse(&delta).unwrap().is_zero(), "({r}, {c}): {delta}");
        }
    }
}

#[test]
fn algebraic_decompositions_reconstruct_without_generator_leaks() {
    let id = SymbolicExprMatrix::identity(2).unwrap();
    for z in algebraic_entries() {
        let one = Expr::integer(1);
        let a = matrix(vec![
            vec![z.clone(), one.clone()],
            vec![one.clone(), z.clone()],
        ]);
        let (l, u, p) = a.lu_decomposition().unwrap();
        let permuted = matrix(
            p.iter()
                .map(|&i| vec![a[(i, 0)].clone(), a[(i, 1)].clone()])
                .collect(),
        );
        assert!(l.domain_conditions().is_empty());
        assert_algebraic_matrix_eq(&l.mul(&u).unwrap(), &permuted);
        let triangular = matrix(vec![
            vec![z.clone(), z.clone()],
            vec![Expr::integer(0), one.clone()],
        ]);
        let (q, r) = triangular.qr_decomposition().unwrap();
        assert_algebraic_matrix_eq(&q.transpose().unwrap().mul(&q).unwrap(), &id);
        assert_algebraic_matrix_eq(&q.mul(&r).unwrap(), &triangular);
        let symmetric = matrix(vec![
            vec![one.clone(), z.clone()],
            vec![z.clone(), Expr::pow(z, 2).unwrap() + one],
        ]);
        let l = symmetric.cholesky_decomposition().unwrap();
        assert_algebraic_matrix_eq(&l.mul(&l.transpose().unwrap()).unwrap(), &symmetric);
    }
}

#[test]
fn algebraic_pivot_guards_and_isotropic_qr_respect_the_original_domain() {
    let x = symbol("_alpha0");
    let pivot = &x + sqrt_two();
    let a = matrix(vec![vec![pivot.clone()], vec![sqrt_two()]]);
    let (l, u, _) = a.lu_decomposition().unwrap();
    let guard = DomainCondition::NonZero(pivot);
    assert!(l.domain_conditions().contains(&guard));
    assert!(u.domain_conditions().contains(&guard));
    let v = matrix(vec![vec![Expr::integer(1)], vec![Expr::apply("I", [])]]);
    assert!(v.qr_decomposition().is_err());
    let positive = matrix(vec![vec![sqrt_two()]]);
    let l = positive.cholesky_decomposition().unwrap();
    assert_algebraic_matrix_eq(&l.mul(&l.transpose().unwrap()).unwrap(), &positive);
}

#[test]
fn repeated_algebraic_root_has_one_jordan_chain() {
    let z = sqrt_two();
    let a = matrix(vec![
        vec![&z + 1, Expr::integer(1)],
        vec![Expr::integer(-1), &z - 1],
    ]);
    assert_eq!(a.eigenvalues(&Symbol::new("t")).unwrap(), vec![(z, 2)]);
    assert_eq!(a.eigenvectors().unwrap()[0].2.len(), 1);
    let (p, j) = a.jordan_form().unwrap();
    assert_eq!(j[(0, 1)], Expr::integer(1));
    assert_eq!(p.rank().unwrap(), 2);
    assert_algebraic_matrix_eq(&a.mul(&p).unwrap(), &p.mul(&j).unwrap());
}

#[test]
fn algebraic_eigenspaces_and_jordan_chains_use_the_selected_embedding() {
    for z in algebraic_entries() {
        let a = matrix(vec![
            vec![z.clone(), Expr::integer(1)],
            vec![Expr::integer(1), z.clone()],
        ]);
        let roots = a.eigenvalues(&Symbol::new("_alpha0")).unwrap();
        assert_eq!(roots.len(), 2);
        for sign in [-1, 1] {
            assert!(roots.contains(&((&z + sign), 1)), "{roots:?}");
        }
        let spaces = a.eigenvectors().unwrap();
        assert_eq!(spaces.len(), 2);
        for (root, count, basis) in spaces {
            assert!(roots.contains(&(root.clone(), count)));
            assert_eq!(basis.len(), 1);
            let image = a.mul(&basis[0]).unwrap();
            let scaled = basis[0].mul(&matrix(vec![vec![root]])).unwrap();
            assert_algebraic_matrix_eq(&image, &scaled);
        }
        let (p, j) = a.jordan_form().unwrap();
        assert_eq!(p.rank().unwrap(), 2);
        assert_algebraic_matrix_eq(&a.mul(&p).unwrap(), &p.mul(&j).unwrap());
    }
}

#[test]
fn determinant_and_charpoly_scale_past_64_for_rational_and_sparse_matrices() {
    let eye65 = SymbolicExprMatrix::identity(65).unwrap();
    assert_eq!(eye65.determinant().unwrap(), Expr::integer(1));

    let zeros65 = SymbolicExprMatrix::zeros(65, 65).unwrap();
    let e = Symbol::new("e");
    assert_eq!(
        zeros65.characteristic_polynomial(&e).unwrap(),
        Expr::pow(Expr::from(&e), 65).unwrap()
    );

    // 89x89 rational upper-triangular + lower perturbation (dense and sparse) determinant.
    let n = 89usize;
    let mut dense_triplets = Vec::with_capacity(n * (n + 1) / 2);
    for r in 0..n {
        for c in r..n {
            let value = if r == c {
                Expr::rational((r + 2) as i64, (r + 1) as i64).unwrap()
            } else {
                Expr::rational(1, ((c - r) + 1) as i64).unwrap()
            };
            dense_triplets.push((r, c, value));
        }
    }
    let upper89 = SymbolicExprMatrix::from_triplets(n, n, dense_triplets).unwrap();
    // Telescoping product prod_{r=0}^{88} (r+2)/(r+1) = 90.
    assert_eq!(upper89.determinant().unwrap(), Expr::integer(90));

    // 89x89 sparse tridiagonal matrix with exact known determinant.
    let mut sparse_triplets = Vec::with_capacity(3 * n);
    for i in 0..n {
        sparse_triplets.push((i, i, Expr::integer(2)));
        if i + 1 < n {
            sparse_triplets.push((i, i + 1, Expr::integer(-1)));
            sparse_triplets.push((i + 1, i, Expr::integer(-1)));
        }
    }
    let tridiag89 = SymbolicExprMatrix::from_triplets(n, n, sparse_triplets).unwrap();
    assert_eq!(
        tridiag89.determinant().unwrap(),
        Expr::integer((n + 1) as i64)
    );
}

#[test]
fn algebraic_coefficients_share_one_field_across_matrix_operations() {
    let i = Expr::apply("I", []);
    let root = Expr::apply("sqrt", [Expr::integer(3)]);
    let t = Symbol::new("_alpha0");
    let x = Expr::from(&t);
    let one = Expr::integer(1);
    let zero = Expr::integer(0);
    let identity = SymbolicExprMatrix::identity(2).unwrap();
    for z in [root, i.clone(), i + sqrt_two()] {
        let a = matrix(vec![
            vec![one.clone(), z.clone()],
            vec![zero.clone(), one.clone()],
        ]);
        assert_eq!(a.determinant().unwrap(), one);
        assert_eq!(
            a.characteristic_polynomial(&t).unwrap(),
            Expr::pow(x.clone(), 2).unwrap() - Expr::integer(2) * x.clone() + one.clone()
        );
        assert_eq!(a.rref().unwrap().matrix(), &identity);
        assert_eq!(a.rank().unwrap(), 2);
        assert!(a.nullspace().unwrap().is_empty());
        let inverse = matrix(vec![
            vec![one.clone(), -z.clone()],
            vec![zero.clone(), one.clone()],
        ]);
        assert_eq!(a.inverse().unwrap(), inverse);
        assert_eq!(a.adjugate().unwrap(), inverse);
        assert_eq!(a.solve(&identity).unwrap(), inverse);
        let singular = matrix(vec![
            vec![one.clone(), z.clone()],
            vec![z.clone(), Expr::pow(z.clone(), 2).unwrap()],
        ]);
        assert_eq!(singular.determinant().unwrap(), zero);
        assert_eq!(singular.inverse(), Err(SymbolicMatrixError::Singular));
        assert_eq!(singular.rank().unwrap(), 1);
        assert_eq!(singular.rref().unwrap().pivot_columns(), &[0]);
        assert_eq!(
            singular.nullspace().unwrap(),
            [matrix(vec![vec![-z], vec![one.clone()]])]
        );
    }
}

#[test]
fn related_roots_reduce_before_testing_pivots_and_lowering_coefficients() {
    let sqrt = |n| Expr::apply("sqrt", [Expr::integer(n)]);
    let (a, b, c) = (sqrt(2), sqrt(3), sqrt(6));
    let matrix = matrix(vec![
        vec![a.clone(), b.clone()],
        vec![Expr::integer(1), c.clone()],
    ]);
    let id = SymbolicExprMatrix::identity(2).unwrap();
    let t = Symbol::new("t");
    let x = Expr::from(&t);
    let lift = symrs_algebra::AlgebraicLift::from_exprs_default([&a, &b, &c])
        .unwrap()
        .unwrap();
    let check = |actual: Expr, expected: Expr| {
        assert!(actual.domain_conditions().is_empty());
        let difference = lift.lift_expr(&(actual - expected)).unwrap();
        let value = RationalFunction::from_expr_algebraic(&difference).unwrap();
        assert!(lift.reduce_rational(&value).unwrap().is_zero());
    };
    check(matrix.determinant().unwrap(), b.clone());
    check(
        matrix.characteristic_polynomial(&t).unwrap(),
        Expr::pow(x.clone(), 2).unwrap() - (a.clone() + c.clone()) * x + b.clone(),
    );
    assert_eq!(matrix.rref().unwrap().matrix(), &id);
    assert_eq!(matrix.rank().unwrap(), 2);
    assert!(matrix.nullspace().unwrap().is_empty());
    let inverse = matrix.inverse().unwrap();
    assert!(inverse.domain_conditions().is_empty());
    assert_eq!(matrix.solve(&id).unwrap(), inverse);
    let adj = matrix.adjugate().unwrap();
    for (row, col, expected) in [
        (0, 0, c),
        (0, 1, -b.clone()),
        (1, 0, Expr::integer(-1)),
        (1, 1, a),
    ] {
        check(adj[(row, col)].clone(), expected.clone());
        check(inverse[(row, col)].clone() * b.clone(), expected);
    }
}

#[test]
fn algebraic_denominators_exclude_only_the_selected_root() {
    let x = symbol("_alpha0");
    let root = Expr::apply("sqrt", [Expr::integer(3)]);
    let sum = x.clone() + root.clone();
    let reciprocal = Expr::pow(sum.clone(), -1).unwrap();
    let a = matrix(vec![vec![sum.clone()]]);
    let inverse = a.inverse().unwrap();
    assert_eq!(inverse[(0, 0)], reciprocal);
    assert_eq!(inverse.domain_conditions(), reciprocal.domain_conditions());
    assert_eq!(inverse.determinant().unwrap(), reciprocal);
    assert_eq!(
        a.rref().unwrap().domain_conditions(),
        reciprocal.domain_conditions()
    );
    let rhs = matrix(vec![vec![sum * symbol("_alpha1")]]);
    let solved = a.solve(&rhs).unwrap();
    assert_eq!(solved[(0, 0)], symbol("_alpha1"));
    assert_eq!(solved.domain_conditions(), reciprocal.domain_conditions());
    let guarded = matrix(vec![
        vec![reciprocal.clone(), root],
        vec![Expr::integer(0), Expr::integer(0)],
    ]);
    assert_eq!(
        guarded.determinant().unwrap(),
        Expr::integer(0).with_conditions(reciprocal.domain_conditions().iter().cloned())
    );
}

#[test]
fn dense_parametric_determinants_recover_rank_one_update() {
    let x = symbol("x");
    for n in [6, 8, 10] {
        let a = matrix(
            (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| {
                            if i == j {
                                x.clone() + Expr::integer(i + 2)
                            } else {
                                Expr::integer(1)
                            }
                        })
                        .collect()
                })
                .collect(),
        );
        let start = std::time::Instant::now();
        let determinant = a.determinant().unwrap();
        eprintln!("{n}x{n} parametric determinant: {:?}", start.elapsed());
        // det(diag(x + i) + 11ᵀ) = p + p′ for p = ∏ (x + i).
        let mut p = Polynomial::one();
        let mut derivative = Polynomial::zero();
        for i in 1..=n {
            let factor = polynomial(&(x.clone() + Expr::integer(i)));
            derivative = derivative.mul(&factor).unwrap().add(&p);
            p = p.mul(&factor).unwrap();
        }
        assert_eq!(polynomial(&determinant), p.add(&derivative));
    }
}

#[test]
fn dense_parametric_rational_poles_and_lifted_characteristic() {
    let x = symbol("x");
    let t = Symbol::new("_alpha0");
    let lambda = Expr::from(&t);
    let n = 6;
    // (x I + J) / x has a repeated source pole, including at the first proof point.
    let pole = Expr::pow(x.clone(), -1).unwrap();
    let a = matrix(
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| pole.clone() + Expr::integer(i32::from(i == j)))
                    .collect()
            })
            .collect(),
    );
    let det = a.determinant().unwrap();
    assert_eq!(det.domain_conditions(), pole.domain_conditions());
    assert_eq!(
        RationalFunction::from_expr_algebraic(&det).unwrap(),
        RationalFunction::from_expr_algebraic(&(Expr::integer(1) + Expr::integer(n) * pole))
            .unwrap()
    );
    // A cyclic shift with det = x^6 - (√3)^6. The same calculation
    // for λI - A checks that the lift never captures the requested λ.
    let root = Expr::apply("sqrt", [Expr::integer(3)]);
    let a = SymbolicExprMatrix::from_triplets(
        n,
        n,
        (0..n).flat_map(|i| [(i, i, x.clone()), (i, (i + 1) % n, root.clone())]),
    )
    .unwrap();
    assert_eq!(
        a.determinant().unwrap(),
        Expr::pow(x.clone(), n).unwrap() - Expr::integer(27)
    );
    assert_eq!(
        polynomial(&a.characteristic_polynomial(&t).unwrap()),
        polynomial(&(Expr::pow(lambda - x, n).unwrap() - Expr::integer(27)))
    );
}

#[test]
fn sparse_high_degree_determinant_keeps_gaps_between_powers() {
    let x = Expr::pow(symbol("x"), 1_000_000).unwrap();
    let a = SymbolicExprMatrix::from_triplets(
        4,
        4,
        (0..4).flat_map(|i| [(i, i, Expr::integer(1)), (i, (i + 1) % 4, x.clone())]),
    )
    .unwrap();
    assert_eq!(
        a.determinant().unwrap(),
        Expr::integer(1) - Expr::pow(symbol("x"), 4_000_000).unwrap()
    );
}

#[test]
fn wide_bivariate_determinant_and_characteristic_have_exact_coefficients() {
    use symrs_algebra::parametric::sparse::split_variable;

    let a = symbol("a");
    let x = symbol("x");
    let t = Symbol::new("t");
    // Orthogonal conjugation by the order-four Walsh matrix gives a dense
    // deformation with known spectrum and >1,000 terms at degree 44.
    let h = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]];
    for degree in [6, 11] {
        let eigenvalues = [1, 2, 3, 4].map(|i| {
            polynomial(&(Expr::integer(1) + &a * Expr::integer(i) + &x * Expr::integer(i * i)))
                .pow(degree)
        });
        let entries =
            h.iter()
                .map(|u| {
                    h.iter()
                        .map(|v| {
                            Expr::add(eigenvalues.iter().enumerate().map(|(i, f)| {
                                Expr::rational(u[i] * v[i], 4).unwrap() * f.to_expr()
                            }))
                        })
                        .collect()
                })
                .collect();
        let m = matrix(entries);
        let expected = eigenvalues
            .iter()
            .fold(Polynomial::one(), |p, f| p.mul(f).unwrap());
        assert_eq!(
            expected.term_count(),
            (4 * degree + 1) * (4 * degree + 2) / 2
        );
        assert_eq!(polynomial(&m.determinant().unwrap()), expected);
        let cp = polynomial(&m.characteristic_polynomial(&t).unwrap());
        let terms = split_variable::<u32>(&cp, &t).unwrap();
        assert_eq!(terms[&0], expected);
        let trace = eigenvalues.iter().fold(Polynomial::zero(), |p, f| p.add(f));
        assert!(terms[&3].add(&trace).is_zero());
    }
}

#[test]
fn scalar_polynomial_determinant_stays_within_elimination_budget() {
    let p = symbol("a") + symbol("x");
    let limits = SymbolicMatrixLimits::unbounded()
        .with_max_polynomial_terms(2)
        .with_max_scalar_operations(2);
    assert_eq!(
        matrix(vec![vec![p.clone()]])
            .determinant_with_limits(limits)
            .unwrap(),
        p
    );
}
