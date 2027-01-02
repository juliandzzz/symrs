use rayon::ThreadPoolBuilder;
use symrs::math::{
    RrefResult, SymbolicMatrixError as Error, SymbolicMatrixLimits as Limits,
    SymbolicMatrixResource as Resource,
};
use symrs::{
    CancellationToken, Cancelled, DomainCondition, Expr, RationalFunction, Symbol,
    SymbolicExprMatrix as Matrix, with_cancellation,
};

fn matrix<const R: usize, const C: usize>(entries: [[i32; C]; R]) -> Matrix {
    Matrix::from_rows(
        entries
            .into_iter()
            .map(|row| row.map(Expr::integer).into())
            .collect(),
    )
    .unwrap()
}

fn field(expression: &Expr) -> RationalFunction {
    RationalFunction::from_expr_algebraic(expression).unwrap()
}

fn assert_field_eq(left: &Matrix, right: &Matrix) {
    assert_eq!(left.shape(), right.shape());
    for r in 0..left.rows() {
        for c in 0..left.columns() {
            assert_eq!(
                field(&left.entry(r, c).unwrap()),
                field(&right.entry(r, c).unwrap()),
                "entry ({r}, {c})"
            );
        }
    }
}

#[test]
fn trace_and_adjugate_preserve_definedness_even_for_empty_scalar_outputs() {
    let x = Expr::symbol("x");
    let reciprocal = Expr::pow(x.clone(), -1).unwrap();
    let a = Matrix::from_rows(vec![
        vec![Expr::integer(3), reciprocal],
        vec![Expr::integer(0), Expr::integer(-2)],
    ])
    .unwrap();
    let trace = a.trace().unwrap();
    assert_eq!(trace.as_rational().unwrap().to_integer(), 1.into());
    assert_eq!(trace.domain_conditions(), &[DomainCondition::NonZero(x)]);
    assert_field_eq(
        &a.mul(&a.adjugate().unwrap()).unwrap(),
        &matrix([[-6, 0], [0, -6]]),
    );
    let empty = Matrix::zeros(0, 0).unwrap();
    assert_eq!(empty.trace().unwrap(), Expr::integer(0));
    assert_eq!(empty.adjugate().unwrap(), empty);
    assert_eq!(empty.inverse().unwrap(), empty);
    assert_eq!(
        Matrix::zeros(2, 0).unwrap().trace(),
        Err(Error::NotSquare {
            rows: 2,
            columns: 0
        })
    );
}

#[test]
fn rational_elimination_returns_pivots_conditions_and_nullspace() {
    let x = Expr::symbol("x");
    let inverse_x = Expr::pow(x.clone(), -1).unwrap();
    let a = Matrix::from_rows(vec![
        vec![x.clone(), Expr::integer(1), inverse_x.clone()],
        vec![
            Expr::integer(1),
            inverse_x.clone(),
            Expr::pow(x.clone(), -2).unwrap(),
        ],
    ])
    .unwrap();
    let result: RrefResult = a.rref().unwrap();
    assert_eq!(result.pivot_columns(), &[0]);
    assert_eq!(result.rank(), 1);
    assert_eq!(a.rank().unwrap(), 1);
    assert!(
        result
            .domain_conditions()
            .contains(&DomainCondition::NonZero(x.clone()))
    );
    assert_eq!(result.matrix().entry(0, 0).unwrap(), Expr::integer(1));
    assert_eq!(
        field(&result.matrix().entry(0, 1).unwrap()),
        field(&inverse_x)
    );
    let expected = Matrix::from_rows(vec![
        vec![Expr::integer(1), inverse_x, Expr::pow(x, -2).unwrap()],
        vec![Expr::integer(0); 3],
    ])
    .unwrap();
    assert_field_eq(&result.into_matrix(), &expected);
    let basis = a.nullspace().unwrap();
    assert_eq!(basis.len(), 2);
    for (column, vector) in basis.iter().enumerate() {
        assert_eq!(vector.entry(column + 1, 0).unwrap(), Expr::integer(1));
        assert_field_eq(&a.mul(vector).unwrap(), &Matrix::zeros(2, 1).unwrap());
    }
    let no_rows = Matrix::zeros(0, 3).unwrap();
    assert_eq!(no_rows.rref().unwrap().matrix().shape(), (0, 3));
    assert_eq!(
        no_rows.nullspace().unwrap(),
        vec![
            matrix([[1], [0], [0]]),
            matrix([[0], [1], [0]]),
            matrix([[0], [0], [1]])
        ]
    );
}

#[test]
fn inverse_uses_determinant_domain_not_incidental_gauss_jordan_pivots() {
    let x = Expr::symbol("x");
    let a = Matrix::from_rows(vec![
        vec![x.clone(), Expr::integer(1)],
        vec![Expr::add([x.clone(), Expr::integer(1)]), Expr::integer(1)],
    ])
    .unwrap();
    let rref = a.rref().unwrap();
    assert_eq!(
        rref.domain_conditions(),
        &[DomainCondition::NonZero(x.clone())]
    );
    let inverse = a.inverse().unwrap();
    assert!(inverse.domain_conditions().is_empty());
    assert_field_eq(&a.mul(&inverse).unwrap(), &Matrix::identity(2).unwrap());
    assert_field_eq(&inverse.mul(&a).unwrap(), &Matrix::identity(2).unwrap());
    let diagonal = Matrix::from_rows(vec![vec![x.clone()]]).unwrap();
    assert_eq!(
        diagonal.inverse().unwrap().domain_conditions(),
        &[DomainCondition::NonZero(x.clone())]
    );
    let tight = Limits {
        max_nonzero_entries: 1,
        max_polynomial_terms: 1,
        ..Limits::default()
    };
    assert_eq!(
        diagonal.inverse_with_limits(tight).unwrap(),
        diagonal.inverse().unwrap()
    );
    let singular = Matrix::from_rows(vec![
        vec![Expr::pow(x.clone(), -1).unwrap(), Expr::integer(1)],
        vec![Expr::integer(1), x],
    ])
    .unwrap();
    assert_eq!(singular.inverse(), Err(Error::Singular));
}

#[test]
fn rectangular_multiple_rhs_solver_distinguishes_failure_modes() {
    let a = matrix([[1, 0], [1, 1], [0, 1]]);
    let x = matrix([[2, 3], [-1, 5]]);
    let rhs = a.mul(&x).unwrap();
    assert_eq!(a.solve(&rhs).unwrap(), x);
    assert_eq!(a.solve(&matrix([[1], [2], [4]])), Err(Error::Inconsistent));
    assert_eq!(
        a.solve(&matrix([[1], [2]])),
        Err(Error::RightHandSideRowMismatch {
            expected: 3,
            actual: 2
        })
    );
    assert_eq!(
        matrix([[1, 2], [2, 4]]).solve(&matrix([[1], [2]])),
        Err(Error::Underdetermined)
    );
    assert_eq!(
        Matrix::zeros(0, 0)
            .unwrap()
            .solve(&Matrix::zeros(0, 3).unwrap())
            .unwrap()
            .shape(),
        (0, 3)
    );
}

#[test]
fn characteristic_factors_and_triangular_spectra_keep_algebraic_multiplicities() {
    let t = Symbol::new("t");
    let as_integers = |a: &Matrix| {
        let mut values = a
            .eigenvalues(&t)
            .unwrap()
            .into_iter()
            .map(|(root, count)| (root.as_rational().unwrap().to_integer(), count))
            .collect::<Vec<_>>();
        values.sort();
        values
    };
    let a = matrix([
        [0, 1, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 2],
    ]);
    assert_eq!(
        as_integers(&a),
        vec![((-1).into(), 2), (1.into(), 2), (2.into(), 1)]
    );
    assert_eq!(
        as_integers(&matrix([[1, 4, 2], [0, 2, 3], [0, 0, 1]])),
        vec![(1.into(), 2), (2.into(), 1)]
    );
    let x = Expr::symbol("x");
    let rational = Matrix::from_rows(vec![
        vec![Expr::integer(0), Expr::pow(x.clone(), -1).unwrap()],
        vec![x.clone(), Expr::integer(0)],
    ])
    .unwrap();
    assert_eq!(
        as_integers(&rational),
        vec![((-1).into(), 1), (1.into(), 1)]
    );
    assert!(
        rational
            .eigenvalues(&t)
            .unwrap()
            .iter()
            .all(|(value, _)| value.domain_conditions() == [DomainCondition::NonZero(x.clone())])
    );
    assert_eq!(
        rational.eigenvalues(&Symbol::new("x")),
        Err(Error::CharacteristicVariableConflict("x".to_owned()))
    );
}

#[test]
fn elimination_respects_work_storage_and_pivot_condition_limits() {
    let a = Matrix::from_rows(vec![vec![Expr::symbol("x"), Expr::integer(1)]]).unwrap();
    let strict = Limits {
        max_domain_conditions: 0,
        ..Limits::default()
    };
    assert_eq!(
        a.rref_with_limits(strict),
        Err(Error::ResourceLimit {
            resource: Resource::DomainConditions,
            limit: 0
        })
    );
    assert_eq!(a.rank_with_limits(strict).unwrap(), 1);
    let no_work = Limits {
        max_scalar_operations: 0,
        ..Limits::default()
    };
    assert_eq!(
        a.rref_with_limits(no_work),
        Err(Error::ResourceLimit {
            resource: Resource::ScalarOperations,
            limit: 0
        })
    );
    let b = matrix([[1, 1, 1], [1, 0, 0], [1, 0, 0]]);
    let constrained = Limits {
        max_nonzero_entries: b.stored_entries(),
        ..Limits::default()
    };
    assert_eq!(
        b.rref_with_limits(constrained),
        Err(Error::ResourceLimit {
            resource: Resource::MatrixEntries,
            limit: b.stored_entries()
        })
    );
}

#[test]
fn parallel_products_and_cofactors_are_order_stable() {
    let one = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let four = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let a = matrix([[1; 20]; 20]);
    let product = || a.mul(&a).unwrap();
    assert_eq!(one.install(product), four.install(product));
    assert_eq!(four.install(product), matrix([[20; 20]; 20]));
    let exact_budget = Limits {
        max_scalar_operations: 15_600,
        ..Limits::default()
    };
    assert_eq!(
        a.mul_with_limits(&a, exact_budget).unwrap(),
        one.install(product)
    );
    let b = matrix(std::array::from_fn::<_, 6, _>(|r| {
        std::array::from_fn::<_, 6, _>(|c| if r == c { 3 } else { 1 })
    }));
    let adjugate = || b.adjugate().unwrap();
    assert_eq!(one.install(adjugate), four.install(adjugate));
    let expected = matrix(std::array::from_fn::<_, 6, _>(|r| {
        std::array::from_fn::<_, 6, _>(|c| if r == c { 256 } else { 0 })
    }));
    assert_eq!(b.mul(&four.install(adjugate)).unwrap(), expected);
}

#[test]
fn sparse_matrix_defaults_cross_former_dimension_caps() {
    let order = 257;
    let identity = Matrix::identity(4_097).unwrap();
    assert_eq!(identity.determinant().unwrap(), Expr::integer(1));
    assert_eq!(identity.inverse().unwrap(), identity);
    let shift = Matrix::from_triplets(
        order,
        order,
        (1..order).map(|i| (i - 1, i, Expr::integer(1))),
    )
    .unwrap();
    let variable = Symbol::new("t");
    assert_eq!(
        shift.characteristic_polynomial(&variable).unwrap(),
        Expr::pow(Expr::symbol(&variable), order).unwrap()
    );

    let wide = Matrix::from_triplets(4_097, 8_193, [(4_096, 8_192, Expr::integer(3))]).unwrap();
    let reduced = wide.rref().unwrap();
    assert_eq!(reduced.pivot_columns(), &[8_192]);
    assert_eq!(reduced.matrix()[(0, 8_192)], Expr::integer(1));
}

#[test]
fn unbounded_matrix_limits_preserve_sparse_shapes_and_reject_storage_overflow() {
    const LIMITS: Limits = Limits::unbounded();
    let wide = Matrix::from_triplets_with_limits(
        1,
        usize::MAX,
        [(0, usize::MAX - 1, Expr::integer(1))],
        LIMITS,
    )
    .unwrap();
    assert_eq!(wide.rref_with_limits(LIMITS).unwrap().matrix(), &wide);
    assert!(matches!(
        wide.transpose_with_limits(LIMITS),
        Err(Error::DimensionOverflow {
            rows: usize::MAX,
            columns: 1
        })
    ));
    assert!(matches!(
        wide.nullspace_with_limits(LIMITS),
        Err(Error::DimensionOverflow { .. })
    ));
    assert!(matches!(
        wide.rref_with_limits(LIMITS.with_max_columns(8)),
        Err(Error::ResourceLimit {
            resource: Resource::Columns,
            limit: 8
        })
    ));
}

#[test]
fn matrix_cancellation_preserves_reason_even_without_resource_caps() {
    let a = Matrix::identity(8).unwrap();
    let limits = Limits::unbounded();
    let token = CancellationToken::new();
    with_cancellation(&token, || {
        token.cancel();
        let error = Error::Cancelled(Cancelled::requested());
        assert_eq!(a.determinant_with_limits(limits).unwrap_err(), error);
        assert_eq!(a.inverse_with_limits(limits).unwrap_err(), error);
        assert_eq!(
            a.characteristic_polynomial_with_limits(&Symbol::new("t"), limits)
                .unwrap_err(),
            error
        );
        assert_eq!(a.rref_with_limits(limits).unwrap_err(), error);
        assert_eq!(a.mul_with_limits(&a, limits).unwrap_err(), error);
    });
    assert_eq!(a.determinant().unwrap(), Expr::integer(1));
}

#[test]
fn matrix_construction_observes_cancellation_during_input() {
    let token = CancellationToken::new();
    let entries = (0..32).map(|i| {
        if i == 16 {
            token.cancel_with(symrs::CancelReason::Timeout);
        }
        (i, i, Expr::integer(1))
    });
    let result = with_cancellation(&token, || Matrix::from_triplets(32, 32, entries));
    assert_eq!(result, Err(Error::Cancelled(Cancelled::timeout())));
}
