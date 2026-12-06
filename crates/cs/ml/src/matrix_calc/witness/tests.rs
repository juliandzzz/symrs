use super::*;
use num_rational::BigRational;
use symrs::{Expr, real_geometry::CadLimits};

#[test]
fn shared_rational_parameter_and_rectangular_rank() {
    let x = Expr::symbol("x");
    let zero = Expr::integer(0);
    let matrix = SymbolicExprMatrix::from_rows(vec![
        vec![zero.clone(), x.clone()],
        vec![zero.clone(), zero.clone()],
        vec![zero.clone(), zero.clone()],
    ])
    .unwrap();
    let second = scalar(Expr::mul([Expr::integer(2), x.clone()]));
    let matrices = BTreeMap::from([("M".into(), matrix.clone()), ("N".into(), second)]);
    let constraints = [
        MatrixWitnessConstraint::rank(matrix.clone(), 1),
        MatrixWitnessConstraint::op_norm(matrix, RelationOp::Eq, integer(1)).unwrap(),
    ];
    let condition = SmtFormula::expr_gt(&x, &zero).unwrap();
    let witness = find_matrix_witness(&matrices, &constraints, &condition, SmtLimits::default())
        .unwrap()
        .unwrap();
    assert_eq!(witness["M"].entry(0, 1).unwrap(), Expr::integer(1));
    assert_eq!(witness["M"].entry(2, 0).unwrap(), zero);
    assert_eq!(witness["N"].entry(0, 0).unwrap(), Expr::integer(2));
}

#[test]
fn exact_norm_comparisons_include_boundary_and_all_principal_minors() {
    let matrix = SymbolicExprMatrix::from_triplets(
        4,
        4,
        [(0, 0, Expr::integer(1)), (3, 3, Expr::integer(2))],
    )
    .unwrap();
    let outputs = BTreeMap::from([("A".into(), matrix.clone())]);
    for (bound, comparison) in [
        (-1, std::cmp::Ordering::Greater),
        (0, std::cmp::Ordering::Greater),
        (1, std::cmp::Ordering::Greater),
        (2, std::cmp::Ordering::Equal),
        (3, std::cmp::Ordering::Less),
    ] {
        for relation in [
            RelationOp::Eq,
            RelationOp::Ne,
            RelationOp::Lt,
            RelationOp::Le,
            RelationOp::Gt,
            RelationOp::Ge,
        ] {
            let constraint =
                MatrixWitnessConstraint::op_norm(matrix.clone(), relation, integer(bound)).unwrap();
            let result = find_matrix_witness(
                &outputs,
                &[constraint],
                &SmtFormula::True,
                SmtLimits::default(),
            )
            .unwrap();
            assert_eq!(
                result.is_some(),
                relation.holds(comparison),
                "bound={bound}, relation={relation}"
            );
        }
    }
    let constraint = MatrixWitnessConstraint::principal_minor(
        matrix.clone(),
        vec![3],
        RelationOp::Eq,
        integer(2),
    )
    .unwrap();
    assert!(
        find_matrix_witness(
            &outputs,
            &[constraint],
            &SmtFormula::True,
            SmtLimits::default()
        )
        .unwrap()
        .is_some()
    );
    let invalid = MatrixWitnessConstraint::principal_minor(
        matrix.clone(),
        vec![1, 1],
        RelationOp::Eq,
        integer(0),
    )
    .unwrap();
    assert!(matches!(
        find_matrix_witness(
            &outputs,
            &[invalid],
            &SmtFormula::True,
            SmtLimits::default()
        ),
        Err(MatrixWitnessError::PrincipalMinorIndices)
    ));
    let raw = BigRational::new_raw(1.into(), 0.into());
    assert!(matches!(
        MatrixWitnessConstraint::op_norm(matrix, RelationOp::Eq, raw),
        Err(MatrixWitnessError::InvalidBound)
    ));
}

#[test]
fn rationality_and_unknown_are_not_real_infeasibility() {
    let x = Expr::symbol("x");
    let matrices = BTreeMap::from([("M".into(), scalar(x.clone()))]);
    let condition =
        SmtFormula::expr_eq(&Expr::pow(x.clone(), 2).unwrap(), &Expr::integer(2)).unwrap();
    assert!(matches!(
        find_matrix_witness(&matrices, &[], &condition, SmtLimits::default()),
        Err(MatrixWitnessError::NonRationalSample(_))
    ));
    assert!(matches!(
        find_matrix_witness(
            &matrices,
            &[],
            &condition,
            SmtLimits::default()
                .with_cad_limits(CadLimits::default().with_max_cells(0))
                .without_virtual_substitution()
        ),
        Err(MatrixWitnessError::Solver(_))
    ));
    let constant = BTreeMap::from([("M".into(), scalar(Expr::integer(1)))]);
    assert!(
        find_matrix_witness(&constant, &[], &condition, SmtLimits::default())
            .unwrap()
            .is_some()
    );
    let unguarded = find_matrix_witness(&matrices, &[], &SmtFormula::True, SmtLimits::default())
        .unwrap()
        .unwrap();
    assert_eq!(unguarded["M"].entry(0, 0).unwrap(), Expr::integer(0));
}

#[test]
fn preserves_exact_fraction_from_a_nonlinear_section() {
    let x = Expr::symbol("x");
    let rational = BigRational::new(1.into(), 3.into());
    let linear = Expr::add([Expr::mul([Expr::integer(3), x.clone()]), Expr::integer(-1)]);
    let quadratic = Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(-2)]);
    let condition = SmtFormula::and_all([
        SmtFormula::expr_eq(&Expr::mul([linear, quadratic]), &Expr::integer(0)).unwrap(),
        SmtFormula::expr_gt(&x, &Expr::integer(0)).unwrap(),
        SmtFormula::expr_lt(&x, &Expr::integer(1)).unwrap(),
    ]);
    let matrices = BTreeMap::from([("M".into(), scalar(x))]);
    let result = find_matrix_witness(&matrices, &[], &condition, SmtLimits::default())
        .unwrap()
        .unwrap();
    assert_eq!(
        result["M"].entry(0, 0).unwrap().as_rational(),
        Some(&rational)
    );
}

#[test]
fn guarded_and_unbounded_entries_fail_before_search() {
    let x = Expr::symbol("x");
    let guarded = BTreeMap::from([("M".into(), scalar(Expr::pow(x.clone(), -1).unwrap()))]);
    assert!(matches!(
        find_matrix_witness(&guarded, &[], &SmtFormula::True, SmtLimits::default()),
        Err(MatrixWitnessError::Polynomial(
            PolynomialError::DomainRestricted
        ))
    ));
    let huge = BTreeMap::from([("M".into(), scalar(Expr::pow(x, 65).unwrap()))]);
    assert!(matches!(
        find_matrix_witness(&huge, &[], &SmtFormula::True, SmtLimits::default()),
        Err(MatrixWitnessError::EntryBudget)
    ));
}

fn integer(value: i32) -> BigRational {
    BigRational::from_integer(value.into())
}

fn scalar(value: Expr) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(vec![vec![value]]).unwrap()
}
