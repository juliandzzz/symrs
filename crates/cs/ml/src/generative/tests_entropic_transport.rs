use super::*;

#[test]
fn positive_rational_scaling_certifies_nonuniform_rectangular_transport() {
    let problem = nonuniform_problem();
    let scaling = problem
        .scaling(vec![r(1, 2), r(1, 1)], ints([2, 1, 1]))
        .unwrap();

    let residuals = scaling.marginal_residuals();
    assert_eq!(residuals.rows(), ints([0, 0]));
    assert_eq!(residuals.columns(), ints([0, 0, 0]));
    let coupling = scaling.coupling().unwrap();
    assert_eq!(coupling.shape(), (2, 3));
    for (i, row) in [[1, 1, 2], [4, 1, 1]].into_iter().enumerate() {
        for (j, value) in row.into_iter().enumerate() {
            assert_eq!(coupling.entry(i, j).unwrap(), Expr::integer(value));
        }
    }

    let expected = Expr::add([
        Expr::integer(1),
        Expr::mul([Expr::integer(4), ln(Expr::rational(1, 2).unwrap())]),
        Expr::mul([Expr::integer(5), ln(Expr::integer(2))]),
    ]);
    assert_eq!(scaling.dual_objective(), expected);
    assert_eq!(scaling.certify_optimality().unwrap(), expected);
}

#[test]
fn finite_sweeps_return_exact_residuals_not_a_convergence_claim() {
    let problem = nonuniform_problem();
    let initial = problem.sinkhorn(0);
    assert_eq!(
        initial.scales(),
        (ints([1, 1]).as_slice(), ints([1, 1, 1]).as_slice())
    );
    assert_eq!(initial.marginal_residuals().rows(), ints([3, -2]));
    assert_eq!(initial.marginal_residuals().columns(), ints([-2, 1, 2]));
    assert_eq!(initial.dual_objective(), Expr::integer(0));

    let after_one = problem.sinkhorn(1);
    assert_eq!(
        after_one.scales(),
        (
            [r(4, 7), r(3, 2)].as_slice(),
            [r(7, 5), r(28, 37), r(42, 53)].as_slice()
        )
    );
    let residuals = after_one.marginal_residuals();
    assert_eq!(residuals.rows(), &[r(-5136, 9805), r(5136, 9805)]);
    assert_eq!(residuals.columns(), ints([0, 0, 0]));
    assert_eq!(
        after_one.certify_optimality(),
        Err(EntropicTransportError::NonzeroResiduals(residuals))
    );
}

#[test]
fn zero_row_residual_does_not_certify_an_incorrect_column_marginal() {
    let problem = nonuniform_problem();
    let row_only = problem
        .scaling(vec![r(4, 7), r(3, 2)], ints([1, 1, 1]))
        .unwrap();
    let residuals = row_only.marginal_residuals();
    assert_eq!(residuals.rows(), ints([0, 0]));
    assert_eq!(residuals.columns(), &[r(-10, 7), r(9, 14), r(11, 14)]);
    assert_eq!(
        row_only.certify_optimality(),
        Err(EntropicTransportError::NonzeroResiduals(residuals))
    );
}

#[test]
fn exact_finite_hit_matches_the_direct_generalized_kl_value() {
    let problem = EntropicTransport::new(
        vec![vec![r(1, 6), r(1, 3)]],
        ints([1]),
        vec![r(1, 3), r(2, 3)],
    )
    .unwrap();
    let scaling = problem.sinkhorn(1);
    assert!(scaling.marginal_residuals().is_zero());
    // The primal plan (1/3, 2/3) has ratios (2, 2) and mass correction 1/2 - 1.
    let log_two = ln(Expr::integer(2));
    let expected = Expr::add([
        Expr::mul([Expr::rational(1, 3).unwrap(), log_two.clone()]),
        Expr::mul([Expr::rational(2, 3).unwrap(), log_two]),
        Expr::rational(-1, 2).unwrap(),
    ]);
    assert_eq!(scaling.certify_optimality().unwrap(), expected);
}

#[test]
fn dual_uses_the_scaled_mass_even_when_the_scaling_is_infeasible() {
    let problem = nonuniform_problem();
    let scaling = problem.scaling(ints([2, 2]), ints([1, 1, 1])).unwrap();
    assert_eq!(
        scaling.dual_objective(),
        Expr::add([
            Expr::integer(-11),
            Expr::mul([Expr::integer(10), ln(Expr::integer(2))]),
        ]),
    );
}

#[test]
fn constructor_rejects_bad_shapes_entries_and_mass() {
    assert_eq!(
        EntropicTransport::new(vec![], vec![], vec![]).unwrap_err(),
        EntropicTransportError::ReferenceShape
    );
    assert_eq!(
        EntropicTransport::new(vec![ints([1, 2]), ints([3])], ints([1, 1]), ints([1, 1]))
            .unwrap_err(),
        EntropicTransportError::ReferenceShape
    );
    assert_eq!(
        EntropicTransport::new(vec![ints([0])], ints([1]), ints([1])).unwrap_err(),
        EntropicTransportError::ReferenceEntry { row: 0, column: 0 }
    );
    let invalid = BigRational::new_raw(1.into(), 0.into());
    assert_eq!(
        EntropicTransport::new(vec![ints([1])], vec![invalid], ints([1])).unwrap_err(),
        EntropicTransportError::VectorEntry {
            vector: "row marginal",
            index: 0
        }
    );
    assert_eq!(
        EntropicTransport::new(vec![ints([1])], ints([1]), ints([-1])).unwrap_err(),
        EntropicTransportError::VectorEntry {
            vector: "column marginal",
            index: 0
        }
    );
    assert_eq!(
        EntropicTransport::new(vec![ints([1])], ints([1]), ints([2])).unwrap_err(),
        EntropicTransportError::UnequalMass
    );
}

#[test]
fn scaling_requires_two_positive_vectors_and_normalizes_raw_ratios() {
    let problem = nonuniform_problem();
    assert_eq!(
        problem.scaling(ints([1]), ints([2, 1, 1])).unwrap_err(),
        EntropicTransportError::ScaleShape
    );
    assert_eq!(
        problem.scaling(ints([0, 1]), ints([2, 1, 1])).unwrap_err(),
        EntropicTransportError::VectorEntry {
            vector: "row scale",
            index: 0
        }
    );
    assert_eq!(
        problem.scaling(ints([1, 1]), ints([2, -1, 1])).unwrap_err(),
        EntropicTransportError::VectorEntry {
            vector: "column scale",
            index: 1
        }
    );
    let raw_half = BigRational::new_raw((-2).into(), (-4).into());
    let scaling = problem
        .scaling(vec![raw_half, r(1, 1)], ints([2, 1, 1]))
        .unwrap();
    assert_eq!(scaling.scales().0[0].denom(), &2.into());
    assert!(scaling.certify_optimality().is_ok());
}

fn nonuniform_problem() -> EntropicTransport {
    EntropicTransport::new(
        vec![ints([1, 2, 4]), ints([2, 1, 1])],
        ints([4, 6]),
        ints([5, 2, 3]),
    )
    .unwrap()
}

fn r(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn ints(values: impl IntoIterator<Item = i64>) -> Vec<BigRational> {
    values.into_iter().map(|value| r(value, 1)).collect()
}
