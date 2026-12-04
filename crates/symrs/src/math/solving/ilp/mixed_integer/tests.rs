use num_rational::BigRational;
use num_traits::Zero;

use super::{MilpError, MilpLimits, MilpOutcome, MilpProofStep, MixedIntegerLinearProgram};

#[test]
fn pure_gomory_cut_and_branching_certify_the_integrality_gap() {
    let model = program(&[&[2, 1]], &[q(3)], &[1, 0], &[true, true]);
    for (limits, use_cut) in [
        (MilpLimits::default(), true),
        (MilpLimits::default().with_max_cuts(0), false),
    ] {
        let outcome = model.solve_with_limits(limits).unwrap();
        assert!(model.verify_outcome(&outcome, limits).unwrap());
        let MilpOutcome::Optimal(mut optimum) = outcome else {
            panic!("expected optimum")
        };
        assert_eq!(optimum.primal, vec![q(1), q(1)]);
        assert_eq!(optimum.objective_value, q(1));
        assert_eq!(optimum.dual_upper_bound, q(1));
        assert_eq!(
            matches!(optimum.proof.steps()[0], MilpProofStep::Cut { .. }),
            use_cut
        );
        assert_eq!(
            matches!(optimum.proof.steps()[0], MilpProofStep::Split { .. }),
            !use_cut
        );
        optimum.dual_upper_bound = q(2);
        assert!(
            !model
                .verify_outcome(&MilpOutcome::Optimal(optimum), limits)
                .unwrap()
        );
    }
}

#[test]
fn mixed_integer_cut_handles_both_signs_of_continuous_coefficients() {
    let positive = program(&[&[2, 1]], &[q(3)], &[1, 0], &[true, false]);
    let negative = program(
        &[&[1, -1, 0], &[0, 1, 1]],
        &[ratio(1, 2), ratio(3, 4)],
        &[0, -1, 0],
        &[true, false, false],
    );
    for (model, expected) in [
        (positive, vec![q(1), q(1)]),
        (negative, vec![q(1), ratio(1, 2), ratio(1, 4)]),
    ] {
        let outcome = model.solve().unwrap();
        assert!(
            model
                .verify_outcome(&outcome, MilpLimits::default())
                .unwrap()
        );
        let MilpOutcome::Optimal(optimum) = outcome else {
            panic!("expected optimum")
        };
        assert_eq!(optimum.primal, expected);
        assert!(matches!(
            optimum.proof.steps()[0],
            MilpProofStep::Cut { .. }
        ));
    }
}

#[test]
fn lp_unbounded_does_not_imply_integer_feasibility() {
    let model = program(&[&[2, 0]], &[q(1)], &[0, 1], &[true, false]);
    let wrong_model = program(&[&[2, 0]], &[q(2)], &[0, 1], &[true, false]);
    for limits in [
        MilpLimits::default(),
        MilpLimits::default().with_max_cuts(0),
    ] {
        let outcome = model.solve_with_limits(limits).unwrap();
        assert!(matches!(outcome, MilpOutcome::Infeasible(_)));
        assert!(model.verify_outcome(&outcome, limits).unwrap());
        assert!(!wrong_model.verify_outcome(&outcome, limits).unwrap());
    }
}

#[test]
fn unboundedness_requires_finding_an_integer_point_and_scaling_the_ray() {
    let model = program(&[&[2, -1]], &[q(1)], &[0, 1], &[true, false]);
    let outcome = model.solve().unwrap();
    let MilpOutcome::Unbounded(ray) = &outcome else {
        panic!("expected unboundedness")
    };
    assert_eq!(ray.feasible_point, vec![q(1), q(1)]);
    assert_eq!(ray.improving_ray, vec![q(1), q(2)]);
    assert_eq!(ray.objective_improvement, q(2));
    assert!(
        model
            .verify_outcome(&outcome, MilpLimits::default())
            .unwrap()
    );

    let mut invalid = ray.clone();
    invalid.improving_ray = vec![ratio(1, 2), q(1)];
    invalid.objective_improvement = q(1);
    assert!(
        !model
            .verify_outcome(&MilpOutcome::Unbounded(invalid), MilpLimits::default())
            .unwrap()
    );
}

#[test]
fn bounded_integer_optima_agree_with_enumeration() {
    for a in 1..4 {
        for b in 1..4 {
            for rhs in 0..10 {
                let model = program(&[&[a, b, 1]], &[q(rhs)], &[3, 2, 0], &[true; 3]);
                let best = (0..=rhs)
                    .flat_map(|x| (0..=rhs).map(move |y| (x, y)))
                    .filter(|&(x, y)| a * x + b * y <= rhs)
                    .map(|(x, y)| 3 * x + 2 * y)
                    .max()
                    .unwrap();
                let outcome = model.solve().unwrap();
                assert!(
                    model
                        .verify_outcome(&outcome, MilpLimits::default())
                        .unwrap()
                );
                let MilpOutcome::Optimal(optimum) = outcome else {
                    panic!("expected optimum")
                };
                assert_eq!(optimum.objective_value, q(best));
            }
        }
    }
}

#[test]
fn exact_zero_problem_and_typed_search_budget() {
    let empty = program(&[], &[], &[], &[]);
    let outcome = empty.solve().unwrap();
    let MilpOutcome::Optimal(optimum) = &outcome else {
        panic!("expected optimum")
    };
    assert!(optimum.primal.is_empty());
    assert!(optimum.dual_upper_bound.is_zero());
    assert!(
        empty
            .verify_outcome(&outcome, MilpLimits::default())
            .unwrap()
    );
    let limits = MilpLimits::default().with_max_nodes(0);
    assert_eq!(
        empty.solve_with_limits(limits),
        Err(MilpError::NodeLimit { limit: 0 })
    );
    assert_eq!(
        empty.verify_outcome(&outcome, limits),
        Err(MilpError::NodeLimit { limit: 0 })
    );
    assert!(matches!(
        MixedIntegerLinearProgram::new(Vec::new(), Vec::new(), vec![q(0)], Vec::new()),
        Err(MilpError::IntegralityDimension { .. })
    ));
}

fn program(
    matrix: &[&[i64]],
    rhs: &[BigRational],
    objective: &[i64],
    integer: &[bool],
) -> MixedIntegerLinearProgram {
    let rows = matrix
        .iter()
        .map(|row| row.iter().copied().map(q).collect())
        .collect();
    MixedIntegerLinearProgram::new(
        rows,
        rhs.to_vec(),
        objective.iter().copied().map(q).collect(),
        integer.to_vec(),
    )
    .unwrap()
}

fn q(n: i64) -> BigRational {
    ratio(n, 1)
}

fn ratio(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}
