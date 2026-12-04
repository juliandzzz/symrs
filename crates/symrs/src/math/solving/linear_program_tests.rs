use super::*;
use num_bigint::BigInt;

fn q(value: i64) -> BigRational {
    BigRational::from_integer(BigInt::from(value))
}

fn lp(matrix: Vec<Vec<i64>>, rhs: Vec<i64>, objective: Vec<i64>) -> StandardFormLinearProgram {
    StandardFormLinearProgram::new(
        matrix
            .into_iter()
            .map(|row| row.into_iter().map(q).collect())
            .collect(),
        rhs.into_iter().map(q).collect(),
        objective.into_iter().map(q).collect(),
    )
    .expect("valid standard form")
}

#[test]
fn exact_optimality_certificate_matches_primal_and_dual() {
    let problem = lp(
        vec![
            vec![1, 1, 1, 0, 0],
            vec![1, 0, 0, 1, 0],
            vec![0, 1, 0, 0, 1],
        ],
        vec![4, 2, 3],
        vec![3, 2, 0, 0, 0],
    );
    let outcome = problem.solve().expect("finite exact optimum");
    let LinearProgramOutcome::Optimal(certificate) = &outcome else {
        panic!("expected an optimum");
    };
    assert_eq!(certificate.objective_value, q(10));
    assert_eq!(certificate.primal[0], q(2));
    assert_eq!(certificate.primal[1], q(2));
    assert_eq!(certificate.boundedness.objective_upper_bound, q(10));
    assert!(problem.verify_outcome(&outcome));
}

#[test]
fn infeasible_phase_one_returns_a_farkas_certificate() {
    let problem = lp(vec![vec![1], vec![1]], vec![0, 1], vec![1]);
    let outcome = problem.solve().expect("infeasibility is certified");
    assert!(matches!(outcome, LinearProgramOutcome::Infeasible(_)));
    assert!(problem.verify_outcome(&outcome));

    let negative_rhs = lp(vec![vec![1, 1]], vec![-1], vec![1, 0]);
    let outcome = negative_rhs
        .solve()
        .expect("nonnegative variables cannot satisfy a negative sum");
    assert!(matches!(outcome, LinearProgramOutcome::Infeasible(_)));
    assert!(negative_rhs.verify_outcome(&outcome));
}

#[test]
fn unbounded_phase_two_returns_a_feasible_improving_ray() {
    let problem = lp(vec![vec![1, -1]], vec![0], vec![1, 1]);
    let outcome = problem.solve().expect("unboundedness is certified");
    let LinearProgramOutcome::Unbounded(certificate) = &outcome else {
        panic!("expected an improving ray");
    };
    assert_eq!(certificate.improving_ray, vec![q(1), q(1)]);
    assert!(problem.verify_outcome(&outcome));
}

#[test]
fn negative_rhs_redundant_rows_and_bounded_objective_are_exact() {
    let problem = lp(vec![vec![-1, 0], vec![1, 0]], vec![-1, 1], vec![1, 0]);
    let outcome = problem.solve().expect("redundant rows are removed exactly");
    let LinearProgramOutcome::Optimal(certificate) = &outcome else {
        panic!("expected an optimum");
    };
    assert_eq!(certificate.objective_value, q(1));
    assert!(problem.verify_outcome(&outcome));

    let unbounded_region_bounded_objective = lp(vec![vec![1, 0]], vec![1], vec![-1, 0]);
    let outcome = unbounded_region_bounded_objective
        .solve()
        .expect("finite objective over an unbounded feasible set");
    let LinearProgramOutcome::Optimal(certificate) = &outcome else {
        panic!("a finite objective must be optimal");
    };
    assert_eq!(certificate.objective_value, q(-1));
    assert!(unbounded_region_bounded_objective.verify_outcome(&outcome));
}

#[test]
fn empty_constraint_set_and_dimension_errors_are_typed() {
    let unconstrained = lp(vec![], vec![], vec![1]);
    let outcome = unconstrained.solve().expect("positive free ray");
    assert!(matches!(outcome, LinearProgramOutcome::Unbounded(_)));

    assert_eq!(
        StandardFormLinearProgram::new(vec![vec![q(1)]], vec![], vec![q(1)]),
        Err(LinearProgramError::ConstraintCountMismatch)
    );
    assert!(matches!(
        StandardFormLinearProgram::new(vec![vec![q(1), q(2)]], vec![q(1)], vec![q(1)]),
        Err(LinearProgramError::RaggedConstraint { .. })
    ));
}

#[test]
fn pivot_limit_is_shared_across_phases() {
    let problem = lp(vec![vec![1, 1]], vec![1], vec![1, 2]);
    let result = problem.solve_with_limits(LinearProgramLimits {
        max_pivots: 1,
        ..LinearProgramLimits::default()
    });

    assert!(matches!(
        result,
        Err(LinearProgramError::ResourceLimit {
            resource: LinearProgramResource::Pivots,
            limit: 1
        })
    ));
}

#[test]
fn degenerate_zero_rhs_pivots_preserve_exact_optimality() {
    let problem = lp(vec![vec![1, 0], vec![0, 1]], vec![0, 0], vec![1, 1]);
    let outcome = problem.solve().expect("degenerate exact optimum");
    let LinearProgramOutcome::Optimal(certificate) = &outcome else {
        panic!("expected an optimal certificate");
    };
    assert_eq!(certificate.primal, vec![q(0), q(0)]);
    assert_eq!(certificate.objective_value, q(0));
    assert!(problem.verify_outcome(&outcome));
}
