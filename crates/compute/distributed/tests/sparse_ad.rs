use std::{collections::BTreeMap, num::NonZeroUsize};

use symrs_core::{Expr, Symbol};
use symrs_distributed::scheduler::{ScheduleMode, ScheduleOptions};
use symrs_distributed::workloads::sparse_ad::{
    MultiStartSolution, SparseDerivativeGrid, distributed_nlp_multistart,
    distributed_sparse_hessian_grid, distributed_sparse_jacobian_grid,
};
use symrs_distributed::{Communicator, DistError, LocalCluster, Result};
use symrs_sparse_ad::ad::{SparseMatrix, sparse_hessian, sparse_jacobian};
use symrs_sparse_ad::kkt::NlpProblem;
use symrs_sparse_ad::nlp::{NlpOptions, NlpSolution, NlpStatus, solve};

#[test]
fn derivative_grids_match_serial_csr_in_both_schedules() {
    let [x, y, p] = ["x", "y", "p"].map(Expr::symbol);
    let objective = Expr::add([
        Expr::mul([x.clone(), pow(y.clone(), 2)]),
        Expr::mul([p, pow(x, 3)]),
    ]);
    let equations = [objective.clone(), pow(y, 2)];
    let variables = ["y", "x", "unused"].map(Symbol::new);
    let parameters = BTreeMap::from([(Symbol::new("p"), 1.5)]);
    let points: Vec<_> = (0..13)
        .map(|i| vec![f64::from(i - 6), f64::from(i) / 2.0, 3.0])
        .collect();
    let jacobian = serial_grid(
        sparse_jacobian(&equations, &variables).unwrap(),
        &variables,
        &parameters,
        &points,
    );
    let hessian = serial_grid(
        sparse_hessian(&objective, &variables).unwrap(),
        &variables,
        &parameters,
        &points,
    );
    assert_eq!(jacobian.pattern.row_offsets(), &[0, 2, 3]);
    assert_eq!(jacobian.pattern.column_indices(), &[0, 1, 0]);
    assert_eq!(hessian.pattern.row_offsets(), &[0, 2, 4, 4]);
    assert_eq!(hessian.pattern.column_indices(), &[0, 1, 0, 1]);
    assert_eq!(hessian.values[2], [2.0, -8.0, -8.0, 9.0]);

    let empty_parameters = BTreeMap::new();
    let worker_objective = Expr::integer(0);
    for (ranks, mode) in [
        (1, ScheduleMode::Static),
        (3, ScheduleMode::Static),
        (5, ScheduleMode::Dynamic),
    ] {
        let results = LocalCluster::run(ranks, |comm| {
            let schedule = schedule(mode, 2);
            let (eqs, obj, vars, params, grid) = if comm.rank() == 0 {
                (
                    equations.as_slice(),
                    &objective,
                    variables.as_slice(),
                    &parameters,
                    points.as_slice(),
                )
            } else {
                (
                    &[][..],
                    &worker_objective,
                    &[][..],
                    &empty_parameters,
                    &[][..],
                )
            };
            let jac =
                distributed_sparse_jacobian_grid(comm, eqs, vars, params, grid, &schedule).unwrap();
            let hess =
                distributed_sparse_hessian_grid(comm, obj, vars, params, grid, &schedule).unwrap();
            (jac, hess)
        });
        assert_eq!(results[0], (Some(jacobian.clone()), Some(hessian.clone())));
        assert!(
            results[1..]
                .iter()
                .all(|(jac, hess)| jac.is_none() && hess.is_none())
        );
    }
}

#[test]
fn bad_grid_point_fails_collectively_then_empty_grid_retains_structure() {
    let variables = [Symbol::new("x")];
    let equations = [pow(Expr::symbol("x"), 2)];
    let mut points = vec![vec![2.0]; 6];
    points[4].clear();
    let parameters = BTreeMap::new();
    LocalCluster::run(3, |comm| {
        let schedule = schedule(ScheduleMode::Static, 2);
        let outcome = distributed_sparse_jacobian_grid(
            comm,
            &equations,
            &variables,
            &parameters,
            &points,
            &schedule,
        );
        assert!(
            matches!(outcome, Err(DistError::Peer { rank: 2, ref message }) if message.contains("matrix input has length 0; expected 1")),
            "{outcome:?}"
        );
        let empty = distributed_sparse_jacobian_grid(
            comm,
            &equations,
            &variables,
            &parameters,
            &[],
            &schedule,
        )
        .unwrap();
        if comm.rank() == 0 {
            let empty = empty.unwrap();
            assert_eq!(empty.pattern.row_offsets(), &[0, 1]);
            assert!(empty.values.is_empty());
        } else {
            assert!(empty.is_none());
        }
    });
}

#[test]
fn selects_lowest_converged_objective_and_breaks_ties_by_global_index() {
    let x = Expr::symbol("x");
    let objective = Expr::add([
        Expr::mul([3.into(), pow(x.clone(), 4)]),
        Expr::mul([(-4).into(), pow(x.clone(), 3)]),
        Expr::mul([(-12).into(), pow(x.clone(), 2)]),
    ]);
    let problem = NlpProblem::new(vec![Symbol::new("x")], objective, vec![], vec![]).unwrap();
    let tied = NlpProblem::new(
        vec![Symbol::new("x")],
        pow(Expr::add([pow(x, 2), (-1).into()]), 2),
        vec![],
        vec![],
    )
    .unwrap();
    let parameters = BTreeMap::new();
    let options = NlpOptions {
        max_iterations: 0,
        ..NlpOptions::default()
    };
    let lower = [-1.0, -0.5, 0.0, -1.0, 2.0, -1.0, 2.0].map(|x| vec![x]);
    let equal = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 1.0].map(|x| vec![x]);
    for (problem, starts, index, objective) in [
        (&problem, lower.as_slice(), 4, -32.0),
        (&tied, equal.as_slice(), 3, 0.0),
    ] {
        let serial = solve(problem, &starts[index], &parameters, &options).unwrap();
        assert_eq!(serial.status, NlpStatus::Converged);
        assert_eq!(serial.objective, objective);
        for (ranks, mode) in [
            (1, ScheduleMode::Static),
            (3, ScheduleMode::Static),
            (5, ScheduleMode::Dynamic),
        ] {
            let winner = root_winner(run_multistart(
                ranks,
                problem,
                starts,
                &parameters,
                &options,
                schedule(mode, 2),
            ))
            .unwrap();
            assert_eq!(winner.start_index, index);
            assert_same_solution(&winner.solution, &serial);
        }
    }
}

#[test]
fn excludes_infeasible_and_unsuccessful_iterates_even_with_lower_objectives() {
    let x = Expr::symbol("x");
    let residual = Expr::add([Expr::symbol("y"), (-1).into()]);
    let objective = Expr::add([
        pow(x.clone(), 2),
        pow(residual.clone(), 2),
        Expr::mul([(-1).into(), pow(x, 4)]),
        Expr::mul([(-1).into(), pow(residual.clone(), 4)]),
    ]);
    let problem = NlpProblem::new(
        ["x", "y"].map(Symbol::new).to_vec(),
        objective,
        vec![residual],
        vec![],
    )
    .unwrap();
    let options = NlpOptions {
        max_iterations: 0,
        ..NlpOptions::default()
    };
    let parameters = BTreeMap::new();
    let starts = [vec![0.0, 3.0], vec![2.0, 1.0], vec![0.0, 1.0]];
    let serial = starts
        .each_ref()
        .map(|start| solve(&problem, start, &parameters, &options).unwrap());
    assert_eq!(serial[0].status, NlpStatus::IterationLimit);
    assert!(serial[0].residuals.equality > options.tolerance);
    assert_eq!(serial[1].status, NlpStatus::IterationLimit);
    assert!(serial[1].residuals.equality <= options.tolerance);
    assert_eq!(serial[2].status, NlpStatus::Converged);
    assert!(
        serial[..2]
            .iter()
            .all(|candidate| candidate.objective < serial[2].objective)
    );
    let schedule = schedule(ScheduleMode::Static, 1);
    let run = |starts| {
        root_winner(run_multistart(
            3,
            &problem,
            starts,
            &parameters,
            &options,
            schedule,
        ))
    };
    let winner = run(&starts).unwrap();
    assert_eq!(winner.start_index, 2);
    assert_same_solution(&winner.solution, &serial[2]);
    assert!(run(&starts[..2]).is_none());
    assert!(run(&[]).is_none());
}

#[test]
fn constrained_multistart_matches_serial_primal_duals_and_iteration_count() {
    let [x, y, cap] = ["x", "y", "cap"].map(Expr::symbol);
    let first_term = Expr::add([x.clone(), (-1).into()]);
    let second_term = Expr::add([y.clone(), Expr::mul([(-1).into(), pow(x.clone(), 2)])]);
    let objective = Expr::add([
        pow(first_term, 2),
        Expr::mul([100.into(), pow(second_term, 2)]),
    ]);
    let equality = Expr::add([x.clone(), y, (-1).into()]);
    let inequality = Expr::add([x, Expr::mul([(-1).into(), cap])]);
    let problem = NlpProblem::new(
        ["x", "y"].map(Symbol::new).to_vec(),
        objective,
        vec![equality],
        vec![inequality],
    )
    .unwrap();
    let parameters = BTreeMap::from([(Symbol::new("cap"), 0.55)]);
    let options = NlpOptions::default();
    let starts = [vec![0.75, 0.2], vec![0.2, 1.1], vec![-0.2, 1.3]];
    let serial = starts
        .each_ref()
        .map(|start| solve(&problem, start, &parameters, &options).unwrap());
    let (index, expected) = serial
        .iter()
        .enumerate()
        .filter(|(_, candidate)| candidate.status == NlpStatus::Converged)
        .min_by(|(_, a), (_, b)| a.objective.total_cmp(&b.objective))
        .unwrap();
    assert!(expected.iterations > 0);
    assert!((expected.primal[0] - 0.55).abs() <= options.tolerance);
    let winner = root_winner(run_multistart(
        3,
        &problem,
        &starts,
        &parameters,
        &options,
        schedule(ScheduleMode::Static, 1),
    ))
    .unwrap();
    assert_eq!(winner.start_index, index);
    assert_same_solution(&winner.solution, expected);
}

#[test]
fn signed_objective_zeros_tie_by_input_order() {
    let problem =
        NlpProblem::new(vec![Symbol::new("x")], Expr::symbol("x"), vec![], vec![]).unwrap();
    let options = NlpOptions {
        tolerance: 1.0,
        max_iterations: 0,
    };
    let starts = [vec![1.0], vec![0.0], vec![-0.0]];
    let parameters = BTreeMap::new();
    let serial = solve(&problem, &starts[2], &parameters, &options).unwrap();
    assert_eq!(serial.objective.to_bits(), (-0.0_f64).to_bits());
    let winner = root_winner(run_multistart(
        3,
        &problem,
        &starts,
        &parameters,
        &options,
        schedule(ScheduleMode::Static, 1),
    ))
    .unwrap();
    assert_eq!(winner.start_index, 1);
    assert_eq!(winner.solution.objective.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn collective_solver_error_identifies_nonroot_rank_and_global_start() {
    let problem = NlpProblem::new(
        vec![Symbol::new("x")],
        pow(Expr::symbol("x"), 2),
        vec![],
        vec![],
    )
    .unwrap();
    let mut starts = vec![vec![0.0]; 7];
    starts[6] = vec![f64::NAN];
    let results = run_multistart(
        3,
        &problem,
        &starts,
        &BTreeMap::new(),
        &NlpOptions::default(),
        schedule(ScheduleMode::Dynamic, 1),
    );
    for result in results {
        assert!(
            matches!(result, Err(DistError::Peer { rank: 2, ref message }) if message == "NLP start 6: initial coordinate 0 is not finite"),
            "{result:?}"
        );
    }
}

fn serial_grid(
    matrix: SparseMatrix,
    variables: &[Symbol],
    parameters: &BTreeMap<Symbol, f64>,
    points: &[Vec<f64>],
) -> SparseDerivativeGrid {
    let evaluator = matrix.compile_numeric(variables, parameters).unwrap();
    SparseDerivativeGrid {
        pattern: matrix.pattern().clone(),
        values: points
            .iter()
            .map(|point| evaluator.values(point).unwrap())
            .collect(),
    }
}

fn run_multistart(
    ranks: usize,
    problem: &NlpProblem,
    starts: &[Vec<f64>],
    params: &BTreeMap<Symbol, f64>,
    opts: &NlpOptions,
    schedule: ScheduleOptions,
) -> Vec<Result<Option<MultiStartSolution>>> {
    let worker_problem = NlpProblem::new(vec![], Expr::integer(0), vec![], vec![]).unwrap();
    let worker_parameters = BTreeMap::new();
    let worker_options = NlpOptions {
        tolerance: f64::NAN,
        max_iterations: 0,
    };
    LocalCluster::run(ranks, |comm| {
        let (problem, starts, params, opts) = if comm.rank() == 0 {
            (problem, starts, params, opts)
        } else {
            (
                &worker_problem,
                &[][..],
                &worker_parameters,
                &worker_options,
            )
        };
        distributed_nlp_multistart(comm, problem, starts, params, opts, &schedule)
    })
}

fn root_winner(results: Vec<Result<Option<MultiStartSolution>>>) -> Option<MultiStartSolution> {
    let mut results = results.into_iter();
    let winner = results.next().unwrap().unwrap();
    assert!(results.all(|result| result.unwrap().is_none()));
    winner
}

fn assert_same_solution(actual: &NlpSolution, serial: &NlpSolution) {
    assert_eq!(actual.status, serial.status);
    assert_eq!(actual.iterations, serial.iterations);
    assert_eq!(actual.primal, serial.primal);
    assert_eq!(actual.equality_multipliers, serial.equality_multipliers);
    assert_eq!(actual.inequality_multipliers, serial.inequality_multipliers);
    assert_eq!(actual.slacks, serial.slacks);
    assert_eq!(actual.objective.to_bits(), serial.objective.to_bits());
    for (value, expected) in [
        (actual.residuals.stationarity, serial.residuals.stationarity),
        (actual.residuals.equality, serial.residuals.equality),
        (actual.residuals.inequality, serial.residuals.inequality),
        (
            actual.residuals.complementarity,
            serial.residuals.complementarity,
        ),
    ] {
        assert_eq!(value.to_bits(), expected.to_bits());
    }
}

fn schedule(mode: ScheduleMode, chunk: usize) -> ScheduleOptions {
    ScheduleOptions::new(mode, NonZeroUsize::new(chunk).unwrap())
        .with_rayon_threshold(NonZeroUsize::MIN)
}

fn pow(base: Expr, exponent: i64) -> Expr {
    Expr::pow(base, exponent).unwrap()
}
