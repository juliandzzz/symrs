use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs::math::REAL_POSITIVE_DOMAIN_PREDICATE;
use symrs_core::{DomainCondition, Expr, Symbol};
use symrs_sparse_ad::kkt::{MultipleShooting, NlpProblem, ShootingStage};
use symrs_sparse_ad::nlp::{NlpError, NlpOptions, NlpSolution, NlpStatus, solve};

#[test]
fn constrained_rosenbrock_from_infeasible_start() {
    let (x, y) = (Expr::symbol("x"), Expr::symbol("y"));
    let parameter = Symbol::new("__symrs_nlp_dual_0");
    let f = Expr::add([
        square(subtract(1.into(), x.clone())),
        Expr::mul([100.into(), square(subtract(y.clone(), square(x.clone())))]),
    ]);
    let h = Expr::add([x.clone(), y, (-1).into()]);
    let g = subtract(x, Expr::symbol(parameter.name()));
    let problem = NlpProblem::new(symbols(["x", "y"]), f, vec![h], vec![g]).unwrap();
    let options = NlpOptions::default();
    let result = solve(
        &problem,
        &[0.2, 1.1],
        &BTreeMap::from([(parameter, 0.55)]),
        &options,
    )
    .unwrap();
    assert_converged(&result, options.tolerance);
    let (x, y) = (result.primal[0], result.primal[1]);
    near(x, 0.55, 1e-8);
    near(y, 0.45, 1e-8);
    near(result.objective, 2.378125, 1e-7);
    let lambda = result.equality_multipliers[0];
    let z = result.inequality_multipliers[0];
    assert!(z > 0.0);
    let quadratic = y - x * x;
    check_residuals(
        &result,
        [
            2.0 * (x - 1.0) - 400.0 * x * quadratic + lambda + z,
            200.0 * quadratic + lambda,
        ],
        [x + y - 1.0],
        [x - 0.55],
        options.tolerance,
    );
}

#[test]
fn hs71_with_all_variable_bounds_as_inequalities() {
    let names = ["x1", "x2", "x3", "x4"];
    let [x1, x2, x3, x4] = names.map(Expr::symbol);
    let variables = [x1.clone(), x2.clone(), x3.clone(), x4.clone()];
    let f = Expr::add([
        Expr::mul([x1, x4, Expr::add([variables[0].clone(), x2, x3.clone()])]),
        x3,
    ]);
    let h = Expr::add(variables.iter().cloned().map(square).chain([(-40).into()]));
    let mut g = vec![subtract(25.into(), Expr::mul(variables.iter().cloned()))];
    for value in variables {
        g.extend([subtract(1.into(), value.clone()), subtract(value, 5.into())]);
    }
    let problem = NlpProblem::new(symbols(names), f, vec![h], g).unwrap();
    let options = NlpOptions::default();
    let result = solve(&problem, &[1.0, 5.0, 5.0, 1.0], &BTreeMap::new(), &options).unwrap();
    assert_converged(&result, options.tolerance);
    near(result.objective, 17.0140173, 1e-6);
    let x = &result.primal;
    let lambda = result.equality_multipliers[0];
    let z = &result.inequality_multipliers;
    assert!(z[0] > 0.1 && z[1] > 0.1);
    let grad = [
        x[3] * (2.0 * x[0] + x[1] + x[2]),
        x[0] * x[3],
        x[0] * x[3] + 1.0,
        x[0] * (x[0] + x[1] + x[2]),
    ];
    let stationarity = (0..4).map(|i| {
        let product_derivative = (0..4).filter(|&j| j != i).map(|j| x[j]).product::<f64>();
        grad[i] + lambda * 2.0 * x[i] - z[0] * product_derivative - z[1 + i * 2] + z[2 + i * 2]
    });
    let inequalities = [25.0 - x.iter().product::<f64>()]
        .into_iter()
        .chain(x.iter().flat_map(|&xi| [1.0 - xi, xi - 5.0]));
    check_residuals(
        &result,
        stationarity,
        [x.iter().map(|xi| xi * xi).sum::<f64>() - 40.0],
        inequalities,
        options.tolerance,
    );
}

#[test]
fn multiple_shooting_matches_analytic_trajectory_and_costates() {
    const STAGES: usize = 32;
    let mut state = Symbol::new("state_0");
    let mut shooting = MultipleShooting::new(vec![state.clone()], vec![1.into()], vec![]).unwrap();
    for k in 0..STAGES {
        let control = Symbol::new(format!("control_{k}"));
        let next = Symbol::new(format!("state_{}", k + 1));
        let u = Expr::symbol(control.name());
        let transition = Expr::add([Expr::symbol(state.name()), u.clone()]);
        shooting
            .push_stage(ShootingStage::new(
                vec![control],
                vec![next.clone()],
                vec![transition],
                square(u),
            ))
            .unwrap();
        state = next;
    }
    let problem = shooting.build(square(Expr::symbol(state.name()))).unwrap();
    let options = NlpOptions::default();
    let solution = solve(
        &problem,
        &vec![0.0; 2 * STAGES + 1],
        &BTreeMap::new(),
        &options,
    )
    .unwrap();
    assert_converged(&solution, options.tolerance);
    let x = &solution.primal;
    let lambda = &solution.equality_multipliers;
    let delta = 1.0 / (STAGES + 1) as f64;
    near(solution.objective, delta, 1e-12);
    assert_eq!(solution.iterations, 1);
    for k in 0..STAGES {
        near(x[2 * k], 1.0 - k as f64 * delta, 1e-12);
        near(x[2 * k + 1], -delta, 1e-12);
        near(lambda[k], -2.0 * delta, 1e-12);
    }
    near(x[2 * STAGES], delta, 1e-12);
    let stationarity = (0..STAGES)
        .flat_map(|k| {
            [
                lambda[k] - lambda[k + 1],
                2.0 * x[2 * k + 1] - lambda[k + 1],
            ]
        })
        .chain([2.0 * x[2 * STAGES] + lambda[STAGES]]);
    let equalities = [x[0] - 1.0]
        .into_iter()
        .chain((0..STAGES).map(|k| x[2 * k + 2] - x[2 * k] - x[2 * k + 1]));
    check_residuals(&solution, stationarity, equalities, [], options.tolerance);
}

#[test]
fn backtracks_from_out_of_domain_newton_trial_and_rejects_bad_start() {
    let x = Expr::symbol("x");
    let log = Expr::apply("log", [x.clone()]).with_domain_condition(DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [x.clone()],
    ));
    let problem = NlpProblem::new(symbols(["x"]), subtract(x, log), vec![], vec![]).unwrap();
    let options = NlpOptions::default();
    let result = solve(&problem, &[4.0], &BTreeMap::new(), &options).unwrap();
    assert_converged(&result, options.tolerance);
    near(result.primal[0], 1.0, 1e-8);
    assert!(matches!(
        solve(&problem, &[-1.0], &BTreeMap::new(), &options),
        Err(NlpError::InitialEvaluation)
    ));
}

#[test]
fn checks_external_inputs_and_reports_iteration_limit() {
    let x = Expr::symbol("x");
    let parameter = Symbol::new("p");
    let problem = NlpProblem::new(
        symbols(["x"]),
        square(subtract(x, Expr::symbol(parameter.name()))),
        vec![],
        vec![],
    )
    .unwrap();
    let options = NlpOptions {
        max_iterations: 0,
        ..NlpOptions::default()
    };
    assert!(matches!(
        solve(&problem, &[], &BTreeMap::new(), &options),
        Err(NlpError::InitialShape { .. })
    ));
    assert!(matches!(
        solve(&problem, &[f64::NAN], &BTreeMap::new(), &options),
        Err(NlpError::NonfiniteInitial(0))
    ));
    assert!(matches!(
        solve(&problem, &[0.0], &BTreeMap::new(), &options),
        Err(NlpError::MissingParameter(_))
    ));
    let result = solve(
        &problem,
        &[0.0],
        &BTreeMap::from([(parameter, 2.0)]),
        &options,
    )
    .unwrap();
    assert_eq!(result.status, NlpStatus::IterationLimit);
    assert_eq!(result.iterations, 0);
    near(result.residuals.stationarity, 4.0, 1e-14);
}

#[test]
fn regularizes_a_newton_direction_that_points_at_a_maximum() {
    let x = Expr::symbol("x");
    let f = square(subtract(square(x), 1.into()));
    let problem = NlpProblem::new(symbols(["x"]), f, vec![], vec![]).unwrap();
    let options = NlpOptions::default();
    let result = solve(&problem, &[0.1], &BTreeMap::new(), &options).unwrap();
    assert_converged(&result, options.tolerance);
    near(result.primal[0].abs(), 1.0, 1e-8);
    near(result.objective, 0.0, 1e-12);
}

#[test]
fn fails_closed_on_a_guard_without_a_binary64_interpretation() {
    let x = Expr::symbol("x");
    let opaque = DomainCondition::predicate("example::opaque", [x.clone()]);
    let problem = NlpProblem::new(
        symbols(["x"]),
        square(x).with_domain_condition(opaque),
        vec![],
        vec![],
    )
    .unwrap();
    assert!(matches!(
        solve(&problem, &[1.0], &BTreeMap::new(), &NlpOptions::default()),
        Err(NlpError::UnsupportedExpression(_)),
    ));
}

#[test]
fn nonzero_rational_cannot_disappear_from_an_equality() {
    let [x, a, b] = ["x", "a", "b"].map(Expr::symbol);
    let large = 2.0_f64.powi(600);
    let parameters = BTreeMap::from([(Symbol::new("a"), large), (Symbol::new("b"), large)]);
    for sign in [-1, 1] {
        let coefficient = Expr::rational(sign, BigInt::from(1) << 1200usize).unwrap();
        // The exact initial residual is ±1, not zero.
        let term = Expr::mul([coefficient, a.clone(), b.clone()]);
        let problem = NlpProblem::new(
            symbols(["x"]),
            square(x.clone()),
            vec![Expr::add([x.clone(), term])],
            vec![],
        )
        .unwrap();
        assert!(matches!(
            solve(&problem, &[0.0], &parameters, &NlpOptions::default()),
            Err(NlpError::UnsupportedExpression(_))
        ));
        assert!(matches!(
            problem.compile_numeric(&parameters),
            Err(NlpError::UnsupportedExpression(_))
        ));
    }
}

#[test]
fn numeric_lowering_rejects_overflow_and_underflowing_power_exponents() {
    let large = BigInt::from(1) << 1200usize;
    let exponent = BigRational::new(1.into(), large.clone());
    for objective in [
        Expr::integer(large),
        Expr::pow_rational(Expr::symbol("x"), exponent).unwrap(),
    ] {
        let problem = NlpProblem::new(symbols(["x"]), objective, vec![], vec![]).unwrap();
        assert!(matches!(
            problem.compile_numeric(&BTreeMap::new()),
            Err(NlpError::UnsupportedExpression(_))
        ));
    }
}

#[test]
fn numeric_lowering_preserves_the_smallest_nonzero_subnormal() {
    let tiny = Expr::rational(1, BigInt::from(1) << 1074usize).unwrap();
    let problem = NlpProblem::new(symbols(["x"]), tiny, vec![], vec![]).unwrap();
    let model = problem.compile_numeric(&BTreeMap::new()).unwrap();
    assert_eq!(model.objective(&[0.0]).unwrap(), f64::from_bits(1));
}

#[test]
fn finite_outer_function_cannot_hide_overflow_in_a_constraint() {
    let [x, a, b] = ["x", "a", "b"].map(Expr::symbol);
    for (inner, b_value) in [
        (Expr::add([a.clone(), b.clone()]), -f64::MAX),
        (Expr::mul([a, b]), 2.0),
    ] {
        let parameters =
            BTreeMap::from([(Symbol::new("a"), -f64::MAX), (Symbol::new("b"), b_value)]);
        let equality = Expr::add([x.clone(), Expr::apply("exp", [inner])]);
        let problem =
            NlpProblem::new(symbols(["x"]), square(x.clone()), vec![equality], vec![]).unwrap();
        assert!(matches!(
            solve(&problem, &[0.0], &parameters, &NlpOptions::default()),
            Err(NlpError::InitialEvaluation)
        ));
        let model = problem.compile_numeric(&parameters).unwrap();
        assert!(matches!(
            model.constraints(&[0.0]),
            Err(NlpError::EvaluationDomain(_))
        ));
    }
}

#[test]
fn dependent_equalities_allow_roundoff_but_not_inconsistent_rhs() {
    let x = Expr::symbol("x");
    let options = NlpOptions::default();
    for (factor, rhs) in [(2, 2), (3, 3), (1, 2), (3, 4)] {
        let objective = square(subtract(x.clone(), 2.into()));
        let equalities = vec![
            subtract(x.clone(), 1.into()),
            subtract(
                Expr::mul([Expr::integer(factor), x.clone()]),
                Expr::integer(rhs),
            ),
        ];
        let problem = NlpProblem::new(symbols(["x"]), objective, equalities, vec![]).unwrap();
        let result = solve(&problem, &[0.0], &BTreeMap::new(), &options).unwrap();
        if factor == rhs {
            assert_converged(&result, options.tolerance);
            near(result.primal[0], 1.0, 1e-8);
            near(result.objective, 1.0, 1e-12);
        } else {
            assert_eq!(result.status, NlpStatus::LinearSolveFailed);
            assert_eq!(result.iterations, 0);
            assert!(result.residuals.equality > options.tolerance);
        }
    }
}

fn assert_converged(result: &NlpSolution, tolerance: f64) {
    assert_eq!(result.status, NlpStatus::Converged, "{result:?}");
    assert!(result.residuals.stationarity <= tolerance, "{result:?}");
    assert!(result.residuals.equality <= tolerance, "{result:?}");
    assert!(result.residuals.inequality <= tolerance, "{result:?}");
    assert!(result.residuals.complementarity <= tolerance, "{result:?}");
}

fn check_residuals(
    result: &NlpSolution,
    stationarity: impl IntoIterator<Item = f64>,
    equalities: impl IntoIterator<Item = f64>,
    inequalities: impl IntoIterator<Item = f64>,
    tolerance: f64,
) {
    near(norm(stationarity), result.residuals.stationarity, 1e-12);
    near(norm(equalities), result.residuals.equality, 1e-12);
    let inequalities: Vec<_> = inequalities.into_iter().collect();
    assert_eq!(inequalities.len(), result.slacks.len());
    assert_eq!(inequalities.len(), result.inequality_multipliers.len());
    let primal = inequalities.iter().zip(&result.slacks).map(|(&g, &s)| {
        assert!(g <= tolerance && s > 0.0);
        g + s
    });
    let complementarity = result
        .slacks
        .iter()
        .zip(&result.inequality_multipliers)
        .map(|(&s, &z)| {
            assert!(z > 0.0);
            s * z
        });
    near(norm(primal), result.residuals.inequality, 1e-12);
    near(
        norm(complementarity),
        result.residuals.complementarity,
        1e-12,
    );
}

fn near(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} != {expected} (tolerance {tolerance})"
    );
}

fn norm(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().map(f64::abs).fold(0.0, f64::max)
}

fn symbols<const N: usize>(names: [&str; N]) -> Vec<Symbol> {
    names.into_iter().map(Symbol::new).collect()
}

fn square(value: Expr) -> Expr {
    Expr::pow(value, 2).unwrap()
}

fn subtract(lhs: Expr, rhs: Expr) -> Expr {
    Expr::add([lhs, Expr::mul([(-1).into(), rhs])])
}
