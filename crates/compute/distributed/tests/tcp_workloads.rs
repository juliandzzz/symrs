use std::f64::consts::{EULER_GAMMA, PI};
use std::net::{Ipv4Addr, TcpListener};
use std::num::NonZeroUsize;

use symrs_algebra::{Polynomial, RationalFunction};
use symrs_core::{Expr, Symbol};
use symrs_distributed::scheduler::{ScheduleMode, ScheduleOptions};
use symrs_distributed::workloads::hep_flow::{FlowEvaluation, distributed_flow_evaluate};
use symrs_distributed::workloads::integrate::distributed_integrate_batch;
use symrs_distributed::workloads::symbolic::distributed_groebner_batch;
use symrs_distributed::{Communicator, TcpClusterConfig, TcpCommunicator};
use symrs_hep::flow::amflow::equal_mass_bubble_seed;
use symrs_hep::flow::{
    BoundaryCache, BoundarySeed, Complex64, DifferentialEquationSystem, EvaluationOptions,
    IntegralEvaluator, LaurentSeries,
};
use symrs_hep::{IntegralFamily, IntegralId, SeedBounds};
use symrs_integrate::{IntegrateOptions, IntegrateOutcome, VerificationMode, integrate_batch};

#[test]
fn reduced_bases_of_independent_ideals_cross_tcp() {
    let x = Polynomial::from_expr(&Expr::symbol("x")).unwrap();
    let y = Polynomial::from_expr(&Expr::symbol("y")).unwrap();
    let ideals = [
        vec![x.clone()],
        vec![],
        vec![x.clone(), x.clone() - Polynomial::one()],
        vec![y.clone()],
    ];
    let bases = run_over_tcp(3, |comm| {
        let ideals = if comm.rank() == 0 { &ideals[..] } else { &[] };
        distributed_groebner_batch(comm, ideals, &static_two_per_chunk()).unwrap()
    });
    assert_eq!(
        bases,
        [
            Some(vec![vec![x], vec![], vec![Polynomial::one()], vec![y]]),
            None,
            None
        ]
    );
}

#[test]
fn equal_mass_bubble_flow_is_bitwise_reproducible_over_tcp() {
    let rho = Symbol::new("rho");
    let epsilon = Symbol::new("eps");
    let scale = RationalFunction::variable(rho.clone());
    let family = IntegralFamily::equal_mass_bubble(RationalFunction::one(), scale.neg());
    let basis = [IntegralId::new(vec![1, 0]), IntegralId::new(vec![1, 1])];
    let system = DifferentialEquationSystem::from_family(
        &family,
        &basis,
        rho,
        epsilon,
        SeedBounds::new(2, 1),
    )
    .unwrap();
    let evaluator = IntegralEvaluator::new(&system, serial_flow_options()).unwrap();
    let singular = equal_mass_bubble_seed(Complex64::ZERO, 1.0, Complex64::ZERO, 1).unwrap();
    let start = 0.5.into();
    let (values, _) = evaluator
        .evaluate_frobenius(&singular, &series(0, &[0.0]), start)
        .unwrap();
    let seed = BoundarySeed::new(start, values).with_abs_error(1e-14);
    let destinations = [2.0, 0.125, 5.0, 1.0, 0.25, 3.0, 13.0, 0.75].map(Complex64::from);

    let results = certify_tcp_flow(&system, seed, &destinations);
    for ((values, errors), destination) in results.iter().zip(destinations) {
        let r = (destination.re / (destination.re + 4.0)).sqrt();
        let finite_part = 2.0 - EULER_GAMMA - 2.0 * r.atanh() / r;
        assert!((values[1].coefficient(-1) - Complex64::ONE).norm() < 1e-11);
        assert!((values[1].coefficient(0) - finite_part.into()).norm() < 1e-11);
        assert!(errors.iter().all(|&error| error >= 1e-14));
    }
}

#[test]
fn massless_sunrise_flow_is_bitwise_reproducible_over_tcp() {
    let rho = Symbol::new("rho");
    let epsilon = Symbol::new("eps");
    let family = IntegralFamily::massless_sunrise(RationalFunction::variable(rho.clone()));
    let basis = [IntegralId::new(vec![1, 1, 1, 0, 0])];
    let system = DifferentialEquationSystem::from_family(
        &family,
        &basis,
        rho,
        epsilon,
        SeedBounds::new(2, 1),
    )
    .unwrap();
    let seed = BoundarySeed::new(0.5.into(), vec![series(-1, &sunrise_reference(0.5))]);
    let destinations = [5.0, 2.0, 0.125, 13.0, 0.25, 7.0, 1.0, 0.75].map(Complex64::from);

    let results = certify_tcp_flow(&system, seed, &destinations);
    for ((values, _), destination) in results.iter().zip(destinations) {
        for (power, expected) in (-1..=1).zip(sunrise_reference(destination.re)) {
            assert!((values[0].coefficient(power) - expected.into()).norm() < 1e-8);
        }
    }
}

#[test]
fn integration_matches_exact_local_batch_over_tcp() {
    let x = Symbol::new("batch::ξ");
    let y = Symbol::new("y");
    let expr = Expr::symbol(x.name());
    let other = Expr::symbol(y.name());
    let unresolved = Expr::apply("unknown_integrand", [expr.clone()]);
    let requests = [
        (Expr::pow(expr.clone(), 7).unwrap(), x.clone()),
        (Expr::apply("sin", [other.clone()]), y.clone()),
        (unresolved.clone(), x.clone()),
        (Expr::pow(other.clone(), 3).unwrap(), y.clone()),
        (Expr::apply("exp", [expr.clone()]), x.clone()),
        (Expr::add([expr, unresolved]), x.clone()),
        (Expr::integer(-13), x),
        (Expr::apply("cos", [other]), y),
    ];
    let local_options = IntegrateOptions::default()
        .with_parallel_threshold(1)
        .with_trace(true)
        .with_verification(VerificationMode::Symbolic);
    let ordered: Vec<_> = requests.iter().map(|(expr, var)| (expr, var)).collect();
    let local: Vec<_> = integrate_batch(&ordered, &local_options)
        .into_iter()
        .map(Result::unwrap)
        .collect();
    assert!(matches!(local[2].outcome(), IntegrateOutcome::Unsolved));
    assert!(matches!(local[5].outcome(), IntegrateOutcome::Partial(_)));
    assert!(matches!(local[7].outcome(), IntegrateOutcome::Solved(_)));

    for ranks in [1, 4] {
        let results = run_over_tcp(ranks, |comm| {
            let batch = if comm.rank() == 0 { &requests[..] } else { &[] };
            distributed_integrate_batch(comm, batch, &local_options, &static_two_per_chunk())
                .unwrap()
        });
        let (actual, workers) = results.split_first().unwrap();
        assert!(workers.iter().all(Option::is_none));
        let actual = actual.as_ref().unwrap();
        assert_eq!(actual.len(), local.len());
        for (distributed, local) in actual.iter().zip(&local) {
            assert_eq!(distributed.outcome(), local.outcome());
            assert_eq!(distributed.stop(), local.stop());
        }
    }
}

#[test]
fn missing_root_boundary_fails_on_every_tcp_rank() {
    let system = DifferentialEquationSystem::from_matrix(
        Symbol::new("rho"),
        Symbol::new("eps"),
        vec![vec![RationalFunction::zero()]],
    )
    .unwrap();
    let evaluator = IntegralEvaluator::new(&system, serial_flow_options()).unwrap();
    let errors = run_over_tcp(4, |comm| {
        distributed_flow_evaluate(comm, &evaluator, None, &[], &static_two_per_chunk())
            .unwrap_err()
            .to_string()
    });
    assert!(
        errors
            .iter()
            .all(|error| error.contains("missing flow boundary seed"))
    );
}

#[test]
fn worker_flow_error_is_reported_on_every_tcp_rank() {
    let rho = Symbol::new("rho");
    let coefficient = RationalFunction::one()
        .div(&RationalFunction::variable(rho.clone()))
        .unwrap();
    let system =
        DifferentialEquationSystem::from_matrix(rho, Symbol::new("eps"), vec![vec![coefficient]])
            .unwrap();
    let evaluator = IntegralEvaluator::new(&system, serial_flow_options()).unwrap();
    let seed = BoundarySeed::new(1.0.into(), vec![series(0, &[1.0, 0.0])]);
    let destinations = [2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 7.0, 8.0].map(Complex64::from);
    let errors = run_over_tcp(4, |comm| {
        let (seed, points) = if comm.rank() == 0 {
            (Some(&seed), &destinations[..])
        } else {
            (None, &[][..])
        };
        distributed_flow_evaluate(comm, &evaluator, seed, points, &static_two_per_chunk())
            .unwrap_err()
            .to_string()
    });
    assert!(errors.iter().all(|error| error == &errors[0]));
    assert!(errors[0].contains("regular transport cannot start or finish at a connection pole"));
}

fn certify_tcp_flow(
    system: &DifferentialEquationSystem,
    seed: BoundarySeed,
    destinations: &[Complex64],
) -> Vec<FlowEvaluation> {
    let options = serial_flow_options();
    let local = IntegralEvaluator::new(system, options)
        .unwrap()
        .evaluate_many(&seed, destinations)
        .unwrap();
    let mut cache = BoundaryCache::new();
    assert!(cache.insert("physical boundary", seed).is_none());
    for ranks in [1, 4] {
        let results = run_over_tcp(ranks, |comm| {
            let (seed, points) = if comm.rank() == 0 {
                (cache.get("physical boundary"), destinations)
            } else {
                (None, &[][..])
            };
            let evaluator = IntegralEvaluator::new(
                system,
                EvaluationOptions {
                    threads: 2,
                    ..options
                },
            )
            .unwrap();
            distributed_flow_evaluate(comm, &evaluator, seed, points, &static_two_per_chunk())
                .unwrap()
        });
        let (actual, workers) = results.split_first().unwrap();
        assert!(workers.iter().all(Option::is_none));
        assert_flow_bits(actual.as_ref().unwrap(), &local);
    }
    local
}

fn assert_flow_bits(actual: &[FlowEvaluation], expected: &[FlowEvaluation]) {
    assert_eq!(actual, expected);
    for ((actual_values, actual_errors), (expected_values, expected_errors)) in
        actual.iter().zip(expected)
    {
        for (actual, expected) in actual_values.iter().zip(expected_values) {
            for (actual, expected) in actual.coefficients().iter().zip(expected.coefficients()) {
                assert_eq!(actual.re.to_bits(), expected.re.to_bits());
                assert_eq!(actual.im.to_bits(), expected.im.to_bits());
            }
        }
        for (actual, expected) in actual_errors.iter().zip(expected_errors) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
}

fn run_over_tcp<T: Send>(ranks: usize, run: impl Fn(&TcpCommunicator) -> T + Sync) -> Vec<T> {
    let listeners: Vec<_> = (0..ranks)
        .map(|_| TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap())
        .collect();
    let addresses: Vec<_> = listeners
        .iter()
        .map(|listener| listener.local_addr().unwrap())
        .collect();
    std::thread::scope(|scope| {
        listeners
            .into_iter()
            .enumerate()
            .map(|(rank, listener)| {
                let config = TcpClusterConfig::new(rank, addresses.clone()).unwrap();
                let run = &run;
                scope.spawn(move || {
                    let comm = TcpCommunicator::connect_with_listener(config, listener).unwrap();
                    run(&comm)
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect()
    })
}

fn static_two_per_chunk() -> ScheduleOptions {
    ScheduleOptions::new(ScheduleMode::Static, NonZeroUsize::new(2).unwrap())
}

fn serial_flow_options() -> EvaluationOptions {
    EvaluationOptions {
        threads: 1,
        ..EvaluationOptions::default()
    }
}

fn series(min_power: i32, coefficients: &[f64]) -> LaurentSeries {
    LaurentSeries::new(
        min_power,
        coefficients.iter().copied().map(Into::into).collect(),
    )
    .unwrap()
}

fn sunrise_reference(rho: f64) -> [f64; 3] {
    // -rho^(1-2 ε) Γ(-1+2 ε) Γ(1-ε)^3 / Γ(3-3 ε).
    let leading = rho / 4.0;
    let log_linear = 6.5 - 2.0 * (EULER_GAMMA + rho.ln());
    let log_quadratic = 61.0 / 8.0 - PI * PI / 6.0;
    [
        leading,
        leading * log_linear,
        leading * (log_quadratic + 0.5 * log_linear * log_linear),
    ]
}
