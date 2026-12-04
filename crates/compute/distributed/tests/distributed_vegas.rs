use std::time::{SystemTime, UNIX_EPOCH};

use symrs::math::VegasResult;
use symrs_distributed::workloads::vegas::{DistributedVegasConfig, distributed_vegas_integrate};
use symrs_distributed::{CheckpointStore, Communicator, LocalCluster};

#[test]
fn one_and_four_ranks_integrate_a_two_dimensional_polynomial() {
    let exact = 5.0 / 3.0;
    let config = DistributedVegasConfig::new(2, 32, 5, 16_387, 1.5, 456);
    let integrand = |x: &[f64]| (1.0 + x[0].powi(2)) * (1.0 + x[1].powi(3));
    let one = run(1, &config, integrand, None);
    let four = run(4, &config, integrand, None);
    assert_analytic(&one, &four, exact, 5 * 16_387);
}

#[test]
fn one_and_four_ranks_integrate_and_adapt_to_a_four_dimensional_exponential() {
    let config = DistributedVegasConfig::new(4, 32, 6, 16_387, 1.5, 788);
    let exact = ((1.0 - (-3.0_f64).exp()) / 3.0).powi(4);
    let one = run(1, &config, exponential, None);
    let four = run(4, &config, exponential, None);
    assert_analytic(&one, &four, exact, 6 * 16_387);
    for result in [one, four] {
        assert!(result.iterations.last().unwrap().err < result.iterations[0].err * 0.6);
    }
}

#[test]
fn checkpoint_resume_exactly_matches_an_uninterrupted_run() {
    let config = |iterations| DistributedVegasConfig::new(4, 16, iterations, 6_147, 1.5, 123);
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let checkpoint = CheckpointStore::new(std::env::temp_dir().join(format!(
        "symrs-distributed-vegas-{}-{nonce}",
        std::process::id(),
    )));
    let full = run(4, &config(5), exponential, None);
    let prefix = run(4, &config(2), exponential, Some(&checkpoint));
    assert_eq!(prefix.iterations, full.iterations[..2]);
    let resumed = run(4, &config(5), exponential, Some(&checkpoint));
    assert_eq!(resumed, full);
    assert_eq!(run(4, &config(5), exponential, Some(&checkpoint)), full);
    for result in LocalCluster::run(2, |comm| {
        let config = config(6);
        let root = comm.rank() == 0;
        distributed_vegas_integrate(
            comm,
            root.then_some(&config),
            exponential,
            root.then_some(&checkpoint),
        )
    }) {
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("rank count does not match")
        );
    }
    checkpoint.remove().unwrap();
}

#[test]
fn an_invalid_integrand_on_one_rank_fails_collectively() {
    let config = DistributedVegasConfig::new(2, 16, 1, 4, 1.5, 45);
    for result in LocalCluster::run(4, |comm| {
        let rank = comm.rank();
        distributed_vegas_integrate(
            comm,
            (rank == 0).then_some(&config),
            move |_| {
                if rank == 2 { f64::NAN } else { 1.0 }
            },
            None,
        )
    }) {
        let message = result.unwrap_err().to_string();
        assert!(
            message.contains("rank 2") && message.contains("not finite"),
            "{message}"
        );
    }
}

#[test]
fn empty_rank_assignments_do_not_distort_constant_integrals() {
    let config = DistributedVegasConfig::new(2, 16, 2, 2, 0.0, 45);
    let result = run(4, &config, |_| 3.0, None);
    assert_eq!(result.evaluations, 4);
    assert_eq!(result.avg, 3.0);
    assert_eq!(result.err, 0.0);
}

fn exponential(x: &[f64]) -> f64 {
    (-3.0 * x.iter().sum::<f64>()).exp()
}

fn run(
    ranks: usize,
    config: &DistributedVegasConfig,
    integrand: impl Fn(&[f64]) -> f64 + Sync,
    checkpoint: Option<&CheckpointStore>,
) -> VegasResult {
    let mut results = LocalCluster::run(ranks, |comm| {
        let root = comm.rank() == 0;
        distributed_vegas_integrate(
            comm,
            root.then_some(config),
            &integrand,
            checkpoint.filter(|_| root),
        )
    })
    .into_iter();
    let root = results.next().unwrap().unwrap().unwrap();
    assert!(results.all(|result| result.unwrap().is_none()));
    root
}

fn assert_analytic(one: &VegasResult, four: &VegasResult, exact: f64, evaluations: usize) {
    for result in [one, four] {
        assert_eq!(result.evaluations, evaluations);
        assert!(result.err > 0.0 && result.err.is_finite(), "{result:?}");
        assert!(
            (result.avg - exact).abs() <= 6.0 * result.err,
            "exact {exact}, got {result:?}"
        );
    }
    assert!((one.avg - four.avg).abs() <= 6.0 * one.err.hypot(four.err));
}
