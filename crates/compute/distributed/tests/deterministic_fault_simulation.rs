use std::cell::Cell;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use symrs_core::{Expr, Symbol};
use symrs_distributed::scheduler::{ScheduleMode, ScheduleOptions};
use symrs_distributed::workloads::symbolic::distributed_diff_batch;
use symrs_distributed::workloads::vegas::{DistributedVegasConfig, distributed_vegas_integrate};
use symrs_distributed::{CheckpointStore, CommError, Communicator, LocalCluster};

static TEMP_ID: AtomicU64 = AtomicU64::new(0);

fn temp_checkpoint(tag: &str) -> CheckpointStore {
    let id = TEMP_ID.fetch_add(1, Ordering::Relaxed);
    CheckpointStore::new(
        std::env::temp_dir().join(format!("symrs-dst-{tag}-{}-{id}", std::process::id(),)),
    )
}

/// Deterministic in-process transport wrapper for fault injection and schedule perturbation.
struct SimCommunicator<'a> {
    inner: &'a dyn Communicator,
    seed: u64,
    sends: Cell<usize>,
    recvs: Cell<usize>,
    fail_send_on_rank: Option<(usize, usize)>,
}

impl<'a> SimCommunicator<'a> {
    fn new(
        inner: &'a dyn Communicator,
        seed: u64,
        fail_send_on_rank: Option<(usize, usize)>,
    ) -> Self {
        Self {
            inner,
            seed,
            sends: Cell::new(0),
            recvs: Cell::new(0),
            fail_send_on_rank,
        }
    }

    fn maybe_yield(&self, op: u64, seq: usize) {
        let mix = self.seed.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ ((self.inner.rank() as u64) << 32)
            ^ (op << 24)
            ^ (seq as u64);
        if mix.wrapping_mul(0xbf58_476d_1ce4_e5b9) & 1 == 1 {
            thread::yield_now();
        }
    }
}

impl Communicator for SimCommunicator<'_> {
    fn rank(&self) -> usize {
        self.inner.rank()
    }

    fn size(&self) -> usize {
        self.inner.size()
    }

    fn send_bytes(&self, dest: usize, tag: u32, payload: &[u8]) -> Result<(), CommError> {
        let seq = self.sends.get();
        self.sends.set(seq + 1);
        if self.fail_send_on_rank == Some((self.rank(), seq)) {
            return Err(CommError::PeerClosed {
                rank: dest,
                cause: None,
            });
        }
        self.maybe_yield(1, seq);
        self.inner.send_bytes(dest, tag, payload)
    }

    fn recv_bytes(
        &self,
        source: Option<usize>,
        tag: Option<u32>,
    ) -> Result<(usize, u32, Vec<u8>), CommError> {
        let seq = self.recvs.get();
        self.recvs.set(seq + 1);
        self.maybe_yield(2, seq);
        self.inner.recv_bytes(source, tag)
    }
}

fn sample_expressions(count: usize) -> Vec<Expr> {
    let x = Expr::symbol("x");
    (1..=count)
        .map(|k| {
            Expr::mul([
                Expr::integer(k as i64),
                Expr::pow(x.clone(), k as i64).unwrap(),
            ])
        })
        .collect()
}

#[test]
fn deterministic_schedule_perturbation_preserves_exact_order() {
    let expressions = sample_expressions(24);
    let x = Symbol::new("x");
    let expected: Vec<Expr> = expressions
        .iter()
        .map(|expr| symrs::diff(expr, &x).unwrap())
        .collect();

    for mode in [ScheduleMode::Static, ScheduleMode::Dynamic] {
        let schedule = ScheduleOptions::new(mode, NonZeroUsize::new(3).unwrap())
            .with_rayon_threshold(NonZeroUsize::new(2).unwrap());
        for seed in [7_u64, 42, 1337] {
            let outputs = LocalCluster::run(4, |comm| {
                let sim = SimCommunicator::new(comm, seed, None);
                let root_inputs = if sim.rank() == 0 {
                    &expressions[..]
                } else {
                    &[]
                };
                distributed_diff_batch(&sim, root_inputs, &x, &schedule).unwrap()
            });
            assert_eq!(outputs[0].as_ref().unwrap(), &expected);
            assert!(outputs[1..].iter().all(Option::is_none));
        }
    }
}

#[test]
fn mid_flight_peer_failure_terminates_all_ranks_without_deadlock() {
    let expressions = sample_expressions(16);
    let x = Symbol::new("x");
    for mode in [ScheduleMode::Static, ScheduleMode::Dynamic] {
        let schedule = ScheduleOptions::new(mode, NonZeroUsize::new(2).unwrap());
        let outcomes = LocalCluster::run(4, |comm| {
            // Inject a transport failure on rank 2's very first send.
            let sim = SimCommunicator::new(comm, 99, Some((2, 0)));
            let root_inputs = if sim.rank() == 0 {
                &expressions[..]
            } else {
                &[]
            };
            distributed_diff_batch(&sim, root_inputs, &x, &schedule)
        });
        assert!(
            outcomes[0].is_err(),
            "root rank must observe peer failure in {mode:?}"
        );
        assert!(
            outcomes[2].is_err(),
            "faulted rank must return error in {mode:?}"
        );
    }
}

#[test]
fn vegas_checkpoint_survives_mid_run_fault_and_resumes_bit_exactly() {
    let config = |iterations| DistributedVegasConfig::new(3, 16, iterations, 4_099, 1.5, 321);
    let integrand = |x: &[f64]| (-x[0] - x[1] - x[2]).exp();
    let checkpoint = temp_checkpoint("vegas-fault");

    let full = LocalCluster::run(4, |comm| {
        let cfg = config(5);
        distributed_vegas_integrate(comm, (comm.rank() == 0).then_some(&cfg), integrand, None)
            .unwrap()
    })
    .into_iter()
    .next()
    .unwrap();

    // Persist 2 completed iterations cleanly.
    let _ = LocalCluster::run(4, |comm| {
        let cfg = config(2);
        let root = comm.rank() == 0;
        distributed_vegas_integrate(
            comm,
            root.then_some(&cfg),
            integrand,
            root.then_some(&checkpoint),
        )
        .unwrap()
    });

    // Inject a mid-flight failure during a resumed run; checkpoint must remain valid.
    let faulted = LocalCluster::run(4, |comm| {
        let sim = SimCommunicator::new(comm, 17, Some((2, 1)));
        let cfg = config(5);
        let root = sim.rank() == 0;
        distributed_vegas_integrate(
            &sim,
            root.then_some(&cfg),
            integrand,
            root.then_some(&checkpoint),
        )
    });
    assert!(faulted.iter().any(Result::is_err));

    // Recover from the intact checkpoint on a healthy cluster and verify exact match.
    let resumed = LocalCluster::run(4, |comm| {
        let cfg = config(5);
        let root = comm.rank() == 0;
        distributed_vegas_integrate(
            comm,
            root.then_some(&cfg),
            integrand,
            root.then_some(&checkpoint),
        )
        .unwrap()
    })
    .into_iter()
    .next()
    .unwrap();
    assert_eq!(resumed, full);
    checkpoint.remove().unwrap();
}
