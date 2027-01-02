#![cfg(feature = "mpi")]

mod compact_gcd;
mod reconstruction;

use std::num::NonZeroUsize;

use mpi::environment::Threading;
use symrs_distributed::scheduler::{ScheduleMode, ScheduleOptions};
use symrs_distributed::transport::MpiCommunicator;

/// Run under `mpirun -np 2` to exercise cross-process pair and prime dispatch.
#[test]
fn compact_batches_and_prime_lifts_cross_mpi_ranks() {
    let (universe, provided) = mpi::initialize_with_threading(Threading::Funneled).unwrap();
    assert!(provided >= Threading::Funneled);
    let comm = MpiCommunicator::world(&universe);
    for mode in [ScheduleMode::Static, ScheduleMode::Dynamic] {
        let options = ScheduleOptions::new(mode, NonZeroUsize::new(2).unwrap())
            .with_rayon_threshold(NonZeroUsize::new(2).unwrap());
        compact_gcd::check_workloads(&comm, &options);
        reconstruction::check_blackbox(&comm, &options, 3, 5);
        reconstruction::check_sparse(&comm, &options, 6);
    }
}
