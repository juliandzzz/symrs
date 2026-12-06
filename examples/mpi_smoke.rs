use std::num::NonZeroUsize;

use mpi::environment::Threading;
use rayon::prelude::*;
use symrs_distributed::{
    DistError, Result,
    scheduler::{Codec, ScheduleMode, ScheduleOptions, distributed_map_ordered},
    transport::{CommError, Communicator, MpiCommunicator},
};

fn main() -> Result<()> {
    let (universe, provided) = mpi::initialize_with_threading(Threading::Funneled)
        .expect("MPI must not already be initialized");
    assert!(
        provided >= Threading::Funneled,
        "MPI must support worker threads"
    );
    let comm = MpiCommunicator::world(&universe);
    let size = comm.size();
    let rank = comm.rank();
    assert!(size >= 2, "launch with at least two MPI ranks");

    // Exceed the MPI eager limit and send two logical tags on the same MPI tag.
    const LATE_TAG: u32 = 0x8000_0042;
    const FIRST_TAG: u32 = 0x8000_0000;
    if rank == 0 {
        comm.send_bytes(1, FIRST_TAG, &vec![42; 256 * 1024])?;
        comm.send_bytes(1, LATE_TAG, b"high logical tag")?;
    } else if rank == 1 {
        assert_eq!(
            comm.recv_bytes(Some(0), Some(LATE_TAG))?,
            (0, LATE_TAG, b"high logical tag".to_vec())
        );
        assert_eq!(
            comm.recv_bytes(None, Some(FIRST_TAG))?,
            (0, FIRST_TAG, vec![42; 256 * 1024])
        );
    }
    comm.send_bytes(rank, FIRST_TAG, b"loopback")?;
    assert_eq!(
        comm.recv_bytes(Some(rank), None)?,
        (rank, FIRST_TAG, b"loopback".to_vec())
    );
    comm.barrier()?;

    let root = size - 1;
    let mut broadcast = if rank == root {
        b"broadcast".to_vec()
    } else {
        Vec::new()
    };
    comm.broadcast_bytes(root, &mut broadcast)?;
    assert_eq!(broadcast, b"broadcast");
    let all: Vec<_> = (0..size).map(|id| id.to_le_bytes().to_vec()).collect();
    assert_eq!(
        comm.gather_bytes(root, &rank.to_le_bytes())?,
        (rank == root).then(|| all.clone())
    );
    assert_eq!(comm.allgather_bytes(&rank.to_le_bytes())?, all);
    let value = match rank {
        0 => 32.0,
        1 => -32.0,
        _ => 1.0,
    };
    assert_eq!(comm.allreduce_f64_sum(&[value])?, vec![(size - 2) as f64]);
    assert!(matches!(
        comm.allreduce_f64_sum(&vec![0.0; if rank == 1 { 2 } else { 1 }]),
        Err(CommError::ReductionLengthMismatch {
            rank: 1,
            expected: 1,
            actual: 2
        })
    ));
    comm.barrier()?;
    exercise_scheduler(&comm)?;
    if rank == 0 {
        println!("MPI transport, collectives, and Rayon scheduling passed on {size} ranks");
    }
    Ok(())
}

fn exercise_scheduler(comm: &dyn Communicator) -> Result<()> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .expect("build worker pool");
    let items = if comm.rank() == 0 {
        (0_u64..257).collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let expected = (comm.rank() == 0).then(|| items.iter().map(|x| x * x + 1).collect());
    for mode in [ScheduleMode::Static, ScheduleMode::Dynamic] {
        let options = ScheduleOptions::new(mode, NonZeroUsize::new(23).unwrap());
        let result = distributed_map_ordered(
            comm,
            &items,
            u64_codec(),
            |chunk| Ok(pool.install(|| chunk.par_iter().map(|x| x * x + 1).collect())),
            u64_codec(),
            &options,
        )?;
        assert_eq!(result, expected);
    }
    Ok(())
}

fn u64_codec() -> Codec<u64> {
    Codec::new(
        |value: &u64| Ok(value.to_le_bytes().to_vec()),
        |bytes| {
            let encoded = bytes
                .try_into()
                .map_err(|_| DistError::Workload("invalid u64 payload".into()))?;
            Ok(u64::from_le_bytes(encoded))
        },
    )
}
