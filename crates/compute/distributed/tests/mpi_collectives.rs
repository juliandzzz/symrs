#![cfg(feature = "mpi")]

use mpi::environment::Threading;
use symrs_distributed::{
    transport::{CommError, Communicator, MpiCommunicator},
    wire::MAX_PAYLOAD,
};

/// Run this test binary under `mpirun -np 1` and `mpirun -np 3`.
#[test]
fn mpi_collectives_are_rank_ordered_and_reusable() {
    let (universe, provided) = mpi::initialize_with_threading(Threading::Funneled).unwrap();
    assert!(provided >= Threading::Funneled);
    let comm = MpiCommunicator::world(&universe);

    check_rounds(&comm);
    check_argument_errors(&comm);
    check_oversized_parts(&comm);
    check_rounds(&comm);
}

fn check_rounds(comm: &MpiCommunicator<'_>) {
    let rank = comm.rank();
    let size = comm.size();
    for round in 0..3 {
        let root = size - 1 - round % size;
        let expected = payload(round, root, root);
        let mut broadcast = if rank == root {
            expected.clone()
        } else {
            vec![0xAA; 3]
        };
        comm.broadcast_bytes(root, &mut broadcast).unwrap();
        assert_eq!(broadcast, expected);

        let local = payload(round, rank, root);
        let by_source: Vec<_> = (0..size).map(|src| payload(round, src, root)).collect();
        let gathered = comm.gather_bytes(root, &local).unwrap();
        assert_eq!(gathered.as_ref(), (rank == root).then_some(&by_source));
        assert_eq!(comm.allgather_bytes(&local).unwrap(), by_source);

        let scattered: Vec<_> = if rank == root {
            (0..size).map(|dest| payload(round, root, dest)).collect()
        } else {
            vec![vec![0xBB]; size + 1]
        };
        assert_eq!(
            comm.scatter_bytes(root, &scattered).unwrap(),
            payload(round, root, rank)
        );

        let outgoing: Vec<_> = (0..size).map(|dest| payload(round, rank, dest)).collect();
        let incoming: Vec<_> = (0..size).map(|src| payload(round, src, rank)).collect();
        assert_eq!(comm.alltoall_bytes(&outgoing).unwrap(), incoming);

        assert!(comm.allreduce_f64_sum(&[]).unwrap().is_empty());
        let value = rank as f64 + 1.0;
        let expected_sum = size as f64 * (size as f64 + 1.0) / 2.0;
        assert_eq!(
            comm.allreduce_f64_sum(&[value, -2.0 * value]).unwrap(),
            [expected_sum, -2.0 * expected_sum]
        );
        comm.barrier().unwrap();
    }
}

fn check_argument_errors(comm: &MpiCommunicator<'_>) {
    let rank = comm.rank();
    let size = comm.size();
    let root = size - 1;

    let invalid_root = |error| matches!(error, CommError::InvalidRank { rank: usize::MAX, size: actual } if actual == size);
    assert!(invalid_root(
        comm.broadcast_bytes(usize::MAX, &mut Vec::new())
            .unwrap_err()
    ));
    assert!(invalid_root(
        comm.gather_bytes(usize::MAX, &[]).unwrap_err()
    ));
    assert!(invalid_root(
        comm.scatter_bytes(usize::MAX, &[]).unwrap_err()
    ));

    assert!(matches!(
        comm.scatter_bytes(root, &[]),
        Err(CommError::CollectiveCountMismatch { rank, expected, actual: 0 })
            if rank == root && expected == size
    ));

    let width = if rank == 0 {
        0
    } else if rank == root {
        size + 1
    } else {
        size
    };
    assert!(matches!(
        comm.alltoall_bytes(&vec![Vec::new(); width]),
        Err(CommError::CollectiveCountMismatch { rank: 0, expected, actual: 0 })
            if expected == size
    ));

    if size > 1 {
        let root_error = |error| matches!(error, CommError::Protocol(message) if message == format!("collective roots differ: 0 and {root}"));
        assert!(root_error(
            comm.broadcast_bytes(rank, &mut Vec::new()).unwrap_err()
        ));
        assert!(root_error(comm.gather_bytes(rank, &[]).unwrap_err()));
        assert!(root_error(comm.scatter_bytes(rank, &[]).unwrap_err()));

        let local = if rank == 0 { &[][..] } else { &[0.0, 0.0][..] };
        assert!(matches!(
            comm.allreduce_f64_sum(local),
            Err(CommError::ReductionLengthMismatch {
                rank: 1,
                expected: 0,
                actual: 2
            })
        ));
    }
}

fn check_oversized_parts(comm: &MpiCommunicator<'_>) {
    let size = comm.size();
    let root = size - 1;
    let length = MAX_PAYLOAD + 1024;
    let mut payload = if comm.rank() == root {
        vec![0xCC; length]
    } else {
        Vec::new()
    };
    let oversized =
        |error| matches!(error, CommError::PayloadTooLarge { actual } if actual == length);
    assert!(oversized(
        comm.broadcast_bytes(root, &mut payload).unwrap_err()
    ));
    assert!(oversized(comm.gather_bytes(0, &payload).unwrap_err()));
    assert!(oversized(comm.allgather_bytes(&payload).unwrap_err()));

    let mut values = vec![Vec::new(); size];
    if comm.rank() == root {
        values[0] = payload;
    }
    assert!(oversized(comm.scatter_bytes(root, &values).unwrap_err()));
    assert!(oversized(comm.alltoall_bytes(&values).unwrap_err()));
}

fn payload(round: usize, source: usize, dest: usize) -> Vec<u8> {
    let length = if round == 0 {
        0
    } else {
        match (round + source + dest) % 3 {
            0 => 0,
            1 => 23 + source,
            _ => 512 * 1024 + source + dest,
        }
    };
    vec![(round * 67 + source * 19 + dest * 13) as u8; length]
}
