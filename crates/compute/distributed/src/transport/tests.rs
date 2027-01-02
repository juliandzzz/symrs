use std::{net::TcpListener, thread};

use super::{CommError, Communicator, LocalCluster, TcpClusterConfig, TcpCommunicator};

#[test]
fn local_clusters_make_progress_inside_saturated_rayon_pools() {
    for workers in [1, 2] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.broadcast(|_| {
            let caller = thread::current().id();
            LocalCluster::run(1, |comm| {
                assert_eq!(thread::current().id(), caller);
                check_nested_map(comm, caller);
            });
            for ranks in [2, 3] {
                LocalCluster::run(ranks, |comm| {
                    let rank_thread = thread::current().id();
                    check_nested_map(comm, rank_thread);
                    LocalCluster::run(1, |child| check_nested_map(child, rank_thread));
                    if comm.rank() == 0 {
                        LocalCluster::run(2, |child| {
                            check_nested_map(child, thread::current().id())
                        });
                    }
                });
            }
        });
    }
}

fn check_nested_map(comm: &dyn Communicator, rank_thread: thread::ThreadId) {
    use crate::scheduler::{ScheduleMode, ScheduleOptions, distributed_rayon_map};
    use crate::wire::codecs::f64_codec;

    let on_worker = rayon::current_thread_index().is_some();
    let points = [3.0; 96];
    for mode in [ScheduleMode::Static, ScheduleMode::Dynamic] {
        let output = distributed_rayon_map(
            comm,
            if comm.rank() == 0 { &points } else { &[] },
            f64_codec(),
            |point| {
                if !on_worker {
                    assert_eq!(thread::current().id(), rank_thread);
                }
                Ok(point * point)
            },
            f64_codec(),
            &ScheduleOptions::new(mode, std::num::NonZeroUsize::new(32).unwrap()),
        )
        .unwrap();
        assert_eq!(output, (comm.rank() == 0).then(|| vec![9.0; points.len()]));
    }
}

#[test]
fn global_worker_can_run_nested_reductions_and_vegas() {
    use crate::scheduler::{Reduction, ScheduleOptions, distributed_map_reduce};
    use crate::wire::codecs::f64_codec;
    use crate::workloads::vegas::{DistributedVegasConfig, distributed_vegas_integrate};

    let (done, receiver) = std::sync::mpsc::channel();
    let worker = thread::spawn(move || {
        let (results, ()) = rayon::join(
            || {
                LocalCluster::run(2, |comm| {
                    let rank_thread = thread::current().id();
                    check_nested_map(comm, rank_thread);
                    let root = comm.rank() == 0;
                    let sum = distributed_map_reduce(
                        comm,
                        if root { &[1.0; 32] } else { &[] },
                        f64_codec(),
                        |&item| {
                            assert_eq!(thread::current().id(), rank_thread);
                            Ok(item)
                        },
                        Reduction::new(f64_codec(), || 0.0, |a, b| Ok(a + b)),
                        &ScheduleOptions::default(),
                    )
                    .unwrap();
                    let config = DistributedVegasConfig::new(1, 8, 1, 2048, 0.5, 17);
                    let integral = distributed_vegas_integrate(
                        comm,
                        root.then_some(&config),
                        |x| {
                            assert_eq!(thread::current().id(), rank_thread);
                            x[0]
                        },
                        None,
                    )
                    .unwrap();
                    (sum, integral.is_some())
                })
            },
            || (),
        );
        done.send(results).unwrap();
    });
    let results = receiver
        .recv_timeout(std::time::Duration::from_secs(10))
        .unwrap();
    worker.join().unwrap();
    assert_eq!(results, [(Some(32.0), true), (None, false)]);
}

#[test]
fn local_rank_order_and_collective_mismatch() {
    let ranks = LocalCluster::run(4, |comm| {
        exercise_endpoint(comm);
        comm.rank()
    });
    assert_eq!(ranks, [0, 1, 2, 3]);
}

#[test]
fn local_receive_drains_queued_messages_before_reporting_exit() {
    LocalCluster::run(2, |comm| {
        if comm.rank() == 0 {
            comm.send_bytes(1, 24, b"last message").unwrap();
        } else {
            assert!(matches!(
                comm.recv_bytes(Some(0), Some(25)),
                Err(CommError::PeerClosed { rank: 0, .. })
            ));
            assert_eq!(
                comm.recv_bytes(None, None).unwrap(),
                (0, 24, b"last message".to_vec())
            );
        }
    });
}

#[test]
fn tcp_progress_while_all_ranks_send_and_collect() {
    let listeners: Vec<_> = (0..4)
        .map(|_| TcpListener::bind("127.0.0.1:0").unwrap())
        .collect();
    let addresses: Vec<_> = listeners
        .iter()
        .map(|listener| listener.local_addr().unwrap())
        .collect();
    thread::scope(|scope| {
        for (rank, listener) in listeners.into_iter().enumerate() {
            let config = TcpClusterConfig::new(rank, addresses.clone()).unwrap();
            scope.spawn(move || {
                let comm = TcpCommunicator::connect_with_listener(config, listener).unwrap();
                exercise_endpoint(&comm);
            });
        }
    });
}

fn exercise_endpoint(comm: &dyn Communicator) {
    let rank = comm.rank();
    let size = comm.size();
    let (prev, next) = ((rank + size - 1) % size, (rank + 1) % size);
    let first_tag = 0xefff_0000;
    let second_tag = 0xffff_dfff;
    let loopback_tag = 0xffff_dffe;
    let msg_len = 2 * 1024 * 1024;
    comm.send_bytes(next, first_tag, &vec![rank as u8; msg_len])
        .unwrap();
    comm.send_bytes(next, second_tag, b"second").unwrap();
    comm.send_bytes(rank, loopback_tag, b"").unwrap();
    assert_eq!(
        comm.recv_bytes(Some(rank), None).unwrap(),
        (rank, loopback_tag, Vec::new())
    );
    assert_eq!(
        comm.recv_bytes(Some(prev), Some(second_tag)).unwrap(),
        (prev, second_tag, b"second".to_vec())
    );
    assert_eq!(
        comm.recv_bytes(None, Some(first_tag)).unwrap(),
        (prev, first_tag, vec![prev as u8; msg_len])
    );

    let root = 2;
    let mut broadcast = if rank == root {
        b"broadcast".to_vec()
    } else {
        vec![255]
    };
    comm.broadcast_bytes(root, &mut broadcast).unwrap();
    assert_eq!(broadcast, b"broadcast");
    let expected: Vec<_> = (0..size).map(|id| vec![id as u8; id]).collect();
    let local = &expected[rank];
    assert_eq!(
        comm.gather_bytes(root, local).unwrap(),
        (rank == root).then(|| expected.clone())
    );
    assert_eq!(comm.allgather_bytes(local).unwrap(), expected);

    let input = match rank {
        0 => 32.0,
        1 => -32.0,
        _ => 1.0,
    };
    assert_eq!(
        comm.allreduce_f64_sum(&[input, rank as f64]).unwrap(),
        vec![2.0, 6.0]
    );
    assert!(matches!(
        comm.allreduce_f64_sum(&vec![0.0; if rank == 1 { 2 } else { 1 }]),
        Err(CommError::ReductionLengthMismatch {
            rank: 1,
            expected: 1,
            actual: 2
        })
    ));
    assert_eq!(comm.allreduce_f64_sum(&[]).unwrap(), Vec::<f64>::new());
    comm.barrier().unwrap();
}

#[test]
fn tcp_retry_delay_is_bounded_exponential_with_deterministic_rank_jitter() {
    use super::tcp::retry_delay;
    use std::time::Duration;

    assert_eq!(retry_delay(0, 1, 0), retry_delay(0, 1, 0));
    let first = retry_delay(0, 1, 0);
    assert!(first >= Duration::from_millis(2) && first <= Duration::from_millis(3));
    let capped = retry_delay(20, 3, 2);
    assert!(capped >= Duration::from_millis(100) && capped <= Duration::from_millis(150));
    let spread: std::collections::HashSet<_> =
        (0..16).map(|rank| retry_delay(4, rank, 0)).collect();
    assert!(
        spread.len() > 1,
        "jitter should desynchronize concurrent ranks"
    );
}
