//! Byte collectives over local, TCP, and synchronous point-to-point transports.

use std::{
    cell::Cell,
    net::TcpListener,
    sync::mpsc::{self, Receiver, SyncSender},
    thread,
    time::Duration,
};

use symrs_distributed::{
    CommError, Communicator, LocalCluster, TcpClusterConfig, TcpCommunicator,
    wire::{MAX_PAYLOAD, encode_frame},
};

#[test]
fn local_collectives_preserve_rank_order_for_every_root() {
    for size in [1, 3, 5, 8] {
        LocalCluster::run(size, |comm| exercise(comm, false));
    }
}

#[test]
fn gather_and_scatter_accept_an_aggregate_larger_than_one_frame() {
    LocalCluster::run(3, |comm| {
        let len = if comm.rank() == 1 {
            0
        } else {
            MAX_PAYLOAD / 2 + 32
        };
        let local = vec![comm.rank() as u8; len];
        let gathered = comm.gather_bytes(1, &local).unwrap();
        drop(local);
        let received = comm
            .scatter_bytes(1, gathered.as_deref().unwrap_or(&[]))
            .unwrap();
        assert_eq!(received.len(), len);
        assert!(received.iter().all(|&byte| byte == comm.rank() as u8));
    });
}

#[test]
fn tcp_collectives_reuse_an_odd_topology_with_large_uneven_payloads() {
    let listeners: Vec<_> = (0..5)
        .map(|_| TcpListener::bind("127.0.0.1:0").unwrap())
        .collect();
    let addresses: Vec<_> = listeners.iter().map(|l| l.local_addr().unwrap()).collect();
    thread::scope(|scope| {
        for (rank, listener) in listeners.into_iter().enumerate() {
            let config = TcpClusterConfig::new(rank, addresses.clone()).unwrap();
            scope.spawn(move || {
                let comm = TcpCommunicator::connect_with_listener(config, listener).unwrap();
                check_width_errors(&comm);
                exercise(&comm, true);
            });
        }
    });
}

#[test]
fn blocking_sends_make_progress_on_odd_and_even_topologies() {
    for size in [1, 4, 7] {
        rendezvous(size, None, |comm| {
            let root = size - 1;
            let mut payload = vec![2];
            comm.broadcast_bytes(root, &mut payload).unwrap();
            let depth = (size - 1).next_power_of_two().trailing_zeros() as usize;
            assert!(comm.broadcast_depth.get() <= depth);
            if comm.rank() == root {
                assert!(comm.sends.get() <= 2 * depth);
            }
            exercise(comm, false);
        });
    }
}

#[test]
fn every_rank_reports_the_same_input_error_and_can_continue() {
    LocalCluster::run(5, |comm| {
        let rank = comm.rank();
        let root = 3;
        let too_large = encode_frame(0, &[]).unwrap().len() + MAX_PAYLOAD + 1;
        let mut local = vec![0; if rank == root { too_large } else { 0 }];
        let oversized = |result: Result<(), CommError>| {
            assert!(
                matches!(result, Err(CommError::PayloadTooLarge { actual }) if actual == too_large)
            );
        };
        oversized(comm.broadcast_bytes(root, &mut local));
        oversized(comm.gather_bytes(4, &local).map(|_| ()));
        oversized(comm.allgather_bytes(&local).map(|_| ()));
        let mut values = vec![Vec::new(); comm.size()];
        values[2] = local;
        oversized(comm.scatter_bytes(root, &values).map(|_| ()));
        oversized(comm.alltoall_bytes(&values).map(|_| ()));

        // The count mismatch at rank 1 wins over an oversized payload at rank 3.
        if rank == 1 {
            values.pop();
        }
        assert!(matches!(
            comm.alltoall_bytes(&values),
            Err(CommError::CollectiveCountMismatch {
                rank: 1,
                expected: 5,
                actual: 4
            })
        ));
        check_width_errors(comm);
        assert!(matches!(
            comm.scatter_bytes(comm.size(), &[]),
            Err(CommError::InvalidRank { rank: 5, size: 5 })
        ));
        let len = match rank {
            0 | 1 | 3 => 1,
            2 => 2,
            _ => 0,
        };
        assert!(matches!(
            comm.allreduce_f64_sum(&vec![0.0; len]),
            Err(CommError::ReductionLengthMismatch {
                rank: 2,
                expected: 1,
                actual: 2
            })
        ));
        exercise(comm, false);
    });
}

#[test]
fn floating_point_sum_uses_tree_grouping() {
    LocalCluster::run(5, |comm| {
        let input = [1e20, 1.0, -1e20, 1.0, 2.0][comm.rank()];
        assert_eq!(comm.allreduce_f64_sum(&[input]).unwrap(), vec![2.0]);
    });
}

#[test]
fn malformed_reduction_data_agrees_in_both_tree_directions() {
    for malformed in [(4, 0), (0, 4)] {
        rendezvous(5, Some(malformed), |comm| {
            assert!(matches!(
                comm.allreduce_f64_sum(&[1.0; 5]),
                Err(CommError::Protocol(message)) if message == "invalid reduction payload length"
            ));
            assert_eq!(comm.allreduce_f64_sum(&[1.0; 5]).unwrap(), vec![5.0; 5]);
        });
    }
}

fn exercise(comm: &dyn Communicator, large: bool) {
    let (rank, size) = (comm.rank(), comm.size());
    for root in (0..size).rev() {
        let expected = payload(root, 0, large);
        let mut data = if rank == root {
            expected.clone()
        } else {
            vec![255]
        };
        comm.broadcast_bytes(root, &mut data).unwrap();
        assert_eq!(data, expected);

        let outgoing: Vec<_> = if rank == root {
            (0..size).map(|dest| payload(root, dest, large)).collect()
        } else {
            vec![vec![255]] // Non-root arguments are ignored.
        };
        let local = comm.scatter_bytes(root, &outgoing).unwrap();
        assert_eq!(local, payload(root, rank, large));
        let gathered = comm.gather_bytes(root, &local).unwrap();
        assert_eq!(gathered, (rank == root).then_some(outgoing));
    }

    for epoch in 0..3 {
        let outgoing: Vec<_> = (0..size)
            .map(|dest| payload(rank + epoch, dest, large))
            .collect();
        let expected: Vec<_> = (0..size)
            .map(|src| payload(src + epoch, rank, large))
            .collect();
        assert_eq!(comm.alltoall_bytes(&outgoing).unwrap(), expected);
        let expected: Vec<_> = (0..size)
            .map(|src| payload(src + epoch, 0, large))
            .collect();
        assert_eq!(comm.allgather_bytes(&outgoing[0]).unwrap(), expected);
        assert_eq!(comm.allreduce_f64_sum(&[1.0]).unwrap(), vec![size as f64]);
        assert!(comm.allreduce_f64_sum(&[]).unwrap().is_empty());
        comm.barrier().unwrap();
    }
}

fn check_width_errors(comm: &dyn Communicator) {
    let size = comm.size();
    assert!(matches!(
        comm.scatter_bytes(size - 1, &[]),
        Err(CommError::CollectiveCountMismatch { rank, expected, actual: 0 })
            if rank == size - 1 && expected == size
    ));
    let rank = comm.rank();
    let values = vec![Vec::new(); if rank >= 2 { rank - 2 } else { size }];
    assert!(matches!(
        comm.alltoall_bytes(&values),
        Err(CommError::CollectiveCountMismatch { rank: 2, expected, actual: 0 }) if expected == size
    ));
}

fn payload(source: usize, dest: usize, large: bool) -> Vec<u8> {
    let len = if large && source == 1 && dest.is_multiple_of(2) {
        4 * 1024 * 1024
    } else {
        (11 * source + 7 * dest) % 17
    };
    vec![(11 * source + dest) as u8; len]
}

type Message = (u32, Vec<u8>, Option<usize>);

struct Rendezvous<'a> {
    rank: usize,
    outgoing: &'a [SyncSender<Message>],
    incoming: Vec<Receiver<Message>>,
    sends: Cell<usize>,
    broadcast_depth: Cell<usize>,
    truncate: Cell<Option<usize>>,
}

impl Communicator for Rendezvous<'_> {
    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.outgoing.len()
    }

    fn send_bytes(&self, dest: usize, tag: u32, bytes: &[u8]) -> Result<(), CommError> {
        self.sends.set(self.sends.get() + 1);
        let mut body = bytes.to_vec();
        if self.truncate.get() == Some(dest) && body.len() == 5 * size_of::<f64>() {
            self.truncate.set(None);
            body.pop();
        }
        // The broadcast marker tracks sequential sends on each critical path.
        let depth = (bytes == [2]).then(|| {
            let depth = self.broadcast_depth.get() + 1;
            self.broadcast_depth.set(depth);
            depth
        });
        self.outgoing[dest].send((tag, body, depth)).unwrap();
        Ok(())
    }

    fn recv_bytes(
        &self,
        source: Option<usize>,
        tag: Option<u32>,
    ) -> Result<(usize, u32, Vec<u8>), CommError> {
        let source = source.unwrap();
        let (actual, bytes, depth) = self.incoming[source]
            .recv_timeout(Duration::from_secs(10))
            .expect("a blocked collective receive did not make progress");
        if let Some(depth) = depth {
            self.broadcast_depth.set(depth);
        }
        assert_eq!(tag, Some(actual));
        Ok((source, actual, bytes))
    }
}

fn rendezvous(
    size: usize,
    malformed: Option<(usize, usize)>,
    run: impl Fn(&Rendezvous<'_>) + Sync,
) {
    let mut incoming = (0..size).map(|_| Vec::new()).collect::<Vec<_>>();
    let outgoing = (0..size)
        .map(|_| {
            incoming
                .iter_mut()
                .map(|inbox| {
                    let (send, receive) = mpsc::sync_channel(0);
                    inbox.push(receive);
                    send
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    thread::scope(|scope| {
        for (rank, incoming) in incoming.into_iter().enumerate() {
            let run = &run;
            let comm = Rendezvous {
                rank,
                outgoing: &outgoing[rank],
                incoming,
                sends: Cell::new(0),
                broadcast_depth: Cell::new(0),
                truncate: Cell::new(
                    malformed
                        .filter(|(src, _)| *src == rank)
                        .map(|(_, dest)| dest),
                ),
            };
            scope.spawn(move || run(&comm));
        }
    });
}
