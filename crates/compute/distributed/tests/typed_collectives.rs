use std::cell::Cell;

use symrs_distributed::collectives::{
    allgather_values, allreduce_with, alltoall_values, broadcast_value, gather_values, reduce_with,
    scatter_values,
};
use symrs_distributed::wire::{
    Codec, MAX_PAYLOAD,
    codecs::{string_codec, vec_codec},
};
use symrs_distributed::{CommError, Communicator, DistError, LocalCluster, Result};

const TEXT: Codec<String> = string_codec();
const REJECT_ENCODE: Codec<String> = Codec::new(
    |_| Err(DistError::Workload("intentional encode failure".into())),
    |bytes| TEXT.decode(bytes),
);
const REJECT_DECODE: Codec<String> = Codec::new(
    |value| TEXT.encode(value),
    |_| Err(DistError::Workload("intentional decode failure".into())),
);

#[test]
fn cancelled_worker_decode_fails_collectively_and_allows_reuse() {
    LocalCluster::run(3, |comm| {
        let values = vec![1, 2, 3];
        let broadcast = || broadcast_value(comm, 0, Some(&values), &vec_codec::<u64>());
        let token = symrs_core::CancellationToken::new();
        if comm.rank() == 1 {
            token.cancel();
        }
        let result = symrs_core::with_cancellation(&token, broadcast);
        expect_peer(result, 1, &symrs_core::Cancelled::requested().to_string());
        assert_eq!(broadcast().unwrap(), values);
    });
}

#[test]
fn typed_exchanges_preserve_rank_order_and_use_only_root_inputs() {
    LocalCluster::run(5, |comm| {
        let comm: &dyn Communicator = comm;
        let rank = comm.rank();
        let root = 3;
        let labels: Vec<_> = (0..comm.size()).map(|r| "x".repeat(r)).collect();
        let codec = if rank == root { &TEXT } else { &REJECT_ENCODE };
        let local = &labels[rank];
        assert_eq!(
            broadcast_value(comm, root, Some(local), codec).unwrap(),
            labels[root]
        );

        let inputs = if rank == root {
            labels.as_slice()
        } else {
            std::slice::from_ref(local)
        };
        assert_eq!(scatter_values(comm, root, inputs, codec).unwrap(), *local);
        assert_eq!(
            gather_values(comm, root, local, &TEXT).unwrap(),
            (rank == root).then_some(labels.clone()),
        );
        assert_eq!(allgather_values(comm, local, &TEXT).unwrap(), labels);

        let outgoing: Vec<_> = (0..comm.size())
            .map(|dest| format!("{rank}->{dest}"))
            .collect();
        let incoming: Vec<_> = (0..comm.size())
            .map(|src| format!("{src}->{rank}"))
            .collect();
        assert_eq!(alltoall_values(comm, &outgoing, &TEXT).unwrap(), incoming);
    });
}

#[test]
fn typed_validation_errors_agree_and_leave_the_communicator_reusable() {
    LocalCluster::run(5, |comm| {
        let rank = comm.rank();
        let invalid_root = comm.size();
        let local = rank.to_string();
        let values = vec![local.clone(); comm.size()];
        let error = broadcast_value(comm, invalid_root, Some(&local), &TEXT).unwrap_err();
        assert!(
            matches!(error, DistError::Comm(CommError::InvalidRank { rank, size }) if rank == size)
        );
        expect_peer(
            broadcast_value(comm, 3, None, &TEXT),
            3,
            "missing broadcast value at root",
        );
        expect_peer(
            scatter_values(comm, 1, &values[..4], &TEXT),
            1,
            "expected 5 values (one per rank), got 4",
        );
        let outgoing = if matches!(rank, 2 | 4) {
            &values[..3]
        } else {
            &values
        };
        expect_peer(
            alltoall_values(comm, outgoing, &TEXT),
            2,
            "expected 5 values (one per rank), got 3",
        );
        assert_eq!(
            alltoall_values(comm, &values, &TEXT).unwrap(),
            ["0", "1", "2", "3", "4"]
        );
    });
}

#[test]
fn typed_exchanges_agree_on_encoding_and_decoding_failures() {
    LocalCluster::run(5, |comm| {
        let rank = comm.rank();
        let local = rank.to_string();
        let values = vec![local.clone(); comm.size()];
        expect_peer(
            broadcast_value(comm, 3, Some(&local), &REJECT_ENCODE),
            3,
            "intentional encode failure",
        );
        let decode = if rank == 4 { &REJECT_DECODE } else { &TEXT };
        expect_peer(
            scatter_values(comm, 2, &values, decode),
            4,
            "intentional decode failure",
        );
        let encode = if rank == 1 { &REJECT_ENCODE } else { &TEXT };
        expect_peer(
            gather_values(comm, 3, &local, encode),
            1,
            "intentional encode failure",
        );
        expect_peer(
            gather_values(comm, 4, &local, decode),
            4,
            "intentional decode failure",
        );
        expect_peer(
            allgather_values(comm, &local, decode),
            4,
            "intentional decode failure",
        );
        expect_peer(
            alltoall_values(comm, &values, encode),
            1,
            "intentional encode failure",
        );
        expect_peer(
            alltoall_values(comm, &values, decode),
            4,
            "intentional decode failure",
        );
        assert_eq!(broadcast_value(comm, 3, Some(&local), &TEXT).unwrap(), "3");
    });
}

#[test]
fn reductions_are_rank_ordered_for_every_root_without_linear_work_at_any_rank() {
    for size in [1_usize, 2, 3, 5, 6, 9, 13] {
        let expected: String = (0..size).map(|rank| format!("[{rank}]")).collect();
        let max_levels = (usize::BITS - (size - 1).leading_zeros()) as usize;
        let counts = LocalCluster::run(size, |comm| {
            let rank = comm.rank();
            let calls = Cell::new(0);
            let combine = |left, right| {
                calls.set(calls.get() + 1);
                concatenate(left, right)
            };
            let counts: Vec<_> = (0..size)
                .map(|root| {
                    let reduced =
                        reduce_with(comm, root, format!("[{rank}]"), &TEXT, combine).unwrap();
                    assert_eq!(reduced.as_ref(), (rank == root).then_some(&expected));
                    calls.replace(0)
                })
                .collect();
            assert_eq!(
                allreduce_with(comm, format!("[{rank}]"), &TEXT, combine).unwrap(),
                expected
            );
            assert!(calls.get() <= max_levels);
            counts
        });
        for root in 0..size {
            assert!(counts.iter().all(|rank| rank[root] <= max_levels));
            assert_eq!(
                counts.iter().map(|rank| rank[root]).sum::<usize>(),
                size - 1
            );
        }
    }
}

#[test]
fn reduction_drains_the_tree_and_agrees_on_codec_and_combine_failures() {
    LocalCluster::run(7, |comm| {
        let rank = comm.rank();
        let local = || rank.to_string();
        for failure_rank in [3, 2, 0] {
            let codec = if rank == failure_rank {
                &REJECT_ENCODE
            } else {
                &TEXT
            };
            expect_peer(
                reduce_with(comm, 5, local(), codec, concatenate),
                failure_rank,
                "intentional encode failure",
            );
        }
        for failure_rank in [2, 5] {
            let codec = if rank == failure_rank {
                &REJECT_DECODE
            } else {
                &TEXT
            };
            expect_peer(
                reduce_with(comm, 5, local(), codec, concatenate),
                failure_rank,
                "intentional decode failure",
            );
        }
        expect_peer(
            allreduce_with(comm, local(), &TEXT, |left, right| {
                if rank == 4 {
                    return Err(DistError::Workload("intentional combine failure".into()));
                }
                concatenate(left, right)
            }),
            4,
            "intentional combine failure",
        );
        let codec = if rank == 5 { &REJECT_DECODE } else { &TEXT };
        expect_peer(
            allreduce_with(comm, local(), codec, concatenate),
            5,
            "intentional decode failure",
        );
        assert_eq!(
            allreduce_with(comm, local(), &TEXT, concatenate).unwrap(),
            "0123456"
        );
    });
}

#[test]
fn zero_length_codec_payloads_are_successful_partials() {
    let codec = Codec::new(
        |()| Ok(Vec::new()),
        |bytes| {
            assert!(bytes.is_empty());
            Ok(())
        },
    );
    LocalCluster::run(3, |comm| {
        allreduce_with(comm, (), &codec, |(), ()| Ok(())).unwrap();
    });
}

#[test]
fn oversized_reduction_partial_is_a_collective_preflight_error() {
    const SIZE: usize = MAX_PAYLOAD + 1024;
    let oversized = Codec::new(|_| Ok(vec![0; SIZE]), |bytes| TEXT.decode(bytes));
    LocalCluster::run(3, |comm| {
        let local = comm.rank().to_string();
        let codec = if comm.rank() == 1 { &oversized } else { &TEXT };
        expect_peer(
            reduce_with(comm, 2, local.clone(), codec, concatenate),
            1,
            &CommError::PayloadTooLarge { actual: SIZE }.to_string(),
        );
        assert_eq!(
            allreduce_with(comm, local, &TEXT, concatenate).unwrap(),
            "012"
        );
    });
}

fn concatenate(mut left: String, right: String) -> Result<String> {
    left.push_str(&right);
    Ok(left)
}

fn expect_peer<T: std::fmt::Debug>(result: Result<T>, rank: usize, message: &str) {
    assert!(
        matches!(&result, Err(DistError::Peer { rank: actual, message: reason }) if *actual == rank && reason == message),
        "expected rank {rank}: {message}, got {result:?}",
    );
}
