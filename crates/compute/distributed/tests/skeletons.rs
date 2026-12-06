use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};

use symrs_distributed::scheduler::{
    Reduction, ScheduleMode, ScheduleOptions, distributed_map_reduce, distributed_race_first,
};
use symrs_distributed::wire::codecs::string_codec;
use symrs_distributed::wire::{Codec, MAX_PAYLOAD, WireError};
use symrs_distributed::{Communicator, DistError, LocalCluster, Result};

#[test]
fn map_reduce_preserves_noncommutative_order_across_chunks_and_ranks() {
    let words: Vec<_> = (0..15).map(|i| format!("[{i}]")).collect();
    for mode in [ScheduleMode::Static, ScheduleMode::Dynamic] {
        for ranks in [1, 2, 4, 19] {
            let outcomes = LocalCluster::run(ranks, |comm| {
                let rank = comm.rank();
                let (items, options) = if rank == 0 {
                    (words.as_slice(), options(mode, 2))
                } else {
                    (&words[..1], options(mode, 100))
                };
                let comm: &dyn Communicator = comm;
                distributed_map_reduce(
                    comm,
                    items,
                    string_codec(),
                    |word| Ok(word.clone()),
                    Reduction::new(string_codec(), String::new, |mut left, right| {
                        left.push_str(&right);
                        Ok(left)
                    }),
                    &options,
                )
            });
            let values = outcomes.into_iter().collect::<Result<Vec<_>>>().unwrap();
            assert_eq!(values[0].as_deref(), Some(words.concat().as_str()));
            assert!(values[1..].iter().all(Option::is_none));
        }
    }
}

#[test]
fn race_agrees_on_earliest_witness_and_never_touches_later_rounds() {
    const FIRST: usize = 7;
    const CHUNK: usize = 2;
    let candidates: Vec<_> = (0..32_u8).collect();
    for ranks in [1, 2, 4, 7] {
        let tried: Vec<_> = candidates.iter().map(|_| AtomicUsize::new(0)).collect();
        let outcomes = LocalCluster::run(ranks, |comm| {
            let inputs = if comm.rank() == 0 {
                candidates.as_slice()
            } else {
                &[255]
            };
            distributed_race_first(
                comm,
                inputs,
                Codec::new(
                    |item| {
                        if *item >= 16 {
                            return Err(DistError::Workload("encoded a later round".into()));
                        }
                        Ok(vec![*item])
                    },
                    |bytes| byte_codec().decode(bytes),
                ),
                |item| {
                    let index = usize::from(*item);
                    tried[index].fetch_add(1, Ordering::Relaxed);
                    Ok([FIRST, 8, 13].contains(&index).then_some(*item))
                },
                byte_codec(),
                &options(ScheduleMode::Dynamic, CHUNK),
            )
        });
        assert_eq!(
            outcomes.into_iter().collect::<Result<Vec<_>>>().unwrap(),
            vec![Some(FIRST as u8); ranks]
        );
        let round_end = (FIRST / (ranks * CHUNK) + 1) * ranks * CHUNK;
        for (index, count) in tried.iter().enumerate() {
            let count = count.load(Ordering::Relaxed);
            if index <= FIRST {
                assert_eq!(count, 1, "candidate {index}");
            } else if index >= round_end {
                assert_eq!(count, 0, "candidate {index}");
            } else {
                assert!(count <= 1, "candidate {index} ran {count} times");
            }
        }
    }
}

#[test]
fn map_reduce_returns_identity_and_race_returns_none_without_a_match() {
    let outcomes = LocalCluster::run(5, |comm| {
        let options = options(ScheduleMode::Static, 1);
        let reduced = distributed_map_reduce(
            comm,
            &[],
            byte_codec(),
            |_| panic!("empty input has no map callback"),
            Reduction::new(byte_codec(), || 0, |left, right| Ok(left + right)),
            &options,
        )?;
        let empty = distributed_race_first(
            comm,
            &[],
            byte_codec(),
            |_| panic!("empty input has no search callback"),
            byte_codec(),
            &options,
        )?;
        let exhausted = distributed_race_first(
            comm,
            &[1, 2, 3, 4, 5, 6, 7],
            byte_codec(),
            |_| Ok(None),
            byte_codec(),
            &options,
        )?;
        Ok((reduced, empty, exhausted))
    });
    let results = outcomes.into_iter().collect::<Result<Vec<_>>>().unwrap();
    assert_eq!(results[0], (Some(0), None, None));
    assert_eq!(results[1..], [(None, None, None); 4]);
}

#[test]
fn map_reduce_limits_individual_chunks_not_the_entire_input() {
    let sizes = [MAX_PAYLOAD / 2; 2];
    let execute = |limit| {
        LocalCluster::run(1, |comm| {
            distributed_map_reduce(
                comm,
                &sizes,
                Codec::new(|size| Ok(vec![0; *size]), |bytes| Ok(bytes.len())),
                |_| Ok(1),
                Reduction::new(byte_codec(), || 0, |left, right| Ok(left + right)),
                &options(ScheduleMode::Static, limit),
            )
        })
    };
    assert_eq!(execute(1).pop().unwrap().unwrap(), Some(2));
    assert_collective_error(execute(2), "wire payload exceeds");
}

#[test]
fn map_reduce_agrees_on_item_codec_and_callback_failures() {
    let run = |fail_decode| {
        LocalCluster::run(3, |comm| {
            distributed_map_reduce(
                comm,
                &[0, 1, 2, 3, 4, 5],
                if fail_decode {
                    Codec::new(
                        |item| Ok(vec![*item]),
                        |bytes| {
                            let item = byte_codec().decode(bytes)?;
                            if item == 2 {
                                Err(DistError::Workload("item decode failed".into()))
                            } else {
                                Ok(item)
                            }
                        },
                    )
                } else {
                    byte_codec()
                },
                |item| {
                    if *item == 3 {
                        Err(DistError::Workload("map failed".into()))
                    } else {
                        Ok(*item)
                    }
                },
                Reduction::new(byte_codec(), || 0, |left, right| Ok(left + right)),
                &options(ScheduleMode::Static, 2),
            )
        })
    };
    assert_collective_error(run(true), "rank 1: item decode failed");
    assert_collective_error(run(false), "rank 1: map failed");
}

#[test]
fn map_reduce_agrees_on_combine_failures_locally_and_between_ranks() {
    let run = |items: &[u8]| {
        LocalCluster::run(3, |comm| {
            distributed_map_reduce(
                comm,
                items,
                byte_codec(),
                |item| Ok(*item),
                Reduction::new(
                    byte_codec(),
                    || 0,
                    |left, right| {
                        if left != 0 && right != 0 {
                            Err(DistError::Workload("combine failed".into()))
                        } else {
                            Ok(left + right)
                        }
                    },
                ),
                &options(ScheduleMode::Dynamic, 2),
            )
        })
    };
    assert_collective_error(run(&[0, 0, 2, 3, 0, 0]), "rank 1: combine failed");
    assert_collective_error(run(&[1, 2, 3]), "combine failed");
}

#[test]
fn race_agrees_on_nonroot_witness_codec_and_callback_failures() {
    let run = |callback_fails, codec_rank, codec: fn() -> Codec<u8>| {
        LocalCluster::run(3, |comm| {
            distributed_race_first(
                comm,
                &[0, 1, 2],
                byte_codec(),
                |item| {
                    if callback_fails && *item == 2 {
                        Err(DistError::Workload("search failed".into()))
                    } else {
                        Ok((*item >= 1).then_some(*item))
                    }
                },
                if comm.rank() == codec_rank {
                    codec()
                } else {
                    byte_codec()
                },
                &options(ScheduleMode::Static, 1),
            )
        })
    };
    fn fail_encode() -> Codec<u8> {
        Codec::new(
            |_| Err(DistError::Workload("witness encode failed".into())),
            |bytes| byte_codec().decode(bytes),
        )
    }
    fn fail_decode() -> Codec<u8> {
        Codec::new(
            |item| Ok(vec![*item]),
            |_| Err(DistError::Workload("witness decode failed".into())),
        )
    }
    assert_collective_error(run(true, 1, byte_codec), "rank 2: search failed");
    assert_collective_error(run(false, 1, fail_encode), "rank 1: witness encode failed");
    assert_collective_error(run(false, 2, fail_decode), "rank 2: witness decode failed");
    assert_eq!(
        run(false, 2, fail_encode)
            .into_iter()
            .collect::<Result<Vec<_>>>()
            .unwrap(),
        vec![Some(1); 3],
    );
}

fn options(mode: ScheduleMode, limit: usize) -> ScheduleOptions {
    ScheduleOptions::new(mode, NonZeroUsize::new(limit).unwrap())
        .with_rayon_threshold(NonZeroUsize::MIN)
}

fn byte_codec() -> Codec<u8> {
    Codec::new(
        |item| Ok(vec![*item]),
        |bytes| match bytes {
            [item] => Ok(*item),
            _ => Err(WireError::InvalidValue("expected a single byte").into()),
        },
    )
}

fn assert_collective_error<T: std::fmt::Debug>(outcomes: Vec<Result<T>>, expected: &str) {
    let messages: Vec<_> = outcomes
        .into_iter()
        .map(|result| result.unwrap_err().to_string())
        .collect();
    assert!(messages[0].contains(expected), "{messages:?}");
    assert!(
        messages.iter().all(|message| message == &messages[0]),
        "{messages:?}"
    );
}
