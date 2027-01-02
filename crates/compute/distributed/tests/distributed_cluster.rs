use std::net::{SocketAddr, TcpListener};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use rayon::prelude::*;
use symrs_distributed::scheduler::{
    Codec, ScheduleMode, ScheduleOptions, distributed_map_ordered, distributed_rayon_map,
};
use symrs_distributed::wire::{WireError, WireReader, WireWriter};
use symrs_distributed::{
    CheckpointStore, Communicator, DistError, LocalCluster, Result, TcpClusterConfig,
    TcpCommunicator,
};

#[test]
fn local_channels_and_tcp_agree_on_collectives() {
    for size in [1, 2, 4, 8] {
        LocalCluster::run(size, exercise_collectives);
    }
    let listeners: Vec<_> = (0..4)
        .map(|_| TcpListener::bind("127.0.0.1:0").unwrap())
        .collect();
    let addresses: Vec<_> = listeners
        .iter()
        .map(|listener| listener.local_addr().unwrap())
        .collect();
    thread::scope(|scope| {
        for (rank, listener) in listeners.into_iter().enumerate() {
            let addresses: Vec<SocketAddr> = addresses.clone();
            scope.spawn(move || {
                let config = TcpClusterConfig::new(rank, addresses).unwrap();
                let comm = TcpCommunicator::connect_with_listener(config, listener).unwrap();
                exercise_collectives(&comm);
            });
        }
    });
}

#[test]
fn static_partitions_and_dynamic_results_are_ordered() {
    const NUM_ITEMS: u64 = 65;
    let inputs: Vec<_> = (0..NUM_ITEMS).collect();
    let expected: Vec<_> = inputs.iter().map(|x| x * x + 1).collect();
    for size in [1, 2, 4, 8] {
        for mode in [ScheduleMode::Static, ScheduleMode::Dynamic] {
            let options = ScheduleOptions::new(mode, NonZeroUsize::new(4).unwrap());
            let values = LocalCluster::run(size, |comm| {
                let items = if comm.rank() == 0 { &inputs[..] } else { &[] };
                distributed_map_ordered(
                    comm,
                    items,
                    u64_codec(),
                    |chunk| {
                        if mode == ScheduleMode::Static {
                            let size = size as u64;
                            let rank = comm.rank() as u64;
                            let (base, extra) = (NUM_ITEMS / size, NUM_ITEMS % size);
                            let offset = |r: u64| r * base + r.min(extra);
                            assert!(
                                chunk
                                    .iter()
                                    .all(|i| (offset(rank)..offset(rank + 1)).contains(i))
                            );
                        }
                        Ok(chunk.par_iter().map(|x| x * x + 1).collect())
                    },
                    u64_codec(),
                    &options,
                )
                .unwrap()
            });
            assert_eq!(values[0].as_ref(), Some(&expected));
            assert!(values.iter().skip(1).all(Option::is_none));
        }
    }
}

#[test]
fn rayon_threshold_applies_per_chunk_including_the_final_short_chunk() {
    let items = [0, 1, 2, 3, 4, 5];
    let options = ScheduleOptions::new(ScheduleMode::Dynamic, NonZeroUsize::new(4).unwrap())
        .with_rayon_threshold(NonZeroUsize::new(4).unwrap());
    for ranks in [1, 3] {
        let results = LocalCluster::run(ranks, |comm| {
            distributed_rayon_map(
                comm,
                if comm.rank() == 0 { &items } else { &[] },
                u64_codec(),
                |&item| {
                    assert_eq!(rayon::current_thread_index().is_some(), item < 4);
                    Ok(item * item)
                },
                u64_codec(),
                &options,
            )
            .unwrap()
        });
        assert_eq!(results[0], Some(vec![0, 1, 4, 9, 16, 25]));
        assert!(results[1..].iter().all(Option::is_none));
    }
}

#[test]
fn static_workers_start_before_rank_zero_finishes() {
    let (signal, ready) = std::sync::mpsc::channel();
    let ready = std::sync::Mutex::new(ready);
    let options = ScheduleOptions::new(ScheduleMode::Static, NonZeroUsize::new(1).unwrap());
    let values = LocalCluster::run(2, |comm| {
        let items = if comm.rank() == 0 { &[3, 7][..] } else { &[] };
        distributed_map_ordered(
            comm,
            items,
            u64_codec(),
            |chunk| {
                if comm.rank() == 0 {
                    ready
                        .lock()
                        .unwrap()
                        .recv_timeout(std::time::Duration::from_secs(5))
                        .unwrap();
                } else {
                    signal.send(()).unwrap();
                }
                Ok(chunk.to_vec())
            },
            u64_codec(),
            &options,
        )
        .unwrap()
    });
    assert_eq!(values, vec![Some(vec![3, 7]), None]);
}

#[test]
fn failed_chunks_and_codecs_stop_all_workers_and_leave_transport_reusable() {
    let size = 4;
    let options = ScheduleOptions::new(ScheduleMode::Dynamic, NonZeroUsize::new(2).unwrap());
    LocalCluster::run(size, |comm| {
        let inputs = if comm.rank() == 0 {
            &[0, 1, 2, 3, 4, 5][..]
        } else {
            &[]
        };
        let results = distributed_map_ordered(
            comm,
            inputs,
            u64_codec(),
            |chunk| {
                if chunk.contains(&2) {
                    Err(DistError::Workload("intentional worker failure".into()))
                } else {
                    Ok(chunk.to_vec())
                }
            },
            u64_codec(),
            &options,
        );
        assert!(
            matches!(results, Err(DistError::Peer { rank, message }) if rank > 0 && message.contains("intentional worker failure"))
        );
        let results = distributed_map_ordered(
            comm,
            inputs,
            Codec::new(
                |_| Err(DistError::Workload("intentional encoding failure".into())),
                decode_u64,
            ),
            |chunk| Ok(chunk.to_vec()),
            u64_codec(),
            &options,
        );
        assert!(
            matches!(results, Err(DistError::Peer { rank: 0, message }) if message.contains("intentional encoding failure"))
        );
        let empty = distributed_map_ordered(
            comm,
            &[],
            u64_codec(),
            |_| unreachable!(),
            u64_codec(),
            &options,
        )
        .unwrap();
        assert_eq!(empty, (comm.rank() == 0).then(Vec::new));
        comm.barrier().unwrap();
    });
}

#[test]
fn wire_is_little_endian_and_rejects_bad_frames() {
    let mut writer = WireWriter::new(0xabcd);
    writer.put_u32(0x1234_5678).unwrap();
    writer.put_f64(-0.0).unwrap();
    writer.put_bytes(b"abc").unwrap();
    let frame = writer.finish();
    assert_eq!(
        &frame[..12],
        &[b'S', b'Y', b'M', b'R', 1, 0, 0xcd, 0xab, 19, 0, 0, 0]
    );
    assert_eq!(&frame[20..24], &[0x78, 0x56, 0x34, 0x12]);
    assert_eq!(
        u64::from_le_bytes(frame[12..20].try_into().unwrap()),
        0xdd35_aa8e_b589_cddd
    );
    let mut reader = WireReader::new(0xabcd, &frame).unwrap();
    assert_eq!(reader.get_u32().unwrap(), 0x1234_5678);
    assert_eq!(reader.get_f64().unwrap().to_bits(), (-0.0_f64).to_bits());
    assert_eq!(reader.get_bytes().unwrap(), b"abc");
    reader.finish().unwrap();
    assert!(matches!(
        WireReader::new(0, &frame),
        Err(WireError::Kind { .. })
    ));
    assert!(matches!(
        WireReader::new(0xabcd, &frame[..frame.len() - 1]),
        Err(WireError::Truncated)
    ));
    let mut wrong_length = frame.clone();
    wrong_length[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        WireReader::new(0xabcd, &wrong_length),
        Err(WireError::Limit)
    ));
    let mut unsupported = frame.clone();
    unsupported[4] = 2;
    assert!(matches!(
        WireReader::new(0xabcd, &unsupported),
        Err(WireError::Version(2))
    ));
    let mut corrupted = frame;
    corrupted[20] ^= 0x01;
    assert!(matches!(
        WireReader::new(0xabcd, &corrupted),
        Err(WireError::Checksum)
    ));
}

#[test]
fn checkpoint_resume_ignores_an_unpublished_partial_write() {
    let sandbox = ScratchDir::new();
    let path = sandbox.0.join("snapshot");
    let original = CheckpointStore::new(&path);
    assert!(!original.exists().unwrap());
    original.save(b"iteration 1").unwrap();
    std::fs::write(sandbox.0.join(".snapshot.tmp-crashed"), b"partial write").unwrap();

    let resumed = CheckpointStore::new(&path);
    assert_eq!(resumed.load().unwrap(), b"iteration 1");
    resumed.save(b"iteration 2").unwrap();
    assert_eq!(original.load().unwrap(), b"iteration 2");
    let mut corrupt = std::fs::read(&path).unwrap();
    *corrupt.last_mut().unwrap() ^= 1;
    std::fs::write(&path, corrupt).unwrap();
    assert!(matches!(
        resumed.load(),
        Err(DistError::Wire(WireError::Checksum))
    ));
    resumed.remove().unwrap();
    resumed.remove().unwrap();
    assert!(!resumed.exists().unwrap());
}

fn exercise_collectives(comm: &impl Communicator) {
    let size = comm.size();
    let rank = comm.rank();
    if size > 1 {
        if rank == 0 {
            comm.send_bytes(1, 31, b"first").unwrap();
            comm.send_bytes(1, 72, b"second").unwrap();
        } else if rank == 1 {
            assert_eq!(
                comm.recv_bytes(None, Some(72)).unwrap(),
                (0, 72, b"second".to_vec())
            );
            assert_eq!(
                comm.recv_bytes(Some(0), None).unwrap(),
                (0, 31, b"first".to_vec())
            );
        }
    }
    comm.barrier().unwrap();
    let root = size - 1;
    let mut bytes = if rank == root {
        b"config".to_vec()
    } else {
        Vec::new()
    };
    comm.broadcast_bytes(root, &mut bytes).unwrap();
    assert_eq!(bytes, b"config");
    let values: Vec<_> = (0..size).map(|i| vec![i as u8; i]).collect();
    assert_eq!(
        comm.gather_bytes(root, &values[rank]).unwrap(),
        (rank == root).then(|| values.clone())
    );
    assert_eq!(comm.allgather_bytes(&values[rank]).unwrap(), values);
    let sum = (size * (size - 1) / 2) as f64;
    assert_eq!(
        comm.allreduce_f64_sum(&[rank as f64, 1.0]).unwrap(),
        vec![sum, size as f64]
    );
    if size > 1 {
        assert!(comm.allreduce_f64_sum(&vec![1.0; rank + 1]).is_err());
    }
    comm.barrier().unwrap();
    // The same collective runs on in-process channels and actual TCP sockets.
    let items = (0..35).collect::<Vec<_>>();
    for mode in [ScheduleMode::Static, ScheduleMode::Dynamic] {
        let options = ScheduleOptions::new(mode, NonZeroUsize::new(8).unwrap());
        let mapped = distributed_rayon_map(
            comm,
            if rank == 0 { &items } else { &[] },
            u64_codec(),
            |&item| Ok(100 - item),
            u64_codec(),
            &options,
        )
        .unwrap();
        assert_eq!(
            mapped,
            (rank == 0).then(|| items.iter().map(|x| 100 - x).collect())
        );
    }
}

fn u64_codec() -> Codec<u64> {
    Codec::new(|value| Ok(value.to_le_bytes().to_vec()), decode_u64)
}

fn decode_u64(bytes: &[u8]) -> Result<u64> {
    let bytes = bytes
        .try_into()
        .map_err(|_| DistError::Workload("expected u64".into()))?;
    Ok(u64::from_le_bytes(bytes))
}

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("symrs-dist-test-{}-{id}", std::process::id()));
            match std::fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => panic!("create test directory: {error}"),
            }
        }
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
