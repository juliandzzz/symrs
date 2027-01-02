//! Rank-zero scheduling with deterministic output order.

mod skeletons;

pub use skeletons::{Reduction, distributed_map_reduce, distributed_race_first};

use std::num::NonZeroUsize;
use std::ops::Range;

use rayon::prelude::*;

use crate::coordination::broadcast_root_status;
use crate::transport::{Communicator, LocalCluster};
pub use crate::wire::Codec;
use crate::wire::{WireReader, WireWriter};
use crate::{DistError, Result};

const ASSIGN_TAG: u32 = 0xffff_e000;
const REPORT_TAG: u32 = 0xffff_e001;
const ASSIGN_KIND: u16 = 0x200;
const REPORT_KIND: u16 = 0x201;

/// Rank-zero assignment policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleMode {
    /// Contiguous, balanced partitions across all ranks, including rank zero.
    Static,
    /// First available worker takes the next chunk; rank zero dispatches.
    Dynamic,
}

/// Assignment policy and maximum items per work message, chosen on rank zero.
#[derive(Clone, Copy, Debug)]
pub struct ScheduleOptions {
    mode: ScheduleMode,
    chunk_size: NonZeroUsize,
    rayon_threshold: NonZeroUsize,
}

impl ScheduleOptions {
    pub const fn new(mode: ScheduleMode, chunk_size: NonZeroUsize) -> Self {
        Self {
            mode,
            chunk_size,
            rayon_threshold: NonZeroUsize::new(8).unwrap(),
        }
    }

    /// Use Rayon on this rank for chunks containing at least `threshold` items.
    #[must_use]
    pub const fn with_rayon_threshold(mut self, threshold: NonZeroUsize) -> Self {
        self.rayon_threshold = threshold;
        self
    }

    /// At most one full chunk per computing rank in flight. Shrink the final
    /// chunk limit so short dynamic waves can still use multiple workers.
    pub(crate) fn next_wave<T>(
        mut self,
        ranks: usize,
        items: &mut impl Iterator<Item = T>,
    ) -> (Vec<T>, Self) {
        let workers = match self.mode {
            ScheduleMode::Static => ranks,
            ScheduleMode::Dynamic => (ranks - 1).max(1),
        };
        let capacity = workers.saturating_mul(self.chunk_size.get());
        let wave: Vec<_> = items.take(capacity).collect();
        if let Some(size) = NonZeroUsize::new(wave.len().div_ceil(workers)) {
            self.chunk_size = size;
        }
        (wave, self)
    }
}

impl Default for ScheduleOptions {
    fn default() -> Self {
        Self::new(ScheduleMode::Dynamic, NonZeroUsize::new(32).unwrap())
    }
}

/// Map individual items across ranks, parallelizing each sufficiently large local chunk.
///
/// Call collectively. Rank zero supplies the items, assignment mode and chunk size;
/// each rank may set its own local Rayon threshold (default: 8). The callback
/// must not communicate. For a pure item function, rank zero receives the same
/// ordered values regardless of rank count, assignment mode or Rayon pool size.
/// All other ranks receive `None`. See [`distributed_map_ordered`] for errors.
/// Multi-rank local clusters started from Rayon run chunks serially per rank
/// so that progress never depends on a worker waiting for the ranks to exit.
///
/// ```
/// use symrs_distributed::{Communicator, LocalCluster, Result};
/// use symrs_distributed::scheduler::{ScheduleOptions, distributed_rayon_map};
/// use symrs_distributed::wire::codecs::f64_codec;
///
/// let results = LocalCluster::run(3, |rank| {
///     let points: &[f64] = if rank.rank() == 0 { &[2.0, -3.0, 0.5] } else { &[] };
///     distributed_rayon_map(rank, points, f64_codec(), |x| Ok(x * x),
///                           f64_codec(), &ScheduleOptions::default())
/// });
/// let ordered = results.into_iter().collect::<Result<Vec<_>>>()?;
/// assert_eq!(ordered, [Some(vec![4.0, 9.0, 0.25]), None, None]);
/// # Ok::<(), symrs_distributed::DistError>(())
/// ```
pub fn distributed_rayon_map<I: Sync, O: Send>(
    comm: &(impl Communicator + ?Sized),
    items: &[I],
    item_codec: Codec<I>,
    run_item: impl Fn(&I) -> Result<O> + Sync,
    result_codec: Codec<O>,
    options: &ScheduleOptions,
) -> Result<Option<Vec<O>>> {
    distributed_map_ordered(
        comm,
        items,
        item_codec,
        |chunk| {
            if chunk.len() < options.rayon_threshold.get() || LocalCluster::joined_by_rayon() {
                chunk.iter().map(&run_item).collect()
            } else {
                chunk.par_iter().map(&run_item).collect()
            }
        },
        result_codec,
        options,
    )
}

/// Map chunks on independent ranks, returning results in input order on rank zero only.
///
/// Call collectively; only rank zero supplies `items` and chooses `options`. Each
/// callback returns one output per input, in chunk order, and can use node-local
/// Rayon. It must not call the communicator. Items computed on rank zero skip
/// encoding.
///
/// # Errors
/// A callback or codec error ends the schedule on all ranks after in-flight
/// chunks finish. Transport failure is not recoverable by the scheduler.
pub fn distributed_map_ordered<I, O>(
    comm: &(impl Communicator + ?Sized),
    items: &[I],
    item_codec: Codec<I>,
    run_chunk_local: impl Fn(&[I]) -> Result<Vec<O>>,
    result_codec: Codec<O>,
    options: &ScheduleOptions,
) -> Result<Option<Vec<O>>> {
    let map = ChunkMap {
        item_codec,
        run: run_chunk_local,
        result_codec,
    };
    if comm.size() == 1 {
        return map.local(items, options.chunk_size.get()).map(Some);
    }
    if comm.rank() == 0 {
        map.coordinate(comm, items, *options).map(Some)
    } else {
        map.work(comm)?;
        Ok(None)
    }
}

struct ChunkMap<I, O, F> {
    item_codec: Codec<I>,
    run: F,
    result_codec: Codec<O>,
}

impl<I, O, F: Fn(&[I]) -> Result<Vec<O>>> ChunkMap<I, O, F> {
    fn local(&self, items: &[I], limit: usize) -> Result<Vec<O>> {
        let mut outputs = Vec::with_capacity(items.len());
        for chunk in items.chunks(limit) {
            outputs.extend(self.run_chunk(chunk)?);
        }
        Ok(outputs)
    }

    fn coordinate(
        &self,
        comm: &(impl Communicator + ?Sized),
        items: &[I],
        options: ScheduleOptions,
    ) -> Result<Vec<O>> {
        let mut states = vec![Worker::Ready; comm.size()];
        states[0] = Worker::Stopped;
        let mut schedule = Schedule {
            items,
            states,
            outputs: (0..items.len()).map(|_| None).collect(),
            source: WorkSource::new(options.mode, items.len(), comm.size()),
            limit: options.chunk_size.get(),
            active: comm.size() - 1,
            failure: None,
        };
        if options.mode == ScheduleMode::Static {
            for rank in 1..comm.size() {
                self.on_request(comm, Some(rank), &mut schedule)?;
            }
            if schedule.failure.is_none()
                && let Some(own) = schedule.source.take(0, usize::MAX)
            {
                match self.local(&items[own.clone()], schedule.limit) {
                    Ok(values) => store(&mut schedule.outputs[own], values),
                    Err(error) => schedule.failure = Some(error),
                }
            }
        }
        while schedule.active != 0 {
            self.on_request(comm, None, &mut schedule)?;
        }
        broadcast_root_status(comm, schedule.failure.as_ref())?;
        Ok(schedule.outputs.into_iter().map(Option::unwrap).collect())
    }

    fn on_request(
        &self,
        comm: &(impl Communicator + ?Sized),
        source: Option<usize>,
        schedule: &mut Schedule<'_, I, O>,
    ) -> Result<()> {
        let (rank, _, report) = comm.recv_bytes(source, Some(REPORT_TAG))?;
        let slot = &mut schedule.states[rank];
        let previous = std::mem::replace(slot, Worker::Stopped);
        if matches!(previous, Worker::Stopped) {
            return Err(crate::CommError::Protocol(format!(
                "unexpected report from stopped rank {rank}"
            ))
            .into());
        }
        if schedule.failure.is_none() {
            schedule.failure = self
                .accept_report(rank, previous, &report, &mut schedule.outputs)
                .err();
        }
        if schedule.failure.is_none()
            && let Some(range) = schedule.source.take(rank, schedule.limit)
        {
            match self.encode_assignment(&schedule.items[range.clone()]) {
                Ok(bytes) => {
                    comm.send_bytes(rank, ASSIGN_TAG, &bytes)?;
                    *slot = Worker::Running(range);
                    return Ok(());
                }
                Err(error) => schedule.failure = Some(error),
            }
        }
        comm.send_bytes(rank, ASSIGN_TAG, &[])?;
        schedule.active -= 1;
        Ok(())
    }

    fn work(&self, comm: &(impl Communicator + ?Sized)) -> Result<()> {
        let mut report = Vec::new();
        loop {
            comm.send_bytes(0, REPORT_TAG, &report)?;
            let (_, _, assignment) = comm.recv_bytes(Some(0), Some(ASSIGN_TAG))?;
            if assignment.is_empty() {
                break;
            }
            report = match self.execute_assignment(&assignment) {
                Ok(bytes) => bytes,
                Err(error) => encode_failure(&error),
            };
        }
        broadcast_root_status(comm, None)
    }

    fn execute_assignment(&self, bytes: &[u8]) -> Result<Vec<u8>> {
        let mut reader = WireReader::new(ASSIGN_KIND, bytes)?;
        let count = reader.get_u32()? as usize;
        if count == 0 || count > bytes.len() / 4 {
            return Err(DistError::Workload("invalid assignment length".into()));
        }
        let mut inputs = Vec::new();
        for _ in 0..count {
            inputs.push(self.item_codec.decode(reader.get_bytes()?)?);
        }
        reader.finish()?;
        let values = self.run_chunk(&inputs)?;
        let mut result = WireWriter::new(REPORT_KIND);
        result.put_u8(0)?;
        for value in &values {
            result.put_bytes(&self.result_codec.encode(value)?)?;
        }
        Ok(result.finish())
    }

    fn run_chunk(&self, chunk: &[I]) -> Result<Vec<O>> {
        let outputs = (self.run)(chunk)?;
        if outputs.len() != chunk.len() {
            return Err(DistError::Workload(format!(
                "chunk produced {} results for {} items",
                outputs.len(),
                chunk.len()
            )));
        }
        Ok(outputs)
    }

    fn encode_assignment(&self, items: &[I]) -> Result<Vec<u8>> {
        let mut message = WireWriter::new(ASSIGN_KIND);
        message.put_u32(u32::try_from(items.len()).map_err(|_| crate::wire::WireError::Limit)?)?;
        for item in items {
            message.put_bytes(&self.item_codec.encode(item)?)?;
        }
        Ok(message.finish())
    }

    fn accept_report(
        &self,
        rank: usize,
        state: Worker,
        bytes: &[u8],
        outputs: &mut [Option<O>],
    ) -> Result<()> {
        match state {
            Worker::Running(range) => self.decode_report(bytes, &mut outputs[range]),
            Worker::Ready if bytes.is_empty() => Ok(()),
            Worker::Ready => Err(DistError::Workload("expected initial work request".into())),
            Worker::Stopped => {
                unreachable!("stopped workers are rejected before accepting reports")
            }
        }
        .map_err(|error| DistError::Peer {
            rank,
            message: error.to_string(),
        })
    }

    fn decode_report(&self, bytes: &[u8], outputs: &mut [Option<O>]) -> Result<()> {
        let mut reader = WireReader::new(REPORT_KIND, bytes)?;
        match reader.get_u8()? {
            0 => {
                for slot in outputs {
                    *slot = Some(self.result_codec.decode(reader.get_bytes()?)?);
                }
                reader.finish()?;
                Ok(())
            }
            1 => {
                let message = reader.get_bytes()?;
                reader.finish()?;
                let message = std::str::from_utf8(message).map_err(|error| {
                    DistError::Workload(format!("invalid work report: {error}"))
                })?;
                Err(DistError::Workload(message.to_owned()))
            }
            _ => Err(DistError::Workload("invalid work report status".into())),
        }
    }
}

struct Schedule<'a, I, O> {
    items: &'a [I],
    states: Vec<Worker>,
    outputs: Vec<Option<O>>,
    source: WorkSource,
    limit: usize,
    active: usize,
    failure: Option<DistError>,
}

#[derive(Clone)]
enum Worker {
    Ready,
    Running(Range<usize>),
    Stopped,
}

enum WorkSource {
    Static(Vec<Range<usize>>),
    Dynamic(Range<usize>),
}

impl WorkSource {
    fn new(mode: ScheduleMode, len: usize, size: usize) -> Self {
        match mode {
            ScheduleMode::Static => Self::Static(
                (0..size)
                    .map(|rank| balanced_partition(len, size, rank))
                    .collect(),
            ),
            ScheduleMode::Dynamic => Self::Dynamic(0..len),
        }
    }

    fn take(&mut self, rank: usize, limit: usize) -> Option<Range<usize>> {
        let work = match self {
            Self::Static(partitions) => &mut partitions[rank],
            Self::Dynamic(unassigned) => unassigned,
        };
        let size = limit.min(work.len());
        (size != 0).then(|| {
            let start = work.start;
            work.start += size;
            start..work.start
        })
    }
}

fn balanced_partition(len: usize, size: usize, rank: usize) -> Range<usize> {
    let (base, extra) = (len / size, len % size);
    let offset = |r: usize| r * base + r.min(extra);
    offset(rank)..offset(rank + 1)
}

fn encode_failure(error: &DistError) -> Vec<u8> {
    let message = error.to_string();
    let cutoff = message.floor_char_boundary(4096);
    let mut writer = WireWriter::new(REPORT_KIND);
    writer.put_u8(1).unwrap();
    writer.put_bytes(&message.as_bytes()[..cutoff]).unwrap();
    writer.finish()
}

fn store<T>(slots: &mut [Option<T>], values: Vec<T>) {
    for (slot, value) in slots.iter_mut().zip(values) {
        *slot = Some(value);
    }
}
