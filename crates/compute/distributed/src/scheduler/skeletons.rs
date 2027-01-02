//! Synchronized, bounded-input map–reduce and ordered search.

use std::{num::NonZeroUsize, ops::Range};

use rayon::prelude::*;

use super::{ScheduleOptions, balanced_partition};
use crate::collectives::{allreduce_with, broadcast_value, reduce_with};
use crate::coordination::{broadcast_root_status, check_collective_status, prepare_on_each_rank};
use crate::wire::{Codec, WireError, WireReader, WireWriter};
use crate::{Communicator, LocalCluster, Result};

const PLAN_KIND: u16 = 0x202;
const CHUNK_KIND: u16 = 0x203;

/// Identity, ordered combine operation and wire codec for a map–reduce accumulator.
pub struct Reduction<A, Identity, Combine> {
    codec: Codec<A>,
    identity: Identity,
    combine: Combine,
}

impl<A, Identity: Fn() -> A, Combine: Fn(A, A) -> Result<A>> Reduction<A, Identity, Combine> {
    /// `combine` must be associative with the given two-sided `identity`; it need not commute.
    pub const fn new(codec: Codec<A>, identity: Identity, combine: Combine) -> Self {
        Self {
            codec,
            identity,
            combine,
        }
    }
}

/// Map input chunks locally, then reduce their results in global input order.
///
/// Call collectively. Rank zero supplies the items and chunk size; each rank chooses its
/// Rayon threshold. Every rank owns a balanced contiguous input range, regardless of
/// [`ScheduleOptions`] mode, so a noncommutative associative reduction preserves input
/// order. Only rank zero receives the final accumulator (the identity for empty input).
/// Callbacks must not communicate. Each input chunk, not the entire input, must fit in a
/// wire frame, as must each transmitted accumulator.
///
/// # Errors
/// Codec and callback failures are reported to all ranks when transport remains intact.
pub fn distributed_map_reduce<I: Sync, A: Send>(
    comm: &(impl Communicator + ?Sized),
    items: &[I],
    item_codec: Codec<I>,
    map: impl Fn(&I) -> Result<A> + Sync,
    reduction: Reduction<A, impl Fn() -> A, impl Fn(A, A) -> Result<A> + Sync>,
    options: &ScheduleOptions,
) -> Result<Option<A>> {
    let input = RoundInput::new(comm, items, item_codec, options.chunk_size)?;
    let mut acc = (reduction.identity)();
    let size = comm.size();
    for offset in (0..input.len.div_ceil(size)).step_by(input.chunk_size.get()) {
        let chunk = input.scatter(comm, |rank| {
            let owned = balanced_partition(input.len, size, rank);
            let start = owned.start + offset.min(owned.len());
            let end = start + input.chunk_size.get().min(owned.end - start);
            start..end
        })?;
        let next = fold_mapped(
            &chunk,
            options.rayon_threshold,
            &map,
            acc,
            &reduction.combine,
        );
        check_collective_status(comm, next.as_ref().err())?;
        acc = next?;
    }
    reduce_with(comm, 0, acc, &reduction.codec, reduction.combine)
}

/// Search consecutive rounds of candidates and return the earliest witness on every rank.
///
/// Call collectively. Rank zero supplies candidates and the chunk size. Both scheduling
/// modes partition each round into contiguous chunks in rank order, with up to one chunk
/// per rank. Each rank chooses its Rayon threshold. Candidates in the active round may
/// run even when an earlier candidate succeeds; subsequent rounds are not started.
/// Callbacks must not communicate. Return `None` everywhere if no candidate succeeds.
///
/// # Errors
/// A codec or callback failure in the active round takes precedence over any witness in
/// that round and is reported to all ranks if transport remains intact.
pub fn distributed_race_first<I: Sync, W: Send>(
    comm: &(impl Communicator + ?Sized),
    candidates: &[I],
    item_codec: Codec<I>,
    try_item: impl Fn(&I) -> Result<Option<W>> + Sync,
    witness_codec: Codec<W>,
    options: &ScheduleOptions,
) -> Result<Option<W>> {
    let input = RoundInput::new(comm, candidates, item_codec, options.chunk_size)?;
    let size = comm.size();
    let round_size = input.chunk_size.get().saturating_mul(size);
    for start in (0..input.len).step_by(round_size) {
        let count = round_size.min(input.len - start);
        let chunk = input.scatter(comm, |rank| {
            let range = balanced_partition(count, size, rank);
            start + range.start..start + range.end
        })?;
        let local = fold_mapped(
            &chunk,
            options.rayon_threshold,
            &try_item,
            None,
            |first, next| Ok(first.or(next)),
        );
        check_collective_status(comm, local.as_ref().err())?;
        let witness = local?;
        let candidate_rank = if witness.is_some() { comm.rank() } else { size };
        let winner = allreduce_with(comm, candidate_rank as u64, &RANK_CODEC, |left, right| {
            Ok(left.min(right))
        })?;
        if winner < size as u64 {
            return broadcast_value(comm, winner as usize, witness.as_ref(), &witness_codec)
                .map(Some);
        }
    }
    Ok(None)
}

const RANK_CODEC: Codec<u64> = Codec::new(
    |rank| Ok(rank.to_le_bytes().to_vec()),
    |bytes| {
        let bytes = bytes
            .try_into()
            .map_err(|_| WireError::InvalidValue("race rank"))?;
        Ok(u64::from_le_bytes(bytes))
    },
);

/// Rank-zero input and the shared dimensions that determine every scatter.
struct RoundInput<'a, I> {
    items: &'a [I],
    codec: Codec<I>,
    len: usize,
    chunk_size: NonZeroUsize,
}

impl<'a, I> RoundInput<'a, I> {
    fn new(
        comm: &(impl Communicator + ?Sized),
        items: &'a [I],
        codec: Codec<I>,
        chunk_size: NonZeroUsize,
    ) -> Result<Self> {
        let (len, chunk_size) = prepare_on_each_rank(
            comm,
            || {
                let mut plan = WireWriter::new(PLAN_KIND);
                plan.put_u64(items.len() as u64)?;
                plan.put_u64(chunk_size.get() as u64)?;
                Ok(plan.finish())
            },
            |bytes| {
                let mut plan = WireReader::new(PLAN_KIND, bytes)?;
                let len = usize::try_from(plan.get_u64()?).map_err(|_| WireError::Limit)?;
                let chunk_size = usize::try_from(plan.get_u64()?).map_err(|_| WireError::Limit)?;
                let chunk_size = NonZeroUsize::new(chunk_size)
                    .ok_or(WireError::InvalidValue("zero scheduler chunk size"))?;
                plan.finish()?;
                Ok((len, chunk_size))
            },
        )?;
        Ok(Self {
            items,
            codec,
            len,
            chunk_size,
        })
    }

    fn scatter(
        &self,
        comm: &(impl Communicator + ?Sized),
        range: impl Fn(usize) -> Range<usize>,
    ) -> Result<Vec<I>> {
        let frames: Result<Vec<_>> = if comm.rank() == 0 {
            (0..comm.size())
                .map(|rank| self.encode(range(rank)))
                .collect()
        } else {
            Ok(Vec::new())
        };
        broadcast_root_status(comm, frames.as_ref().err())?;
        let bytes = comm.scatter_bytes(0, &frames?)?;
        let chunk = self.decode(&bytes, range(comm.rank()).len());
        check_collective_status(comm, chunk.as_ref().err())?;
        chunk
    }

    fn encode(&self, range: Range<usize>) -> Result<Vec<u8>> {
        let mut frame = WireWriter::new(CHUNK_KIND);
        for item in &self.items[range] {
            frame.put_bytes(&self.codec.encode(item)?)?;
        }
        Ok(frame.finish())
    }

    fn decode(&self, bytes: &[u8], count: usize) -> Result<Vec<I>> {
        let mut frame = WireReader::new(CHUNK_KIND, bytes)?;
        let items = (0..count)
            .map(|_| self.codec.decode(frame.get_bytes()?))
            .collect::<Result<Vec<_>>>()?;
        frame.finish()?;
        Ok(items)
    }
}

fn fold_mapped<I: Sync, O: Send, A>(
    chunk: &[I],
    threshold: NonZeroUsize,
    map: &(impl Fn(&I) -> Result<O> + Sync),
    initial: A,
    mut combine: impl FnMut(A, O) -> Result<A>,
) -> Result<A> {
    let fold = |acc, result: Result<O>| combine(acc, result?);
    if chunk.len() < threshold.get() || LocalCluster::joined_by_rayon() {
        chunk.iter().map(map).try_fold(initial, fold)
    } else {
        let mapped: Vec<_> = chunk.par_iter().map(map).collect();
        mapped.into_iter().try_fold(initial, fold)
    }
}
