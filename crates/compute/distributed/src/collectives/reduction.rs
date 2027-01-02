//! Ordered tree reduction, with codec failures carried through the tree.

use super::{agree, broadcast_value, encode};
use crate::Result;
use crate::transport::{CommError, Communicator, validate_rank};
use crate::wire::Codec;

const PARTIAL_STATUS: u32 = 0xffff_d000;
const PARTIAL_VALUE: u32 = 0xffff_d001;

/// Reduces one value per rank to the root. Non-root ranks return `None`.
///
/// `combine` must be associative, but need not be commutative: its left and
/// right inputs represent contiguous rank ranges in ascending order, regardless
/// of which rank is the root. Only values transferred between ranks use `codec`.
/// The tree takes O(log P) communication steps for P ranks.
///
/// ```
/// use symrs_distributed::{Communicator, LocalCluster, Result};
/// use symrs_distributed::{collectives::reduce_with, wire::codecs::string_codec};
///
/// // Concatenation is associative but not commutative. Even a nonzero root
/// // receives the values in global rank order.
/// let results = LocalCluster::run(5, |comm| {
///     reduce_with(comm, 2, comm.rank().to_string(), &string_codec(), |mut left, right| {
///         left.push_str(&right);
///         Ok(left)
///     })
/// }).into_iter().collect::<Result<Vec<_>>>()?;
/// assert_eq!(results, [None, None, Some(String::from("01234")), None, None]);
/// # Ok::<(), symrs_distributed::DistError>(())
/// ```
///
/// # Errors
/// Returns an error on every rank for an invalid root or for a codec or
/// `combine` failure. Transport failures may also be reported.
pub fn reduce_with<T>(
    comm: &(impl Communicator + ?Sized),
    root: usize,
    local: T,
    codec: &Codec<T>,
    combine: impl Fn(T, T) -> Result<T>,
) -> Result<Option<T>> {
    validate_rank(root, comm.size())?;
    let partial = reduce_to_zero(comm, local, codec, combine)?;
    agree(comm, deliver_to_root(comm, root, partial, codec)?)
}

/// Reduces one value per rank and delivers the result to every rank.
///
/// See [`reduce_with`] for the requirements on `combine` and rank ordering.
///
/// # Errors
/// Returns an error on every rank for a codec or `combine` failure.
/// Transport failures may also be reported.
pub fn allreduce_with<T>(
    comm: &(impl Communicator + ?Sized),
    local: T,
    codec: &Codec<T>,
    combine: impl Fn(T, T) -> Result<T>,
) -> Result<T> {
    let reduced = agree(comm, reduce_to_zero(comm, local, codec, combine)?)?;
    broadcast_value(comm, 0, reduced.as_ref(), codec)
}

// The inner result retains local failures until agreement; transport failures
// in the outer result cannot be recovered by continuing the collective.
type Partial<T> = Result<Option<T>>;

// An absent value has already been sent or depends on a failed subtree.
fn reduce_to_zero<T>(
    comm: &(impl Communicator + ?Sized),
    local: T,
    codec: &Codec<T>,
    combine: impl Fn(T, T) -> Result<T>,
) -> std::result::Result<Partial<T>, CommError> {
    let mut partial = Ok(Some(local));
    let size = comm.size();
    let rank = comm.rank();
    let levels = usize::BITS - (size - 1).leading_zeros();
    for level in 0..levels {
        let span = 1 << level;
        if rank & span != 0 {
            return send_partial(comm, rank - span, partial, codec);
        }
        let right = rank | span;
        if right < size {
            let bytes = recv_partial(comm, right)?;
            partial = partial.and_then(|left| match (left, bytes) {
                (Some(left), Some(bytes)) => combine(left, codec.decode(&bytes)?).map(Some),
                _ => Ok(None),
            });
        }
    }
    Ok(partial)
}

fn deliver_to_root<T>(
    comm: &(impl Communicator + ?Sized),
    root: usize,
    partial: Partial<T>,
    codec: &Codec<T>,
) -> std::result::Result<Partial<T>, CommError> {
    if root == 0 {
        return Ok(partial);
    }
    match comm.rank() {
        0 => send_partial(comm, root, partial, codec),
        rank if rank == root => {
            let bytes = recv_partial(comm, 0)?;
            Ok(partial.and_then(|_| {
                bytes
                    .as_deref()
                    .map(|bytes| codec.decode(bytes))
                    .transpose()
            }))
        }
        _ => Ok(partial),
    }
}

fn send_partial<T>(
    comm: &(impl Communicator + ?Sized),
    dest: usize,
    partial: Partial<T>,
    codec: &Codec<T>,
) -> std::result::Result<Partial<T>, CommError> {
    let bytes =
        partial.and_then(|value| value.as_ref().map(|value| encode(codec, value)).transpose());
    // The marker is separate so an arbitrary codec may use all available payload
    // bytes, including a zero-length encoding.
    comm.send_bytes(
        dest,
        PARTIAL_STATUS,
        &[u8::from(matches!(&bytes, Ok(Some(_))))],
    )?;
    Ok(match bytes {
        Ok(Some(bytes)) => {
            comm.send_bytes(dest, PARTIAL_VALUE, &bytes)?;
            Ok(None)
        }
        Ok(None) => Ok(None),
        Err(error) => Err(error),
    })
}

fn recv_partial(
    comm: &(impl Communicator + ?Sized),
    source: usize,
) -> std::result::Result<Option<Vec<u8>>, CommError> {
    let (_, _, status) = comm.recv_bytes(Some(source), Some(PARTIAL_STATUS))?;
    match status.as_slice() {
        [0] => Ok(None),
        [1] => Ok(Some(comm.recv_bytes(Some(source), Some(PARTIAL_VALUE))?.2)),
        _ => Err(CommError::Protocol(
            "invalid reduction partial status".into(),
        )),
    }
}
