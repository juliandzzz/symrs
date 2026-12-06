//! Typed collectives over a rank-oriented [`Communicator`].
//!
//! Ranks must call the same collective in the same order, with the same root (if
//! applicable). Local validation and codec or reduction failures are agreed
//! before any rank returns; these failures do not prevent reuse of the
//! communicator. An encoding that exceeds the transport message size limit is
//! a local failure. The first local failure in rank order within each phase
//! is reported on all ranks. Transport failures are not recoverable by this protocol.
//! Tags `0xffff_d000..=0xffff_d0ff` are reserved for these collectives.

mod reduction;

pub use reduction::{allreduce_with, reduce_with};

use crate::coordination::check_collective_status;
use crate::transport::{Communicator, validate_payload, validate_rank};
use crate::wire::Codec;
use crate::{DistError, Result};

/// Broadcasts the root’s value to every rank. Only the root’s `value` is used.
///
/// # Errors
/// Returns an error on every rank for an invalid root, a missing root value,
/// or a codec failure. Transport failures may also be reported.
pub fn broadcast_value<T>(
    comm: &(impl Communicator + ?Sized),
    root: usize,
    value: Option<&T>,
    codec: &Codec<T>,
) -> Result<T> {
    validate_rank(root, comm.size())?;
    let encoded = if comm.rank() == root {
        value
            .ok_or_else(|| DistError::Workload("missing broadcast value at root".into()))
            .and_then(|value| encode(codec, value))
    } else {
        Ok(Vec::new())
    };
    let mut bytes = agree(comm, encoded)?;
    comm.broadcast_bytes(root, &mut bytes)?;
    agree(comm, codec.decode(&bytes))
}

/// Sends `values[rank]` from the root to each rank. Non-root slices are ignored.
///
/// # Errors
/// Returns an error on every rank for an invalid root, an incorrect number of
/// root values, or a codec failure. Transport failures may also be reported.
pub fn scatter_values<T>(
    comm: &(impl Communicator + ?Sized),
    root: usize,
    values: &[T],
    codec: &Codec<T>,
) -> Result<T> {
    validate_rank(root, comm.size())?;
    let encoded = if comm.rank() == root {
        encode_rank_values(comm.size(), values, codec)
    } else {
        Ok(Vec::new())
    };
    let bytes = comm.scatter_bytes(root, &agree(comm, encoded)?)?;
    agree(comm, codec.decode(&bytes))
}

/// Collects one value per rank in ascending rank order at the root.
/// Non-root ranks return `None`.
///
/// # Errors
/// Returns an error on every rank for an invalid root or a codec failure.
/// Transport failures may also be reported.
pub fn gather_values<T>(
    comm: &(impl Communicator + ?Sized),
    root: usize,
    local: &T,
    codec: &Codec<T>,
) -> Result<Option<Vec<T>>> {
    validate_rank(root, comm.size())?;
    let bytes = comm.gather_bytes(root, &agree(comm, encode(codec, local))?)?;
    agree(
        comm,
        bytes.map(|bytes| decode_values(codec, bytes)).transpose(),
    )
}

/// Collects one value per rank in ascending rank order at every rank.
///
/// # Errors
/// Returns an error on every rank for a codec failure. Transport failures may
/// also be reported.
pub fn allgather_values<T>(
    comm: &(impl Communicator + ?Sized),
    local: &T,
    codec: &Codec<T>,
) -> Result<Vec<T>> {
    let bytes = comm.allgather_bytes(&agree(comm, encode(codec, local))?)?;
    agree(comm, decode_values(codec, bytes))
}

/// Sends `values[dest]` to each destination. The result is in source rank order.
///
/// # Errors
/// Returns an error on every rank for an incorrect number of outgoing values
/// or a codec failure. Transport failures may also be reported.
pub fn alltoall_values<T>(
    comm: &(impl Communicator + ?Sized),
    values: &[T],
    codec: &Codec<T>,
) -> Result<Vec<T>> {
    let bytes = comm.alltoall_bytes(&agree(
        comm,
        encode_rank_values(comm.size(), values, codec),
    )?)?;
    agree(comm, decode_values(codec, bytes))
}

fn agree<T>(comm: &(impl Communicator + ?Sized), local: Result<T>) -> Result<T> {
    check_collective_status(comm, local.as_ref().err())?;
    local
}

fn encode_rank_values<T>(size: usize, values: &[T], codec: &Codec<T>) -> Result<Vec<Vec<u8>>> {
    if values.len() != size {
        return Err(DistError::Workload(format!(
            "expected {size} values (one per rank), got {}",
            values.len()
        )));
    }
    values.iter().map(|value| encode(codec, value)).collect()
}

fn encode<T>(codec: &Codec<T>, value: &T) -> Result<Vec<u8>> {
    let bytes = codec.encode(value)?;
    validate_payload(bytes.len())?;
    Ok(bytes)
}

fn decode_values<T>(codec: &Codec<T>, bytes: Vec<Vec<u8>>) -> Result<Vec<T>> {
    bytes
        .into_iter()
        .map(|bytes| codec.decode(&bytes))
        .collect()
}
