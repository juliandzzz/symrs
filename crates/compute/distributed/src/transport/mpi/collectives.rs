//! Native agreement and checked layouts for MPI’s variable-count collectives.

use mpi::{
    Count, Rank,
    collective::SystemOperation,
    datatype::{Partition, PartitionMut},
    topology::Process,
    traits::{Communicator as _, CommunicatorCollectives, Root},
};

use super::{CommError, Communicator, MpiCommunicator, validate_rank};
use crate::transport::protocol::MAX_MESSAGE;

impl MpiCommunicator<'_> {
    pub(super) fn collective_root(&self, root: usize) -> Result<Process<'_>, CommError> {
        let [min, max] = self.collective_bounds(root);
        if min != max {
            return Err(CommError::Protocol(format!(
                "collective roots differ: {min} and {max}"
            )));
        }
        validate_rank(root, self.size())?;
        Ok(self.comm.process_at_rank(root as Rank))
    }

    pub(super) fn agree_reduction_width(&self, width: usize) -> Result<(), CommError> {
        let [min, max] = self.collective_bounds(width);
        if min == max {
            return Ok(());
        }

        let mut widths = vec![0; self.size()];
        self.comm.all_gather_into(&width, &mut widths[..]);
        let expected = widths[0];
        let (rank, actual) = widths
            .into_iter()
            .enumerate()
            .find(|&(_, actual)| actual != expected)
            .expect("the collective found differing widths");
        Err(CommError::ReductionLengthMismatch {
            rank,
            expected,
            actual,
        })
    }

    pub(super) fn agree_layout<T>(&self, local: LayoutResult<T>) -> Result<T, CommError> {
        let candidate = if local.is_err() {
            self.comm.rank()
        } else {
            Rank::MAX
        };
        let mut first = Rank::MAX;
        self.comm
            .all_reduce_into(&candidate, &mut first, SystemOperation::min());
        if first == Rank::MAX {
            Ok(local.expect("no rank failed layout validation"))
        } else {
            self.agree_layout_at(&self.comm.process_at_rank(first), local)
        }
    }

    pub(super) fn agree_layout_at<T>(
        &self,
        root: &Process<'_>,
        local: LayoutResult<T>,
    ) -> Result<T, CommError> {
        let mut status = local.as_ref().err().map_or([0, 0], |error| error.encode());
        root.broadcast_into(&mut status[..]);
        if let Some(error) = LayoutError::decode(status) {
            return Err(error.into_comm_error(root.rank() as usize, self.size()));
        }
        Ok(local.expect("the collective found no layout error"))
    }

    fn collective_bounds(&self, value: usize) -> [usize; 2] {
        // Reversing the second value computes both extrema in one MPI_Allreduce.
        let mut bounds = [0; 2];
        self.comm.all_reduce_into(
            &[value, !value][..],
            &mut bounds[..],
            SystemOperation::min(),
        );
        [bounds[0], !bounds[1]]
    }
}

/// Contiguous byte partitions in MPI peer order, with representable counts and displacements.
pub(super) struct ByteLayout {
    counts: Vec<Count>,
    displacements: Vec<Count>,
    total: Count,
}

impl ByteLayout {
    pub(super) fn outgoing(values: &[Vec<u8>], size: usize) -> LayoutResult<Self> {
        if values.len() != size {
            return Err(LayoutError::WrongWidth(values.len()));
        }
        Self::from_lengths(values.iter().map(Vec::len))
    }

    pub(super) fn from_lengths(lengths: impl Iterator<Item = usize>) -> LayoutResult<Self> {
        const { assert!(MAX_MESSAGE <= Count::MAX as usize) };
        let counts = lengths
            .map(|length| {
                if length > MAX_MESSAGE {
                    Err(LayoutError::PartTooLarge(length))
                } else {
                    Ok(length as Count)
                }
            })
            .collect::<Result<_, _>>()?;
        Self::from_counts(counts)
    }

    pub(super) fn from_counts(counts: Vec<Count>) -> LayoutResult<Self> {
        // rsmpi’s Partition also represents the backing buffer length as an MPI Count.
        let mut total: Count = 0;
        let mut displacements = Vec::with_capacity(counts.len());
        for &count in &counts {
            displacements.push(total);
            total = total
                .checked_add(count)
                .ok_or(LayoutError::AggregateTooLarge)?;
        }
        Ok(Self {
            counts,
            displacements,
            total,
        })
    }

    pub(super) fn counts(&self) -> &[Count] {
        &self.counts
    }

    pub(super) fn pack(&self, values: &[Vec<u8>]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.total as usize);
        for value in values {
            bytes.extend_from_slice(value);
        }
        bytes
    }

    pub(super) fn partition<'a>(
        &'a self,
        bytes: &'a [u8],
    ) -> Partition<'a, [u8], &'a [Count], &'a [Count]> {
        Partition::new(
            byte_buffer(bytes),
            &self.counts[..],
            &self.displacements[..],
        )
    }

    pub(super) fn receive<F>(&self, receive: F) -> Vec<Vec<u8>>
    where
        F: FnOnce(&mut PartitionMut<'_, [u8], &[Count], &[Count]>),
    {
        let bytes = receive_bytes(self.total as usize, |buffer| {
            receive(&mut PartitionMut::new(
                buffer,
                &self.counts[..],
                &self.displacements[..],
            ));
        });
        self.counts
            .iter()
            .zip(&self.displacements)
            .map(|(&count, &start)| bytes[start as usize..(start + count) as usize].to_vec())
            .collect()
    }
}

pub(super) type LayoutResult<T> = Result<T, LayoutError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LayoutError {
    WrongWidth(usize),
    PartTooLarge(usize),
    AggregateTooLarge,
}

impl LayoutError {
    pub(super) fn into_comm_error(self, rank: usize, size: usize) -> CommError {
        match self {
            Self::WrongWidth(actual) => CommError::CollectiveCountMismatch {
                rank,
                expected: size,
                actual,
            },
            Self::PartTooLarge(actual) => CommError::PayloadTooLarge { actual },
            Self::AggregateTooLarge => CommError::Protocol(format!(
                "MPI collective byte layout at rank {rank} exceeds the {}-byte count/displacement limit",
                Count::MAX
            )),
        }
    }

    fn encode(self) -> [usize; 2] {
        match self {
            Self::WrongWidth(actual) => [1, actual],
            Self::PartTooLarge(actual) => [2, actual],
            Self::AggregateTooLarge => [3, 0],
        }
    }

    fn decode([kind, actual]: [usize; 2]) -> Option<Self> {
        match kind {
            0 => None,
            1 => Some(Self::WrongWidth(actual)),
            2 => Some(Self::PartTooLarge(actual)),
            3 => Some(Self::AggregateTooLarge),
            _ => unreachable!("status was produced by LayoutError::encode"),
        }
    }
}

// Open MPI uses address 1 for MPI_IN_PLACE, which is also Rust’s dangling empty u8
// buffer pointer. Give zero-count buffers real addresses without changing their counts.
pub(super) fn byte_buffer(bytes: &[u8]) -> &[u8] {
    static STORAGE: [u8; 1] = [0];
    if bytes.is_empty() {
        &STORAGE[..0]
    } else {
        bytes
    }
}

pub(super) fn receive_bytes(length: usize, receive: impl FnOnce(&mut [u8])) -> Vec<u8> {
    let mut bytes = vec![0; length];
    with_byte_buffer_mut(&mut bytes, receive);
    bytes
}

pub(super) fn with_byte_buffer_mut(bytes: &mut [u8], receive: impl FnOnce(&mut [u8])) {
    if bytes.is_empty() {
        receive(&mut [0_u8; 1][..0]);
    } else {
        receive(bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_rejects_aggregate_overflow_without_allocating_payloads() {
        let limit = Count::MAX as usize;
        let parts =
            std::iter::repeat_n(MAX_MESSAGE, limit / MAX_MESSAGE).chain([limit % MAX_MESSAGE]);
        let full = ByteLayout::from_lengths(parts.clone().chain([0])).unwrap();
        assert_eq!(full.total, Count::MAX);
        assert_eq!(full.displacements.last(), Some(&Count::MAX));
        let error = ByteLayout::from_lengths(parts.chain([1])).err();
        assert_eq!(error, Some(LayoutError::AggregateTooLarge));
    }
}
