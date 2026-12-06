use std::{cell::RefCell, collections::VecDeque, marker::PhantomData, rc::Rc};

use mpi::{
    Count, Rank,
    collective::SystemOperation,
    datatype::{Partition, PartitionMut},
    environment::Universe,
    topology::{Process, SimpleCommunicator},
    traits::{Communicator as _, CommunicatorCollectives, Destination, Equivalence, Root, Source},
};

use super::{
    mailbox::{Message, matches, take_matching},
    protocol::{CommError, Communicator, MAX_MESSAGE, validate_payload, validate_rank},
};

const PHYSICAL_TAG: mpi::Tag = 0;
const LOGICAL_TAG_BYTES: usize = size_of::<u32>();

/// An MPI endpoint with a private MPI communication context.
///
/// Keep the endpoint on the MPI calling thread; initialize with `Threading::Funneled`
/// or stronger when also using worker threads. Remote sends use MPI’s blocking standard
/// mode: two ranks must not rely on MPI buffering when sending to each other before
/// receiving. Native MPI failures follow the MPI runtime’s error policy.
/// Variable-count collectives reject contiguous layouts exceeding MPI’s signed count limit.
pub struct MpiCommunicator<'mpi> {
    comm: SimpleCommunicator,
    pending: RefCell<VecDeque<Message>>,
    _thread_and_universe: PhantomData<(&'mpi Universe, Rc<()>)>,
}

impl<'mpi> MpiCommunicator<'mpi> {
    /// Collectively duplicates `MPI_COMM_WORLD` so unrelated MPI traffic cannot interfere.
    pub fn world(universe: &'mpi Universe) -> Self {
        Self {
            comm: universe.world().duplicate(),
            pending: RefCell::default(),
            _thread_and_universe: PhantomData,
        }
    }

    fn recv_envelope(&self, source: Option<usize>) -> Result<Message, CommError> {
        // This context has a single receiver, so a separate probe can bound the allocation
        // before receiving without another receive racing it.
        let status = match source {
            Some(rank) => self
                .comm
                .process_at_rank(rank as Rank)
                .probe_with_tag(PHYSICAL_TAG),
            None => self.comm.any_process().probe_with_tag(PHYSICAL_TAG),
        };
        let count = usize::try_from(status.count(u8::equivalent_datatype()))
            .map_err(|_| CommError::Protocol("invalid MPI byte count".into()))?;
        let payload_len = count
            .checked_sub(LOGICAL_TAG_BYTES)
            .ok_or_else(|| CommError::Protocol("missing MPI logical tag".into()))?;
        validate_payload(payload_len)?;
        let rank = status.source_rank();
        let mut envelope = vec![0_u8; count];
        self.comm
            .process_at_rank(rank)
            .receive_into_with_tag(&mut envelope, PHYSICAL_TAG);
        let tag = u32::from_le_bytes(envelope[payload_len..].try_into().unwrap());
        envelope.truncate(payload_len);
        Ok((rank as usize, tag, envelope))
    }

    fn collective_root(&self, root: usize) -> Result<Process<'_>, CommError> {
        let [min, max] = self.collective_bounds(root);
        if min != max {
            return Err(CommError::Protocol(format!(
                "collective roots differ: {min} and {max}"
            )));
        }
        validate_rank(root, self.size())?;
        Ok(self.comm.process_at_rank(root as Rank))
    }

    fn agree_reduction_width(&self, width: usize) -> Result<(), CommError> {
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

    fn agree_layout<T>(&self, local: LayoutResult<T>) -> Result<T, CommError> {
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

    fn agree_layout_at<T>(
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

impl Communicator for MpiCommunicator<'_> {
    fn rank(&self) -> usize {
        self.comm.rank() as usize
    }

    fn size(&self) -> usize {
        self.comm.size() as usize
    }

    fn send_bytes(&self, dest: usize, tag: u32, payload: &[u8]) -> Result<(), CommError> {
        validate_rank(dest, self.size())?;
        validate_payload(payload.len())?;
        if dest == self.rank() {
            self.pending
                .borrow_mut()
                .push_back((dest, tag, payload.to_vec()));
        } else {
            let mut envelope = Vec::with_capacity(payload.len() + LOGICAL_TAG_BYTES);
            envelope.extend_from_slice(payload);
            envelope.extend_from_slice(&tag.to_le_bytes());
            self.comm
                .process_at_rank(dest as Rank)
                .send_with_tag(&envelope, PHYSICAL_TAG);
        }
        Ok(())
    }

    fn recv_bytes(&self, source: Option<usize>, tag: Option<u32>) -> Result<Message, CommError> {
        if let Some(rank) = source {
            validate_rank(rank, self.size())?;
        }
        let mut pending = self.pending.borrow_mut();
        if let Some(message) = take_matching(&mut pending, source, tag) {
            return Ok(message);
        }
        if source == Some(self.rank()) || self.size() == 1 {
            return Err(CommError::NoMatchingMessage);
        }
        loop {
            let message = self.recv_envelope(source)?;
            if matches(&message, source, tag) {
                return Ok(message);
            }
            pending.push_back(message);
        }
    }

    fn broadcast_bytes(&self, root: usize, payload: &mut Vec<u8>) -> Result<(), CommError> {
        let root = self.collective_root(root)?;
        let mut length = payload.len();
        root.broadcast_into(&mut length);
        validate_payload(length)?;
        payload.resize(length, 0);
        with_byte_buffer_mut(payload, |buffer| root.broadcast_into(buffer));
        Ok(())
    }

    fn gather_bytes(&self, root: usize, local: &[u8]) -> Result<Option<Vec<Vec<u8>>>, CommError> {
        let root = self.collective_root(root)?;
        let layout = if self.comm.rank() == root.rank() {
            let mut lengths = vec![0; self.size()];
            root.gather_into_root(&local.len(), &mut lengths[..]);
            ByteLayout::from_lengths(lengths.into_iter()).map(Some)
        } else {
            root.gather_into(&local.len());
            Ok(None)
        };
        if let Some(layout) = self.agree_layout_at(&root, layout)? {
            Ok(Some(layout.receive(|buffer| {
                root.gather_varcount_into_root(byte_buffer(local), buffer);
            })))
        } else {
            root.gather_varcount_into(byte_buffer(local));
            Ok(None)
        }
    }

    fn allgather_bytes(&self, local: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        let mut lengths = vec![0; self.size()];
        self.comm.all_gather_into(&local.len(), &mut lengths[..]);
        let layout = ByteLayout::from_lengths(lengths.into_iter())
            .map_err(|error| error.into_comm_error(0, self.size()))?;
        Ok(layout.receive(|buffer| {
            self.comm
                .all_gather_varcount_into(byte_buffer(local), buffer)
        }))
    }

    fn scatter_bytes(&self, root: usize, values: &[Vec<u8>]) -> Result<Vec<u8>, CommError> {
        let root = self.collective_root(root)?;
        let layout = (self.comm.rank() == root.rank())
            .then(|| ByteLayout::outgoing(values, self.size()))
            .transpose();
        let mut count = 0;
        if let Some(layout) = self.agree_layout_at(&root, layout)? {
            root.scatter_into_root(layout.counts(), &mut count);
            let bytes = layout.pack(values);
            Ok(receive_bytes(count as usize, |buffer| {
                root.scatter_varcount_into_root(&layout.partition(&bytes), buffer);
            }))
        } else {
            root.scatter_into(&mut count);
            Ok(receive_bytes(count as usize, |buffer| {
                root.scatter_varcount_into(buffer);
            }))
        }
    }

    fn alltoall_bytes(&self, values: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, CommError> {
        let outgoing = self.agree_layout(ByteLayout::outgoing(values, self.size()))?;
        let mut counts = vec![0; self.size()];
        self.comm
            .all_to_all_into(outgoing.counts(), &mut counts[..]);
        let incoming = self.agree_layout(ByteLayout::from_counts(counts))?;
        let bytes = outgoing.pack(values);
        let send = outgoing.partition(&bytes);
        Ok(incoming.receive(|recv| self.comm.all_to_all_varcount_into(&send, recv)))
    }

    fn allreduce_f64_sum(&self, local: &[f64]) -> Result<Vec<f64>, CommError> {
        self.agree_reduction_width(local.len())?;
        validate_payload(local.len().saturating_mul(size_of::<f64>()))?;
        let mut sum = vec![0.0; local.len()];
        self.comm
            .all_reduce_into(local, &mut sum[..], SystemOperation::sum());
        Ok(sum)
    }

    fn barrier(&self) -> Result<(), CommError> {
        self.comm.barrier();
        Ok(())
    }
}

/// Contiguous byte partitions in MPI peer order, with representable counts and displacements.
struct ByteLayout {
    counts: Vec<Count>,
    displacements: Vec<Count>,
    total: Count,
}

impl ByteLayout {
    fn outgoing(values: &[Vec<u8>], size: usize) -> LayoutResult<Self> {
        if values.len() != size {
            return Err(LayoutError::WrongWidth(values.len()));
        }
        Self::from_lengths(values.iter().map(Vec::len))
    }

    fn from_lengths(lengths: impl Iterator<Item = usize>) -> LayoutResult<Self> {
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

    fn from_counts(counts: Vec<Count>) -> LayoutResult<Self> {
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

    fn counts(&self) -> &[Count] {
        &self.counts
    }

    fn pack(&self, values: &[Vec<u8>]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.total as usize);
        for value in values {
            bytes.extend_from_slice(value);
        }
        bytes
    }

    fn partition<'a>(&'a self, bytes: &'a [u8]) -> Partition<'a, [u8], &'a [Count], &'a [Count]> {
        Partition::new(
            byte_buffer(bytes),
            &self.counts[..],
            &self.displacements[..],
        )
    }

    fn receive<F>(&self, receive: F) -> Vec<Vec<u8>>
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

type LayoutResult<T> = Result<T, LayoutError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LayoutError {
    WrongWidth(usize),
    PartTooLarge(usize),
    AggregateTooLarge,
}

impl LayoutError {
    fn into_comm_error(self, rank: usize, size: usize) -> CommError {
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
fn byte_buffer(bytes: &[u8]) -> &[u8] {
    static STORAGE: [u8; 1] = [0];
    if bytes.is_empty() {
        &STORAGE[..0]
    } else {
        bytes
    }
}

fn receive_bytes(length: usize, receive: impl FnOnce(&mut [u8])) -> Vec<u8> {
    let mut bytes = vec![0; length];
    with_byte_buffer_mut(&mut bytes, receive);
    bytes
}

fn with_byte_buffer_mut(bytes: &mut [u8], receive: impl FnOnce(&mut [u8])) {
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
