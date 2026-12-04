use std::{cell::RefCell, collections::VecDeque, marker::PhantomData, rc::Rc};

use mpi::{
    Rank,
    collective::SystemOperation,
    environment::Universe,
    topology::SimpleCommunicator,
    traits::{Communicator as _, CommunicatorCollectives, Destination, Equivalence, Root, Source},
};

use super::{
    mailbox::{Message, matches, take_matching},
    protocol::{CommError, Communicator, validate_payload, validate_rank},
};

mod collectives;

use collectives::{ByteLayout, byte_buffer, receive_bytes, with_byte_buffer_mut};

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
