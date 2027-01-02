//! Shared transport limits, error types, and byte collective contracts.

mod validation;

use std::{io, sync::Arc};

use thiserror::Error;

use crate::wire::{HEADER_LEN, MAX_PAYLOAD};

use self::validation::Fault;

pub(super) const MAX_MESSAGE: usize = HEADER_LEN + MAX_PAYLOAD;

/// Communication, peer, and collective errors.
#[derive(Debug, Error)]
pub enum CommError {
    #[error("transport I/O: {0}")]
    Io(#[from] io::Error),
    #[error("invalid cluster configuration: {0}")]
    InvalidConfig(String),
    #[error("transport protocol: {0}")]
    Protocol(String),
    #[error("rank {rank} is outside a communicator of size {size}")]
    InvalidRank { rank: usize, size: usize },
    #[error("message contains {actual} bytes, above the {MAX_MESSAGE}-byte limit")]
    PayloadTooLarge { actual: usize },
    #[error("rank {rank} disconnected")]
    PeerClosed {
        rank: usize,
        #[source]
        cause: Option<Arc<CommError>>,
    },
    #[error("no matching message can arrive")]
    NoMatchingMessage,
    #[error("collective payload count mismatch at rank {rank}: expected {expected}, got {actual}")]
    CollectiveCountMismatch {
        rank: usize,
        expected: usize,
        actual: usize,
    },
    #[error("reduction length mismatch at rank {rank}: expected {expected}, got {actual}")]
    ReductionLengthMismatch {
        rank: usize,
        expected: usize,
        actual: usize,
    },
}

/// An endpoint in a fixed, nonempty group of ranks numbered `0..size()`.
///
/// Each rank issues operations serially. All ranks must enter collectives in the same
/// order with the same roots. Collective message tags are reserved (`0xffff_f000..=u32::MAX`);
/// point-to-point code must not use them when sharing an endpoint with collectives.
/// Individual messages may contain at most 64 MiB plus 20 bytes. Collective input
/// validation errors are reported identically on every rank; transport failures do
/// not imply collective recovery.
pub trait Communicator {
    fn rank(&self) -> usize;
    fn size(&self) -> usize;

    /// Sends one message. Backends may block until the receiving rank makes progress.
    fn send_bytes(&self, dest: usize, tag: u32, payload: &[u8]) -> Result<(), CommError>;

    /// Receives a matching message in per-source order without discarding nonmatches.
    /// `None` is a wildcard.
    fn recv_bytes(
        &self,
        source: Option<usize>,
        tag: Option<u32>,
    ) -> Result<(usize, u32, Vec<u8>), CommError>;

    /// Copies the root’s value to the other ranks.
    fn broadcast_bytes(&self, root: usize, payload: &mut Vec<u8>) -> Result<(), CommError> {
        validate_rank(root, self.size())?;
        let tree = Tree::new(self, root);
        tree.check_root(|| Fault::payload(root, payload.len()))?;
        tree.broadcast(Tag::Broadcast, payload)
    }

    /// Collects values in rank order at `root`. Other ranks receive `None`.
    fn gather_bytes(&self, root: usize, local: &[u8]) -> Result<Option<Vec<Vec<u8>>>, CommError> {
        gather(self, root, local)
    }

    /// Returns every rank’s value in rank order, without concatenating values into a frame.
    fn allgather_bytes(&self, local: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        allgather(self, local)
    }

    /// Gives rank `i` the value `values[i]` supplied by the root.
    /// `values` must contain one entry per rank at the root and is ignored elsewhere.
    fn scatter_bytes(&self, root: usize, values: &[Vec<u8>]) -> Result<Vec<u8>, CommError> {
        scatter(self, root, values)
    }

    /// Sends `values[i]` to rank `i` and returns the received values in source-rank order.
    /// Each rank supplies one value per destination, including itself.
    fn alltoall_bytes(&self, values: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, CommError> {
        alltoall(self, values)
    }

    /// Elementwise sum. The default tree fixes the grouping for a given rank count;
    /// native overrides may use a different reduction order. Every rank reports
    /// the same error on a length mismatch.
    fn allreduce_f64_sum(&self, local: &[f64]) -> Result<Vec<f64>, CommError> {
        sum_f64(self, local)
    }

    /// Waits until every rank has entered the barrier.
    fn barrier(&self) -> Result<(), CommError> {
        Tree::new(self, 0).allreduce(Tag::Barrier, &mut Vec::new(), |_, _| {})
    }
}

pub(crate) fn validate_rank(rank: usize, size: usize) -> Result<(), CommError> {
    if rank >= size {
        return Err(CommError::InvalidRank { rank, size });
    }
    Ok(())
}

pub(crate) fn validate_payload(actual: usize) -> Result<(), CommError> {
    if actual > MAX_MESSAGE {
        return Err(CommError::PayloadTooLarge { actual });
    }
    Ok(())
}

fn gather(
    comm: &(impl Communicator + ?Sized),
    root: usize,
    local: &[u8],
) -> Result<Option<Vec<Vec<u8>>>, CommError> {
    let (rank, size) = (comm.rank(), comm.size());
    validate_rank(root, size)?;
    Tree::new(comm, root).agree(Fault::payload(rank, local.len()))?;
    if rank != root {
        comm.send_bytes(root, Tag::Gather as u32, local)?;
        return Ok(None);
    }
    (0..size)
        .map(|source| {
            if source == root {
                Ok(local.to_vec())
            } else {
                receive(comm, source, Tag::Gather)
            }
        })
        .collect::<Result<_, _>>()
        .map(Some)
}

fn allgather(comm: &(impl Communicator + ?Sized), local: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
    let (rank, size) = (comm.rank(), comm.size());
    Tree::new(comm, 0).agree(Fault::payload(rank, local.len()))?;
    let previous = |r| if r == 0 { size - 1 } else { r - 1 };
    let (prev, next) = (previous(rank), (rank + 1) % size);
    let mut values = vec![Vec::new(); size];
    values[rank] = local.to_vec();
    let mut origin = rank;
    for _ in 1..size {
        let incoming = previous(origin);
        // Odd ranks receive first, breaking the blocking-send cycle even on an odd ring.
        let value = if rank.is_multiple_of(2) {
            comm.send_bytes(next, Tag::Allgather as u32, &values[origin])?;
            receive(comm, prev, Tag::Allgather)?
        } else {
            let value = receive(comm, prev, Tag::Allgather)?;
            comm.send_bytes(next, Tag::Allgather as u32, &values[origin])?;
            value
        };
        values[incoming] = value;
        origin = incoming;
    }
    Ok(values)
}

fn scatter(
    comm: &(impl Communicator + ?Sized),
    root: usize,
    values: &[Vec<u8>],
) -> Result<Vec<u8>, CommError> {
    let size = comm.size();
    validate_rank(root, size)?;
    Tree::new(comm, root).check_root(|| Fault::outgoing(root, size, values))?;
    if comm.rank() != root {
        return receive(comm, root, Tag::Scatter);
    }
    for (dest, payload) in values.iter().enumerate() {
        if dest != root {
            comm.send_bytes(dest, Tag::Scatter as u32, payload)?;
        }
    }
    Ok(values[root].clone())
}

fn alltoall(
    comm: &(impl Communicator + ?Sized),
    values: &[Vec<u8>],
) -> Result<Vec<Vec<u8>>, CommError> {
    let (rank, size) = (comm.rank(), comm.size());
    Tree::new(comm, 0).agree(Fault::outgoing(rank, size, values))?;
    let mut received = vec![Vec::new(); size];
    received[rank] = values[rank].clone();
    // Each XOR mask is a matching; missing ranks in a truncated matching sit out.
    for mask in 1..size.next_power_of_two() {
        let peer = rank ^ mask;
        if peer >= size {
            continue;
        }
        received[peer] = if rank < peer {
            comm.send_bytes(peer, Tag::Alltoall as u32, &values[peer])?;
            receive(comm, peer, Tag::Alltoall)?
        } else {
            let value = receive(comm, peer, Tag::Alltoall)?;
            comm.send_bytes(peer, Tag::Alltoall as u32, &values[peer])?;
            value
        };
    }
    Ok(received)
}

fn sum_f64(comm: &(impl Communicator + ?Sized), local: &[f64]) -> Result<Vec<f64>, CommError> {
    let tree = Tree::new(comm, 0);
    check_reduction_length(comm.rank(), &tree, local.len())?;
    let byte_len = local.len().saturating_mul(size_of::<f64>());
    validate_payload(byte_len)?;
    if local.is_empty() {
        return Ok(Vec::new());
    }

    let mut sum = local.iter().flat_map(|x| x.to_le_bytes()).collect();
    tree.allreduce(Tag::Reduce, &mut sum, |sum, child| {
        // An empty packet propagates malformed data without skipping a tree edge.
        if child.len() != byte_len {
            sum.clear();
            return;
        }
        for (total, value) in sum
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(child.as_chunks::<8>().0)
        {
            *total = (f64::from_le_bytes(*total) + f64::from_le_bytes(*value)).to_le_bytes();
        }
    })?;
    tree.agree((sum.len() != byte_len).then(|| Fault::reduction_data(comm.rank())))?;
    Ok(sum
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(f64::from_le_bytes)
        .collect())
}

fn check_reduction_length<C: Communicator + ?Sized>(
    rank: usize,
    tree: &Tree<'_, C>,
    len: usize,
) -> Result<(), CommError> {
    let mut reference = if rank == 0 {
        (len as u64).to_le_bytes().to_vec()
    } else {
        Vec::new()
    };
    tree.broadcast(Tag::ReduceLen, &mut reference)?;
    let expected = <[u8; 8]>::try_from(reference.as_slice())
        .ok()
        .and_then(|bytes| usize::try_from(u64::from_le_bytes(bytes)).ok());
    tree.agree(match expected {
        Some(expected) if len != expected => Some(Fault::reduction_length(rank, expected, len)),
        Some(_) => None,
        None => Some(Fault::reduction_control(rank)),
    })
}

struct Tree<'a, C: ?Sized> {
    comm: &'a C,
    root: usize,
    offset: usize,
}

impl<'a, C: Communicator + ?Sized> Tree<'a, C> {
    fn new(comm: &'a C, root: usize) -> Self {
        let rank = comm.rank();
        let offset = if rank >= root {
            rank - root
        } else {
            comm.size() - (root - rank)
        };
        Self { comm, root, offset }
    }

    fn broadcast(&self, tag: Tag, bytes: &mut Vec<u8>) -> Result<(), CommError> {
        if let Some(parent) = self.parent() {
            *bytes = receive(self.comm, parent, tag)?;
        }
        // Start the deepest branch first to keep the blocking critical path logarithmic.
        for child in self.children().rev() {
            self.comm.send_bytes(child, tag as u32, bytes)?;
        }
        Ok(())
    }

    fn allreduce(
        &self,
        tag: Tag,
        bytes: &mut Vec<u8>,
        mut combine: impl FnMut(&mut Vec<u8>, Vec<u8>),
    ) -> Result<(), CommError> {
        for child in self.children() {
            combine(bytes, receive(self.comm, child, tag)?);
        }
        if let Some(parent) = self.parent() {
            self.comm.send_bytes(parent, tag as u32, bytes)?;
        }
        self.broadcast(tag, bytes)
    }

    fn check_root(&self, check: impl FnOnce() -> Option<Fault>) -> Result<(), CommError> {
        let mut bytes = Fault::encode(if self.offset == 0 { check() } else { None });
        self.broadcast(Tag::Check, &mut bytes)?;
        Fault::finish(&bytes)
    }

    fn agree(&self, fault: Option<Fault>) -> Result<(), CommError> {
        let mut bytes = Fault::encode(fault);
        self.allreduce(Tag::Check, &mut bytes, |current, next| {
            // The rank is the first big-endian word. An empty packet means success.
            if !next.is_empty() && (current.is_empty() || next < *current) {
                *current = next;
            }
        })?;
        Fault::finish(&bytes)
    }

    fn parent(&self) -> Option<usize> {
        (self.offset != 0).then(|| self.physical(self.offset & (self.offset - 1)))
    }

    fn children(&self) -> impl DoubleEndedIterator<Item = usize> + '_ {
        // An offset joins at its lowest set bit and forwards at all smaller steps.
        let available = self.comm.size() - self.offset - 1;
        let limit = if self.offset == 0 {
            available
        } else {
            available.min((1_usize << self.offset.trailing_zeros()) - 1)
        };
        let levels = usize::BITS - limit.leading_zeros();
        (0..levels).map(|bit| self.physical(self.offset + (1 << bit)))
    }

    fn physical(&self, offset: usize) -> usize {
        let unwrapped = self.comm.size() - self.root;
        if offset < unwrapped {
            self.root + offset
        } else {
            offset - unwrapped
        }
    }
}

#[derive(Clone, Copy)]
#[repr(u32)]
enum Tag {
    Broadcast = 0xffff_f000,
    Gather,
    Allgather,
    Scatter,
    Alltoall,
    Reduce,
    ReduceLen,
    Barrier,
    Check,
}

fn receive(
    comm: &(impl Communicator + ?Sized),
    source: usize,
    tag: Tag,
) -> Result<Vec<u8>, CommError> {
    comm.recv_bytes(Some(source), Some(tag as u32))
        .map(|(_, _, bytes)| bytes)
}
