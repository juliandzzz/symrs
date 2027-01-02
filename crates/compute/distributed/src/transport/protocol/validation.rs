//! Bounded error reports for collective preflight and result validation.

use super::{CommError, validate_payload};

pub(super) struct Fault {
    rank: usize,
    reason: Reason,
    expected: usize,
    actual: usize,
}

#[repr(u64)]
enum Reason {
    Payload = 1,
    Count,
    ReductionLength,
    ReductionControl,
    ReductionData,
}

impl Fault {
    pub(super) fn payload(rank: usize, actual: usize) -> Option<Self> {
        validate_payload(actual)
            .err()
            .map(|_| Self::new(rank, Reason::Payload, 0, actual))
    }

    pub(super) fn outgoing(rank: usize, expected: usize, values: &[Vec<u8>]) -> Option<Self> {
        if values.len() != expected {
            return Some(Self::new(rank, Reason::Count, expected, values.len()));
        }
        values
            .iter()
            .find_map(|value| Self::payload(rank, value.len()))
    }

    pub(super) fn reduction_length(rank: usize, expected: usize, actual: usize) -> Self {
        Self::new(rank, Reason::ReductionLength, expected, actual)
    }

    pub(super) fn reduction_control(rank: usize) -> Self {
        Self::new(rank, Reason::ReductionControl, 0, 0)
    }

    pub(super) fn reduction_data(rank: usize) -> Self {
        Self::new(rank, Reason::ReductionData, 0, 0)
    }

    pub(super) fn encode(fault: Option<Self>) -> Vec<u8> {
        let Some(fault) = fault else {
            return Vec::new();
        };
        [
            fault.rank as u64,
            fault.reason as u64,
            fault.expected as u64,
            fault.actual as u64,
        ]
        .into_iter()
        .flat_map(u64::to_be_bytes)
        .collect()
    }

    pub(super) fn finish(bytes: &[u8]) -> Result<(), CommError> {
        if bytes.is_empty() {
            return Ok(());
        }
        let invalid = || CommError::Protocol("invalid collective agreement".into());
        let ([rank, reason, expected, actual], []) = bytes.as_chunks::<8>() else {
            return Err(invalid());
        };
        let size = |word| usize::try_from(u64::from_be_bytes(word)).map_err(|_| invalid());
        let (rank, expected, actual) = (size(*rank)?, size(*expected)?, size(*actual)?);
        Err(match u64::from_be_bytes(*reason) {
            n if n == Reason::Payload as u64 => CommError::PayloadTooLarge { actual },
            n if n == Reason::Count as u64 => CommError::CollectiveCountMismatch {
                rank,
                expected,
                actual,
            },
            n if n == Reason::ReductionLength as u64 => CommError::ReductionLengthMismatch {
                rank,
                expected,
                actual,
            },
            n if n == Reason::ReductionControl as u64 => {
                CommError::Protocol("invalid reduction length agreement".into())
            }
            n if n == Reason::ReductionData as u64 => {
                CommError::Protocol("invalid reduction payload length".into())
            }
            _ => invalid(),
        })
    }

    fn new(rank: usize, reason: Reason, expected: usize, actual: usize) -> Self {
        Self {
            rank,
            reason,
            expected,
            actual,
        }
    }
}
