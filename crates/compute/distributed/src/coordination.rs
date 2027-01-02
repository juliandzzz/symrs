use crate::transport::Communicator;
use crate::{DistError, Result};

const STATUS_TREE_TAG: u32 = 0xffff_d100;

/// Broadcast rank-zero configuration, then agree on initialization before dispatch.
pub(crate) fn prepare_on_each_rank<T>(
    comm: &(impl Communicator + ?Sized),
    encode_root: impl FnOnce() -> Result<Vec<u8>>,
    prepare: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    let bytes = broadcast_root_result(comm, encode_root)?;
    let local = prepare(&bytes);
    check_collective_status(comm, local.as_ref().err())?;
    local
}

pub(crate) fn broadcast_root_result(
    comm: &(impl Communicator + ?Sized),
    root: impl FnOnce() -> Result<Vec<u8>>,
) -> Result<Vec<u8>> {
    let result = if comm.rank() == 0 {
        root()
    } else {
        Ok(Vec::new())
    };
    broadcast_root_status(comm, result.as_ref().err())?;
    let mut bytes = result?;
    comm.broadcast_bytes(0, &mut bytes)?;
    Ok(bytes)
}

pub(crate) fn broadcast_root_status(
    comm: &(impl Communicator + ?Sized),
    failure: Option<&DistError>,
) -> Result<()> {
    let mut status = encode_status(0, failure);
    comm.broadcast_bytes(0, &mut status)?;
    check_status(comm.size(), &status)
}

/// Agree on rank-local setup failures before any rank enters the next collective.
pub(crate) fn check_collective_status(
    comm: &(impl Communicator + ?Sized),
    failure: Option<&DistError>,
) -> Result<()> {
    let rank = comm.rank();
    let mut status = encode_status(rank, failure);
    // Each surviving rank represents a contiguous interval. Preserve its first error.
    let mut step = 1;
    while step < comm.size() {
        if rank & step != 0 {
            comm.send_bytes(rank - step, STATUS_TREE_TAG, &status)?;
            break;
        }
        let peer = rank | step;
        if peer < comm.size() {
            let (_, _, right) = comm.recv_bytes(Some(peer), Some(STATUS_TREE_TAG))?;
            if status.is_empty() {
                status = right;
            }
        }
        step = step.saturating_mul(2);
    }
    comm.broadcast_bytes(0, &mut status)?;
    check_status(comm.size(), &status)
}

fn encode_status(rank: usize, failure: Option<&DistError>) -> Vec<u8> {
    match failure {
        None => Vec::new(),
        Some(DistError::Peer { rank, message }) => encode_error(*rank, message),
        Some(error) => encode_error(rank, &error.to_string()),
    }
}

fn encode_error(rank: usize, message: &str) -> Vec<u8> {
    let mut bytes = (rank as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&message.as_bytes()[..message.floor_char_boundary(4096)]);
    bytes
}

fn check_status(size: usize, bytes: &[u8]) -> Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    if let Some((rank, message)) = bytes.split_first_chunk()
        && let Ok(rank) = usize::try_from(u64::from_le_bytes(*rank))
        && rank < size
        && let Ok(message) = std::str::from_utf8(message)
    {
        return Err(DistError::Peer {
            rank,
            message: message.to_owned(),
        });
    }
    Err(DistError::Workload(
        "invalid collective status packet".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LocalCluster;

    #[test]
    fn first_setup_failure_reaches_every_rank_and_next_collective_can_run() {
        LocalCluster::run(7, |comm| {
            let result = prepare_on_each_rank(
                comm,
                || Ok(b"config".to_vec()),
                |bytes| {
                    assert_eq!(bytes, b"config");
                    if matches!(comm.rank(), 2 | 4) {
                        Err(DistError::Workload(format!("bad rank {}", comm.rank())))
                    } else {
                        Ok(())
                    }
                },
            );
            assert!(
                matches!(result, Err(DistError::Peer { rank: 2, message }) if message == "bad rank 2")
            );
            assert_eq!(
                prepare_on_each_rank(comm, || Ok(vec![7]), |bytes| Ok(bytes[0])).unwrap(),
                7
            );
        });
    }
}
