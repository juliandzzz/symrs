//! Transport, typed collectives, hybrid scheduling, and cross-engine CAS workloads.

mod checkpoint;
pub mod collectives;
mod coordination;
pub mod prelude;
pub mod scheduler;
pub mod transport;
pub mod wire;
pub mod workloads;

pub use checkpoint::CheckpointStore;
pub use transport::{CommError, Communicator, LocalCluster, TcpClusterConfig, TcpCommunicator};

/// Errors from the transport, wire format, checkpoint I/O or a distributed workload.
#[derive(Debug, thiserror::Error)]
pub enum DistError {
    #[error(transparent)]
    Comm(#[from] CommError),
    #[error(transparent)]
    Wire(#[from] wire::WireError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Workload(String),
    #[error("rank {rank}: {message}")]
    Peer { rank: usize, message: String },
}

pub type Result<T> = std::result::Result<T, DistError>;
