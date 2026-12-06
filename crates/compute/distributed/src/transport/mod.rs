//! Rank-oriented communication and deterministic byte collectives.

mod local;
mod mailbox;
#[cfg(feature = "mpi")]
mod mpi;
mod protocol;
mod tcp;

pub use local::{LocalCluster, LocalCommunicator};
#[cfg(feature = "mpi")]
pub use mpi::MpiCommunicator;
pub use protocol::{CommError, Communicator};
pub(crate) use protocol::{validate_payload, validate_rank};
pub use tcp::{TcpClusterConfig, TcpCommunicator};

#[cfg(test)]
mod tests;
