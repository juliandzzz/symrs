//! Common imports for implementing and running a distributed workload.
//!
//! ```
//! use symrs_distributed::prelude::*;
//!
//! let item = Some(("weight".to_owned(), 1.5_f64));
//! let codec = Option::<(String, f64)>::CODEC;
//! let bytes = codec.encode(&item)?;
//! assert_eq!(codec.decode(&bytes)?, item);
//! # Ok::<(), DistError>(())
//! ```

pub use crate::scheduler::{Reduction, ScheduleMode, ScheduleOptions};
pub use crate::transport::{
    CommError, Communicator, LocalCluster, TcpClusterConfig, TcpCommunicator,
};
pub use crate::wire::{Codec, WireCodec};
pub use crate::{CheckpointStore, DistError, Result};
