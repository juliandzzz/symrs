//! In-memory lattice interchange: LIME records, XML metadata and portable data profiles.

mod chroma;
mod json;
mod lime;
mod metadata;
mod profile;
mod profile_json;
mod profile_xml;
mod xml;

pub use chroma::{ChromaConfig, ChromaMeasurement};
pub use lime::{LimeError, LimeRecord, decode_lime, encode_lime};
pub use metadata::{IldgFormat, ScidacChecksum};
pub use profile::{CorrelatorSample, CorrelatorSeries, ExchangeOperator, LatticeExchange};
pub use profile_json::{parse_exchange_json, write_exchange_json};
pub use profile_xml::{parse_exchange_xml, write_exchange_xml};

/// Maximum input size of the XML and JSON exchange readers, in bytes.
pub const MAX_EXCHANGE_BYTES: usize = 1 << 20;

/// Failure reading an exchange document or mapping its domain objects.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ExchangeError {
    #[error("exchange limit exceeded: {0}")]
    Limit(&'static str),
    #[error("XML at byte {offset}: {reason}")]
    Xml { offset: usize, reason: &'static str },
    #[error("unsupported or invalid exchange schema: {0}")]
    Schema(String),
    #[error("JSON at byte {offset}: {reason}")]
    Json { offset: usize, reason: &'static str },
    #[error(transparent)]
    Wick(#[from] super::wick::WickError),
    #[error(transparent)]
    Cubic(#[from] super::irreps::IrrepError),
}

#[cfg(test)]
mod tests;
