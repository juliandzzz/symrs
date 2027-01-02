//! Versioned, little-endian binary frames for bounded, borrowed decoding.

pub mod codecs;

use symrs_core::{BudgetExceeded, Cancelled};

pub use codecs::{ProofStreamDecoder, ProofStreamEncoder, WireCodec};
pub use symrs::io::binary::{StreamDecoder, StreamEncoder, StreamError, StreamStats};

const MAGIC: [u8; 4] = *b"SYMR";
const VERSION: u16 = 1;
pub(crate) const HEADER_LEN: usize = 20;
/// Maximum body size, excluding the fixed frame header.
pub const MAX_PAYLOAD: usize = 64 * 1024 * 1024;

/// A framing, value validation or cancellation error during wire processing.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum WireError {
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error("wire payload exceeds {MAX_PAYLOAD} bytes")]
    Limit,
    #[error("invalid SYMR magic")]
    Magic,
    #[error("unsupported SYMR version {0}")]
    Version(u16),
    #[error("unexpected SYMR frame kind: {actual:#x}, expected {expected:#x}")]
    Kind { expected: u16, actual: u16 },
    #[error("truncated SYMR frame")]
    Truncated,
    #[error("trailing bytes in SYMR frame")]
    Trailing,
    #[error("SYMR checksum mismatch")]
    Checksum,
    #[error("wire value nesting is too deep")]
    ValueDepth,
    #[error("wire value contains too many items")]
    ValueItems,
    #[error("wire integer magnitude is too large")]
    IntegerLimit,
    #[error("unexpected wire type in value schema: {actual:#x}, expected {expected:#x}")]
    ValueType { expected: u8, actual: u8 },
    #[error("invalid wire value: {0}")]
    InvalidValue(&'static str),
}

impl From<BudgetExceeded> for WireError {
    fn from(error: BudgetExceeded) -> Self {
        match error {
            BudgetExceeded::Cancelled(reason) => Self::Cancelled(reason),
            BudgetExceeded::Exhausted { .. } | BudgetExceeded::Overflow => Self::ValueItems,
        }
    }
}

/// A byte-exact round trip for one item or result transferred between ranks.
pub struct Codec<T> {
    encode: fn(&T) -> crate::Result<Vec<u8>>,
    decode: fn(&[u8]) -> crate::Result<T>,
}

impl<T> Codec<T> {
    pub const fn new(
        encode: fn(&T) -> crate::Result<Vec<u8>>,
        decode: fn(&[u8]) -> crate::Result<T>,
    ) -> Self {
        Self { encode, decode }
    }

    /// Encode a value using this codec.
    pub fn encode(&self, value: &T) -> crate::Result<Vec<u8>> {
        (self.encode)(value)
    }

    /// Decode a value using this codec.
    pub fn decode(&self, bytes: &[u8]) -> crate::Result<T> {
        (self.decode)(bytes)
    }
}

/// Encode a single raw payload slice into a versioned, checksummed `SYMR` frame.
pub fn encode_frame(kind: u16, payload: &[u8]) -> Result<Vec<u8>, WireError> {
    let mut writer = WireWriter::new(kind);
    writer.append(payload)?;
    Ok(writer.finish())
}

/// Validate a versioned, checksummed `SYMR` frame and return its `(kind, body)` slice.
pub fn decode_frame(frame: &[u8], expected_kind: Option<u16>) -> Result<(u16, &[u8]), WireError> {
    let Some((header, body)) = frame.split_first_chunk::<HEADER_LEN>() else {
        return Err(WireError::Truncated);
    };
    if header[..4] != MAGIC {
        return Err(WireError::Magic);
    }
    let version = u16::from_le_bytes([header[4], header[5]]);
    if version != VERSION {
        return Err(WireError::Version(version));
    }
    let actual = u16::from_le_bytes([header[6], header[7]]);
    if let Some(expected) = expected_kind
        && expected != actual
    {
        return Err(WireError::Kind { expected, actual });
    }
    let declared = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
    if declared > MAX_PAYLOAD {
        return Err(WireError::Limit);
    }
    match body.len().cmp(&declared) {
        std::cmp::Ordering::Less => return Err(WireError::Truncated),
        std::cmp::Ordering::Greater => return Err(WireError::Trailing),
        std::cmp::Ordering::Equal => {}
    }
    let expected_checksum = u64::from_le_bytes(header[12..].try_into().unwrap());
    if frame_checksum(frame) != expected_checksum {
        return Err(WireError::Checksum);
    }
    Ok((actual, body))
}

/// Construct a frame with a caller-defined message kind.
/// The `put_*` methods return [`WireError::Limit`] without appending if the
/// value would exceed [`MAX_PAYLOAD`].
pub struct WireWriter {
    frame: Vec<u8>,
}

impl WireWriter {
    pub fn new(kind: u16) -> Self {
        let mut frame = vec![0; HEADER_LEN];
        frame[..4].copy_from_slice(&MAGIC);
        frame[4..6].copy_from_slice(&VERSION.to_le_bytes());
        frame[6..8].copy_from_slice(&kind.to_le_bytes());
        Self { frame }
    }

    pub fn put_u8(&mut self, value: u8) -> Result<(), WireError> {
        self.append(&[value])
    }

    pub fn put_u32(&mut self, value: u32) -> Result<(), WireError> {
        self.append(&value.to_le_bytes())
    }

    pub fn put_u64(&mut self, value: u64) -> Result<(), WireError> {
        self.append(&value.to_le_bytes())
    }

    pub fn put_f64(&mut self, value: f64) -> Result<(), WireError> {
        self.put_u64(value.to_bits())
    }

    /// Append a u32 length prefix followed by the bytes.
    pub fn put_bytes(&mut self, bytes: &[u8]) -> Result<(), WireError> {
        let remaining = HEADER_LEN + MAX_PAYLOAD - self.frame.len();
        if remaining < 4 || bytes.len() > remaining - 4 {
            return Err(WireError::Limit);
        }
        self.frame
            .extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        self.frame.extend_from_slice(bytes);
        Ok(())
    }

    pub fn finish(mut self) -> Vec<u8> {
        let len = (self.frame.len() - HEADER_LEN) as u32;
        self.frame[8..12].copy_from_slice(&len.to_le_bytes());
        let checksum = frame_checksum(&self.frame);
        self.frame[12..HEADER_LEN].copy_from_slice(&checksum.to_le_bytes());
        self.frame
    }

    fn append(&mut self, bytes: &[u8]) -> Result<(), WireError> {
        if bytes.len() > HEADER_LEN + MAX_PAYLOAD - self.frame.len() {
            return Err(WireError::Limit);
        }
        self.frame.extend_from_slice(bytes);
        Ok(())
    }
}

/// Validated frame body, borrowed from the original message buffer.
pub struct WireReader<'a> {
    remaining: &'a [u8],
}

impl<'a> WireReader<'a> {
    pub fn new(kind: u16, frame: &'a [u8]) -> Result<Self, WireError> {
        let (_, body) = decode_frame(frame, Some(kind))?;
        Ok(Self { remaining: body })
    }

    pub fn get_u8(&mut self) -> Result<u8, WireError> {
        Ok(self.take_array::<1>()?[0])
    }

    pub fn get_u32(&mut self) -> Result<u32, WireError> {
        Ok(u32::from_le_bytes(self.take_array()?))
    }

    pub fn get_u64(&mut self) -> Result<u64, WireError> {
        Ok(u64::from_le_bytes(self.take_array()?))
    }

    pub fn get_f64(&mut self) -> Result<f64, WireError> {
        Ok(f64::from_bits(self.get_u64()?))
    }

    /// Borrow the next u32 length-prefixed byte string without copying it.
    pub fn get_bytes(&mut self) -> Result<&'a [u8], WireError> {
        let len = self.get_u32()? as usize;
        let (bytes, remaining) = self
            .remaining
            .split_at_checked(len)
            .ok_or(WireError::Truncated)?;
        self.remaining = remaining;
        Ok(bytes)
    }

    /// Reject unconsumed bytes at the end of a record.
    pub fn finish(self) -> Result<(), WireError> {
        if self.remaining.is_empty() {
            Ok(())
        } else {
            Err(WireError::Trailing)
        }
    }

    fn take_array<const N: usize>(&mut self) -> Result<[u8; N], WireError> {
        let (bytes, remaining) = self
            .remaining
            .split_first_chunk()
            .ok_or(WireError::Truncated)?;
        self.remaining = remaining;
        Ok(*bytes)
    }
}

fn frame_checksum(frame: &[u8]) -> u64 {
    fnv1a64(frame[..12].iter().chain(&frame[HEADER_LEN..]).copied())
}

pub(crate) fn fnv1a64(bytes: impl Iterator<Item = u8>) -> u64 {
    bytes.fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}
