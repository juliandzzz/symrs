use std::sync::Arc;

use thiserror::Error;

const HEADER: usize = 144;
const TYPE_START: usize = 16;
const MAGIC: [u8; 4] = 0x4567_89ab_u32.to_be_bytes();
const VERSION: [u8; 2] = 1u16.to_be_bytes();
const MB: u8 = 0x80;
const ME: u8 = 0x40;

/// An invalid LIME record, message boundary, or stream length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum LimeError {
    #[error("LIME type must be 1–127 printable ASCII bytes")]
    RecordType,
    #[error("truncated LIME header at byte {0}")]
    Header(usize),
    #[error("invalid LIME magic at byte {0}")]
    Magic(usize),
    #[error("unsupported LIME version at byte {0}")]
    Version(usize),
    #[error("reserved LIME flag bits are set in record {0}")]
    Flags(usize),
    #[error("invalid NUL-terminated LIME type field in record {0}")]
    WireType(usize),
    #[error("truncated LIME payload or padding in record {0}")]
    Truncated(usize),
    #[error("nonzero LIME padding in record {0}")]
    Padding(usize),
    #[error("invalid LIME message boundary at record {0}")]
    Boundary(usize),
    #[error("LIME message is missing a final ME record")]
    UnclosedMessage,
    #[error("LIME length exceeds the machine address space")]
    Length,
    #[error("cannot reserve memory for the encoded LIME stream")]
    Capacity,
}

/// One LIME v1 record with an opaque ILDG/SciDAC or application payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LimeRecord {
    record_type: String,
    payload: Arc<[u8]>,
    message_begin: bool,
    message_end: bool,
}

impl LimeRecord {
    /// Build a record. Message nesting is checked when the records are encoded.
    ///
    /// # Errors
    /// Rejects names outside the supported printable ASCII type field.
    pub fn new(
        record_type: impl Into<String>,
        payload: impl Into<Arc<[u8]>>,
        message_begin: bool,
        message_end: bool,
    ) -> Result<Self, LimeError> {
        let record_type = record_type.into();
        if !valid_type(record_type.as_bytes()) {
            return Err(LimeError::RecordType);
        }
        Ok(Self {
            record_type,
            payload: payload.into(),
            message_begin,
            message_end,
        })
    }

    pub fn record_type(&self) -> &str {
        &self.record_type
    }
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }
    pub fn message_begin(&self) -> bool {
        self.message_begin
    }
    pub fn message_end(&self) -> bool {
        self.message_end
    }
}

/// Decode a complete LIME v1 stream in memory, preserving record order.
/// Empty input is an empty sequence of messages. Payloads are not interpreted.
///
/// # Errors
/// Rejects invalid headers, truncated records, nonzero padding and broken message boundaries.
pub fn decode_lime(input: &[u8]) -> Result<Vec<LimeRecord>, LimeError> {
    let mut records = Vec::new();
    let mut remaining = input;
    let mut in_message = false;
    while !remaining.is_empty() {
        let index = records.len();
        let offset = input.len() - remaining.len();
        let (header, after_header) = remaining
            .split_first_chunk::<HEADER>()
            .ok_or(LimeError::Header(offset))?;
        if header[..4] != MAGIC {
            return Err(LimeError::Magic(offset));
        }
        if header[4..6] != VERSION {
            return Err(LimeError::Version(offset));
        }
        let flags = header[6];
        if flags & !(MB | ME) != 0 || header[7] != 0 {
            return Err(LimeError::Flags(index));
        }
        let (message_begin, message_end) = (flags & MB != 0, flags & ME != 0);
        check_boundary(&mut in_message, message_begin, message_end, index)?;
        let length_bytes = std::array::from_fn(|i| header[8 + i]);
        let length =
            usize::try_from(u64::from_be_bytes(length_bytes)).map_err(|_| LimeError::Length)?;
        let aligned = aligned_length(length)?;
        let (padded, rest) = after_header
            .split_at_checked(aligned)
            .ok_or(LimeError::Truncated(index))?;
        let (payload, padding) = padded.split_at(length);
        if padding.iter().any(|&byte| byte != 0) {
            return Err(LimeError::Padding(index));
        }
        let record_type = read_type(&header[TYPE_START..]).ok_or(LimeError::WireType(index))?;
        records.push(LimeRecord {
            record_type: record_type.to_owned(),
            payload: Arc::from(payload),
            message_begin,
            message_end,
        });
        remaining = rest;
    }
    if in_message {
        return Err(LimeError::UnclosedMessage);
    }
    Ok(records)
}

/// Encode complete LIME v1 messages with big-endian headers and zero padding.
///
/// # Errors
/// Rejects broken message boundaries, overflowing lengths or allocation failure.
pub fn encode_lime(records: &[LimeRecord]) -> Result<Vec<u8>, LimeError> {
    let mut total = 0usize;
    let mut in_message = false;
    for (index, record) in records.iter().enumerate() {
        check_boundary(
            &mut in_message,
            record.message_begin,
            record.message_end,
            index,
        )?;
        let aligned = aligned_length(record.payload.len())?;
        total = total
            .checked_add(HEADER)
            .and_then(|n| n.checked_add(aligned))
            .ok_or(LimeError::Length)?;
        u64::try_from(record.payload.len()).map_err(|_| LimeError::Length)?;
    }
    if in_message {
        return Err(LimeError::UnclosedMessage);
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(total)
        .map_err(|_| LimeError::Capacity)?;
    for record in records {
        let mut header = [0; HEADER];
        header[..4].copy_from_slice(&MAGIC);
        header[4..6].copy_from_slice(&VERSION);
        header[6] = (u8::from(record.message_begin) * MB) | (u8::from(record.message_end) * ME);
        let length = record.payload.len();
        header[8..16].copy_from_slice(&(length as u64).to_be_bytes());
        let name = record.record_type.as_bytes();
        header[TYPE_START..TYPE_START + name.len()].copy_from_slice(name);
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&record.payload);
        bytes.resize(bytes.len() + alignment_padding(length), 0);
    }
    Ok(bytes)
}

fn check_boundary(open: &mut bool, begin: bool, end: bool, index: usize) -> Result<(), LimeError> {
    if *open == begin {
        return Err(LimeError::Boundary(index));
    }
    *open = !end;
    Ok(())
}

fn read_type(field: &[u8]) -> Option<&str> {
    let end = field.iter().position(|&byte| byte == 0)?;
    let (name, zeros) = field.split_at(end);
    if !valid_type(name) || zeros.iter().any(|&byte| byte != 0) {
        return None;
    }
    std::str::from_utf8(name).ok()
}

fn valid_type(name: &[u8]) -> bool {
    !name.is_empty()
        && name.len() < HEADER - TYPE_START
        && name.iter().all(|&b| (b' '..=b'~').contains(&b))
}

fn aligned_length(length: usize) -> Result<usize, LimeError> {
    length
        .checked_add(alignment_padding(length))
        .ok_or(LimeError::Length)
}

fn alignment_padding(length: usize) -> usize {
    (8 - length % 8) % 8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(name: &str, data: &[u8], begin: bool, end: bool) -> LimeRecord {
        LimeRecord::new(name, data, begin, end).unwrap()
    }

    #[test]
    fn wire_layout_and_adjacent_messages() {
        let records = [
            record("ildg-format", b"XML", true, false),
            record("ildg-binary-data", &[3; 8], false, true),
            record("scidac-checksum", b"", true, true),
        ];
        let bytes = encode_lime(&records).unwrap();
        assert_eq!(bytes.len(), 448);
        assert_eq!(
            &bytes[..16],
            &[
                0x45, 0x67, 0x89, 0xab, 0, 1, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 3
            ]
        );
        assert_eq!(&bytes[16..28], b"ildg-format\0");
        assert_eq!(&bytes[143..152], b"\0XML\0\0\0\0\0");
        assert_eq!(bytes[158], 0x40);
        assert_eq!(bytes[310], 0xc0);
        assert_eq!(decode_lime(&bytes).unwrap(), records);
    }

    #[test]
    fn rejects_every_truncation_and_invalid_header() {
        let bytes = encode_lime(&[record("a", &[1], true, true)]).unwrap();
        for n in 1..bytes.len() {
            assert!(decode_lime(&bytes[..n]).is_err());
        }
        for (byte, value, error) in [
            (0, 0, LimeError::Magic(0)),
            (5, 2, LimeError::Version(0)),
            (6, 0xc1, LimeError::Flags(0)),
            (7, 1, LimeError::Flags(0)),
            (6, 0x40, LimeError::Boundary(0)),
            (6, 0x80, LimeError::UnclosedMessage),
            (16, 0, LimeError::WireType(0)),
            (18, 1, LimeError::WireType(0)),
            (151, 1, LimeError::Padding(0)),
        ] {
            let mut corrupted = bytes.clone();
            corrupted[byte] = value;
            assert_eq!(decode_lime(&corrupted), Err(error));
        }
        let mut huge = bytes;
        huge[8..16].fill(0xff);
        assert_eq!(decode_lime(&huge), Err(LimeError::Length));
        assert_eq!(
            encode_lime(&[record("a", b"", true, false), record("b", b"", true, true)]),
            Err(LimeError::Boundary(1))
        );
    }
}
