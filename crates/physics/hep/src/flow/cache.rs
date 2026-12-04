//! Deterministic binary storage for transported boundary seeds.
//!
//! Each stream stores an f64 section followed by an exact multiprecision
//! section, both written in key order. Every stream is magic, version,
//! declared section counts, entries, and a trailing FNV-1a checksum.
//! Loading is a trust boundary: counts and field lengths are checked against the
//! remaining bytes before allocation, numeric values are validated, keys are
//! unique within each section, and the stream is consumed exactly.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use thiserror::Error;

use super::series::MpBoundarySeed;
use super::{Complex64, FlowError, LaurentSeries};

#[path = "cache_mp.rs"]
mod mp;

const MAGIC: [u8; 8] = *b"CASHEPBC";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 8 + 4 + 8 + 8;
const TRAILER_BYTES: usize = 8;
const COMPLEX_BYTES: u64 = 16;
const MIN_ENTRY_BYTES: u64 = 4 + COMPLEX_BYTES + 1 + 4;
const MIN_SERIES_BYTES: u64 = 4 + 4;
const MAX_FILE_BYTES: u64 = 1 << 28;
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Failure to persist or reconstruct a [`BoundaryCache`].
#[derive(Debug, Error)]
pub enum CacheError {
    #[error("boundary cache I/O failed: {0}")]
    Io(#[from] io::Error),
    #[error("invalid boundary cache: {0}")]
    InvalidData(String),
    #[error("invalid Laurent series in boundary cache: {0}")]
    Series(#[from] FlowError),
}

impl CacheError {
    fn invalid(reason: impl Into<String>) -> Self {
        Self::InvalidData(reason.into())
    }
}

/// Boundary values for a basis of master integrals at one complex coordinate.
/// `values` stores one Laurent series per master; `abs_error` is an optional
/// absolute accuracy accepted for them.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundarySeed {
    coordinate: Complex64,
    values: Vec<LaurentSeries>,
    abs_error: Option<f64>,
}

impl BoundarySeed {
    pub fn new(coordinate: Complex64, values: Vec<LaurentSeries>) -> Self {
        Self {
            coordinate,
            values,
            abs_error: None,
        }
    }

    /// Attaches an absolute error estimate; [`BoundaryCache::save`] rejects invalid values.
    pub fn with_abs_error(mut self, abs_error: f64) -> Self {
        self.abs_error = Some(abs_error);
        self
    }

    pub fn coordinate(&self) -> Complex64 {
        self.coordinate
    }

    pub fn values(&self) -> &[LaurentSeries] {
        &self.values
    }

    pub fn abs_error(&self) -> Option<f64> {
        self.abs_error
    }
}

/// Deterministic map from master key to transported boundary seed.
/// Double-precision and multiprecision entries are independent namespaces;
/// [`BoundaryCache::len`] reports their combined size.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BoundaryCache {
    seeds: BTreeMap<String, BoundarySeed>,
    mp_seeds: BTreeMap<String, MpBoundarySeed>,
}

impl BoundaryCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a double-precision seed, returning the seed it replaced.
    pub fn insert(&mut self, key: impl Into<String>, seed: BoundarySeed) -> Option<BoundarySeed> {
        self.seeds.insert(key.into(), seed)
    }

    /// Returns the double-precision seed stored under `key`.
    pub fn get(&self, key: &str) -> Option<&BoundarySeed> {
        self.seeds.get(key)
    }

    /// Inserts a multiprecision seed, returning the seed it replaced.
    pub fn insert_mp(
        &mut self,
        key: impl Into<String>,
        seed: MpBoundarySeed,
    ) -> Option<MpBoundarySeed> {
        self.mp_seeds.insert(key.into(), seed)
    }

    /// Returns the multiprecision seed stored under `key`.
    pub fn get_mp(&self, key: &str) -> Option<&MpBoundarySeed> {
        self.mp_seeds.get(key)
    }

    /// Returns the combined number of double-precision and multiprecision entries.
    pub fn len(&self) -> usize {
        self.seeds.len() + self.mp_seeds.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seeds.is_empty() && self.mp_seeds.is_empty()
    }

    /// Encodes the cache in key order, rejecting invalid or non-finite seed data.
    pub fn to_bytes(&self) -> Result<Vec<u8>, CacheError> {
        self.encode()
    }

    /// Decodes a cache from raw bytes, rejecting oversized, corrupt, or incompatible streams.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CacheError> {
        if bytes.len() as u64 > MAX_FILE_BYTES {
            return Err(CacheError::invalid("file exceeds the size limit"));
        }
        Self::decode(bytes)
    }

    /// Writes the cache in key order, rejecting invalid or non-finite seed data.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), CacheError> {
        std::fs::write(path, self.to_bytes()?)?;
        Ok(())
    }

    /// Reads a cache from `path`, rejecting corrupt or incompatible streams.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, CacheError> {
        let mut bytes = Vec::new();
        File::open(path)?
            .take(MAX_FILE_BYTES + 1)
            .read_to_end(&mut bytes)?;
        Self::from_bytes(&bytes)
    }

    fn encode(&self) -> Result<Vec<u8>, CacheError> {
        mp::encode(&self.seeds, &self.mp_seeds)
    }

    fn decode(bytes: &[u8]) -> Result<Self, CacheError> {
        let (version, mut reader) = split_stream(bytes)?;
        if version != VERSION {
            return Err(CacheError::invalid(format!(
                "unsupported version {version}, expected {VERSION}"
            )));
        }
        let (seeds, mp_seeds) = mp::decode(&mut reader)?;
        Ok(Self { seeds, mp_seeds })
    }
}

fn validate_f64_seed(seed: &BoundarySeed) -> Result<(), CacheError> {
    if !seed.coordinate.is_finite()
        || seed
            .abs_error
            .is_some_and(|value| !value.is_finite() || value < 0.0)
    {
        return Err(CacheError::invalid(
            "seed coordinate or absolute error is not finite",
        ));
    }
    Ok(())
}

fn write_f64_entry(bytes: &mut Vec<u8>, key: &str, seed: &BoundarySeed) -> Result<(), CacheError> {
    let key_length = u32::try_from(key.len()).map_err(|_| CacheError::invalid("key too long"))?;
    bytes.extend_from_slice(&key_length.to_le_bytes());
    bytes.extend_from_slice(key.as_bytes());
    write_complex(bytes, seed.coordinate);
    match seed.abs_error {
        Some(value) => {
            bytes.push(1);
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        None => bytes.push(0),
    }
    let value_count =
        u32::try_from(seed.values.len()).map_err(|_| CacheError::invalid("too many series"))?;
    bytes.extend_from_slice(&value_count.to_le_bytes());
    for series in &seed.values {
        bytes.extend_from_slice(&series.min_power().to_le_bytes());
        let coefficient_count = u32::try_from(series.coefficients().len())
            .map_err(|_| CacheError::invalid("too many coefficients"))?;
        bytes.extend_from_slice(&coefficient_count.to_le_bytes());
        for coefficient in series.coefficients() {
            write_complex(bytes, *coefficient);
        }
    }
    Ok(())
}

fn split_stream(bytes: &[u8]) -> Result<(u32, Reader<'_>), CacheError> {
    if bytes.len() < HEADER_BYTES + TRAILER_BYTES {
        return Err(CacheError::invalid(
            "file is shorter than the format header",
        ));
    }
    let (payload, trailer) = bytes.split_at(bytes.len() - TRAILER_BYTES);
    let mut reader = Reader::new(payload);
    if checksum(payload) != Reader::new(trailer).u64()? {
        return Err(CacheError::invalid("checksum does not match file contents"));
    }
    if reader.take(MAGIC.len() as u64)? != MAGIC {
        return Err(CacheError::invalid("unrecognised magic header"));
    }
    let version = reader.u32()?;
    Ok((version, reader))
}

fn decode_f64_entries(
    reader: &mut Reader<'_>,
    count: u64,
) -> Result<BTreeMap<String, BoundarySeed>, CacheError> {
    let mut seeds = BTreeMap::new();
    for _ in 0..count {
        let key = read_key(reader)?;
        let coordinate = reader.complex()?;
        if !coordinate.is_finite() {
            return Err(CacheError::invalid("stored coordinate is not finite"));
        }
        let abs_error = match reader.array::<1>()?[0] {
            0 => None,
            1 => {
                let value = reader.f64()?;
                if !value.is_finite() || value < 0.0 {
                    return Err(CacheError::invalid("stored absolute error is invalid"));
                }
                Some(value)
            }
            _ => return Err(CacheError::invalid("invalid absolute-error tag")),
        };
        let value_count = reader.u32()?;
        ensure_fits(reader.remaining(), u64::from(value_count), MIN_SERIES_BYTES)?;
        let mut values = Vec::with_capacity(value_count as usize);
        for _ in 0..value_count {
            let min_power = i32::from_le_bytes(reader.array()?);
            let coefficient_count = reader.u32()?;
            ensure_fits(
                reader.remaining(),
                u64::from(coefficient_count),
                COMPLEX_BYTES,
            )?;
            let coefficients = (0..coefficient_count)
                .map(|_| reader.complex())
                .collect::<Result<Vec<_>, _>>()?;
            values.push(LaurentSeries::new(min_power, coefficients)?);
        }
        let seed = BoundarySeed {
            coordinate,
            values,
            abs_error,
        };
        if seeds.insert(key.clone(), seed).is_some() {
            return Err(CacheError::invalid(format!("duplicate key {key:?}")));
        }
    }
    Ok(seeds)
}

fn read_key(reader: &mut Reader<'_>) -> Result<String, CacheError> {
    let key_length = u64::from(reader.u32()?);
    std::str::from_utf8(reader.take(key_length)?)
        .map_err(|_| CacheError::invalid("key is not valid UTF-8"))
        .map(str::to_owned)
}

fn ensure_consumed(reader: &Reader<'_>) -> Result<(), CacheError> {
    if reader.remaining() != 0 {
        return Err(CacheError::invalid(format!(
            "{} trailing bytes after the last entry",
            reader.remaining()
        )));
    }
    Ok(())
}

fn check_size(bytes: &[u8]) -> Result<(), CacheError> {
    if bytes.len() as u64 + TRAILER_BYTES as u64 > MAX_FILE_BYTES {
        return Err(CacheError::invalid("encoded cache exceeds the size limit"));
    }
    Ok(())
}

fn finish(mut bytes: Vec<u8>) -> Result<Vec<u8>, CacheError> {
    check_size(&bytes)?;
    let checksum = checksum(&bytes);
    bytes.extend_from_slice(&checksum.to_le_bytes());
    Ok(bytes)
}

fn ensure_fits(available: usize, count: u64, unit: u64) -> Result<(), CacheError> {
    if count.saturating_mul(unit) > available as u64 {
        return Err(CacheError::invalid(
            "declared count does not fit the file length",
        ));
    }
    Ok(())
}

fn write_complex(buffer: &mut Vec<u8>, value: Complex64) {
    buffer.extend_from_slice(&value.re.to_le_bytes());
    buffer.extend_from_slice(&value.im.to_le_bytes());
}

fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(FNV_OFFSET_BASIS, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME)
    })
}

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.position
    }

    fn take(&mut self, count: u64) -> Result<&'a [u8], CacheError> {
        let count =
            usize::try_from(count).map_err(|_| CacheError::invalid("field length is too large"))?;
        if count > self.remaining() {
            return Err(CacheError::invalid("file ends inside a record"));
        }
        let start = self.position;
        self.position += count;
        Ok(&self.bytes[start..self.position])
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], CacheError> {
        self.take(N as u64)?
            .try_into()
            .map_err(|_| CacheError::invalid("file ends inside a record"))
    }

    fn u32(&mut self) -> Result<u32, CacheError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, CacheError> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn f64(&mut self) -> Result<f64, CacheError> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn complex(&mut self) -> Result<Complex64, CacheError> {
        Ok(Complex64::new(self.f64()?, self.f64()?))
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    fn temp_path(name: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let unique = NEXT.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("chc-{}-{name}-{unique}.bin", std::process::id()))
    }

    fn series(min_power: i32, coefficients: &[(f64, f64)]) -> LaurentSeries {
        let coefficients = coefficients
            .iter()
            .map(|&(re, im)| Complex64::new(re, im))
            .collect();
        LaurentSeries::new(min_power, coefficients).expect("test series is valid")
    }

    fn sample() -> BoundaryCache {
        let mut cache = BoundaryCache::new();
        let second = BoundarySeed::new(
            Complex64::new(0.5, -1.25),
            vec![
                series(0, &[(1.0, 0.0), (2.0, -3.0)]),
                series(-2, &[(0.25, 0.5)]),
            ],
        )
        .with_abs_error(1e-12);
        let first = BoundarySeed::new(Complex64::new(2.0, 0.0), vec![series(1, &[(4.0, 2.0)])]);
        cache.insert("b", second);
        cache.insert("a", first);
        cache
    }

    fn assert_invalid(bytes: &[u8], needle: &str) {
        let path = temp_path("invalid");
        std::fs::write(&path, bytes).expect("test file is writable");
        let error = BoundaryCache::load(&path).expect_err("invalid file is rejected");
        let _ = std::fs::remove_file(&path);
        assert!(
            error.to_string().contains(needle),
            "unexpected error: {error}"
        );
    }

    fn reseal(bytes: &mut Vec<u8>) {
        let checksum = checksum(&bytes[..bytes.len() - TRAILER_BYTES]);
        bytes.truncate(bytes.len() - TRAILER_BYTES);
        bytes.extend_from_slice(&checksum.to_le_bytes());
    }

    #[test]
    fn round_trip_is_deterministic() {
        let path = temp_path("round-trip");
        sample().save(&path).expect("save succeeds");
        let loaded = BoundaryCache::load(&path).expect("load succeeds");
        assert_eq!(loaded, sample());
        assert_eq!(loaded.get("b").expect("seed").abs_error(), Some(1e-12));

        let mut reversed = BoundaryCache::new();
        reversed.insert("a", sample().get("a").expect("seed").clone());
        reversed.insert("b", sample().get("b").expect("seed").clone());
        assert!(sample().encode().expect("bytes") == reversed.encode().expect("bytes"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_corrupt_streams() {
        let valid = sample().encode().expect("sample encodes");
        let mut corrupt = valid.clone();
        let last = corrupt.len() - TRAILER_BYTES - 1;
        corrupt[last] ^= 1;
        assert_invalid(&corrupt, "checksum");
        assert_invalid(&valid[..valid.len() - 3], "invalid");

        let mut version = valid.clone();
        version[8..12].copy_from_slice(&(VERSION + 2).to_le_bytes());
        reseal(&mut version);
        assert_invalid(&version, "version");

        let mut count = valid.clone();
        count[12..20].copy_from_slice(&u64::MAX.to_le_bytes());
        reseal(&mut count);
        assert_invalid(&count, "does not fit");

        let mut trailing = Vec::new();
        trailing.extend_from_slice(&MAGIC);
        trailing.extend_from_slice(&VERSION.to_le_bytes());
        trailing.extend_from_slice(&0u64.to_le_bytes());
        trailing.extend_from_slice(&0u64.to_le_bytes());
        trailing.extend_from_slice(b"junk");
        let computed = checksum(&trailing);
        trailing.extend_from_slice(&computed.to_le_bytes());
        assert_invalid(&trailing, "trailing");

        let mut one = BoundaryCache::new();
        one.insert(
            "m",
            BoundarySeed::new(Complex64::ONE, vec![series(0, &[(1.0, 0.0)])]),
        );
        let single = one.encode().expect("single entry encodes");
        let entry = &single[HEADER_BYTES..single.len() - TRAILER_BYTES];
        let mut duplicate = Vec::new();
        duplicate.extend_from_slice(&MAGIC);
        duplicate.extend_from_slice(&VERSION.to_le_bytes());
        duplicate.extend_from_slice(&2u64.to_le_bytes());
        duplicate.extend_from_slice(&0u64.to_le_bytes());
        duplicate.extend_from_slice(entry);
        duplicate.extend_from_slice(entry);
        let checksum = checksum(&duplicate);
        duplicate.extend_from_slice(&checksum.to_le_bytes());
        assert_invalid(&duplicate, "duplicate");
    }

    #[test]
    fn rejects_non_finite_values() {
        let mut coordinate = sample().encode().expect("sample encodes");
        let key_end = HEADER_BYTES + 4 + 1;
        coordinate[key_end..key_end + 8].copy_from_slice(&f64::NAN.to_le_bytes());
        reseal(&mut coordinate);
        assert_invalid(&coordinate, "coordinate is not finite");

        let mut coefficient = sample().encode().expect("sample encodes");
        let end = coefficient.len() - TRAILER_BYTES;
        coefficient[end - 8..end].copy_from_slice(&f64::INFINITY.to_le_bytes());
        reseal(&mut coefficient);
        assert_invalid(&coefficient, "invalid Laurent series");
    }
}
