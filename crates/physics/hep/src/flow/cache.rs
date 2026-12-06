//! Deterministic binary storage for transported boundary seeds.
//!
//! Each stream stores an f64 section followed by an exact multiprecision
//! section, both written in key order. Every stream is magic, version,
//! declared section counts, entries, and a trailing FNV-1a checksum.
//! Loading is a trust boundary: counts and field lengths are checked against the
//! remaining bytes before allocation, numeric values are validated, keys are
//! unique within each section, and the stream is consumed exactly.
//!
//! Each `HighPrecisionReal` is stored as its precision and canonical signed
//! fixed-point significand. Decoding rebuilds that significand in bounded chunks
//! through `checked_mul`/`checked_div`/`checked_add`, so a value whose canonical
//! rational numerator exceeds the high-precision input limit still round-trips
//! bit-exactly.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use num_bigint::{BigInt, BigUint, Sign};
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::{
    BinaryPrecision, HighPrecisionComplex, HighPrecisionError, HighPrecisionReal,
    MAX_BINARY_PRECISION_BITS, MAX_NUMERIC_MAGNITUDE_BITS,
};

use thiserror::Error;

use super::series::{MpBoundarySeed, MpLaurentSeries};
use super::{Complex64, FlowError, LaurentSeries};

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
        encode(&self.seeds, &self.mp_seeds)
    }

    fn decode(bytes: &[u8]) -> Result<Self, CacheError> {
        let (version, mut reader) = split_stream(bytes)?;
        if version != VERSION {
            return Err(CacheError::invalid(format!(
                "unsupported version {version}, expected {VERSION}"
            )));
        }
        let (seeds, mp_seeds) = decode(&mut reader)?;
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

type Sections = (
    BTreeMap<String, BoundarySeed>,
    BTreeMap<String, MpBoundarySeed>,
);

const MIN_REAL_BYTES: u64 = 4 + 1 + 4;
const MIN_MP_COMPLEX_BYTES: u64 = 2 * MIN_REAL_BYTES;
const MIN_MP_SERIES_BYTES: u64 = 4 + 4 + MIN_MP_COMPLEX_BYTES;
const MIN_MP_ENTRY_BYTES: u64 = 4 + MIN_MP_COMPLEX_BYTES + 1 + 4 + MIN_MP_SERIES_BYTES;
const MAX_SIGNIFICAND_BYTES: u64 =
    (MAX_BINARY_PRECISION_BITS as u64 + MAX_NUMERIC_MAGNITUDE_BITS).div_ceil(8);

/// Encodes both sections in key order and appends the shared checksum.
fn encode(
    seeds: &BTreeMap<String, BoundarySeed>,
    mp_seeds: &BTreeMap<String, MpBoundarySeed>,
) -> Result<Vec<u8>, CacheError> {
    for seed in seeds.values() {
        validate_f64_seed(seed)?;
    }
    let mut bytes = Vec::with_capacity(HEADER_BYTES + TRAILER_BYTES);
    bytes.extend_from_slice(&MAGIC);
    bytes.extend_from_slice(&VERSION.to_le_bytes());
    bytes.extend_from_slice(&(seeds.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(mp_seeds.len() as u64).to_le_bytes());
    for (key, seed) in seeds {
        write_f64_entry(&mut bytes, key, seed)?;
        check_size(&bytes)?;
    }
    for (key, seed) in mp_seeds {
        write_mp_entry(&mut bytes, key, seed)?;
        check_size(&bytes)?;
    }
    finish(bytes)
}

/// Decodes the payload after the magic and version, restoring both sections.
fn decode(reader: &mut Reader<'_>) -> Result<Sections, CacheError> {
    let f64_count = reader.u64()?;
    let mp_count = reader.u64()?;
    ensure_fits(reader.remaining(), f64_count, MIN_ENTRY_BYTES)?;
    let seeds = decode_f64_entries(reader, f64_count)?;
    ensure_fits(reader.remaining(), mp_count, MIN_MP_ENTRY_BYTES)?;
    let mut mp_seeds = BTreeMap::new();
    for _ in 0..mp_count {
        let key = read_key(reader)?;
        let seed = read_mp_seed(reader)?;
        if mp_seeds.insert(key.clone(), seed).is_some() {
            return Err(CacheError::invalid(format!(
                "duplicate multiprecision key {key:?}"
            )));
        }
    }
    ensure_consumed(reader)?;
    Ok((seeds, mp_seeds))
}

fn write_mp_entry(bytes: &mut Vec<u8>, key: &str, seed: &MpBoundarySeed) -> Result<(), CacheError> {
    let key_length = u32::try_from(key.len()).map_err(|_| CacheError::invalid("key too long"))?;
    bytes.extend_from_slice(&key_length.to_le_bytes());
    bytes.extend_from_slice(key.as_bytes());
    write_mp_complex(bytes, seed.coordinate())?;
    match seed.abs_error() {
        Some(error) => {
            bytes.push(1);
            write_real(bytes, error)?;
        }
        None => bytes.push(0),
    }
    let value_count = u32::try_from(seed.values().len())
        .map_err(|_| CacheError::invalid("too many multiprecision series"))?;
    bytes.extend_from_slice(&value_count.to_le_bytes());
    for series in seed.values() {
        bytes.extend_from_slice(&series.min_power().to_le_bytes());
        let coefficient_count = u32::try_from(series.coefficients().len())
            .map_err(|_| CacheError::invalid("too many multiprecision coefficients"))?;
        bytes.extend_from_slice(&coefficient_count.to_le_bytes());
        for coefficient in series.coefficients() {
            write_mp_complex(bytes, coefficient)?;
        }
    }
    Ok(())
}

fn read_mp_seed(reader: &mut Reader<'_>) -> Result<MpBoundarySeed, CacheError> {
    let coordinate = read_mp_complex(reader)?;
    let abs_error = match reader.array::<1>()?[0] {
        0 => None,
        1 => Some(read_real(reader)?),
        _ => {
            return Err(CacheError::invalid(
                "invalid multiprecision absolute-error tag",
            ));
        }
    };
    let value_count = reader.u32()?;
    ensure_fits(
        reader.remaining(),
        u64::from(value_count),
        MIN_MP_SERIES_BYTES,
    )?;
    let mut values = Vec::with_capacity(value_count as usize);
    for _ in 0..value_count {
        let min_power = i32::from_le_bytes(reader.array::<4>()?);
        let coefficient_count = reader.u32()?;
        ensure_fits(
            reader.remaining(),
            u64::from(coefficient_count),
            MIN_MP_COMPLEX_BYTES,
        )?;
        let mut coefficients = Vec::with_capacity(coefficient_count as usize);
        for _ in 0..coefficient_count {
            coefficients.push(read_mp_complex(reader)?);
        }
        values.push(MpLaurentSeries::new(min_power, coefficients)?);
    }
    let seed = MpBoundarySeed::new(coordinate, values)?;
    match abs_error {
        Some(error) => Ok(seed.with_abs_error(error)?),
        None => Ok(seed),
    }
}

fn write_mp_complex(bytes: &mut Vec<u8>, value: &HighPrecisionComplex) -> Result<(), CacheError> {
    write_real(bytes, value.real())?;
    write_real(bytes, value.imaginary())
}

fn read_mp_complex(reader: &mut Reader<'_>) -> Result<HighPrecisionComplex, CacheError> {
    let real = read_real(reader)?;
    let imaginary = read_real(reader)?;
    HighPrecisionComplex::new(real, imaginary).map_err(precision_error)
}

fn write_real(bytes: &mut Vec<u8>, value: &HighPrecisionReal) -> Result<(), CacheError> {
    let precision = value.precision().bits();
    let significand = significand(value)?;
    if significand.bits() > u64::from(precision) + MAX_NUMERIC_MAGNITUDE_BITS {
        return Err(CacheError::invalid(
            "high-precision value exceeds the magnitude limit",
        ));
    }
    bytes.extend_from_slice(&precision.to_le_bytes());
    write_signed(bytes, &significand)
}

fn read_real(reader: &mut Reader<'_>) -> Result<HighPrecisionReal, CacheError> {
    let precision = BinaryPrecision::new(reader.u32()?)
        .map_err(|error| CacheError::invalid(format!("invalid precision: {error}")))?;
    let significand = read_signed(reader)?;
    if significand.bits() > u64::from(precision.bits()) + MAX_NUMERIC_MAGNITUDE_BITS {
        return Err(CacheError::invalid(
            "stored significand exceeds the magnitude limit",
        ));
    }
    real_from_significand(&significand, precision)
}

/// Returns the canonical fixed-point significand `value * 2^precision`.
fn significand(value: &HighPrecisionReal) -> Result<BigInt, CacheError> {
    let precision = u64::from(value.precision().bits());
    let rational = value.to_rational();
    let denominator = rational.denom().magnitude();
    if denominator.count_ones() != 1 {
        return Err(CacheError::invalid("high-precision value is not dyadic"));
    }
    let shift = denominator.bits() - 1;
    if shift > precision {
        return Err(CacheError::invalid(
            "high-precision value exceeds its precision",
        ));
    }
    Ok(rational.numer() << (precision - shift) as usize)
}

fn real_from_significand(
    significand: &BigInt,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal, CacheError> {
    if significand.is_zero() {
        return Ok(HighPrecisionReal::zero(precision));
    }
    let negative = significand.is_negative();
    let magnitude = significand.magnitude();
    let value = if magnitude.bits() <= MAX_NUMERIC_MAGNITUDE_BITS {
        let numerator = BigInt::from(magnitude.clone());
        from_rational(numerator, precision)?
    } else {
        let split = MAX_NUMERIC_MAGNITUDE_BITS as usize;
        let low_mask = BigUint::one() << split;
        let low = magnitude & (&low_mask - BigUint::one());
        let high = magnitude >> split;
        let high_value = HighPrecisionReal::from_integer(&BigInt::from(high), precision)
            .map_err(precision_error)?;
        let scale_bits = i64::try_from(MAX_NUMERIC_MAGNITUDE_BITS)
            .map_err(|_| CacheError::invalid("magnitude split is unsupported"))?
            - i64::from(precision.bits());
        let high_term = if scale_bits >= 0 {
            let scale =
                HighPrecisionReal::from_integer(&(BigInt::one() << scale_bits as usize), precision)
                    .map_err(precision_error)?;
            high_value.checked_mul(&scale).map_err(precision_error)?
        } else {
            let scale = HighPrecisionReal::from_integer(
                &(BigInt::one() << (-scale_bits) as usize),
                precision,
            )
            .map_err(precision_error)?;
            high_value.checked_div(&scale).map_err(precision_error)?
        };
        let low_value = from_rational(BigInt::from(low), precision)?;
        high_term.checked_add(&low_value).map_err(precision_error)?
    };
    Ok(if negative { value.negated() } else { value })
}

fn from_rational(
    numerator: BigInt,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal, CacheError> {
    let denominator = BigInt::one() << precision.bits();
    HighPrecisionReal::from_rational(&BigRational::new(numerator, denominator), precision)
        .map_err(precision_error)
}

fn write_signed(bytes: &mut Vec<u8>, value: &BigInt) -> Result<(), CacheError> {
    let (sign, magnitude) = value.to_bytes_be();
    let magnitude = trim_leading_zeros(&magnitude);
    bytes.push(match sign {
        Sign::Minus => 1,
        _ => 0,
    });
    let length = u32::try_from(magnitude.len())
        .map_err(|_| CacheError::invalid("significand is too long"))?;
    bytes.extend_from_slice(&length.to_le_bytes());
    bytes.extend_from_slice(magnitude);
    Ok(())
}

fn read_signed(reader: &mut Reader<'_>) -> Result<BigInt, CacheError> {
    let sign = reader.array::<1>()?[0];
    let length = u64::from(reader.u32()?);
    if length > MAX_SIGNIFICAND_BYTES {
        return Err(CacheError::invalid(
            "significand exceeds the supported length",
        ));
    }
    let magnitude = reader.take(length)?;
    if magnitude.first() == Some(&0) {
        return Err(CacheError::invalid(
            "significand has a non-canonical leading zero",
        ));
    }
    match (sign, magnitude.is_empty()) {
        (0, true) => Ok(BigInt::zero()),
        (0, false) => Ok(BigInt::from_bytes_be(Sign::Plus, magnitude)),
        (1, false) => Ok(BigInt::from_bytes_be(Sign::Minus, magnitude)),
        (1, true) => Err(CacheError::invalid("negative zero is not canonical")),
        _ => Err(CacheError::invalid("invalid significand sign tag")),
    }
}

fn trim_leading_zeros(bytes: &[u8]) -> &[u8] {
    let first = bytes
        .iter()
        .position(|&byte| byte != 0)
        .unwrap_or(bytes.len());
    &bytes[first..]
}

fn precision_error(error: HighPrecisionError) -> CacheError {
    CacheError::invalid(format!("invalid high-precision value: {error}"))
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

#[cfg(test)]
mod mp_tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::One;
    use symrs_algebra::{
        BinaryPrecision, HighPrecisionComplex, HighPrecisionReal, MAX_NUMERIC_MAGNITUDE_BITS,
    };

    use super::significand;
    use super::{HEADER_BYTES, VERSION};
    use crate::flow::{
        BoundaryCache, BoundarySeed, Complex64, LaurentSeries, MpBoundarySeed, MpLaurentSeries,
    };

    fn precision(bits: u32) -> BinaryPrecision {
        BinaryPrecision::new(bits).expect("test precision is supported")
    }

    fn dyadic(numerator: i64, shift: u32, bits: u32) -> HighPrecisionReal {
        HighPrecisionReal::from_rational(
            &BigRational::new(BigInt::from(numerator), BigInt::one() << shift),
            precision(bits),
        )
        .expect("dyadic value is representable")
    }

    fn complex(real: HighPrecisionReal, imaginary: HighPrecisionReal) -> HighPrecisionComplex {
        HighPrecisionComplex::new(real, imaginary).expect("components share precision")
    }

    fn mp_series(bits: u32, min_power: i32) -> MpLaurentSeries {
        let coefficients = vec![
            complex(dyadic(3, 8, bits), dyadic(-7, 4, bits)),
            complex(
                HighPrecisionReal::pi(precision(bits)).expect("pi computes"),
                dyadic(1, 0, bits),
            ),
        ];
        MpLaurentSeries::new(min_power, coefficients).expect("test series is valid")
    }

    fn mp_seed(bits: u32) -> MpBoundarySeed {
        let coordinate = complex(
            HighPrecisionReal::pi(precision(bits)).expect("pi computes"),
            dyadic(-5, 3, bits),
        );
        MpBoundarySeed::new(coordinate, vec![mp_series(bits, -2), mp_series(bits, 0)])
            .expect("test seed is valid")
            .with_abs_error(dyadic(1, 10, bits))
            .expect("test error is valid")
    }

    fn f64_series() -> LaurentSeries {
        LaurentSeries::new(
            0,
            vec![Complex64::new(1.0, 0.0), Complex64::new(0.25, -0.5)],
        )
        .expect("test series is valid")
    }

    fn sample_cache() -> BoundaryCache {
        let mut cache = BoundaryCache::new();
        cache.insert(
            "f64_seed",
            BoundarySeed::new(Complex64::new(0.5, -1.25), vec![f64_series()]).with_abs_error(1e-12),
        );
        cache.insert_mp("b", mp_seed(192));
        cache.insert_mp("a", mp_seed(64));
        cache
    }

    fn temp_path(name: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let unique = NEXT.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("chc-mp-{}-{name}-{unique}.bin", std::process::id()))
    }

    fn reseal(bytes: &mut Vec<u8>) {
        let checksum = super::checksum(&bytes[..bytes.len() - super::TRAILER_BYTES]);
        bytes.truncate(bytes.len() - super::TRAILER_BYTES);
        bytes.extend_from_slice(&checksum.to_le_bytes());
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

    fn large_significand_value(bits: u32) -> HighPrecisionReal {
        let p = precision(bits);
        let odd = (BigInt::one() << 16_288) + BigInt::one();
        let base =
            HighPrecisionReal::from_integer(&odd, p).expect("large integer is representable");
        let three =
            HighPrecisionReal::from_integer(&BigInt::from(3), p).expect("three is representable");
        let value = base.checked_div(&three).expect("exact division succeeds");
        assert!(significand(&value).expect("value is dyadic").bits() > MAX_NUMERIC_MAGNITUDE_BITS);
        value
    }

    #[test]
    fn multiprecision_round_trip_is_exact_and_deterministic() {
        let cache = sample_cache();
        let bytes = cache.encode().expect("cache encodes");
        assert_eq!(&bytes[..8], b"CASHEPBC");
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().expect("version")),
            VERSION
        );
        let loaded = BoundaryCache::decode(&bytes).expect("cache decodes");
        assert_eq!(loaded, cache);
        assert_eq!(loaded.len(), 3);
        assert_eq!(
            loaded.get("f64_seed").expect("f64 seed").abs_error(),
            Some(1e-12)
        );
        assert!(loaded.get_mp("f64_seed").is_none());
        assert_eq!(loaded.get_mp("a").expect("mp seed").precision().bits(), 64);

        let path = temp_path("round-trip");
        cache.save(&path).expect("save succeeds");
        assert_eq!(BoundaryCache::load(&path).expect("load succeeds"), cache);
        let _ = std::fs::remove_file(path);

        let mut reversed = BoundaryCache::new();
        reversed.insert("f64_seed", cache.get("f64_seed").expect("seed").clone());
        reversed.insert_mp("a", cache.get_mp("a").expect("seed").clone());
        reversed.insert_mp("b", cache.get_mp("b").expect("seed").clone());
        assert_eq!(
            cache.encode().expect("bytes"),
            reversed.encode().expect("bytes")
        );
    }

    #[test]
    fn edge_values_round_trip_bit_exactly() {
        let bits = 512;
        let p = precision(bits);
        let special = [
            HighPrecisionReal::zero(p),
            HighPrecisionReal::one(p),
            dyadic(-3, 0, bits),
            HighPrecisionReal::pi(p).expect("pi computes"),
            large_significand_value(bits),
        ];
        let coefficients = special
            .iter()
            .cloned()
            .map(|value| complex(value, HighPrecisionReal::zero(p)))
            .collect();
        let coordinate = complex(dyadic(1, 2, bits), HighPrecisionReal::zero(p));
        let seed = MpBoundarySeed::new(
            coordinate,
            vec![MpLaurentSeries::new(-1, coefficients).expect("series")],
        )
        .expect("seed");
        let mut cache = BoundaryCache::new();
        cache.insert_mp("edge", seed.clone());
        let loaded = BoundaryCache::decode(&cache.encode().expect("bytes")).expect("decodes");
        let restored = loaded.get_mp("edge").expect("mp seed");
        assert_eq!(restored, &seed);
    }

    #[test]
    fn f64_only_and_mixed_caches_share_unified_format() {
        let mut cache = BoundaryCache::new();
        cache.insert(
            "f64_only",
            BoundarySeed::new(Complex64::new(2.0, 0.0), vec![f64_series()]),
        );
        let bytes = cache.encode().expect("f64 bytes");
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().expect("version")),
            VERSION
        );
        let loaded = BoundaryCache::decode(&bytes).expect("f64 decodes");
        assert_eq!(loaded, cache);
        assert!(loaded.get_mp("f64_only").is_none());
        assert_eq!(loaded.len(), 1);

        cache.insert_mp("mp", mp_seed(128));
        let mixed = cache.encode().expect("mixed bytes");
        assert_eq!(
            u32::from_le_bytes(mixed[8..12].try_into().expect("version")),
            VERSION
        );
        let loaded = BoundaryCache::decode(&mixed).expect("mixed decodes");
        assert_eq!(loaded, cache);
        assert_eq!(loaded.len(), 2);
    }

    #[test]
    fn empty_cache_round_trips() {
        let cache = BoundaryCache::new();
        assert!(cache.is_empty());
        let bytes = cache.encode().expect("empty cache encodes");
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().expect("version")),
            VERSION
        );
        assert_eq!(
            BoundaryCache::decode(&bytes).expect("empty cache decodes"),
            cache
        );
    }

    #[test]
    fn rejects_corrupt_or_incompatible_streams() {
        let valid = sample_cache().encode().expect("sample encodes");
        let mut corrupt = valid.clone();
        let last = corrupt.len() - super::TRAILER_BYTES - 1;
        corrupt[last] ^= 1;
        assert_invalid(&corrupt, "checksum");
        assert_invalid(&valid[..valid.len() - 3], "invalid");

        let mut version = valid.clone();
        version[8..12].copy_from_slice(&3u32.to_le_bytes());
        reseal(&mut version);
        assert_invalid(&version, "unsupported version");

        let mut trailing = valid.clone();
        let end = trailing.len() - super::TRAILER_BYTES;
        trailing.splice(end..end, [0u8]);
        reseal(&mut trailing);
        assert_invalid(&trailing, "trailing");
    }

    #[test]
    fn rejects_malformed_multiprecision_fields() {
        let mut cache = BoundaryCache::new();
        cache.insert_mp("m", mp_seed(128));
        let valid = cache.encode().expect("mp cache encodes");

        let mut precision = valid.clone();
        let real_precision = HEADER_BYTES + 4 + 1;
        precision[real_precision..real_precision + 4].copy_from_slice(&1u32.to_le_bytes());
        reseal(&mut precision);
        assert_invalid(&precision, "precision");

        let mut duplicate = Vec::new();
        duplicate.extend_from_slice(&valid[..HEADER_BYTES]);
        duplicate[20..28].copy_from_slice(&2u64.to_le_bytes());
        let entry = &valid[HEADER_BYTES..valid.len() - super::TRAILER_BYTES];
        duplicate.extend_from_slice(entry);
        duplicate.extend_from_slice(entry);
        let checksum = super::checksum(&duplicate);
        duplicate.extend_from_slice(&checksum.to_le_bytes());
        assert_invalid(&duplicate, "duplicate multiprecision key");
    }
}
