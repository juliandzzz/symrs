//! Unified boundary-cache streams: an f64 section plus an exact multiprecision section.
//!
//! Each `HighPrecisionReal` is stored as its precision and canonical signed
//! fixed-point significand. Decoding rebuilds that significand in bounded chunks
//! through `checked_mul`/`checked_div`/`checked_add`, so a value whose canonical
//! rational numerator exceeds the high-precision input limit still round-trips
//! bit-exactly.

use std::collections::BTreeMap;

use num_bigint::{BigInt, BigUint, Sign};
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::{
    BinaryPrecision, HighPrecisionComplex, HighPrecisionError, HighPrecisionReal,
    MAX_BINARY_PRECISION_BITS, MAX_NUMERIC_MAGNITUDE_BITS,
};

use super::{
    BoundarySeed, CacheError, HEADER_BYTES, MAGIC, MIN_ENTRY_BYTES, Reader, TRAILER_BYTES, VERSION,
    check_size, decode_f64_entries, ensure_fits, write_f64_entry,
};
use crate::flow::series::{MpBoundarySeed, MpLaurentSeries};

type Sections = (
    BTreeMap<String, BoundarySeed>,
    BTreeMap<String, MpBoundarySeed>,
);

const MIN_REAL_BYTES: u64 = 4 + 1 + 4;
const MIN_COMPLEX_BYTES: u64 = 2 * MIN_REAL_BYTES;
const MIN_SERIES_BYTES: u64 = 4 + 4 + MIN_COMPLEX_BYTES;
const MIN_MP_ENTRY_BYTES: u64 = 4 + MIN_COMPLEX_BYTES + 1 + 4 + MIN_SERIES_BYTES;
const MAX_SIGNIFICAND_BYTES: u64 =
    (MAX_BINARY_PRECISION_BITS as u64 + MAX_NUMERIC_MAGNITUDE_BITS).div_ceil(8);

/// Encodes both sections in key order and appends the shared checksum.
pub(super) fn encode(
    seeds: &BTreeMap<String, BoundarySeed>,
    mp_seeds: &BTreeMap<String, MpBoundarySeed>,
) -> Result<Vec<u8>, CacheError> {
    for seed in seeds.values() {
        super::validate_f64_seed(seed)?;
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
    super::finish(bytes)
}

/// Decodes the payload after the magic and version, restoring both sections.
pub(super) fn decode(reader: &mut Reader<'_>) -> Result<Sections, CacheError> {
    let f64_count = reader.u64()?;
    let mp_count = reader.u64()?;
    ensure_fits(reader.remaining(), f64_count, MIN_ENTRY_BYTES)?;
    let seeds = decode_f64_entries(reader, f64_count)?;
    ensure_fits(reader.remaining(), mp_count, MIN_MP_ENTRY_BYTES)?;
    let mut mp_seeds = BTreeMap::new();
    for _ in 0..mp_count {
        let key = super::read_key(reader)?;
        let seed = read_mp_seed(reader)?;
        if mp_seeds.insert(key.clone(), seed).is_some() {
            return Err(CacheError::invalid(format!(
                "duplicate multiprecision key {key:?}"
            )));
        }
    }
    super::ensure_consumed(reader)?;
    Ok((seeds, mp_seeds))
}

fn write_mp_entry(bytes: &mut Vec<u8>, key: &str, seed: &MpBoundarySeed) -> Result<(), CacheError> {
    let key_length = u32::try_from(key.len()).map_err(|_| CacheError::invalid("key too long"))?;
    bytes.extend_from_slice(&key_length.to_le_bytes());
    bytes.extend_from_slice(key.as_bytes());
    write_complex(bytes, seed.coordinate())?;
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
            write_complex(bytes, coefficient)?;
        }
    }
    Ok(())
}

fn read_mp_seed(reader: &mut Reader<'_>) -> Result<MpBoundarySeed, CacheError> {
    let coordinate = read_complex(reader)?;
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
    ensure_fits(reader.remaining(), u64::from(value_count), MIN_SERIES_BYTES)?;
    let mut values = Vec::with_capacity(value_count as usize);
    for _ in 0..value_count {
        let min_power = i32::from_le_bytes(reader.array::<4>()?);
        let coefficient_count = reader.u32()?;
        ensure_fits(
            reader.remaining(),
            u64::from(coefficient_count),
            MIN_COMPLEX_BYTES,
        )?;
        let mut coefficients = Vec::with_capacity(coefficient_count as usize);
        for _ in 0..coefficient_count {
            coefficients.push(read_complex(reader)?);
        }
        values.push(MpLaurentSeries::new(min_power, coefficients)?);
    }
    let seed = MpBoundarySeed::new(coordinate, values)?;
    match abs_error {
        Some(error) => Ok(seed.with_abs_error(error)?),
        None => Ok(seed),
    }
}

fn write_complex(bytes: &mut Vec<u8>, value: &HighPrecisionComplex) -> Result<(), CacheError> {
    write_real(bytes, value.real())?;
    write_real(bytes, value.imaginary())
}

fn read_complex(reader: &mut Reader<'_>) -> Result<HighPrecisionComplex, CacheError> {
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

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::One;
    use symrs_algebra::{
        BinaryPrecision, HighPrecisionComplex, HighPrecisionReal, MAX_NUMERIC_MAGNITUDE_BITS,
    };

    use super::super::{HEADER_BYTES, VERSION};
    use super::significand;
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
        let checksum = super::super::checksum(&bytes[..bytes.len() - super::super::TRAILER_BYTES]);
        bytes.truncate(bytes.len() - super::super::TRAILER_BYTES);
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
        let last = corrupt.len() - super::super::TRAILER_BYTES - 1;
        corrupt[last] ^= 1;
        assert_invalid(&corrupt, "checksum");
        assert_invalid(&valid[..valid.len() - 3], "invalid");

        let mut version = valid.clone();
        version[8..12].copy_from_slice(&3u32.to_le_bytes());
        reseal(&mut version);
        assert_invalid(&version, "unsupported version");

        let mut trailing = valid.clone();
        let end = trailing.len() - super::super::TRAILER_BYTES;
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
        let entry = &valid[HEADER_BYTES..valid.len() - super::super::TRAILER_BYTES];
        duplicate.extend_from_slice(entry);
        duplicate.extend_from_slice(entry);
        let checksum = super::super::checksum(&duplicate);
        duplicate.extend_from_slice(&checksum.to_le_bytes());
        assert_invalid(&duplicate, "duplicate multiprecision key");
    }
}
