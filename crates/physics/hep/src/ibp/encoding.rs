//! Canonical binary primitives for the IBP reduction cache.
//!
//! The format is deliberately small and structural: little-endian fixed-width
//! integers, `u32`-length-prefixed byte strings, polynomial variable bases of
//! used symbols only, dense exponent vectors, and exact `BigRational`
//! coefficients. Encoding is deterministic; decoding validates canonical form
//! and rejects hostile or redundant representations. Persisted-file framing
//!
//! `Writer::finish` is infallible for trusted values; `Writer::finish_checked`
//! additionally reports any value that would exceed a reader limit, without
//! re-encoding or running a polynomial GCD.
//! (magic, version, checksum, and file-size limits) belongs to the cache caller.

use std::{collections::BTreeMap, io};

use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{Monomial, Polynomial, RationalFunction, Symbol};

/// A variable basis wider than this cannot arise in a single IBP coefficient.
const MAX_VARIABLES: usize = 256;
/// Expanded rational coefficients above this are treated as a space-time bomb.
const MAX_TERMS_PER_POLYNOMIAL: usize = 1 << 16;
/// Propagator powers in IBP families are small; this leaves ample headroom.
const MAX_EXPONENT: u32 = 1 << 12;
/// Total terms across a rational numerator and denominator.
const MAX_RATIONAL_TERMS: u64 = 1 << 17;
/// Total exponent weight across a rational; bounds GCD densification work.
const MAX_RATIONAL_TOTAL_DEGREE: u64 = 1 << 18;
/// Coefficients are exact integers; this bounds one encoded integer operand.
const MAX_COEFFICIENT_BYTES: usize = 1 << 16;

/// Smallest encoded symbol: its `u32` byte length (names may be empty).
const MIN_SYMBOL_BYTES: usize = 4;
/// Smallest encoded nonzero coefficient: sign plus two byte-string lengths and
/// at least one magnitude byte for the numerator and denominator.
const MIN_COEFFICIENT_BYTES: usize = 1 + 4 + 1 + 4 + 1;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Creates an `InvalidData` I/O error for a malformed canonical stream.
pub fn invalid(reason: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason.to_owned())
}

/// Returns the FNV-1a 64-bit checksum of `bytes`.
pub fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(FNV_OFFSET_BASIS, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME)
    })
}

#[derive(Default)]
struct ComplexityBudget {
    terms: u64,
    total_degree: u64,
}

impl ComplexityBudget {
    fn charge(&mut self, term_degree: u64) -> Result<(), &'static str> {
        self.terms += 1;
        self.total_degree = self.total_degree.saturating_add(term_degree);
        if self.terms > MAX_RATIONAL_TERMS {
            return Err("rational function term budget exceeded");
        }
        if self.total_degree > MAX_RATIONAL_TOTAL_DEGREE {
            return Err("rational function degree budget exceeded");
        }
        Ok(())
    }
}

/// Append-only canonical encoder for trusted in-process values.
#[derive(Default)]
pub struct Writer {
    buffer: Vec<u8>,
    violation: Option<&'static str>,
    max_bytes: Option<usize>,
}

impl Writer {
    /// Creates an empty encoder.
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bounded(max_bytes: usize) -> Self {
        Self {
            max_bytes: Some(max_bytes),
            ..Self::default()
        }
    }

    pub fn fixed_bytes(&mut self, bytes: &[u8]) {
        if let Some(max_bytes) = self.max_bytes {
            if self.violation.is_some() {
                return;
            }
            if bytes.len() > max_bytes - self.buffer.len() {
                self.record_limit("IBP cache file exceeds the size limit");
                return;
            }
        }
        self.buffer.extend_from_slice(bytes);
    }

    /// Appends one raw byte.
    pub fn u8(&mut self, value: u8) {
        self.fixed_bytes(&[value]);
    }

    /// Appends a little-endian `u32`.
    pub fn u32(&mut self, value: u32) {
        self.fixed_bytes(&value.to_le_bytes());
    }

    /// Appends a little-endian `i32`.
    pub fn i32(&mut self, value: i32) {
        self.fixed_bytes(&value.to_le_bytes());
    }

    /// Appends a little-endian `u64`.
    pub fn u64(&mut self, value: u64) {
        self.fixed_bytes(&value.to_le_bytes());
    }

    /// Appends a `u32` length followed by the raw bytes.
    pub fn bytes(&mut self, bytes: &[u8]) {
        let length = u32::try_from(bytes.len()).expect("byte slice length must fit a u32 prefix");
        self.u32(length);
        self.fixed_bytes(bytes);
    }

    /// Appends one canonical symbol name.
    pub fn symbol(&mut self, symbol: &Symbol) {
        self.bytes(symbol.name().as_bytes());
    }

    /// Appends one canonical rational function.
    pub fn rational(&mut self, value: &RationalFunction) {
        let mut budget = ComplexityBudget::default();
        self.polynomial(value.numerator(), &mut budget);
        self.polynomial(value.denominator(), &mut budget);
    }

    /// Consumes the encoder and returns the encoded bytes.
    pub fn finish(self) -> Vec<u8> {
        self.buffer
    }

    /// Consumes the encoder and returns the encoded bytes, failing when the
    /// written values exceed any limit the reader enforces.
    pub fn finish_checked(self) -> io::Result<Vec<u8>> {
        match self.violation {
            Some(reason) => Err(invalid(reason)),
            None => Ok(self.buffer),
        }
    }

    fn record_limit(&mut self, reason: &'static str) {
        if self.violation.is_none() {
            self.violation = Some(reason);
        }
    }

    fn polynomial(&mut self, value: &Polynomial, budget: &mut ComplexityBudget) {
        if value.variables.len() > MAX_VARIABLES {
            self.record_limit("polynomial variable count exceeds the limit");
        }
        let variable_count =
            u32::try_from(value.variables.len()).expect("variable count must fit a u32 prefix");
        self.u32(variable_count);
        for symbol in &value.variables {
            self.symbol(symbol);
        }
        if value.terms.len() > MAX_TERMS_PER_POLYNOMIAL {
            self.record_limit("polynomial term count exceeds the limit");
        }
        let term_count =
            u32::try_from(value.terms.len()).expect("term count must fit a u32 prefix");
        self.u32(term_count);
        for (monomial, coefficient) in &value.terms {
            debug_assert_eq!(
                monomial.0.len(),
                value.variables.len(),
                "monomial width must match the variable basis"
            );
            let mut term_degree = 0u64;
            for &exponent in monomial.0.iter() {
                if exponent > MAX_EXPONENT {
                    self.record_limit("monomial exponent exceeds the limit");
                }
                term_degree += u64::from(exponent);
                self.u32(exponent);
            }
            if let Err(reason) = budget.charge(term_degree) {
                self.record_limit(reason);
            }
            self.coefficient(coefficient);
        }
    }

    fn coefficient(&mut self, value: &BigRational) {
        debug_assert!(
            value.denom().sign() == Sign::Plus,
            "canonical coefficient denominator must be positive"
        );
        self.signed_integer(value.numer());
        self.signed_integer(value.denom());
    }

    fn signed_integer(&mut self, value: &BigInt) {
        let (sign, magnitude) = value.to_bytes_be();
        match sign {
            Sign::NoSign => self.u8(0),
            Sign::Plus => {
                self.u8(1);
                self.integer_magnitude(&magnitude);
            }
            Sign::Minus => {
                self.u8(2);
                self.integer_magnitude(&magnitude);
            }
        }
    }

    fn integer_magnitude(&mut self, magnitude: &[u8]) {
        if magnitude.len() > MAX_COEFFICIENT_BYTES {
            self.record_limit("integer magnitude exceeds the size limit");
        }
        self.bytes(magnitude);
    }
}

/// Bounded decoder for canonical streams.
pub struct Reader<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    /// Creates a reader over `bytes`.
    pub fn new(bytes: &'a [u8]) -> Self {
        Self {
            data: bytes,
            position: 0,
        }
    }

    /// Returns the number of bytes not yet consumed.
    pub fn remaining(&self) -> usize {
        self.data.len() - self.position
    }

    /// Consumes exactly `count` bytes or fails when the stream is short.
    pub fn take(&mut self, count: usize) -> io::Result<&'a [u8]> {
        if count > self.remaining() {
            return Err(invalid("stream ends inside a field"));
        }
        let start = self.position;
        self.position += count;
        Ok(&self.data[start..self.position])
    }

    /// Reads one raw byte.
    pub fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    /// Reads a little-endian `u32`.
    pub fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    /// Reads a little-endian `i32`.
    pub fn i32(&mut self) -> io::Result<i32> {
        Ok(i32::from_le_bytes(self.array()?))
    }

    /// Reads a little-endian `u64`.
    pub fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    /// Reads a `u32`-length-prefixed byte string.
    pub fn bytes(&mut self) -> io::Result<&'a [u8]> {
        let length = usize::try_from(self.u32()?)
            .map_err(|_| invalid("byte-string length does not fit usize"))?;
        self.take(length)
    }

    /// Reads one canonical symbol name.
    pub fn symbol(&mut self) -> io::Result<Symbol> {
        let bytes = self.bytes()?;
        let name =
            std::str::from_utf8(bytes).map_err(|_| invalid("symbol name is not valid UTF-8"))?;
        Ok(Symbol::new(name))
    }

    /// Reads one canonical rational function.
    pub fn rational(&mut self) -> io::Result<RationalFunction> {
        let mut budget = ComplexityBudget::default();
        let numerator = self.polynomial_within(&mut budget)?;
        let denominator = self.polynomial_within(&mut budget)?;
        if denominator.is_zero() {
            return Err(invalid("rational function denominator is zero"));
        }
        if numerator.is_zero() {
            if !polynomial_is_one(&denominator) {
                return Err(invalid("zero rational function must have denominator one"));
            }
            return Ok(RationalFunction::zero());
        }
        if polynomial_is_one(&denominator) {
            return Ok(RationalFunction::from_polynomial(numerator));
        }
        let normalized = RationalFunction::new(numerator.clone(), denominator.clone())
            .map_err(|error| invalid(&format!("noncanonical rational function: {error}")))?;
        if normalized.numerator() != &numerator || normalized.denominator() != &denominator {
            return Err(invalid("noncanonical rational function representation"));
        }
        Ok(normalized)
    }

    /// Reads a `u32` entry count and proves that `count * min_size` fits the
    /// remaining bytes before the caller allocates or loops.
    pub fn count(&mut self, min_size: usize) -> io::Result<usize> {
        let count = usize::try_from(self.u32()?)
            .map_err(|_| invalid("declared count does not fit usize"))?;
        if count.saturating_mul(min_size) > self.remaining() {
            return Err(invalid("declared count does not fit the remaining bytes"));
        }
        Ok(count)
    }

    fn array<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let bytes = self.take(N)?;
        Ok(bytes
            .try_into()
            .expect("a fixed-width slice has the requested length"))
    }

    #[cfg(test)]
    fn polynomial(&mut self) -> io::Result<Polynomial> {
        self.polynomial_within(&mut ComplexityBudget::default())
    }

    fn polynomial_within(&mut self, budget: &mut ComplexityBudget) -> io::Result<Polynomial> {
        let variable_count = self.count(MIN_SYMBOL_BYTES)?;
        if variable_count > MAX_VARIABLES {
            return Err(invalid("polynomial variable count exceeds the limit"));
        }
        let mut variables = Vec::with_capacity(variable_count);
        for _ in 0..variable_count {
            let symbol = self.symbol()?;
            if variables.last().is_some_and(|previous| previous >= &symbol) {
                return Err(invalid("polynomial variables are not strictly increasing"));
            }
            variables.push(symbol);
        }

        let term_count = self.count(minimum_term_bytes(variable_count))?;
        if term_count > MAX_TERMS_PER_POLYNOMIAL {
            return Err(invalid("polynomial term count exceeds the limit"));
        }
        let mut terms = BTreeMap::new();
        let mut previous: Option<Monomial> = None;
        let mut used = vec![false; variable_count];
        for _ in 0..term_count {
            let mut exponents = Vec::with_capacity(variable_count);
            let mut term_degree = 0u64;
            for slot in used.iter_mut() {
                let exponent = self.u32()?;
                if exponent > MAX_EXPONENT {
                    return Err(invalid("monomial exponent exceeds the limit"));
                }
                if exponent != 0 {
                    *slot = true;
                }
                term_degree += u64::from(exponent);
                exponents.push(exponent);
            }
            budget.charge(term_degree).map_err(invalid)?;
            let coefficient = self.coefficient()?;
            if coefficient.is_zero() {
                return Err(invalid("polynomial term has a zero coefficient"));
            }
            let monomial = Monomial(exponents.into_boxed_slice());
            if previous
                .as_ref()
                .is_some_and(|previous| &monomial <= previous)
            {
                if previous.as_ref() == Some(&monomial) {
                    return Err(invalid("duplicate polynomial monomial"));
                }
                return Err(invalid("polynomial terms are not strictly increasing"));
            }
            previous = Some(monomial.clone());
            terms.insert(monomial, coefficient);
        }

        if term_count == 0 {
            if variable_count != 0 {
                return Err(invalid("zero polynomial carries a variable basis"));
            }
        } else if used.iter().any(|used| !used) {
            return Err(invalid("polynomial variable is not used by any term"));
        }
        Ok(Polynomial { variables, terms })
    }

    fn coefficient(&mut self) -> io::Result<BigRational> {
        let numerator = self.signed_integer()?;
        let denominator = self.signed_integer()?;
        if denominator.is_zero() {
            return Err(invalid("rational coefficient has a zero denominator"));
        }
        if denominator.sign() == Sign::Minus {
            return Err(invalid("rational coefficient denominator is negative"));
        }
        if numerator.is_zero() {
            if !denominator.is_one() {
                return Err(invalid("noncanonical zero rational coefficient"));
            }
            return Ok(BigRational::zero());
        }
        let value = BigRational::new(numerator.clone(), denominator.clone());
        if value.numer() != &numerator || value.denom() != &denominator {
            return Err(invalid("noncanonical rational coefficient"));
        }
        Ok(value)
    }

    fn signed_integer(&mut self) -> io::Result<BigInt> {
        match self.u8()? {
            0 => {
                if !self.bytes()?.is_empty() {
                    return Err(invalid("zero integer has a nonempty magnitude"));
                }
                Ok(BigInt::zero())
            }
            1 => Ok(BigInt::from_bytes_be(Sign::Plus, self.magnitude()?)),
            2 => Ok(BigInt::from_bytes_be(Sign::Minus, self.magnitude()?)),
            _ => Err(invalid("invalid integer sign tag")),
        }
    }

    fn magnitude(&mut self) -> io::Result<&'a [u8]> {
        let bytes = self.bytes()?;
        if bytes.is_empty() {
            return Err(invalid("nonzero integer has an empty magnitude"));
        }
        if bytes[0] == 0 {
            return Err(invalid("integer magnitude has a leading zero"));
        }
        if bytes.len() > MAX_COEFFICIENT_BYTES {
            return Err(invalid("integer magnitude exceeds the size limit"));
        }
        Ok(bytes)
    }
}

fn minimum_term_bytes(variable_count: usize) -> usize {
    variable_count
        .saturating_mul(4)
        .saturating_add(MIN_COEFFICIENT_BYTES)
}

fn polynomial_is_one(polynomial: &Polynomial) -> bool {
    polynomial.variables.is_empty()
        && polynomial.terms.len() == 1
        && polynomial
            .terms
            .values()
            .next()
            .is_some_and(|coefficient| coefficient.is_one())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    fn polynomial(variables: &[&str], terms: &[(&[u32], i64, i64)]) -> Polynomial {
        let variables = variables
            .iter()
            .map(|name| Symbol::new(*name))
            .collect::<Vec<_>>();
        let terms = terms
            .iter()
            .map(|(exponents, numerator, denominator)| {
                (
                    Monomial(exponents.to_vec().into_boxed_slice()),
                    rational(*numerator, *denominator),
                )
            })
            .collect::<BTreeMap<_, _>>();
        Polynomial { variables, terms }
    }

    fn write_polynomial_raw(writer: &mut Writer, variables: &[&str], terms: &[(&[u32], i64, i64)]) {
        writer.u32(u32::try_from(variables.len()).expect("test variable count fits"));
        for name in variables {
            writer.symbol(&Symbol::new(*name));
        }
        writer.u32(u32::try_from(terms.len()).expect("test term count fits"));
        for (exponents, numerator, denominator) in terms {
            for &exponent in *exponents {
                writer.u32(exponent);
            }
            writer.coefficient(&rational(*numerator, *denominator));
        }
    }

    fn assert_roundtrip(value: &RationalFunction) -> Vec<u8> {
        let mut writer = Writer::new();
        writer.rational(value);
        let bytes = writer
            .finish_checked()
            .expect("canonical value fits the limits");
        let mut reader = Reader::new(&bytes);
        let decoded = reader.rational().expect("canonical value decodes");
        assert_eq!(&decoded, value);
        assert_eq!(reader.remaining(), 0);
        bytes
    }

    #[test]
    fn finish_checked_reports_limit_violations() {
        let oversized =
            RationalFunction::from_polynomial(polynomial(&["x"], &[(&[MAX_EXPONENT + 1], 1, 1)]));

        let mut writer = Writer::new();
        writer.rational(&oversized);
        assert!(writer.finish_checked().is_err());

        let mut writer = Writer::new();
        writer.rational(&oversized);
        assert!(!writer.finish().is_empty());
    }

    #[test]
    fn primitives_roundtrip() {
        let mut writer = Writer::new();
        writer.u8(0xab);
        writer.u32(0xdead_beef);
        writer.i32(-7);
        writer.u64(0x0123_4567_89ab_cdef);
        writer.bytes(b"payload");
        writer.symbol(&Symbol::new("x"));
        let bytes = writer.finish();

        let mut reader = Reader::new(&bytes);
        assert_eq!(reader.u8().unwrap(), 0xab);
        assert_eq!(reader.u32().unwrap(), 0xdead_beef);
        assert_eq!(reader.i32().unwrap(), -7);
        assert_eq!(reader.u64().unwrap(), 0x0123_4567_89ab_cdef);
        assert_eq!(reader.bytes().unwrap(), &b"payload"[..]);
        assert_eq!(reader.symbol().unwrap(), Symbol::new("x"));
        assert_eq!(reader.remaining(), 0);
    }

    #[test]
    fn checksum_matches_fnv1a() {
        assert_eq!(checksum(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(checksum(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(checksum(b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn canonical_rational_functions_roundtrip() {
        let zero = RationalFunction::zero();
        let one = RationalFunction::one();
        let constant = RationalFunction::from_rational(rational(3, 7));
        let variable = RationalFunction::variable(Symbol::new("x"));
        let fraction = RationalFunction::new(
            polynomial(&["x"], &[(&[1], 1, 1), (&[0], 1, 1)]),
            polynomial(&["x"], &[(&[1], 1, 1)]),
        )
        .expect("fraction is valid");
        let multivariate = RationalFunction::new(
            polynomial(&["x", "y"], &[(&[1, 1], 1, 1), (&[0, 0], 2, 1)]),
            polynomial(&["y"], &[(&[1], 1, 1), (&[0], 1, 1)]),
        )
        .expect("multivariate value is valid");

        for value in [&zero, &one, &constant, &variable, &fraction, &multivariate] {
            assert_roundtrip(value);
        }
    }

    #[test]
    fn equivalent_values_encode_identically() {
        let reduced = RationalFunction::new(
            polynomial(&["x"], &[(&[0], 1, 2)]),
            polynomial(&["x"], &[(&[1], 1, 1)]),
        )
        .expect("canonical value");
        let unreduced = RationalFunction::new(
            polynomial(&["x"], &[(&[1], 2, 1)]),
            polynomial(&["x"], &[(&[2], 4, 1)]),
        )
        .expect("same value");
        assert_eq!(reduced, unreduced);
        assert_eq!(assert_roundtrip(&reduced), assert_roundtrip(&unreduced));
    }

    #[test]
    fn rejects_noncanonical_polynomial_ordering() {
        let mut descending = Writer::new();
        write_polynomial_raw(&mut descending, &["x"], &[(&[1], 1, 1), (&[0], 1, 1)]);
        let bytes = descending.finish();
        assert!(Reader::new(&bytes).polynomial().is_err());

        let mut duplicate = Writer::new();
        write_polynomial_raw(&mut duplicate, &["x"], &[(&[1], 1, 1), (&[1], 1, 1)]);
        let bytes = duplicate.finish();
        assert!(Reader::new(&bytes).polynomial().is_err());
    }

    #[test]
    fn rejects_unused_variable_basis() {
        let mut constant = Writer::new();
        write_polynomial_raw(&mut constant, &["x"], &[(&[0], 1, 1)]);
        let bytes = constant.finish();
        assert!(Reader::new(&bytes).polynomial().is_err());

        let mut zero = Writer::new();
        write_polynomial_raw(&mut zero, &["x"], &[]);
        let bytes = zero.finish();
        assert!(Reader::new(&bytes).polynomial().is_err());
    }

    #[test]
    fn rejects_noncanonical_coefficients() {
        let mut unreduced = Writer::new();
        unreduced.u32(1);
        unreduced.symbol(&Symbol::new("x"));
        unreduced.u32(1);
        unreduced.u32(1);
        unreduced.signed_integer(&BigInt::from(2));
        unreduced.signed_integer(&BigInt::from(4));
        let bytes = unreduced.finish();
        assert!(Reader::new(&bytes).polynomial().is_err());

        let mut zero_denominator = Writer::new();
        zero_denominator.u32(1);
        zero_denominator.symbol(&Symbol::new("x"));
        zero_denominator.u32(1);
        zero_denominator.u32(1);
        zero_denominator.signed_integer(&BigInt::from(1));
        zero_denominator.signed_integer(&BigInt::zero());
        let bytes = zero_denominator.finish();
        assert!(Reader::new(&bytes).polynomial().is_err());
    }

    #[test]
    fn rejects_noncanonical_rationals() {
        let mut zero_numerator = Writer::new();
        write_polynomial_raw(&mut zero_numerator, &[], &[]);
        write_polynomial_raw(&mut zero_numerator, &["x"], &[(&[1], 1, 1)]);
        let bytes = zero_numerator.finish();
        assert!(Reader::new(&bytes).rational().is_err());

        let mut non_monic = Writer::new();
        write_polynomial_raw(&mut non_monic, &["x"], &[(&[1], 1, 1)]);
        write_polynomial_raw(&mut non_monic, &["x"], &[(&[1], 2, 1)]);
        let bytes = non_monic.finish();
        assert!(Reader::new(&bytes).rational().is_err());

        let mut reducible = Writer::new();
        write_polynomial_raw(&mut reducible, &["x"], &[(&[2], 1, 1)]);
        write_polynomial_raw(&mut reducible, &["x"], &[(&[1], 1, 1)]);
        let bytes = reducible.finish();
        assert!(Reader::new(&bytes).rational().is_err());

        let mut zero_denominator = Writer::new();
        write_polynomial_raw(&mut zero_denominator, &["x"], &[(&[1], 1, 1)]);
        write_polynomial_raw(&mut zero_denominator, &[], &[]);
        let bytes = zero_denominator.finish();
        assert!(Reader::new(&bytes).rational().is_err());
    }

    #[test]
    fn rejects_oversized_exponents() {
        let mut exponent = Writer::new();
        exponent.u32(1);
        exponent.symbol(&Symbol::new("x"));
        exponent.u32(1);
        exponent.u32(MAX_EXPONENT + 1);
        exponent.coefficient(&rational(1, 1));
        let bytes = exponent.finish();
        assert!(Reader::new(&bytes).polynomial().is_err());
    }

    #[test]
    fn count_rejects_lengths_that_do_not_fit() {
        let bytes = [10, 0, 0, 0, 1, 2, 3];
        let mut reader = Reader::new(&bytes);
        assert!(reader.count(1).is_err());

        let bytes = [2, 0, 0, 0, 1, 2];
        let mut reader = Reader::new(&bytes);
        assert_eq!(reader.count(1).unwrap(), 2);
        assert_eq!(reader.remaining(), 2);
    }

    #[test]
    fn symbols_roundtrip_verbatim() {
        for name in [String::new(), "x".to_owned(), "y".repeat(5000)] {
            let mut writer = Writer::new();
            writer.symbol(&Symbol::new(name.as_str()));
            let bytes = writer.finish();
            let mut reader = Reader::new(&bytes);
            assert_eq!(reader.symbol().unwrap(), Symbol::new(name.as_str()));
            assert_eq!(reader.remaining(), 0);
        }

        let mut invalid_utf8 = Writer::new();
        invalid_utf8.bytes(&[0xff, 0xfe]);
        let bytes = invalid_utf8.finish();
        assert!(Reader::new(&bytes).symbol().is_err());
    }
}
