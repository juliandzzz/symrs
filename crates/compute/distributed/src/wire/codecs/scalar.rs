use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::Symbol;

use super::MAX_INTEGER_BYTES;
use super::value::{Decoder, Depth, Encoder, Kind, ValueResult, WireCodec};
use crate::wire::WireError;

impl super::value::Sealed for BigInt {}

impl WireCodec for BigInt {
    const KIND: Kind = Kind::BigInt;
    const MIN_BYTES: usize = 5;

    fn write(&self, out: &mut Encoder, _depth: Depth) -> ValueResult<()> {
        check_integer_size(self)?;
        let tag = match self.sign() {
            Sign::NoSign => 0,
            Sign::Plus => 1,
            Sign::Minus => 2,
        };
        out.wire.put_u8(tag)?;
        if self.is_zero() {
            return out.wire.put_bytes(&[]);
        }
        out.wire.put_bytes(&self.magnitude().to_bytes_le())
    }

    fn read(input: &mut Decoder<'_>, _depth: Depth) -> ValueResult<Self> {
        let sign = match input.wire.get_u8()? {
            0 => Sign::NoSign,
            1 => Sign::Plus,
            2 => Sign::Minus,
            _ => return Err(WireError::InvalidValue("unknown integer sign")),
        };
        let magnitude = input.wire.get_bytes()?;
        if magnitude.len() > MAX_INTEGER_BYTES {
            return Err(WireError::IntegerLimit);
        }
        if (sign == Sign::NoSign) != magnitude.is_empty() || magnitude.last() == Some(&0) {
            return Err(WireError::InvalidValue("noncanonical integer magnitude"));
        }
        Ok(BigInt::from_bytes_le(sign, magnitude))
    }
}

impl super::value::Sealed for BigRational {}

impl WireCodec for BigRational {
    const KIND: Kind = Kind::Rational;
    const MIN_BYTES: usize = 2 * BigInt::MIN_BYTES + 1;

    fn write(&self, out: &mut Encoder, depth: Depth) -> ValueResult<()> {
        self.numer().write(out, depth)?;
        self.denom().write(out, depth)?;
        check_rational(self)
    }

    fn read(input: &mut Decoder<'_>, depth: Depth) -> ValueResult<Self> {
        let numerator = BigInt::read(input, depth)?;
        let denominator = BigInt::read(input, depth)?;
        let value = BigRational::new_raw(numerator, denominator);
        check_rational(&value)?;
        Ok(value)
    }
}

impl super::value::Sealed for Symbol {}

impl WireCodec for Symbol {
    const KIND: Kind = Kind::Symbol;
    const MIN_BYTES: usize = 4;

    fn write(&self, out: &mut Encoder, _depth: Depth) -> ValueResult<()> {
        out.wire.put_bytes(self.name().as_bytes())
    }

    fn read(input: &mut Decoder<'_>, _depth: Depth) -> ValueResult<Self> {
        Ok(Self::new(read_text(input)?))
    }
}

impl super::value::Sealed for u64 {}

impl WireCodec for u64 {
    const KIND: Kind = Kind::Unsigned64;
    const MIN_BYTES: usize = 8;

    fn write(&self, out: &mut Encoder, _depth: Depth) -> ValueResult<()> {
        out.wire.put_u64(*self)
    }

    fn read(input: &mut Decoder<'_>, _depth: Depth) -> ValueResult<Self> {
        input.wire.get_u64()
    }
}

impl super::value::Sealed for f64 {}

impl WireCodec for f64 {
    const KIND: Kind = Kind::Float;
    const MIN_BYTES: usize = 8;

    fn write(&self, out: &mut Encoder, _depth: Depth) -> ValueResult<()> {
        out.wire.put_f64(*self)
    }

    fn read(input: &mut Decoder<'_>, _depth: Depth) -> ValueResult<Self> {
        input.wire.get_f64()
    }
}

impl super::value::Sealed for String {}

impl WireCodec for String {
    const KIND: Kind = Kind::String;
    const MIN_BYTES: usize = 4;

    fn write(&self, out: &mut Encoder, _depth: Depth) -> ValueResult<()> {
        out.wire.put_bytes(self.as_bytes())
    }

    fn read(input: &mut Decoder<'_>, _depth: Depth) -> ValueResult<Self> {
        Ok(read_text(input)?.to_owned())
    }
}

pub(super) fn read_text<'a>(input: &mut Decoder<'a>) -> ValueResult<&'a str> {
    std::str::from_utf8(input.wire.get_bytes()?)
        .map_err(|_| WireError::InvalidValue("invalid UTF-8"))
}

fn check_integer_size(value: &BigInt) -> ValueResult<()> {
    if value.bits() > (MAX_INTEGER_BYTES as u64) * 8 {
        return Err(WireError::IntegerLimit);
    }
    Ok(())
}

fn check_rational(value: &BigRational) -> ValueResult<()> {
    let denominator = value.denom();
    match denominator.sign() {
        Sign::NoSign | Sign::Minus => Err(WireError::InvalidValue(
            "rational denominator is not positive",
        )),
        Sign::Plus if denominator.is_one() => Ok(()),
        Sign::Plus if value.reduced().denom() == denominator => Ok(()),
        Sign::Plus => Err(WireError::InvalidValue("unreduced rational")),
    }
}
