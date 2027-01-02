//! Text layout for exact expression values, independent of node storage.

use std::fmt::{self, Write as _};

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};

pub(super) fn term<T>(
    coefficient: Option<&BigRational>,
    factors: &[T],
    first: bool,
    f: &mut fmt::Formatter<'_>,
    format_factor: fn(&T, &mut fmt::Formatter<'_>, u8) -> fmt::Result,
) -> fmt::Result {
    if coefficient.is_some_and(Signed::is_negative) {
        f.write_str(if first { "-" } else { " - " })?;
    } else if !first {
        f.write_str(" + ")?;
    }
    if let Some(value) = coefficient
        && (factors.is_empty() || !value.numer().magnitude().is_one() || !value.denom().is_one())
    {
        unsigned_rational(value, f)?;
        if !factors.is_empty() {
            f.write_char('*')?;
        }
    }
    separated(factors, "*", f, |factor, f| format_factor(factor, f, 2))
}

pub(super) fn application<T>(
    name: &str,
    args: &[T],
    f: &mut fmt::Formatter<'_>,
    format_arg: fn(&T, &mut fmt::Formatter<'_>, u8) -> fmt::Result,
) -> fmt::Result {
    f.write_str(name)?;
    f.write_char('(')?;
    separated(args, ", ", f, |arg, f| format_arg(arg, f, 0))?;
    f.write_char(')')
}

pub(super) fn rational(value: &BigRational, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    if value.is_negative() {
        f.write_char('-')?;
    }
    unsigned_rational(value, f)
}

fn unsigned_rational(value: &BigRational, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    magnitude(value.numer().magnitude(), f)?;
    if !value.denom().is_one() {
        f.write_char('/')?;
        magnitude(value.denom().magnitude(), f)?;
    }
    Ok(())
}

pub(super) fn integer(value: &BigInt, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    if value.is_negative() {
        f.write_char('-')?;
    }
    magnitude(value.magnitude(), f)
}

fn magnitude(value: &BigUint, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    if let Some(small) = value.to_u64() {
        write!(f, "{small}")
    } else {
        write!(f, "{value}")
    }
}

fn separated<T>(
    items: &[T],
    separator: &str,
    f: &mut fmt::Formatter<'_>,
    format_item: impl Fn(&T, &mut fmt::Formatter<'_>) -> fmt::Result,
) -> fmt::Result {
    for (index, item) in items.iter().enumerate() {
        if index > 0 {
            f.write_str(separator)?;
        }
        format_item(item, f)?;
    }
    Ok(())
}
