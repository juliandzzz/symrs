//! Text layout for exact expression values, independent of node storage.

use std::fmt::{self, Write as _};

use num_rational::BigRational;
use num_traits::{One, Signed};

pub(super) fn term<T>(
    coefficient: BigRational,
    factors: Option<&[T]>,
    first: bool,
    f: &mut fmt::Formatter<'_>,
    format_factor: fn(&T, &mut fmt::Formatter<'_>, u8) -> fmt::Result,
) -> fmt::Result {
    if coefficient.is_negative() {
        f.write_str(if first { "-" } else { " - " })?;
    } else if !first {
        f.write_str(" + ")?;
    }
    let magnitude = coefficient.abs();
    match factors {
        None => rational(&magnitude, f),
        Some(items) => {
            if !magnitude.is_one() {
                rational(&magnitude, f)?;
                f.write_char('*')?;
            }
            separated(items, "*", f, |item, f| format_factor(item, f, 2))
        }
    }
}

pub(super) fn product<T>(
    coefficient: Option<&BigRational>,
    factors: &[T],
    f: &mut fmt::Formatter<'_>,
    format_factor: fn(&T, &mut fmt::Formatter<'_>, u8) -> fmt::Result,
) -> fmt::Result {
    let factors = if let Some(value) = coefficient {
        if value.is_negative() {
            f.write_char('-')?;
        }
        let rest = &factors[1..];
        let magnitude = value.abs();
        if !magnitude.is_one() || rest.is_empty() {
            rational(&magnitude, f)?;
            if !rest.is_empty() {
                f.write_char('*')?;
            }
        }
        rest
    } else {
        if factors.is_empty() {
            f.write_char('1')?;
        }
        factors
    };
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
    if value.denom().is_one() {
        write!(f, "{}", value.numer())
    } else {
        write!(f, "{}/{}", value.numer(), value.denom())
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
