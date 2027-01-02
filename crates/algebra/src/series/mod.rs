//! Formal series over runtime coefficient rings and fields.
//! Dense windows end at the first *unknown* coefficient. The free slice
//! operations instead take finite polynomials (zero outside the slices).

use symrs_core::{Cancelled, check_cancelled};
use thiserror::Error;

use crate::linear::{FieldContext, FieldRing, RingContext};

mod dense;
#[cfg(test)]
mod fast_tests;
mod formal;
pub mod frobenius;
mod karatsuba;
mod laurent;
mod modular;
pub mod scaling;
mod sparse;
mod substitution;
#[cfg(test)]
mod tests;

pub use crate::polynomial::pow_by;
pub use dense::TruncatedPowerSeries;
pub use formal::{FormalExprField, IndeterminateZero};
pub use laurent::TruncatedLaurentSeries;
pub use sparse::OrderedTermIter;

#[derive(Clone, Debug, Eq, PartialEq, Error)]
pub enum SeriesError<E> {
    #[error("coefficient arithmetic failed: {0}")]
    Scalar(E),
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error("series exponent or storage size overflow")]
    Overflow,
    #[error("a required coefficient is not invertible")]
    NonUnit,
    #[error("invalid or unknown constant coefficient")]
    InvalidConstant,
    #[error("the antiderivative requires a logarithm")]
    LogarithmicTerm,
}

/// First `len` coefficients of a polynomial product, padded with zeros.
pub fn convolve<C: Clone, R: RingContext<C>>(
    left: &[C],
    right: &[C],
    len: usize,
    ring: &R,
) -> Result<Vec<C>, SeriesError<R::Error>> {
    let mut out = buffer(len)?;
    out.resize(len, ring.zero());
    accumulate(
        &mut out,
        left,
        right,
        ring,
        || Ok(check_cancelled()?),
        SeriesError::Scalar,
    )?;
    Ok(out)
}

fn accumulate<C, R: RingContext<C>, E>(
    out: &mut [C],
    left: &[C],
    right: &[C],
    ring: &R,
    checkpoint: impl Fn() -> Result<(), E>,
    error: impl Fn(R::Error) -> E,
) -> Result<(), E> {
    for (i, a) in left.iter().take(out.len()).enumerate() {
        checkpoint()?;
        // Even a zero factor can acquire domain guards from a symbolic partner.
        for (dest, b) in out[i..].iter_mut().zip(right) {
            checkpoint()?;
            let product = ring.mul(a, b).map_err(&error)?;
            *dest = ring.add(dest, &product).map_err(&error)?;
        }
    }
    Ok(())
}

/// One antidiagonal of the Cauchy product, without computing earlier terms.
pub fn product_coefficient<C, R: RingContext<C>>(
    left: &[C],
    right: &[C],
    degree: usize,
    ring: &R,
) -> Result<C, SeriesError<R::Error>> {
    let mut sum = ring.zero();
    let first = degree.saturating_sub(right.len().saturating_sub(1));
    if right.is_empty() || first >= left.len() {
        return Ok(sum);
    }
    for (a, b) in left[first..]
        .iter()
        .zip(right[..=degree - first].iter().rev())
    {
        check_cancelled()?;
        sum = scalar(ring.add(&sum, &scalar(ring.mul(a, b))?))?;
    }
    Ok(sum)
}

/// Expand a rational function at zero; the denominator must be a unit.
pub fn quotient<C: Clone, F: FieldContext<C>>(
    numerator: &[C],
    denominator: &[C],
    len: usize,
    field: &F,
) -> Result<Vec<C>, SeriesError<F::Error>> {
    let lead = denominator.first().ok_or(SeriesError::NonUnit)?;
    let inv = inverse(lead, field)?;
    divide(
        numerator,
        &denominator[1..],
        len,
        &FieldRing(field),
        |_, v| field.mul(&v, &inv),
    )
}

/// Division by a polynomial starting with one, including over non-fields.
pub fn unit_quotient<C: Clone, R: RingContext<C>>(
    numerator: &[C],
    denominator: &[C],
    len: usize,
    ring: &R,
) -> Result<Vec<C>, SeriesError<R::Error>> {
    unit_quotient_checked(numerator, denominator, len, ring, |_, _| Ok(()))
}

/// As `unit_quotient`, but check each final coefficient before continuing.
pub fn unit_quotient_checked<C: Clone, R: RingContext<C>, E: From<R::Error>>(
    numerator: &[C],
    denominator: &[C],
    len: usize,
    ring: &R,
    mut check: impl FnMut(usize, &C) -> Result<(), E>,
) -> Result<Vec<C>, SeriesError<E>> {
    let lead = denominator.first().ok_or(SeriesError::NonUnit)?;
    let delta = scalar(ring.sub(lead, &ring.one()).map_err(E::from))?;
    if !scalar(ring.try_is_zero(&delta).map_err(E::from))? {
        return Err(SeriesError::InvalidConstant);
    }
    divide(numerator, &denominator[1..], len, ring, |i, v| {
        check(i, &v)?;
        Ok(v)
    })
}

fn divide<C: Clone, R: RingContext<C>, E: From<R::Error>>(
    numerator: &[C],
    tail: &[C],
    len: usize,
    ring: &R,
    mut normalize: impl FnMut(usize, C) -> Result<C, E>,
) -> Result<Vec<C>, SeriesError<E>> {
    let mut out = buffer(len)?;
    for n in 0..len {
        check_cancelled()?;
        let mut next = numerator.get(n).cloned().unwrap_or_else(|| ring.zero());
        if n > 0 {
            let previous =
                product_coefficient(tail, &out, n - 1, ring).map_err(SeriesError::convert)?;
            next = scalar(ring.sub(&next, &previous).map_err(E::from))?;
        }
        out.push(scalar(normalize(n, next))?);
    }
    Ok(out)
}

impl<E> SeriesError<E> {
    pub fn convert<T: From<E>>(self) -> SeriesError<T> {
        match self {
            Self::Scalar(e) => SeriesError::Scalar(e.into()),
            Self::Cancelled(e) => SeriesError::Cancelled(e),
            Self::Overflow => SeriesError::Overflow,
            Self::NonUnit => SeriesError::NonUnit,
            Self::InvalidConstant => SeriesError::InvalidConstant,
            Self::LogarithmicTerm => SeriesError::LogarithmicTerm,
        }
    }
}

fn inverse<C, F: FieldContext<C>>(value: &C, field: &F) -> Result<C, SeriesError<F::Error>> {
    scalar(field.try_inverse(value))?.ok_or(SeriesError::NonUnit)
}

fn scalar<T, E>(v: Result<T, E>) -> Result<T, SeriesError<E>> {
    v.map_err(SeriesError::Scalar)
}

fn buffer<C, E>(len: usize) -> Result<Vec<C>, SeriesError<E>> {
    check_cancelled()?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| SeriesError::Overflow)?;
    Ok(out)
}

fn valuation<C, R: RingContext<C>>(values: &[C], ring: &R) -> Result<usize, SeriesError<R::Error>> {
    for (i, value) in values.iter().enumerate() {
        check_cancelled()?;
        if !scalar(ring.try_is_zero(value))? {
            return Ok(i);
        }
    }
    Ok(values.len())
}

fn integer<C, R: RingContext<C>>(mut n: u64, ring: &R) -> Result<C, SeriesError<R::Error>> {
    let mut sum = ring.zero();
    let mut unit = ring.one();
    while n != 0 {
        if n & 1 != 0 {
            sum = scalar(ring.add(&sum, &unit))?;
        }
        n >>= 1;
        if n != 0 {
            unit = scalar(ring.add(&unit, &unit))?;
        }
    }
    Ok(sum)
}
