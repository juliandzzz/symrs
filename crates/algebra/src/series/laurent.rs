//! Dense Laurent windows, with an explicit lower bound and exclusive Big-O.

use super::{
    SeriesError, TruncatedPowerSeries, buffer, convolve, integer, inverse, quotient, scalar,
    valuation,
};
use crate::linear::{FieldContext, FieldRing, RingContext};
use std::convert::Infallible;
use symrs_core::check_cancelled;

/// `x^start (c[0] + ... + O(x^len))`. Powers below `start` are zero.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TruncatedLaurentSeries<C> {
    start: i64,
    coefficients: Vec<C>,
}

impl<C> TruncatedLaurentSeries<C> {
    pub fn new(start: i64, coefficients: Vec<C>) -> Result<Self, SeriesError<Infallible>> {
        Self::window(start, coefficients)
    }

    pub fn start(&self) -> i64 {
        self.start
    }

    pub fn precision(&self) -> i64 {
        self.start + self.coefficients.len() as i64
    }

    pub fn coefficients(&self) -> &[C] {
        &self.coefficients
    }

    pub fn into_coefficients(self) -> Vec<C> {
        self.coefficients
    }

    /// First nonzero power, or the end of the window for a pure O-term.
    pub fn valuation<R: RingContext<C>>(&self, ring: &R) -> Result<i64, SeriesError<R::Error>> {
        Ok(self.start + valuation(&self.coefficients, ring)? as i64)
    }

    pub fn add<R: RingContext<C>>(
        &self,
        rhs: &Self,
        ring: &R,
    ) -> Result<Self, SeriesError<R::Error>> {
        self.combine(rhs, ring, |a, b| ring.add(a, b))
    }

    pub fn sub<R: RingContext<C>>(
        &self,
        rhs: &Self,
        ring: &R,
    ) -> Result<Self, SeriesError<R::Error>> {
        self.combine(rhs, ring, |a, b| ring.sub(a, b))
    }

    pub fn diff<R: RingContext<C>>(&self, ring: &R) -> Result<Self, SeriesError<R::Error>> {
        let start = self.start.checked_sub(1).ok_or(SeriesError::Overflow)?;
        let mut out = buffer(self.coefficients.len())?;
        for (n, c) in (self.start..self.precision()).zip(&self.coefficients) {
            check_cancelled()?;
            out.push(scalar(ring.mul(c, &signed(n, ring)?))?);
        }
        Self::window(start, out)
    }

    /// Zero constant of integration. Reject known nonzero or unknown residues.
    pub fn integrate<F: FieldContext<C>>(&self, field: &F) -> Result<Self, SeriesError<F::Error>> {
        if self.precision() < 0 {
            return Err(SeriesError::LogarithmicTerm);
        }
        let start = self.start.checked_add(1).ok_or(SeriesError::Overflow)?;
        self.precision()
            .checked_add(1)
            .ok_or(SeriesError::Overflow)?;
        let mut out = buffer(self.coefficients.len())?;
        for (n, c) in (start..=self.precision()).zip(&self.coefficients) {
            check_cancelled()?;
            if n == 0 {
                if !scalar(field.try_is_zero(c))? {
                    return Err(SeriesError::LogarithmicTerm);
                }
                out.push(field.zero());
            } else {
                let divisor = signed(n, &FieldRing(field))?;
                out.push(scalar(field.mul(c, &inverse(&divisor, field)?))?);
            }
        }
        Self::window(start, out)
    }

    fn window<E>(start: i64, coefficients: Vec<C>) -> Result<Self, SeriesError<E>> {
        let span = i64::try_from(coefficients.len()).map_err(|_| SeriesError::Overflow)?;
        start.checked_add(span).ok_or(SeriesError::Overflow)?;
        Ok(Self {
            start,
            coefficients,
        })
    }

    fn combine<R: RingContext<C>>(
        &self,
        rhs: &Self,
        ring: &R,
        op: impl Fn(&C, &C) -> Result<C, R::Error>,
    ) -> Result<Self, SeriesError<R::Error>> {
        let start = self.start.min(rhs.start);
        let end = self.precision().min(rhs.precision());
        let len = usize::try_from(end.abs_diff(start)).map_err(|_| SeriesError::Overflow)?;
        let mut out = buffer(len)?;
        let zero = ring.zero();
        for i in start..end {
            check_cancelled()?;
            out.push(scalar(op(self.at(i, &zero), rhs.at(i, &zero)))?);
        }
        Self::window(start, out)
    }

    fn at<'a>(&'a self, n: i64, zero: &'a C) -> &'a C {
        if n < self.start {
            zero
        } else {
            &self.coefficients[(n - self.start) as usize]
        }
    }
}

impl<C: Clone> TruncatedLaurentSeries<C> {
    /// Product at the common relative precision, retaining leading zeros.
    pub fn mul<R: RingContext<C>>(
        &self,
        rhs: &Self,
        ring: &R,
    ) -> Result<Self, SeriesError<R::Error>> {
        let start = self
            .start
            .checked_add(rhs.start)
            .ok_or(SeriesError::Overflow)?;
        let len = self.coefficients.len().min(rhs.coefficients.len());
        Self::window(
            start,
            convolve(&self.coefficients, &rhs.coefficients, len, ring)?,
        )
    }

    pub fn pow<R: RingContext<C>>(
        &self,
        n: usize,
        ring: &R,
    ) -> Result<Self, SeriesError<R::Error>> {
        let start =
            i64::try_from(i128::from(self.start) * n as i128).map_err(|_| SeriesError::Overflow)?;
        let unit = TruncatedPowerSeries::new(self.coefficients.clone()).pow(n, ring)?;
        Self::window(start, unit.into_coefficients())
    }

    pub fn inv<F: FieldContext<C>>(&self, field: &F) -> Result<Self, SeriesError<F::Error>> {
        let (v, unit) = self.leading(field)?;
        let start = v.checked_neg().ok_or(SeriesError::Overflow)?;
        Self::window(start, quotient(&[field.one()], unit, unit.len(), field)?)
    }

    pub fn div<F: FieldContext<C>>(
        &self,
        rhs: &Self,
        field: &F,
    ) -> Result<Self, SeriesError<F::Error>> {
        let (v, den) = rhs.leading(field)?;
        let start = self.start.checked_sub(v).ok_or(SeriesError::Overflow)?;
        let len = self.coefficients.len().min(den.len());
        Self::window(start, quotient(&self.coefficients, den, len, field)?)
    }

    /// Substitute a germ with known positive valuation, including into poles.
    /// If B = x^v U and A = x^s F, the regular factor is U^s F(B).
    /// Its relative precision is bounded by both U and the first unknown
    /// term in F(B); padding F to that length is safe only because v > 0.
    pub fn compose<F: FieldContext<C>>(
        &self,
        inner: &Self,
        field: &F,
    ) -> Result<Self, SeriesError<F::Error>> {
        let (v, unit) = inner.leading(field)?;
        if v <= 0 {
            return Err(SeriesError::InvalidConstant);
        }
        let start = self.start.checked_mul(v).ok_or(SeriesError::Overflow)?;
        let shift = usize::try_from(v).map_err(|_| SeriesError::Overflow)?;
        let len = unit
            .len()
            .min(self.coefficients.len().saturating_mul(shift));
        if len == 0 {
            return Self::window(start, Vec::new());
        }
        let mut inner_terms = buffer(len)?;
        inner_terms.resize(shift.min(len), field.zero());
        inner_terms.extend_from_slice(&unit[..len - inner_terms.len()]);
        let mut outer_terms = buffer(len)?;
        outer_terms.extend_from_slice(&self.coefficients[..len.min(self.coefficients.len())]);
        outer_terms.resize(len, field.zero());
        let ring = FieldRing(field);
        let regular = TruncatedPowerSeries::new(outer_terms)
            .compose(&TruncatedPowerSeries::new(inner_terms), &ring)?;
        if self.start == 0 {
            return Self::window(start, regular.into_coefficients());
        }
        let exponent =
            usize::try_from(self.start.unsigned_abs()).map_err(|_| SeriesError::Overflow)?;
        let mut factor = TruncatedPowerSeries::new(unit[..len].to_vec());
        if self.start < 0 {
            factor = factor.inv(field)?;
        }
        let result = regular.mul(&factor.pow(exponent, &ring)?, &ring)?;
        Self::window(start, result.into_coefficients())
    }

    /// Convert a regular germ to a power series. Poles and unknown constants
    /// cannot be passed to formal exp/log or compositional reversion.
    pub fn regular<R: RingContext<C>>(
        &self,
        ring: &R,
    ) -> Result<TruncatedPowerSeries<C>, SeriesError<R::Error>> {
        if self.precision() <= 0 || self.valuation(ring)? < 0 {
            return Err(SeriesError::InvalidConstant);
        }
        let len = usize::try_from(self.precision()).map_err(|_| SeriesError::Overflow)?;
        let mut out = buffer(len)?;
        let zero = ring.zero();
        for i in 0..self.precision() {
            check_cancelled()?;
            out.push(self.at(i, &zero).clone());
        }
        Ok(TruncatedPowerSeries::new(out))
    }

    fn leading<F: FieldContext<C>>(&self, field: &F) -> Result<(i64, &[C]), SeriesError<F::Error>> {
        let v = self.valuation(&FieldRing(field))?;
        if v == self.precision() {
            return Err(SeriesError::NonUnit);
        }
        Ok((v, &self.coefficients[(v - self.start) as usize..]))
    }
}

fn signed<C, R: RingContext<C>>(n: i64, ring: &R) -> Result<C, SeriesError<R::Error>> {
    let value = integer(n.unsigned_abs(), ring)?;
    if n < 0 {
        scalar(ring.neg(&value))
    } else {
        Ok(value)
    }
}
