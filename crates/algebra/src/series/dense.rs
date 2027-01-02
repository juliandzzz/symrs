//! Power series modulo x^n with a common precision for binary operations.

use std::convert::Infallible;
use symrs_core::check_cancelled;

use super::scaling::{Exact, ScalingPolicy};
use super::{
    SeriesError, buffer, convolve, inverse, product_coefficient, quotient, scalar, valuation,
};
use crate::linear::{FieldContext, FieldRing, RingContext};

/// Coefficients in ascending degree; trailing zeros carry precision.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TruncatedPowerSeries<C>(Vec<C>);

impl<C> TruncatedPowerSeries<C> {
    #[must_use]
    pub fn new(coefficients: Vec<C>) -> Self {
        Self(coefficients)
    }

    pub fn coefficients(&self) -> &[C] {
        &self.0
    }

    pub fn into_coefficients(self) -> Vec<C> {
        self.0
    }

    /// First unknown degree.
    pub fn precision(&self) -> usize {
        self.0.len()
    }

    /// First nonzero degree, or the precision for a pure O-term.
    pub fn valuation<R: RingContext<C>>(&self, ring: &R) -> Result<usize, SeriesError<R::Error>> {
        valuation(&self.0, ring)
    }

    pub fn add<R: RingContext<C>>(
        &self,
        rhs: &Self,
        ring: &R,
    ) -> Result<Self, SeriesError<R::Error>> {
        self.combine(rhs, |a, b| ring.add(a, b))
    }

    pub fn sub<R: RingContext<C>>(
        &self,
        rhs: &Self,
        ring: &R,
    ) -> Result<Self, SeriesError<R::Error>> {
        self.combine(rhs, |a, b| ring.sub(a, b))
    }

    fn combine<E>(
        &self,
        rhs: &Self,
        op: impl Fn(&C, &C) -> Result<C, E>,
    ) -> Result<Self, SeriesError<E>> {
        let mut out = buffer(self.precision().min(rhs.precision()))?;
        for (a, b) in self.0.iter().zip(&rhs.0) {
            check_cancelled()?;
            out.push(scalar(op(a, b))?);
        }
        Ok(Self(out))
    }

    pub fn scale<R: RingContext<C>>(
        &self,
        factor: &C,
        ring: &R,
    ) -> Result<Self, SeriesError<R::Error>> {
        let mut out = buffer(self.precision())?;
        for c in &self.0 {
            check_cancelled()?;
            out.push(scalar(ring.mul(c, factor))?);
        }
        Ok(Self(out))
    }

    /// Miller recurrence for U^r, obtained from U V′ = r U′ V, U(0) = 1.
    pub fn unit_pow<F: FieldContext<C>>(
        &self,
        exponent: &C,
        field: &F,
    ) -> Result<Self, SeriesError<F::Error>> {
        self.require_constant(&field.one(), field)?;
        let mut out = buffer(self.precision())?;
        out.push(field.one());
        let step = scalar(field.add(exponent, &field.one()))?;
        let mut degree = field.zero();
        for n in 1..self.precision() {
            degree = scalar(field.add(&degree, &field.one()))?;
            let mut weight = field.neg(&degree);
            let mut sum = field.zero();
            for (u, v) in self.0[1..=n].iter().zip(out.iter().rev()) {
                check_cancelled()?;
                weight = scalar(field.add(&weight, &step))?;
                let product = scalar(field.mul(u, v))?;
                sum = scalar(field.add(&sum, &scalar(field.mul(&weight, &product))?))?;
            }
            out.push(scalar(field.mul(&sum, &inverse(&degree, field)?))?);
        }
        Ok(Self(out))
    }

    pub fn diff<R: RingContext<C>>(&self, ring: &R) -> Result<Self, SeriesError<R::Error>> {
        let mut degree = ring.zero();
        let mut out = buffer(self.precision().saturating_sub(1))?;
        for c in self.0.iter().skip(1) {
            check_cancelled()?;
            degree = scalar(ring.add(&degree, &ring.one()))?;
            out.push(scalar(ring.mul(c, &degree))?);
        }
        Ok(Self(out))
    }

    /// Antiderivative with zero constant. Requires invertible indices.
    pub fn integrate<F: FieldContext<C>>(&self, field: &F) -> Result<Self, SeriesError<F::Error>> {
        let mut out = buffer(
            self.precision()
                .checked_add(1)
                .ok_or(SeriesError::Overflow)?,
        )?;
        out.push(field.zero());
        let mut degree = field.zero();
        for c in &self.0 {
            check_cancelled()?;
            degree = scalar(field.add(&degree, &field.one()))?;
            out.push(scalar(field.mul(c, &inverse(&degree, field)?))?);
        }
        Ok(Self(out))
    }

    /// Formal exponential of a series with zero constant: (exp f)′ = f′ exp f.
    pub fn exp<F: FieldContext<C>>(&self, field: &F) -> Result<Self, SeriesError<F::Error>> {
        self.require_constant(&field.zero(), field)?;
        let ring = FieldRing(field);
        let derivative = self.diff(&ring)?;
        let mut out = buffer(self.precision())?;
        out.push(field.one());
        let mut degree = field.zero();
        for n in 1..self.precision() {
            check_cancelled()?;
            degree = scalar(field.add(&degree, &field.one()))?;
            let rhs = product_coefficient(&derivative.0, &out, n - 1, &ring)?;
            out.push(scalar(field.mul(&rhs, &inverse(&degree, field)?))?);
        }
        Ok(Self(out))
    }

    fn require_constant<F: FieldContext<C>>(
        &self,
        expected: &C,
        field: &F,
    ) -> Result<(), SeriesError<F::Error>> {
        let constant = self.0.first().ok_or(SeriesError::InvalidConstant)?;
        if !scalar(field.try_is_zero(&scalar(field.sub(constant, expected))?))? {
            return Err(SeriesError::InvalidConstant);
        }
        Ok(())
    }
}

impl<C: Clone> TruncatedPowerSeries<C> {
    /// Arithmetic for callers with no fallible boundary or cancellation scope.
    pub fn add_infallible<R: RingContext<C, Error = Infallible>>(
        &self,
        rhs: &Self,
        ring: &R,
    ) -> Self {
        Self(
            self.0
                .iter()
                .zip(&rhs.0)
                .map(|(a, b)| ring.add(a, b).unwrap())
                .collect(),
        )
    }

    pub fn scale_infallible<R: RingContext<C, Error = Infallible>>(
        &self,
        factor: &C,
        ring: &R,
    ) -> Self {
        Self(
            self.0
                .iter()
                .map(|c| ring.mul(c, factor).unwrap())
                .collect(),
        )
    }

    pub fn mul_infallible<R: RingContext<C, Error = Infallible>>(
        &self,
        rhs: &Self,
        ring: &R,
    ) -> Self {
        let mut out = vec![ring.zero(); self.precision().min(rhs.precision())];
        super::accumulate(
            &mut out,
            &self.0,
            &rhs.0,
            ring,
            || Ok(()),
            std::convert::identity,
        )
        .unwrap();
        Self(out)
    }

    pub fn mul<R: RingContext<C>>(
        &self,
        rhs: &Self,
        ring: &R,
    ) -> Result<Self, SeriesError<R::Error>> {
        self.mul_with_policy(rhs, ring, Exact)
    }

    pub fn mul_with_policy<R: RingContext<C>>(
        &self,
        rhs: &Self,
        ring: &R,
        policy: impl ScalingPolicy,
    ) -> Result<Self, SeriesError<R::Error>> {
        let len = policy.retained(self.precision().min(rhs.precision()));
        convolve(&self.0, &rhs.0, len, ring).map(Self)
    }

    pub fn pow<R: RingContext<C>>(
        &self,
        exponent: usize,
        ring: &R,
    ) -> Result<Self, SeriesError<R::Error>> {
        let mut unit = buffer(self.precision())?;
        unit.resize(self.precision(), ring.zero());
        if let Some(constant) = unit.first_mut() {
            *constant = ring.one();
        }
        super::pow_by(Self(unit), self.clone(), exponent, |a, b| a.mul(b, ring))
    }

    pub fn div<F: FieldContext<C>>(
        &self,
        rhs: &Self,
        field: &F,
    ) -> Result<Self, SeriesError<F::Error>> {
        quotient(
            &self.0,
            &rhs.0,
            self.precision().min(rhs.precision()),
            field,
        )
        .map(Self)
    }

    pub fn inv<F: FieldContext<C>>(&self, field: &F) -> Result<Self, SeriesError<F::Error>> {
        quotient(&[field.one()], &self.0, self.precision(), field).map(Self)
    }

    /// Formal logarithm with zero constant, for f(0) = 1.
    pub fn log<F: FieldContext<C>>(&self, field: &F) -> Result<Self, SeriesError<F::Error>> {
        self.require_constant(&field.one(), field)?;
        self.diff(&FieldRing(field))?
            .div(self, field)?
            .integrate(field)
    }
}
