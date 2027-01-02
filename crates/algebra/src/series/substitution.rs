//! Block substitution and Lagrange–Bürmann coefficient extraction.

use super::{
    SeriesError, TruncatedPowerSeries, buffer, convolve, inverse, product_coefficient, quotient,
    scalar,
};
use crate::linear::{FieldContext, FieldRing, RingContext};
use symrs_core::check_cancelled;

impl<C: Clone> TruncatedPowerSeries<C> {
    /// Substitute an inner series with zero constant. Evaluate blocks of
    /// √n terms by Horner in g^√n: O(n^2.5) ring operations, O(n^1.5) space.
    pub fn compose<R: RingContext<C>>(
        &self,
        inner: &Self,
        ring: &R,
    ) -> Result<Self, SeriesError<R::Error>> {
        self.compose_by(
            inner,
            ring,
            |a, b| convolve(a, b, a.len(), ring),
            |out, power, c| {
                for (dest, value) in out.iter_mut().zip(power) {
                    check_cancelled()?;
                    *dest = scalar(ring.add(dest, &scalar(ring.mul(c, value))?))?;
                }
                Ok(())
            },
        )
    }

    pub(super) fn compose_by<R: RingContext<C>>(
        &self,
        inner: &Self,
        ring: &R,
        multiply: impl Fn(&[C], &[C]) -> Result<Vec<C>, SeriesError<R::Error>>,
        add_scaled: impl Fn(&mut [C], &[C], &C) -> Result<(), SeriesError<R::Error>>,
    ) -> Result<Self, SeriesError<R::Error>> {
        let n = self.precision().min(inner.precision());
        if n == 0 {
            return Ok(Self::new(Vec::new()));
        }
        if !scalar(ring.try_is_zero(&inner.coefficients()[0]))? {
            return Err(SeriesError::InvalidConstant);
        }
        let powers = blocks(&inner.coefficients()[..n], &multiply)?;
        let (stride, babies) = powers.split_last().expect("at least one power");
        let mut out = buffer(n)?;
        for chunk in self.coefficients()[..n].chunks(powers.len()).rev() {
            check_cancelled()?;
            if out.is_empty() {
                out.resize(n, ring.zero());
            } else {
                out = multiply(&out, stride)?;
            }
            out[0] = scalar(ring.add(&out[0], &chunk[0]))?;
            for (coefficient, power) in chunk[1..].iter().zip(babies) {
                if !scalar(ring.try_is_zero(coefficient))? {
                    add_scaled(&mut out, power, coefficient)?;
                }
            }
        }
        Ok(Self::new(out))
    }

    /// Compositional inverse of f(0)=0 with invertible linear coefficient.
    /// Newton lifting uses (f∘g)′=f′(g)g′ and needs no division by indices,
    /// including when the characteristic is smaller than the precision.
    pub fn revert<F: FieldContext<C>>(&self, field: &F) -> Result<Self, SeriesError<F::Error>> {
        let [constant, linear, ..] = self.coefficients() else {
            return Err(SeriesError::NonUnit);
        };
        if !scalar(field.try_is_zero(constant))? {
            return Err(SeriesError::InvalidConstant);
        }
        let ring = FieldRing(field);
        let mut g = vec![field.zero(), inverse(linear, field)?];
        while g.len() < self.precision() {
            check_cancelled()?;
            let known = g.len();
            let len = known
                .checked_mul(2)
                .ok_or(SeriesError::Overflow)?
                .min(self.precision());
            g.resize(len, field.zero());
            let approx = Self::new(g);
            let image = self.compose(&approx, &ring)?;
            // f(g)-x vanishes below `known`; only the new high half changes.
            let error = &image.coefficients()[known..];
            let ratio = quotient(error, image.diff(&ring)?.coefficients(), error.len(), field)?;
            let correction = convolve(
                &ratio,
                approx.diff(&ring)?.coefficients(),
                error.len(),
                &ring,
            )?;
            g = approx.into_coefficients();
            for (c, v) in g[known..].iter_mut().zip(correction) {
                *c = field.neg(&v);
            }
        }
        Ok(Self::new(g))
    }

    /// Compute H(z(x)) where z = x φ(z), H = self. Requires invertible
    /// indices 1..n. For ordinary reversion in arbitrary characteristic use
    /// [`Self::revert`]. Only √n baby and giant powers are multiplied in full;
    /// individual coefficients are dot products, for O(n^2.5) operations.
    pub fn lagrange_compose<F: FieldContext<C>>(
        &self,
        phi: &Self,
        field: &F,
    ) -> Result<Self, SeriesError<F::Error>> {
        let degree = self.precision().saturating_sub(1).min(phi.precision());
        if degree == 0 {
            return Ok(Self::new(
                self.coefficients().first().cloned().into_iter().collect(),
            ));
        }
        let ring = FieldRing(field);
        let powers = blocks(&phi.coefficients()[..degree], |a, b| {
            convolve(a, b, degree, &ring)
        })?;
        let stride = powers.last().expect("at least one power");
        let mut giant = self.diff(&ring)?.into_coefficients();
        let mut out = buffer(degree + 1)?;
        out.push(self.coefficients()[0].clone());
        let mut index = field.zero();
        for k in 0..degree {
            check_cancelled()?;
            let j = k % powers.len();
            if j == 0 && k > 0 {
                giant = convolve(&giant, stride, degree, &ring)?;
            }
            // [x^(k+1)] H(z(x)) = [t^k] H′(t) φ(t)^(k+1) / (k+1).
            index = scalar(field.add(&index, &field.one()))?;
            let value = product_coefficient(&giant, &powers[j], k, &ring)?;
            out.push(scalar(field.mul(&value, &inverse(&index, field)?))?);
        }
        Ok(Self::new(out))
    }
}

/// g, g², …, g^m where m = floor(√n); the last entry is the giant step.
fn blocks<C: Clone, E>(
    g: &[C],
    multiply: impl Fn(&[C], &[C]) -> Result<Vec<C>, SeriesError<E>>,
) -> Result<Vec<Vec<C>>, SeriesError<E>> {
    let width = g.len().isqrt();
    let mut powers = buffer(width)?;
    let mut first = buffer(g.len())?;
    first.extend_from_slice(g);
    powers.push(first);
    for i in 1..width {
        check_cancelled()?;
        powers.push(multiply(&powers[i - 1], g)?);
    }
    Ok(powers)
}
