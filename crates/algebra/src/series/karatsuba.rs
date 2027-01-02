//! Truncated divide-and-conquer products for rings permitting reassociation.

use super::{SeriesError, TruncatedPowerSeries, accumulate, buffer, scalar};
use crate::linear::RingContext;
use symrs_core::check_cancelled;

impl<C: Clone> TruncatedPowerSeries<C> {
    /// Product at the common precision, using Karatsuba above the crossover.
    /// Use [`Self::mul`] instead for symbolic guards, checked intermediates or
    /// other contexts where changing the order of ring operations is observable.
    pub fn mul_karatsuba<R: RingContext<C>>(
        &self,
        rhs: &Self,
        ring: &R,
    ) -> Result<Self, SeriesError<R::Error>> {
        let n = self.precision().min(rhs.precision());
        product(
            self.coefficients(),
            rhs.coefficients(),
            n,
            ring,
            &|out, a, b| {
                accumulate(
                    out,
                    a,
                    b,
                    ring,
                    || Ok(check_cancelled()?),
                    SeriesError::Scalar,
                )
            },
        )
        .map(Self::new)
    }
}

pub(super) fn product<C: Clone, R: RingContext<C>>(
    a: &[C],
    b: &[C],
    n: usize,
    ring: &R,
    leaf: &impl Fn(&mut [C], &[C], &[C]) -> Result<(), SeriesError<R::Error>>,
) -> Result<Vec<C>, SeriesError<R::Error>> {
    crate::karatsuba::product(a, b, n, &SeriesRing { ring, leaf })
}

struct SeriesRing<'a, R, F> {
    ring: &'a R,
    leaf: F,
}

impl<C: Clone, R: RingContext<C>, F> crate::karatsuba::Arithmetic<C> for SeriesRing<'_, R, F>
where
    F: Fn(&mut [C], &[C], &[C]) -> Result<(), SeriesError<R::Error>>,
{
    type Error = SeriesError<R::Error>;

    fn zeroes(&self, len: usize) -> Result<Vec<C>, Self::Error> {
        let mut out = buffer(len)?;
        out.resize(len, self.ring.zero());
        Ok(out)
    }

    fn add(&self, a: &C, b: &C) -> Result<C, Self::Error> {
        scalar(self.ring.add(a, b))
    }

    fn sub(&self, a: &C, b: &C) -> Result<C, Self::Error> {
        scalar(self.ring.sub(a, b))
    }

    fn accumulate(&self, out: &mut [C], a: &[C], b: &[C]) -> Result<(), Self::Error> {
        (self.leaf)(out, a, b)
    }
}
