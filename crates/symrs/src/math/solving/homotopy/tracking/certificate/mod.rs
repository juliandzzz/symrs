//! Krawczyk inclusion at the target, independent of the path used to reach it.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::ball::{ComplexBall, Error, KrawczykBox, RealBall, linear};
use symrs_algebra::high_precision::{BinaryPrecision, MAX_BINARY_PRECISION_BITS};
use symrs_algebra::linear::numeric::Complex64;

use super::evaluate::{Evaluator, Scalar};
use super::numerical::dyadics;

impl Evaluator<ComplexBall> {
    pub(super) fn certify_endpoint(
        &self,
        point: &[Complex64],
        inverse: Option<&[Vec<BigRational>]>,
        precision: BinaryPrecision,
        max_iterations: usize,
    ) -> Result<Option<Vec<ComplexBall>>, Error> {
        let mut center = Vec::new();
        let mut scale = 1.0_f64;
        for &z in point {
            let Some((re, im)) = dyadics(z) else {
                return Ok(None);
            };
            scale = scale.max(z.max_component());
            center.extend([
                RealBall::from_rational(&re, precision),
                RealBall::from_rational(&im, precision),
            ]);
        }
        if let Some(inverse) = inverse {
            let radius =
                BigRational::from_float(64.0 * f64::EPSILON * scale).expect("finite point");
            let values = self.residual(&center)?;
            if let Some(root) = self.include(&center, &values, &radius, inverse)? {
                return Ok(Some(root));
            }
        }
        self.refine(center, max_iterations)
    }

    // The binary64 center or inverse may be inadequate for an ill-conditioned
    // root. Recompute both on this path only. The midpoint updates are still
    // proposals; only strict inclusion with norm < 1 is a certificate.
    fn refine(
        &self,
        mut center: Vec<RealBall>,
        max_iterations: usize,
    ) -> Result<Option<Vec<ComplexBall>>, Error> {
        let mut previous = None;
        for _ in 0..max_iterations {
            symrs_core::check_cancelled()?;
            let precision = center[0].precision();
            let jacobian = self.derivative(&center)?;
            let Some(inverse) = linear::inverse(&jacobian, precision)? else {
                if jacobian.iter().flatten().all(|v| v.radius().is_zero())
                    || !refine_grid(&mut center)
                {
                    return Ok(None);
                }
                continue;
            };
            let values = self.residual(&center)?;
            let correction = linear::matvec(&inverse, &values, precision)?;
            let norm = correction
                .iter()
                .map(|dx| dx.abs().upper())
                .max()
                .expect("nonempty system");
            let unit = BigRational::new(BigInt::one(), BigInt::one() << precision.bits());
            let radius = (&norm + unit) * BigInt::from(4);
            let inverse: Vec<_> = inverse
                .iter()
                .map(|row| row.iter().map(|v| v.midpoint().clone()).collect())
                .collect();
            if let Some(root) = self.include(&center, &values, &radius, &inverse)? {
                return Ok(Some(root));
            }
            if norm.is_zero() && complex_box(&center).iter().any(ComplexBall::contains_zero) {
                return Ok(None);
            }
            if correction
                .iter()
                .any(|v| v.radius() * BigInt::from(2) >= norm)
            {
                if !refine_grid(&mut center) {
                    return Ok(None);
                }
                continue;
            }
            if previous.is_some_and(|last| &norm * BigInt::from(2) >= last) {
                return Ok(None);
            }
            previous = Some(norm);
            for (x, dx) in center.iter_mut().zip(correction) {
                *x = RealBall::from_rational(&(x.midpoint() - dx.midpoint()), precision);
            }
        }
        Ok(None)
    }

    fn include(
        &self,
        center: &[RealBall],
        values: &[RealBall],
        radius: &BigRational,
        inverse: &[Vec<BigRational>],
    ) -> Result<Option<Vec<ComplexBall>>, Error> {
        let region = center
            .iter()
            .map(|x| {
                RealBall::from_midpoint_radius(x.midpoint().clone(), radius.clone(), x.precision())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let jacobian = self.derivative(&region)?;
        match KrawczykBox::new(&region, values, &jacobian, inverse)?.certify() {
            Ok(image) => {
                let root = complex_box(&image);
                Ok((!root.iter().any(ComplexBall::contains_zero)).then_some(root))
            }
            Err(Error::NoCertificate) => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn residual(&self, center: &[RealBall]) -> Result<Vec<RealBall>, Error> {
        let t = ComplexBall::one(center[0].precision());
        Ok(real_box(&self.values(&t, &complex_box(center))?))
    }

    fn derivative(&self, region: &[RealBall]) -> Result<Vec<Vec<RealBall>>, Error> {
        let t = ComplexBall::one(region[0].precision());
        let x = complex_box(region);
        let mut rows = vec![vec![ComplexBall::zero(t.precision()); x.len()]; x.len()];
        self.jacobian_into(&t, &x, rows.iter_mut().map(Vec::as_mut_slice))?;
        Ok(real_jacobian(rows))
    }
}

fn refine_grid(center: &mut [RealBall]) -> bool {
    let bits = center[0].precision().bits();
    if bits == MAX_BINARY_PRECISION_BITS {
        return false;
    }
    let precision =
        BinaryPrecision::new((bits * 2).min(MAX_BINARY_PRECISION_BITS)).expect("supported grid");
    for x in center {
        *x = RealBall::from_rational(x.midpoint(), precision);
    }
    true
}

fn real_box(complex: &[ComplexBall]) -> Vec<RealBall> {
    complex
        .iter()
        .flat_map(|z| [z.real().clone(), z.imaginary().clone()])
        .collect()
}

fn complex_box(real: &[RealBall]) -> Vec<ComplexBall> {
    real.as_chunks::<2>()
        .0
        .iter()
        .map(|[real, imaginary]| ComplexBall::new(real.clone(), imaginary.clone()))
        .collect()
}

fn real_jacobian(complex: Vec<Vec<ComplexBall>>) -> Vec<Vec<RealBall>> {
    complex
        .into_iter()
        .flat_map(|row| {
            let mut re_row = Vec::with_capacity(2 * row.len());
            let mut im_row = Vec::with_capacity(2 * row.len());
            for z in row {
                re_row.extend([z.real().clone(), z.imaginary().neg()]);
                im_row.extend([z.imaginary().clone(), z.real().clone()]);
            }
            [re_row, im_row]
        })
        .collect()
}

impl Scalar for ComplexBall {
    type Error = Error;
    fn zero_like(&self) -> Self {
        Self::zero(self.precision())
    }
    fn one_like(&self) -> Self {
        Self::one(self.precision())
    }

    fn add(&self, rhs: &Self) -> Self {
        self.add(rhs)
    }

    fn sub(&self, rhs: &Self) -> Self {
        self.sub(rhs)
    }

    fn mul(&self, rhs: &Self) -> Self {
        self.mul(rhs)
    }

    fn pow(&self, power: u32) -> Result<Self, Error> {
        self.checked_pow_u32(power)
    }

    fn scale(&self, factor: u32) -> Self {
        if factor == 1 {
            return self.clone();
        }
        Self::new(
            self.real().mul_int(factor),
            self.imaginary().mul_int(factor),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn certificate_propagates_power_limits_from_the_jacobian() {
        let precision = BinaryPrecision::new(32).unwrap();
        let one = BigRational::from_integer(1.into());
        let evaluator = Evaluator::new(
            &[vec![vec![u32::MAX]]],
            &[vec![one.clone()]],
            &[vec![0]],
            ComplexBall::zero(precision),
            |value| {
                Ok(ComplexBall::from_real(RealBall::from_rational(
                    value, precision,
                )))
            },
        )
        .unwrap();
        let point = [
            RealBall::from_integer(2, precision),
            RealBall::zero(precision),
        ];
        assert_eq!(
            evaluator.derivative(&point),
            Err(Error::Limit("power exponent"))
        );
    }
}
