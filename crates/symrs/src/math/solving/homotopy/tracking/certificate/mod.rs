use num_rational::BigRational;
use symrs_algebra::ball::{ComplexBall, Error, KrawczykBox, RealBall, certify_unique_root_nd};
use symrs_algebra::high_precision::BinaryPrecision;

use super::evaluate::{Evaluator, Scalar};
use super::numerical::Approx;

pub(super) fn boxes(
    points: &[Approx],
    radius: f64,
    precision: BinaryPrecision,
) -> Option<Vec<ComplexBall>> {
    let r = BigRational::from_float(radius)?;
    points
        .iter()
        .map(|point| {
            let (re, im) = point.dyadics()?;
            Some(ComplexBall::new(
                RealBall::from_midpoint_radius(re, r.clone(), precision)
                    .expect("nonnegative radius"),
                RealBall::from_midpoint_radius(im, r.clone(), precision)
                    .expect("nonnegative radius"),
            ))
        })
        .collect()
}

impl Evaluator<ComplexBall> {
    pub(super) fn certify_segment(
        &self,
        interval: &RealBall,
        start: &[ComplexBall],
        end: &[ComplexBall],
        inverse: &[Vec<BigRational>],
    ) -> Result<bool, Error> {
        let sweep: Vec<_> = start.iter().zip(end).map(|(x, y)| x.hull(y)).collect();
        if sweep.iter().any(ComplexBall::contains_zero) {
            return Ok(false);
        }
        let duration = interval.width();
        let parameter = ComplexBall::from_real(interval.clone());
        let center = RealBall::from_rational(interval.midpoint(), interval.precision());
        let displacement = ComplexBall::from_real(interval.sub(&center));
        let (midpoints, velocities): (Vec<_>, Vec<_>) = start
            .iter()
            .zip(end)
            .map(|(x, y)| {
                let (a, b) = x.midpoint();
                let (c, d) = y.midpoint();
                let re = (a + c) / BigRational::from_integer(2.into());
                let im = (b + d) / BigRational::from_integer(2.into());
                (
                    ComplexBall::from_rationals(&re, &im, x.precision()),
                    ComplexBall::from_rationals(
                        &((c - a) / &duration),
                        &((d - b) / &duration),
                        x.precision(),
                    ),
                )
            })
            .unzip();
        let jacobian = self.jacobian(&parameter, &sweep);
        let derivative = self.parameter_derivative(&parameter, &sweep);
        // Certify in displacement coordinates about the affine segment c(t).
        // The chain rule encloses F(c(t), t) with cancellation of the path tangent.
        let values = self
            .values(&ComplexBall::from_real(center), &midpoints)
            .into_iter()
            .zip(derivative)
            .zip(&jacobian)
            .map(|((value, partial), row)| {
                let drift = row
                    .iter()
                    .zip(&velocities)
                    .fold(partial, |sum, (j, v)| sum.add(&j.mul(v)));
                value.add(&drift.mul(&displacement))
            })
            .collect::<Vec<_>>();
        let region = real_box(start)
            .into_iter()
            .map(|x| {
                RealBall::from_midpoint_radius(
                    BigRational::default(),
                    x.radius().clone(),
                    x.precision(),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let image = KrawczykBox::new(
            &region,
            &real_box(&values),
            &real_jacobian(jacobian),
            inverse,
        )?;
        Ok(accept(image.certify())?.is_some())
    }

    pub(super) fn certify_endpoint(
        &self,
        parameter: &RealBall,
        region: &[ComplexBall],
        inverse: &[Vec<BigRational>],
    ) -> Result<Option<Vec<ComplexBall>>, Error> {
        let t = ComplexBall::from_real(parameter.clone());
        let certified = certify_unique_root_nd(
            &real_box(region),
            inverse,
            |point| Ok(real_box(&self.values(&t, &complex_box(point)))),
            |space| Ok(real_jacobian(self.jacobian(&t, &complex_box(space)))),
        );
        Ok(accept(certified)?.map(|result| complex_box(&result)))
    }
}

fn accept<T>(certificate: Result<T, Error>) -> Result<Option<T>, Error> {
    match certificate {
        Ok(image) => Ok(Some(image)),
        Err(Error::NoCertificate) => Ok(None),
        Err(error) => Err(error),
    }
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
    fn add(&self, rhs: &Self) -> Self {
        self.add(rhs)
    }

    fn sub(&self, rhs: &Self) -> Self {
        self.sub(rhs)
    }

    fn mul(&self, rhs: &Self) -> Self {
        self.mul(rhs)
    }

    fn pow(&self, power: u32) -> Self {
        match power {
            1 => self.clone(),
            2 => self.square(),
            _ => self.pow_u32(power),
        }
    }

    fn scale(&self, factor: u32) -> Self {
        if factor == 1 {
            return self.clone();
        }
        let factor =
            RealBall::from_rational(&BigRational::from_integer(factor.into()), self.precision());
        Self::new(self.real().mul(&factor), self.imaginary().mul(&factor))
    }
}
