//! Exact certification and affine conditioning of real branch points.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::super::CurveError;
use super::quadrature::integrate_interval;
use crate::univariate::UniPolynomial;

pub(super) struct RealBranches {
    roots: Vec<BigRational>,
    phase: usize,
    gain: f64,
    center_gain: f64,
    span_gain: f64,
}

impl RealBranches {
    pub(super) fn new(polynomial: &UniPolynomial, max_bits: u64) -> Result<Self, CurveError> {
        let degree = match polynomial.degree() {
            None => return Err(CurveError::InvalidInput("zero branch polynomial")),
            Some(degree @ 3..=6) => degree,
            _ => return Err(CurveError::Unsupported("periods require genus one or two")),
        };
        if polynomial.coefficient_bits() > max_bits {
            return Err(CurveError::LimitExceeded(
                "period polynomial coefficient bits",
            ));
        }
        if polynomial.gcd(&polynomial.derivative()).degree() != Some(0) {
            return Err(CurveError::InvalidInput(
                "branch polynomial has repeated roots",
            ));
        }

        let leading = &polynomial[degree];
        let (center, span) = affine_chart(polynomial, degree, leading)?;
        let affine = UniPolynomial::from_coefficients([center.clone(), span.clone()]);
        let chart_polynomial = polynomial
            .coefficients()
            .iter()
            .rev()
            .fold(UniPolynomial::zero(), |acc, c| {
                acc.mul(&affine).add(&UniPolynomial::constant(c.clone()))
            });
        let roots = interlacing_roots(&chart_polynomial)?;
        if roots
            .windows(2)
            .any(|pair| &pair[1] - &pair[0] < power_of_two(-32))
        {
            return Err(CurveError::Arithmetic(
                "branch points are too close in the affine chart",
            ));
        }

        let degree_i32 = i32::try_from(degree).expect("supported degree fits i32");
        let squared_gain = span.pow(2 - degree_i32) / leading.abs();
        let gain = positive_sqrt(&squared_gain)?;
        let (center_gain, span_gain) = if degree >= 5 {
            let center_gain =
                if center.is_zero() {
                    0.0
                } else {
                    positive_sqrt(&(&squared_gain * center.pow(2)))?
                        .copysign(if center.is_negative() { -1.0 } else { 1.0 })
                };
            (center_gain, positive_sqrt(&(squared_gain * span.pow(2)))?)
        } else {
            (0.0, 0.0)
        };
        // i^phase is the reciprocal square-root phase on the leftmost interval.
        let phase = (4 - (degree - 1 + usize::from(leading.is_negative())) % 4) % 4;
        Ok(Self {
            roots,
            phase,
            gain,
            center_gain,
            span_gain,
        })
    }

    pub(super) fn genus(&self) -> usize {
        (self.roots.len() - 1) / 2
    }

    pub(super) fn cycle_moments(
        &self,
        interval: usize,
        max_panels: u32,
        tolerance: f64,
    ) -> Result<[f64; 2], CurveError> {
        integrate_interval(&self.roots, interval, max_panels, tolerance)
    }

    pub(super) fn phase(&self) -> usize {
        self.phase
    }

    pub(super) fn unscale(&self, moments: [f64; 2]) -> Result<[f64; 2], CurveError> {
        let [first, second] = moments;
        let raw = [
            self.gain * first,
            self.center_gain.mul_add(first, self.span_gain * second),
        ];
        if raw.iter().all(|value| value.is_finite()) {
            Ok(raw)
        } else {
            Err(CurveError::Arithmetic(
                "raw periods are outside the floating-point range",
            ))
        }
    }
}

fn affine_chart(
    polynomial: &UniPolynomial,
    degree: usize,
    leading: &BigRational,
) -> Result<(BigRational, BigRational), CurveError> {
    let sum = -&polynomial[degree - 1] / leading;
    let center = &sum / BigInt::from(degree);
    // Newton identities give the sum of squared distances to the mean. For
    // all-real roots its square root bounds every distance to the mean.
    let squared_radius =
        (&sum - &center) * &sum - &polynomial[degree - 2] / leading * BigInt::from(2);
    if !squared_radius.is_positive() {
        return Err(CurveError::Unsupported("branch roots are not all real"));
    }
    Ok((center, power_of_two(sqrt_scale_exponent(&squared_radius)?)))
}

fn interlacing_roots(polynomial: &UniPolynomial) -> Result<Vec<BigRational>, CurveError> {
    let one = BigRational::one();
    if polynomial.degree() == Some(1) {
        let root = -&polynomial[0] / &polynomial[1];
        return if root.abs() < one {
            Ok(vec![root])
        } else {
            Err(CurveError::Unsupported(
                "could not certify all branch roots as real",
            ))
        };
    }
    let anchors: Vec<_> = std::iter::once(-&one)
        .chain(interlacing_roots(&polynomial.derivative())?)
        .chain(std::iter::once(one))
        .map(|point| {
            let sign = polynomial.evaluate(&point).cmp(&BigRational::zero());
            (point, sign)
        })
        .collect();
    // The degree-many disjoint exact sign changes, not the numerical locations
    // of the derivative roots, certify distinct real roots in the chart.
    if anchors.iter().any(|(_, sign)| sign.is_eq())
        || anchors.windows(2).any(|pair| pair[0].1 == pair[1].1)
    {
        return Err(CurveError::Unsupported(
            "could not certify all branch roots as real",
        ));
    }
    anchors
        .windows(2)
        .map(|pair| {
            bisect(
                polynomial,
                pair[0].0.clone(),
                pair[1].0.clone(),
                pair[0].1.is_gt(),
            )
        })
        .collect()
}

fn bisect(
    polynomial: &UniPolynomial,
    mut left: BigRational,
    mut right: BigRational,
    left_positive: bool,
) -> Result<BigRational, CurveError> {
    let two = BigInt::from(2);
    // An absolute error below 2^-96 is negligible even at the accepted gap floor.
    for _ in 0..96 {
        symrs_core::check_cancelled()?;
        let midpoint = (&left + &right) / &two;
        let value = polynomial.evaluate(&midpoint);
        if value.is_zero() {
            return Ok(midpoint);
        }
        if value.is_positive() == left_positive {
            left = midpoint;
        } else {
            right = midpoint;
        }
    }
    Ok((left + right) / two)
}

fn sqrt_scale_exponent(value: &BigRational) -> Result<i32, CurveError> {
    let bits = i128::from(value.numer().bits()) - i128::from(value.denom().bits());
    i32::try_from(bits.div_euclid(2) + 1)
        .map_err(|_| CurveError::LimitExceeded("period affine chart exponent"))
}

fn power_of_two(exponent: i32) -> BigRational {
    let magnitude = BigInt::one() << exponent.unsigned_abs();
    if exponent < 0 {
        BigRational::new(BigInt::one(), magnitude)
    } else {
        BigRational::from_integer(magnitude)
    }
}

fn positive_sqrt(value: &BigRational) -> Result<f64, CurveError> {
    let exponent = sqrt_scale_exponent(value)?.clamp(-1022, 1023);
    let scaled = value / power_of_two(exponent).pow(2);
    let result = scaled.to_f64().map(|v| v.sqrt() * 2.0_f64.powi(exponent));
    result
        .filter(|v| v.is_normal())
        .ok_or(CurveError::Arithmetic(
            "raw period scale is outside the normal floating-point range",
        ))
}
