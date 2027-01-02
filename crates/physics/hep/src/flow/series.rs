use symrs_algebra::high_precision::{BinaryPrecision, HighPrecisionComplex, HighPrecisionReal};
use symrs_algebra::series::TruncatedLaurentSeries;

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use super::FlowError;

/// Complex double precision value used for coordinates and series coefficients.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

impl Complex64 {
    pub const ZERO: Self = Self::new(0.0, 0.0);
    pub const ONE: Self = Self::new(1.0, 0.0);

    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    pub fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }

    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    pub fn exp(self) -> Self {
        let (sin, cos) = self.im.sin_cos();
        Self::new(cos, sin) * self.re.exp()
    }

    pub fn ln(self) -> Self {
        Self::new(self.norm().ln(), self.im.atan2(self.re))
    }

    pub fn powu(self, mut power: u32) -> Self {
        let mut result = Self::ONE;
        let mut base = self;
        while power > 0 {
            if power % 2 == 1 {
                result = result * base;
            }
            power /= 2;
            if power > 0 {
                base = base * base;
            }
        }
        result
    }
}

impl From<f64> for Complex64 {
    fn from(value: f64) -> Self {
        Self::new(value, 0.0)
    }
}

impl Add for Complex64 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl AddAssign for Complex64 {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Neg for Complex64 {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

impl Sub for Complex64 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl SubAssign for Complex64 {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Mul for Complex64 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl Mul<f64> for Complex64 {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self {
        Self::new(self.re * rhs, self.im * rhs)
    }
}

impl Div for Complex64 {
    type Output = Self;

    fn div(self, rhs: Self) -> Self {
        let scale = rhs.re.abs().max(rhs.im.abs());
        let a = self / scale;
        let b = rhs / scale;
        Self::new(a.re * b.re + a.im * b.im, a.im * b.re - a.re * b.im) / b.norm_sqr()
    }
}

impl Div<f64> for Complex64 {
    type Output = Self;

    fn div(self, rhs: f64) -> Self {
        Self::new(self.re / rhs, self.im / rhs)
    }
}

pub(super) fn series_length<T>(lowest: i32, highest: i32) -> Result<usize, FlowError> {
    let count = highest
        .checked_sub(lowest)
        .and_then(|span| usize::try_from(span).ok())
        .and_then(|span| span.checked_add(1))
        .filter(|&count| crate::fits_dense_buffer::<T>(&[count]));
    count.ok_or_else(|| FlowError::InvalidInput("invalid or oversized Laurent window".into()))
}

/// Contiguous finite Laurent expansion starting at an integer power of ε.
#[derive(Clone, Debug, PartialEq)]
pub struct LaurentSeries(TruncatedLaurentSeries<Complex64>);

impl LaurentSeries {
    pub fn new(min_power: i32, coefficients: Vec<Complex64>) -> Result<Self, FlowError> {
        regulator_window(min_power, coefficients)
            .filter(|window| window.coefficients().iter().all(|c| c.is_finite()))
            .map(Self)
            .ok_or_else(|| FlowError::InvalidInput("invalid Laurent series".into()))
    }

    pub fn min_power(&self) -> i32 {
        lowest(&self.0)
    }

    pub fn max_power(&self) -> i32 {
        highest(&self.0)
    }

    pub fn coefficients(&self) -> &[Complex64] {
        self.0.coefficients()
    }

    /// Returns zero outside the stored coefficient window.
    pub fn coefficient(&self, power: i32) -> Complex64 {
        regulator_coefficient(&self.0, power)
            .copied()
            .unwrap_or_default()
    }
}

/// A dense Laurent interval in the regulator, at one binary precision.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MpLaurentSeries(TruncatedLaurentSeries<HighPrecisionComplex>);

/// Multiprecision master values at a regular point (or Frobenius mode data).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MpBoundarySeed {
    coordinate: HighPrecisionComplex,
    values: Vec<MpLaurentSeries>,
    abs_error: Option<HighPrecisionReal>,
}

impl MpLaurentSeries {
    /// Constructs a nonempty interval of same-precision coefficients.
    pub fn new(min_power: i32, coefficients: Vec<HighPrecisionComplex>) -> Result<Self, FlowError> {
        let precision = coefficients
            .first()
            .ok_or_else(|| FlowError::InvalidInput("empty multiprecision Laurent interval".into()))?
            .precision();
        regulator_window(min_power, coefficients)
            .filter(|window| {
                window
                    .coefficients()
                    .iter()
                    .all(|c| c.precision() == precision)
            })
            .map(Self)
            .ok_or_else(|| {
                FlowError::InvalidInput(
                    "inconsistent multiprecision Laurent coefficients or power range".into(),
                )
            })
    }

    pub fn precision(&self) -> BinaryPrecision {
        self.coefficients()[0].precision()
    }

    pub fn min_power(&self) -> i32 {
        lowest(&self.0)
    }

    pub fn max_power(&self) -> i32 {
        highest(&self.0)
    }

    pub fn coefficients(&self) -> &[HighPrecisionComplex] {
        self.0.coefficients()
    }

    /// Returns zero at powers outside the stored interval.
    pub fn coefficient(&self, power: i32) -> HighPrecisionComplex {
        regulator_coefficient(&self.0, power)
            .cloned()
            .unwrap_or_else(|| HighPrecisionComplex::zero(self.precision()))
    }
}

impl MpBoundarySeed {
    /// Validates that the coordinate and all master data use the same precision.
    pub fn new(
        coordinate: HighPrecisionComplex,
        values: Vec<MpLaurentSeries>,
    ) -> Result<Self, FlowError> {
        if values.is_empty()
            || values
                .iter()
                .any(|value| value.precision() != coordinate.precision())
        {
            return Err(FlowError::InvalidInput(
                "multiprecision boundary requires nonempty same-precision master data".into(),
            ));
        }
        Ok(Self {
            coordinate,
            values,
            abs_error: None,
        })
    }

    /// Attaches a nonnegative same-precision absolute uncertainty estimate.
    pub fn with_abs_error(mut self, error: HighPrecisionReal) -> Result<Self, FlowError> {
        if error.is_negative() || error.precision() != self.precision() {
            return Err(FlowError::InvalidInput(
                "boundary uncertainty must be nonnegative and match its precision".into(),
            ));
        }
        self.abs_error = Some(error);
        Ok(self)
    }

    pub fn precision(&self) -> BinaryPrecision {
        self.coordinate.precision()
    }

    pub fn coordinate(&self) -> &HighPrecisionComplex {
        &self.coordinate
    }

    pub fn values(&self) -> &[MpLaurentSeries] {
        &self.values
    }

    pub fn abs_error(&self) -> Option<&HighPrecisionReal> {
        self.abs_error.as_ref()
    }
}

fn regulator_window<C>(min_power: i32, coefficients: Vec<C>) -> Option<TruncatedLaurentSeries<C>> {
    let offset = i32::try_from(coefficients.len().checked_sub(1)?).ok()?;
    min_power.checked_add(offset)?;
    TruncatedLaurentSeries::new(i64::from(min_power), coefficients).ok()
}

fn regulator_coefficient<C>(window: &TruncatedLaurentSeries<C>, power: i32) -> Option<&C> {
    let index = usize::try_from(i64::from(power) - window.start()).ok()?;
    window.coefficients().get(index)
}

fn lowest<C>(window: &TruncatedLaurentSeries<C>) -> i32 {
    i32::try_from(window.start()).expect("validated regulator power")
}

fn highest<C>(window: &TruncatedLaurentSeries<C>) -> i32 {
    i32::try_from(window.precision() - 1).expect("validated regulator power")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inclusive_regulator_endpoints_and_padded_zeros() {
        for start in [i32::MIN, i32::MAX - 1] {
            let series = LaurentSeries::new(start, vec![Complex64::ONE, Complex64::ZERO]).unwrap();
            assert_eq!(series.min_power(), start);
            assert_eq!(series.max_power(), start + 1);
            assert_eq!(series.coefficient(start), Complex64::ONE);
            assert_eq!(series.coefficient(0), Complex64::ZERO);
        }
        assert!(LaurentSeries::new(i32::MAX, vec![Complex64::ONE; 2]).is_err());
    }
}
