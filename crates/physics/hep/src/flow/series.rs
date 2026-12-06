use symrs_algebra::high_precision::{BinaryPrecision, HighPrecisionComplex, HighPrecisionReal};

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

/// Contiguous finite Laurent expansion starting at an integer power of ε.
#[derive(Clone, Debug, PartialEq)]
pub struct LaurentSeries {
    min_power: i32,
    coefficients: Vec<Complex64>,
}

impl LaurentSeries {
    pub fn new(min_power: i32, coefficients: Vec<Complex64>) -> Result<Self, FlowError> {
        if coefficients.is_empty()
            || i32::try_from(coefficients.len() - 1)
                .ok()
                .and_then(|offset| min_power.checked_add(offset))
                .is_none()
            || coefficients.iter().any(|value| !value.is_finite())
        {
            return Err(FlowError::InvalidInput("invalid Laurent series".into()));
        }
        Ok(Self {
            min_power,
            coefficients,
        })
    }

    pub fn min_power(&self) -> i32 {
        self.min_power
    }

    pub fn max_power(&self) -> i32 {
        self.min_power + (self.coefficients.len() - 1) as i32
    }

    pub fn coefficients(&self) -> &[Complex64] {
        &self.coefficients
    }

    /// Returns zero outside the stored coefficient window.
    pub fn coefficient(&self, power: i32) -> Complex64 {
        power
            .checked_sub(self.min_power)
            .and_then(|offset| usize::try_from(offset).ok())
            .and_then(|offset| self.coefficients.get(offset))
            .copied()
            .unwrap_or_default()
    }
}

/// A dense Laurent interval in the regulator, at one binary precision.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MpLaurentSeries {
    min_power: i32,
    coefficients: Vec<HighPrecisionComplex>,
}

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
        let first = coefficients.first().ok_or_else(|| {
            FlowError::InvalidInput("empty multiprecision Laurent interval".into())
        })?;
        if coefficients
            .iter()
            .any(|coefficient| coefficient.precision() != first.precision())
            || i32::try_from(coefficients.len() - 1)
                .ok()
                .and_then(|len| min_power.checked_add(len))
                .is_none()
        {
            return Err(FlowError::InvalidInput(
                "inconsistent multiprecision Laurent coefficients or power range".into(),
            ));
        }
        Ok(Self {
            min_power,
            coefficients,
        })
    }

    pub fn precision(&self) -> BinaryPrecision {
        self.coefficients[0].precision()
    }

    pub fn min_power(&self) -> i32 {
        self.min_power
    }

    pub fn max_power(&self) -> i32 {
        self.min_power + (self.coefficients.len() - 1) as i32
    }

    pub fn coefficients(&self) -> &[HighPrecisionComplex] {
        &self.coefficients
    }

    /// Returns zero at powers outside the stored interval.
    pub fn coefficient(&self, power: i32) -> HighPrecisionComplex {
        power
            .checked_sub(self.min_power)
            .and_then(|offset| usize::try_from(offset).ok())
            .and_then(|offset| self.coefficients.get(offset))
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
