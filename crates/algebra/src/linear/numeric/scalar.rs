//! Binary64 arithmetic shared by real and complex factorizations.

use std::fmt::Debug;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Complex number in Cartesian form, with binary64 components.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex64 {
    real: f64,
    imaginary: f64,
}

/// Scalar operations needed by unitary transformations; default is zero.
pub trait Scalar:
    sealed::Sealed
    + Debug
    + Copy
    + Default
    + From<f64>
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + Mul<f64, Output = Self>
    + Div<f64, Output = Self>
{
    fn abs(self) -> f64;
    fn real(self) -> f64;
    fn conj(self) -> Self;
    fn is_finite(self) -> bool;
    fn subtract_product(self, a: Self, b: Self) -> Self {
        self - a * b
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f64 {}
    impl Sealed for super::Complex64 {}
}

impl Scalar for f64 {
    fn abs(self) -> f64 {
        self.abs()
    }
    fn real(self) -> f64 {
        self
    }
    fn conj(self) -> Self {
        self
    }
    fn is_finite(self) -> bool {
        self.is_finite()
    }
    fn subtract_product(self, a: Self, b: Self) -> Self {
        (-a).mul_add(b, self)
    }
}

impl Scalar for Complex64 {
    fn abs(self) -> f64 {
        self.abs()
    }
    fn real(self) -> f64 {
        self.real
    }
    fn conj(self) -> Self {
        self.conj()
    }
    fn is_finite(self) -> bool {
        self.is_finite()
    }
}

impl Complex64 {
    pub const fn new(real: f64, imaginary: f64) -> Self {
        Self { real, imaginary }
    }

    pub const fn parts(self) -> (f64, f64) {
        (self.real, self.imaginary)
    }

    pub const fn conj(self) -> Self {
        Self::new(self.real, -self.imaginary)
    }

    pub fn abs(self) -> f64 {
        self.real.hypot(self.imaginary)
    }

    pub fn phase(self) -> f64 {
        self.imaginary.atan2(self.real)
    }

    pub fn abs_squared(self) -> f64 {
        self.real * self.real + self.imaginary * self.imaginary
    }

    pub fn max_component(self) -> f64 {
        self.real.abs().max(self.imaginary.abs())
    }

    pub fn is_finite(self) -> bool {
        self.real.is_finite() && self.imaginary.is_finite()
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
        Self::new(self.real + rhs.real, self.imaginary + rhs.imaginary)
    }
}

impl Sub for Complex64 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self::new(self.real - rhs.real, self.imaginary - rhs.imaginary)
    }
}

impl Mul for Complex64 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.real * rhs.real - self.imaginary * rhs.imaginary,
            self.real * rhs.imaginary + self.imaginary * rhs.real,
        )
    }
}

impl Mul<f64> for Complex64 {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self {
        Self::new(self.real * rhs, self.imaginary * rhs)
    }
}

impl Div<f64> for Complex64 {
    type Output = Self;

    fn div(self, rhs: f64) -> Self {
        Self::new(self.real / rhs, self.imaginary / rhs)
    }
}

impl Neg for Complex64 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.real, -self.imaginary)
    }
}

impl Div for Complex64 {
    type Output = Self;

    fn div(self, rhs: Self) -> Self {
        // Normalize before squaring: neither huge nor subnormal pivots lose their phase.
        let scale = rhs.max_component();
        let (c, d) = (rhs / scale).parts();
        let denominator = c.mul_add(c, d * d);
        let scaled = self / scale;
        let numerator = if scaled.is_finite() {
            scaled / denominator
        } else {
            (self / denominator) / scale
        };
        let (a, b) = numerator.parts();
        Self::new(a.mul_add(c, b * d), b.mul_add(c, -a * d))
    }
}
