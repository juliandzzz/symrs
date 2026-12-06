use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::high_precision::{
    BinaryPrecision, HighPrecisionComplex as Complex, HighPrecisionReal as Real,
};

use crate::flow::connection::JetArithmetic;
use crate::flow::frobenius::{FrobeniusNumber, LogBranch};
use crate::flow::{Complex64, FlowError};

#[derive(Clone, Copy)]
pub(super) struct Arithmetic {
    working: BinaryPrecision,
    requested: BinaryPrecision,
}

impl Arithmetic {
    pub(super) fn new(requested: BinaryPrecision) -> Result<Self, FlowError> {
        use symrs_algebra::high_precision::MAX_BINARY_PRECISION_BITS;
        let working = BinaryPrecision::new((requested.bits() + 40).min(MAX_BINARY_PRECISION_BITS))?;
        Ok(Self { working, requested })
    }

    pub(super) fn working(self) -> BinaryPrecision {
        self.working
    }
    pub(super) fn requested(self) -> BinaryPrecision {
        self.requested
    }

    pub(super) fn binary64(self, value: Complex64) -> Result<Complex, FlowError> {
        Ok(Complex::new(
            Real::from_f64(value.re, self.working)?,
            Real::from_f64(value.im, self.working)?,
        )?)
    }

    pub(super) fn input(self, value: &Complex) -> Result<Complex, FlowError> {
        change_precision(value, self.working)
    }

    pub(super) fn output(self, value: &Complex) -> Result<Complex, FlowError> {
        change_precision(value, self.requested)
    }

    pub(super) fn tolerance(self, guard: u32) -> Result<Real, FlowError> {
        binary_unit(self.requested.bits().saturating_sub(guard), self.working)
    }

    pub(super) fn working_tolerance(self, guard: u32) -> Result<Real, FlowError> {
        binary_unit(self.working.bits().saturating_sub(guard), self.working)
    }
}

impl JetArithmetic for Arithmetic {
    type Value = Complex;

    fn zero(&self) -> Complex {
        Complex::zero(self.working)
    }

    fn coefficient(&self, value: &BigRational, imaginary: bool) -> Result<Complex, FlowError> {
        let coefficient = Real::from_rational(value, self.working)?;
        if coefficient.is_zero() {
            return Err(FlowError::Numerical(
                "nonzero rational coefficient underflows working precision".into(),
            ));
        }
        Ok(if imaginary {
            Complex::new(Real::zero(self.working), coefficient)?
        } else {
            Complex::from_real(coefficient)
        })
    }

    fn is_zero(&self, value: &Complex) -> bool {
        value.is_zero()
    }

    fn add(&self, a: &Complex, b: &Complex) -> Result<Complex, FlowError> {
        Ok(a.checked_add(b)?)
    }
    fn sub(&self, a: &Complex, b: &Complex) -> Result<Complex, FlowError> {
        Ok(a.checked_sub(b)?)
    }
    fn mul(&self, a: &Complex, b: &Complex) -> Result<Complex, FlowError> {
        multiply(a, b)
    }
    fn div(&self, a: &Complex, b: &Complex) -> Result<Complex, FlowError> {
        divide(a, b)
    }

    fn cancels(
        &self,
        terms: &[(u32, Complex)],
        center: &Complex,
        value: &Complex,
    ) -> Result<bool, FlowError> {
        let radius = norm(center)?;
        let mut scale = Real::zero(self.working);
        for (power, coefficient) in terms {
            let term = norm(coefficient)?.checked_mul(&radius.checked_pow(&(*power).into())?)?;
            scale = scale.checked_add(&term)?;
        }
        let tolerance = self.tolerance(8)?.checked_mul(&scale)?;
        Ok(norm(value)?.compare(&tolerance)?.is_le())
    }
}

impl FrobeniusNumber for Arithmetic {
    type Scalar = Complex;

    fn zero(&self) -> Complex {
        Complex::zero(self.working)
    }
    fn integer(&self, n: usize) -> Result<Complex, FlowError> {
        Ok(Complex::from_real(Real::from_integer(
            &n.into(),
            self.working,
        )?))
    }
    fn add(&self, a: &Complex, b: &Complex) -> Result<Complex, FlowError> {
        Ok(a.checked_add(b)?)
    }
    fn sub(&self, a: &Complex, b: &Complex) -> Result<Complex, FlowError> {
        Ok(a.checked_sub(b)?)
    }
    fn mul(&self, a: &Complex, b: &Complex) -> Result<Complex, FlowError> {
        multiply(a, b)
    }
    fn div(&self, a: &Complex, b: &Complex) -> Result<Complex, FlowError> {
        divide(a, b)
    }
    fn conj(&self, z: &Complex) -> Result<Complex, FlowError> {
        Ok(Complex::new(z.real().clone(), z.imaginary().negated())?)
    }
    fn norm_cmp(&self, a: &Complex, b: &Complex) -> Result<Ordering, FlowError> {
        Ok(norm(a)?.compare(&norm(b)?)?)
    }
    fn vector_norm(&self, values: &[Complex]) -> Result<Complex, FlowError> {
        let mut scale = Real::zero(self.working);
        for value in values {
            scale = max_real(scale, max_norm(value)?)?;
        }
        if scale.is_zero() {
            return Ok(Complex::zero(self.working));
        }
        let mut squared = Real::zero(self.working);
        for component in values.iter().flat_map(|z| [z.real(), z.imaginary()]) {
            let scaled = component.checked_div(&scale)?;
            squared = squared.checked_add(&scaled.checked_mul(&scaled)?)?;
        }
        Ok(Complex::from_real(squared.sqrt()?.checked_mul(&scale)?))
    }
    fn negligible(&self, value: &Complex, scale: &Complex) -> Result<bool, FlowError> {
        Ok(norm(value)?
            .compare(&norm(scale)?.checked_mul(&self.tolerance(8)?)?)?
            .is_le())
    }
    fn is_zero(&self, value: &Complex) -> bool {
        value.is_zero()
    }
    fn is_finite(&self, _: &Complex) -> bool {
        true
    }
}

pub(super) fn multiply(a: &Complex, b: &Complex) -> Result<Complex, FlowError> {
    if b.imaginary().is_zero() {
        return scale(a, b.real());
    }
    if a.imaginary().is_zero() {
        return scale(b, a.real());
    }
    Ok(a.checked_mul(b)?)
}

pub(super) fn divide(a: &Complex, b: &Complex) -> Result<Complex, FlowError> {
    if b.imaginary().is_zero() {
        return Ok(Complex::new(
            a.real().checked_div(b.real())?,
            a.imaginary().checked_div(b.real())?,
        )?);
    }
    let scale = max_norm(b)?;
    let scaled = |z: &Complex| {
        Complex::new(
            z.real().checked_div(&scale)?,
            z.imaginary().checked_div(&scale)?,
        )
    };
    Ok(scaled(a)?.checked_div(&scaled(b)?)?)
}

pub(super) fn scale(z: &Complex, factor: &Real) -> Result<Complex, FlowError> {
    Ok(Complex::new(
        z.real().checked_mul(factor)?,
        z.imaginary().checked_mul(factor)?,
    )?)
}

pub(super) fn norm(z: &Complex) -> Result<Real, FlowError> {
    if z.imaginary().is_zero() {
        return Ok(z.real().abs());
    }
    if z.real().is_zero() {
        return Ok(z.imaginary().abs());
    }
    let a = z.real().abs();
    let b = z.imaginary().abs();
    let (a, b) = if a.compare(&b)?.is_lt() {
        (b, a)
    } else {
        (a, b)
    };
    let ratio = b.checked_div(&a)?;
    Ok(a.checked_mul(
        &Real::one(z.precision())
            .checked_add(&ratio.checked_mul(&ratio)?)?
            .sqrt()?,
    )?)
}

pub(super) fn exp(z: &Complex) -> Result<Complex, FlowError> {
    let radius = z.real().exp()?;
    if z.imaginary().is_zero() {
        return Ok(Complex::from_real(radius));
    }
    Ok(Complex::new(
        radius.checked_mul(&z.imaginary().cos()?)?,
        radius.checked_mul(&z.imaginary().sin()?)?,
    )?)
}

pub(super) fn log(z: &Complex, branch: LogBranch) -> Result<Complex, FlowError> {
    let real = norm(z)?.ln()?;
    let mut imaginary = argument(z)?;
    if branch.winding() != 0 {
        let turns = Real::from_integer(&(i64::from(branch.winding()) * 2).into(), z.precision())?;
        imaginary = imaginary.checked_add(&Real::pi(z.precision())?.checked_mul(&turns)?)?;
    }
    Ok(Complex::new(real, imaginary)?)
}

pub(super) fn min_real(a: Real, b: Real) -> Result<Real, FlowError> {
    Ok(if a.compare(&b)?.is_le() { a } else { b })
}

pub(super) fn max_real(a: Real, b: Real) -> Result<Real, FlowError> {
    Ok(if a.compare(&b)?.is_ge() { a } else { b })
}

pub(super) fn max_norm(z: &Complex) -> Result<Real, FlowError> {
    max_real(z.real().abs(), z.imaginary().abs())
}

pub(super) fn binary_unit(exponent: u32, precision: BinaryPrecision) -> Result<Real, FlowError> {
    Ok(Real::from_rational(
        &BigRational::new(1.into(), BigInt::from(1) << exponent),
        precision,
    )?)
}

fn change_precision(value: &Complex, precision: BinaryPrecision) -> Result<Complex, FlowError> {
    Ok(Complex::new(
        value.real().with_precision(precision)?,
        value.imaginary().with_precision(precision)?,
    )?)
}

fn argument(z: &Complex) -> Result<Real, FlowError> {
    let precision = z.precision();
    let (x, y) = (z.real(), z.imaginary());
    if y.is_zero() {
        return Ok(if x.is_negative() {
            Real::pi(precision)?
        } else {
            Real::zero(precision)
        });
    }
    let (a, b) = (x.abs(), y.abs());
    let half = binary_unit(1, precision)?;
    let mut angle = if a.compare(&b)?.is_ge() {
        atan_unit(&b.checked_div(&a)?)?
    } else {
        Real::pi(precision)?
            .checked_mul(&half)?
            .checked_sub(&atan_unit(&a.checked_div(&b)?)?)?
    };
    if x.is_negative() {
        angle = Real::pi(precision)?.checked_sub(&angle)?;
    }
    Ok(if y.is_negative() {
        angle.negated()
    } else {
        angle
    })
}

fn atan_unit(x: &Real) -> Result<Real, FlowError> {
    let precision = x.precision();
    let half = binary_unit(1, precision)?;
    let one = Real::one(precision);
    let (mut sum, reduced) = if x.compare(&half)? == Ordering::Greater {
        let quarter_pi = Real::pi(precision)?.checked_mul(&binary_unit(2, precision)?)?;
        (
            quarter_pi,
            x.checked_sub(&one)?.checked_div(&x.checked_add(&one)?)?,
        )
    } else {
        (Real::zero(precision), x.clone())
    };
    let factor = reduced.checked_mul(&reduced)?.negated();
    let mut power = reduced;
    for index in 0..=precision.bits() {
        if power.is_zero() {
            return Ok(sum);
        }
        let denominator = Real::from_integer(&(2 * index + 1).into(), precision)?;
        sum = sum.checked_add(&power.checked_div(&denominator)?)?;
        power = power.checked_mul(&factor)?;
    }
    Err(FlowError::Numerical(
        "multiprecision argument series did not converge".into(),
    ))
}
