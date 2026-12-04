use num_bigint::BigInt;
use num_complex::Complex64;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs::HighPrecisionComplex;

use crate::numerics::eval_engine::{
    power::{self, PowerBranch},
    precision::{NumericError, real_at},
};

use super::{Evaluator, Result};

/// A numeric value produced by symbolic evaluation.
#[derive(Clone, Debug)]
pub(crate) enum Num {
    /// Binary64 real.
    Real(f64),
    /// Binary64 complex.
    Complex(f64, f64),
    /// Exact rational carried at the requested precision.
    Decimal(BigRational),
    /// Exact rational real and imaginary parts.
    DecimalComplex(BigRational, BigRational),
}

impl Num {
    pub(crate) fn real(value: f64) -> Self {
        Self::Real(value)
    }

    pub(crate) fn decimal(value: BigRational) -> Self {
        Self::Decimal(value)
    }

    /// Converts to a Python-facing binary64 real.
    pub(crate) fn to_f64(&self) -> Option<f64> {
        match self {
            Self::Real(value) => Some(*value),
            Self::Decimal(value) => value.to_f64(),
            Self::Complex(real, imaginary) if *imaginary == 0.0 => Some(*real),
            Self::DecimalComplex(real, imaginary) if imaginary.is_zero() => real.to_f64(),
            Self::Complex(..) | Self::DecimalComplex(..) => None,
        }
    }

    /// Real and imaginary binary64 parts.
    pub(crate) fn parts(&self) -> (f64, f64) {
        match self {
            Self::Real(value) => (*value, 0.0),
            Self::Complex(real, imaginary) => (*real, *imaginary),
            other => {
                let (real, imaginary) = other.clone().into_decimal_complex();
                (
                    real.to_f64().unwrap_or(f64::NAN),
                    imaginary.to_f64().unwrap_or(f64::NAN),
                )
            }
        }
    }

    pub(crate) fn real_part(&self) -> Option<BigRational> {
        match self {
            Self::Decimal(value) => Some(value.clone()),
            Self::DecimalComplex(real, _) => Some(real.clone()),
            _ => None,
        }
    }

    pub(crate) fn imaginary_part(&self) -> Option<BigRational> {
        match self {
            Self::DecimalComplex(_, imaginary) => Some(imaginary.clone()),
            Self::Decimal(_) => Some(BigRational::zero()),
            _ => None,
        }
    }

    fn into_decimal_complex(self) -> (BigRational, BigRational) {
        match self {
            Self::Real(value) => (
                BigRational::from_float(value).unwrap_or_else(BigRational::zero),
                BigRational::zero(),
            ),
            Self::Complex(real, imaginary) => (
                BigRational::from_float(real).unwrap_or_else(BigRational::zero),
                BigRational::from_float(imaginary).unwrap_or_else(BigRational::zero),
            ),
            Self::Decimal(value) => (value, BigRational::zero()),
            Self::DecimalComplex(real, imaginary) => (real, imaginary),
        }
    }
}

impl Evaluator<'_> {
    pub(super) fn add(&self, left: Num, right: Num) -> Num {
        match (left, right) {
            (Num::Real(left), Num::Real(right)) => Num::Real(left + right),
            (Num::Decimal(left), Num::Decimal(right)) => Num::Decimal(left + right),
            (Num::DecimalComplex(lr, li), other) | (other, Num::DecimalComplex(lr, li)) => {
                let (rr, ri) = other.into_decimal_complex();
                Num::DecimalComplex(lr + rr, li + ri)
            }
            (left, right) => {
                let (left, right) = binary_pair(left, right);
                Num::Complex(left.0 + right.0, left.1 + right.1)
            }
        }
    }

    pub(super) fn multiply(&self, left: Num, right: Num) -> Num {
        match (left, right) {
            (Num::Real(left), Num::Real(right)) => Num::Real(left * right),
            (Num::Decimal(left), Num::Decimal(right)) => Num::Decimal(left * right),
            (Num::DecimalComplex(lr, li), other) | (other, Num::DecimalComplex(lr, li)) => {
                let (rr, ri) = other.into_decimal_complex();
                Num::DecimalComplex(&lr * &rr - &li * &ri, lr * ri + li * rr)
            }
            (left, right) => {
                let (left, right) = binary_pair(left, right);
                Num::Complex(
                    left.0 * right.0 - left.1 * right.1,
                    left.0 * right.1 + left.1 * right.0,
                )
            }
        }
    }

    pub(super) fn power(&self, base: Num, exponent: i32) -> Result<Num> {
        if exponent == 0 {
            return Ok(Num::decimal(BigRational::one()));
        }
        match base {
            Num::Decimal(value) => Ok(Num::Decimal(value.pow(exponent))),
            Num::DecimalComplex(real, imaginary) => {
                if real.is_zero() && imaginary.is_zero() {
                    return if exponent > 0 {
                        Ok(Num::DecimalComplex(
                            BigRational::zero(),
                            BigRational::zero(),
                        ))
                    } else {
                        Err(NumericError::new(
                            "zero cannot be raised to a negative power".to_owned(),
                        ))
                    };
                }
                let mut count = exponent.unsigned_abs();
                let (mut base_r, mut base_i) = if exponent < 0 {
                    let denom = &real * &real + &imaginary * &imaginary;
                    (real / &denom, -imaginary / &denom)
                } else {
                    (real, imaginary)
                };
                let (mut res_r, mut res_i) = (BigRational::one(), BigRational::zero());
                while count != 0 {
                    if count & 1 == 1 {
                        let next_r = &res_r * &base_r - &res_i * &base_i;
                        let next_i = &res_r * &base_i + &res_i * &base_r;
                        res_r = next_r;
                        res_i = next_i;
                    }
                    count >>= 1;
                    if count != 0 {
                        let next_r = &base_r * &base_r - &base_i * &base_i;
                        let next_i =
                            (&base_r * &base_i) * BigRational::from_integer(BigInt::from(2));
                        base_r = next_r;
                        base_i = next_i;
                    }
                }
                Ok(Num::DecimalComplex(res_r, res_i))
            }
            other => {
                let ((real, imaginary), _) = binary_pair(other, Num::Real(0.0));
                complex_power((real, imaginary), exponent)
            }
        }
    }

    pub(super) fn branch_power(
        &self,
        base: Num,
        exponent: Num,
        branch: PowerBranch,
    ) -> Result<Num> {
        match (base, exponent) {
            (Num::Real(base), Num::Real(exponent))
                if !(branch == PowerBranch::Principal && base < 0.0) =>
            {
                branch.binary_real(base, exponent).map(Num::Real)
            }
            (Num::Decimal(base), Num::Decimal(exponent))
                if !(branch == PowerBranch::Principal && base.is_negative()) =>
            {
                let base = real_at(&base, self.precision)?;
                let exponent = real_at(&exponent, self.precision)?;
                Ok(Num::Decimal(
                    branch.precise_real(&base, &exponent)?.to_rational(),
                ))
            }
            (base, exponent) if self.decimal_digits.is_some() => {
                let to_complex = |value: Num| -> Result<_> {
                    let (r, i) = value.into_decimal_complex();
                    Ok(HighPrecisionComplex::new(
                        real_at(&r, self.precision)?,
                        real_at(&i, self.precision)?,
                    )?)
                };
                let value = power::precise_complex(
                    &to_complex(base)?,
                    &to_complex(exponent)?,
                    self.precision,
                )?;
                Ok(Num::DecimalComplex(
                    value.real().to_rational(),
                    value.imaginary().to_rational(),
                ))
            }
            (base, exponent) => {
                let ((br, bi), (er, ei)) = binary_pair(base, exponent);
                let value = power::binary_complex(Complex64::new(br, bi), Complex64::new(er, ei))?;
                Ok(Num::Complex(value.re, value.im))
            }
        }
    }
}

pub(super) fn binary_pair(left: Num, right: Num) -> ((f64, f64), (f64, f64)) {
    (complex_pair(left), complex_pair(right))
}

fn complex_pair(value: Num) -> (f64, f64) {
    match value {
        Num::Real(value) => (value, 0.0),
        Num::Complex(real, imaginary) => (real, imaginary),
        other => {
            let (real, imaginary) = other.into_decimal_complex();
            (
                real.to_f64().unwrap_or(f64::NAN),
                imaginary.to_f64().unwrap_or(f64::NAN),
            )
        }
    }
}

fn complex_multiply(left: (f64, f64), right: (f64, f64)) -> (f64, f64) {
    (
        left.0 * right.0 - left.1 * right.1,
        left.0 * right.1 + left.1 * right.0,
    )
}

fn complex_power(base: (f64, f64), exponent: i32) -> Result<Num> {
    let mut result = (1.0, 0.0);
    let mut square = base;
    let mut remaining = exponent.unsigned_abs();
    while remaining > 0 {
        if remaining & 1 == 1 {
            result = complex_multiply(result, square);
        }
        remaining >>= 1;
        if remaining > 0 {
            square = complex_multiply(square, square);
        }
    }
    if exponent < 0 {
        result = complex_divide((1.0, 0.0), result)?;
    }
    Ok(Num::Complex(result.0, result.1))
}

pub(super) fn complex_divide(left: (f64, f64), right: (f64, f64)) -> Result<(f64, f64)> {
    let denominator = right.0 * right.0 + right.1 * right.1;
    if denominator == 0.0 {
        return Err(NumericError::new("division by zero".to_owned()));
    }
    Ok((
        (left.0 * right.0 + left.1 * right.1) / denominator,
        (left.1 * right.0 - left.0 * right.1) / denominator,
    ))
}
