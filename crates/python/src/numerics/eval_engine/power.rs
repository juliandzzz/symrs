use num_complex::Complex64;
use num_rational::BigRational;
use num_traits::Zero;
use symrs::{BinaryPrecision, HighPrecisionComplex, HighPrecisionReal};

use super::precision::{NumericError, arctan2, real_at};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum PowerBranch {
    Real,
    OddRoot { negative_result: bool },
    Principal,
}

impl PowerBranch {
    pub(super) fn for_head(name: &str, exact: Option<&BigRational>) -> Option<Self> {
        match name {
            "real_power" => Some(exact.map_or(Self::Real, Self::for_rational)),
            "principal_power" => Some(Self::Principal),
            _ => None,
        }
    }

    pub(super) fn for_rational(exponent: &BigRational) -> Self {
        if exponent.denom().bit(0) {
            Self::OddRoot {
                negative_result: exponent.numer().bit(0),
            }
        } else {
            Self::Real
        }
    }

    pub(super) fn negative_sign(self) -> Option<i32> {
        match self {
            Self::OddRoot { negative_result } => Some(if negative_result { -1 } else { 1 }),
            Self::Real | Self::Principal => None,
        }
    }

    pub(super) fn binary_real(self, base: f64, exponent: f64) -> Result<f64, NumericError> {
        if base == 0.0 && exponent <= 0.0 {
            return Err(undefined_zero_power());
        }
        if base < 0.0 {
            if let Some(sign) = self.negative_sign() {
                return Ok(f64::from(sign) * (-base).powf(exponent));
            }
            if self != Self::Principal || exponent.fract() != 0.0 {
                return Err(non_real_power());
            }
        }
        Ok(base.powf(exponent))
    }

    pub(super) fn precise_real(
        self,
        base: &HighPrecisionReal,
        exponent: &HighPrecisionReal,
    ) -> Result<HighPrecisionReal, NumericError> {
        if base.is_zero() {
            return if exponent.is_positive() {
                Ok(base.clone())
            } else {
                Err(undefined_zero_power())
            };
        }
        let mut sign = 1;
        if base.is_negative() {
            sign = self.negative_sign().ok_or_else(non_real_power)?;
        }
        let exponent_rational = exponent.to_rational();
        let abs = base.abs();
        let half = BigRational::new(1.into(), 2.into());
        let magnitude = if exponent_rational.is_integer() {
            abs.checked_pow(exponent_rational.numer())?
        } else if exponent_rational == half {
            abs.sqrt()?
        } else if exponent_rational == -half {
            HighPrecisionReal::one(base.precision()).checked_div(&abs.sqrt()?)?
        } else {
            abs.ln()?.checked_mul(exponent)?.exp()?
        };
        Ok(if sign < 0 {
            magnitude.negated()
        } else {
            magnitude
        })
    }
}

pub(super) fn binary_complex(
    base: Complex64,
    exponent: Complex64,
) -> Result<Complex64, NumericError> {
    if base.is_zero() {
        return if exponent.im == 0.0 && exponent.re > 0.0 {
            Ok(base)
        } else {
            Err(undefined_zero_power())
        };
    }
    Ok(base.powc(exponent))
}

pub(super) fn precise_complex(
    base: &HighPrecisionComplex,
    exponent: &HighPrecisionComplex,
    precision: BinaryPrecision,
) -> Result<HighPrecisionComplex, NumericError> {
    if base.is_zero() {
        return if exponent.imaginary().is_zero() && exponent.real().is_positive() {
            Ok(base.clone())
        } else {
            Err(undefined_zero_power())
        };
    }
    if exponent.imaginary().is_zero() {
        let exponent_real = exponent.real().to_rational();
        if exponent_real.is_integer() {
            return Ok(base.checked_pow(exponent_real.numer())?);
        }
    }
    let r = base.real();
    let i = base.imaginary();
    let log_modulus = r
        .checked_mul(r)?
        .checked_add(&i.checked_mul(i)?)?
        .sqrt()?
        .ln()?;
    let argument = real_at(
        &arctan2(&i.to_rational(), &r.to_rational(), precision)?,
        precision,
    )?;
    let logarithm = HighPrecisionComplex::new(log_modulus, argument)?;
    let scaled = logarithm.checked_mul(exponent)?;
    let magnitude = scaled.real().exp()?;
    Ok(HighPrecisionComplex::new(
        magnitude.checked_mul(&scaled.imaginary().cos()?)?,
        magnitude.checked_mul(&scaled.imaginary().sin()?)?,
    )?)
}

fn non_real_power() -> NumericError {
    NumericError::new(
        "negative base requires an exact rational exponent with odd denominator in real mode"
            .to_owned(),
    )
}

fn undefined_zero_power() -> NumericError {
    NumericError::new("zero may only be raised to a strictly positive real exponent".to_owned())
}
