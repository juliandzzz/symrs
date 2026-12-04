use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::HighPrecisionReal;

use crate::numerics::eval_engine::{
    execute,
    ir::Func,
    precision::{
        NumericError, arctan, arctan2, decimal_cos, decimal_cosh, decimal_exp, decimal_ln,
        decimal_pi, decimal_sin, decimal_sinh, decimal_sqrt, halve, halve_rational, real_at,
    },
};
use crate::special::numeric::{Binary64Special, MAX_SPECIAL_DECIMAL_DIGITS};

use super::value::complex_divide;
use super::{Evaluator, Num, Result};

impl Evaluator<'_> {
    pub(super) fn apply_special(
        &self,
        function: Binary64Special,
        name: &str,
        argument: &Num,
    ) -> Result<Num> {
        if self
            .decimal_digits
            .is_some_and(|digits| digits > MAX_SPECIAL_DECIMAL_DIGITS)
        {
            return Err(NumericError::new(format!(
                "{name} uses binary64 and supports at most {MAX_SPECIAL_DECIMAL_DIGITS} decimal digits"
            )));
        }
        let x = argument
            .to_f64()
            .ok_or_else(|| NumericError::new(format!("{name} expects a real argument")))?;
        if matches!(function, Binary64Special::ExpIntegralE(_)) && x <= 0.0 {
            return Err(NumericError::new(format!(
                "{name}: {}",
                symrs::SpecialEvalError::Domain
            )));
        }
        let value = function
            .evaluate(x)
            .map_err(|error| NumericError::new(format!("{name}: {error}")))?;
        Ok(if self.decimal_digits.is_some() {
            // Preserve the full binary64 range instead of rounding to fixed-point precision.
            Num::decimal(
                BigRational::from_float(value).expect("successful kernel output is finite"),
            )
        } else {
            Num::real(value)
        })
    }

    pub(super) fn apply_function(&self, function: Func, argument: Num) -> Result<Num> {
        match argument {
            Num::Real(value) => Ok(Num::Real(execute::apply(function, value)?)),
            Num::Complex(real, imaginary) => {
                let value = complex_apply(function, real, imaginary)?;
                Ok(Num::Complex(value.0, value.1))
            }
            Num::Decimal(value) => Ok(Num::Decimal(self.apply_decimal(function, &value)?)),
            Num::DecimalComplex(real, imaginary) => {
                let value = self.apply_decimal_complex(function, &real, &imaginary)?;
                Ok(Num::DecimalComplex(value.0, value.1))
            }
        }
    }

    fn apply_decimal(&self, function: Func, value: &BigRational) -> Result<BigRational> {
        let precision = self.precision;
        let real = real_at(value, precision)?;
        if function == Func::Sqrt {
            return decimal_sqrt(value, precision);
        }
        let result = match function {
            Func::Sqrt => unreachable!(),
            Func::Exp => real.exp()?,
            Func::Log => real.ln()?,
            Func::LogAbs => real.abs().ln()?,
            Func::Sin => real.sin()?,
            Func::Cos => real.cos()?,
            Func::Tan => {
                let sine = real.sin()?;
                let cosine = real.cos()?;
                sine.checked_div(&cosine)?
            }
            Func::Sinh => {
                let positive = real.exp()?;
                let negative = real.negated().exp()?;
                halve(&positive.checked_sub(&negative)?)?
            }
            Func::Cosh => {
                let positive = real.exp()?;
                let negative = real.negated().exp()?;
                halve(&positive.checked_add(&negative)?)?
            }
            Func::Tanh => {
                let positive = real.exp()?;
                let negative = real.negated().exp()?;
                let sine = halve(&positive.checked_sub(&negative)?)?;
                let cosine = halve(&positive.checked_add(&negative)?)?;
                sine.checked_div(&cosine)?
            }
            Func::ArcTan => arctan(&real, precision)?,
            Func::ArcSin | Func::ArcCos => {
                let one = HighPrecisionReal::one(precision);
                let squared = real.checked_mul(&real)?;
                let root = one.checked_sub(&squared)?.sqrt()?;
                let ratio = real.checked_div(&root)?;
                let angle = arctan(&ratio, precision)?;
                if function == Func::ArcSin {
                    angle
                } else {
                    halve(&decimal_pi(precision)?)?.checked_sub(&angle)?
                }
            }
            Func::Abs => real.abs(),
        };
        Ok(result.to_rational())
    }

    fn apply_decimal_complex(
        &self,
        function: Func,
        real: &BigRational,
        imaginary: &BigRational,
    ) -> Result<(BigRational, BigRational)> {
        let precision = self.precision;
        match function {
            Func::Sqrt => {
                let squared = real * real + imaginary * imaginary;
                let modulus = decimal_sqrt(&squared, precision)?;
                let real_part = decimal_sqrt(&halve_rational(&(&modulus + real)), precision)?;
                let imaginary_part = decimal_sqrt(&halve_rational(&(&modulus - real)), precision)?;
                if imaginary.is_negative() {
                    Ok((real_part, -imaginary_part))
                } else {
                    Ok((real_part, imaginary_part))
                }
            }
            Func::Exp => {
                let scale = decimal_exp(real, precision)?;
                Ok((
                    &scale * decimal_cos(imaginary, precision)?,
                    &scale * decimal_sin(imaginary, precision)?,
                ))
            }
            Func::Log => {
                let squared = real * real + imaginary * imaginary;
                let modulus = decimal_sqrt(&squared, precision)?;
                Ok((
                    decimal_ln(&modulus, precision)?,
                    arctan2(imaginary, real, precision)?,
                ))
            }
            Func::LogAbs => self.apply_decimal_complex(Func::Log, real, imaginary),
            Func::Sin => Ok((
                &decimal_sin(real, precision)? * decimal_cosh(imaginary, precision)?,
                &decimal_cos(real, precision)? * decimal_sinh(imaginary, precision)?,
            )),
            Func::Cos => Ok((
                &decimal_cos(real, precision)? * decimal_cosh(imaginary, precision)?,
                -(&decimal_sin(real, precision)? * decimal_sinh(imaginary, precision)?),
            )),
            Func::Tan => {
                let sine = self.apply_decimal_complex(Func::Sin, real, imaginary)?;
                let cosine = self.apply_decimal_complex(Func::Cos, real, imaginary)?;
                divide_complex(&sine, &cosine)
            }
            Func::Sinh | Func::Cosh | Func::Tanh => {
                let positive = self.apply_decimal_complex(Func::Exp, real, imaginary)?;
                let negative =
                    self.apply_decimal_complex(Func::Exp, &-real.clone(), &-imaginary.clone())?;
                let hyperbolic_sine = (
                    halve_rational(&(&positive.0 - &negative.0)),
                    halve_rational(&(&positive.1 - &negative.1)),
                );
                let hyperbolic_cosine = (
                    halve_rational(&(&positive.0 + &negative.0)),
                    halve_rational(&(&positive.1 + &negative.1)),
                );
                match function {
                    Func::Sinh => Ok(hyperbolic_sine),
                    Func::Cosh => Ok(hyperbolic_cosine),
                    _ => divide_complex(&hyperbolic_sine, &hyperbolic_cosine),
                }
            }
            Func::Abs => {
                let squared = real * real + imaginary * imaginary;
                Ok((decimal_sqrt(&squared, precision)?, BigRational::zero()))
            }
            Func::ArcTan | Func::ArcSin | Func::ArcCos => Err(NumericError::new(format!(
                "{} is not supported for complex high-precision evaluation",
                function.name()
            ))),
        }
    }
}

fn divide_complex(
    left: &(BigRational, BigRational),
    right: &(BigRational, BigRational),
) -> Result<(BigRational, BigRational)> {
    let denominator = &right.0 * &right.0 + &right.1 * &right.1;
    if denominator.is_zero() {
        return Err(NumericError::new("division by zero".to_owned()));
    }
    Ok((
        (&left.0 * &right.0 + &left.1 * &right.1) / &denominator,
        (&left.1 * &right.0 - &left.0 * &right.1) / denominator,
    ))
}

fn complex_apply(function: Func, real: f64, imaginary: f64) -> Result<(f64, f64)> {
    let value = match function {
        Func::Exp => {
            let scale = real.exp();
            (scale * imaginary.cos(), scale * imaginary.sin())
        }
        Func::Log | Func::LogAbs => (real.hypot(imaginary).ln(), imaginary.atan2(real)),
        Func::Sin => (real.sin() * imaginary.cosh(), real.cos() * imaginary.sinh()),
        Func::Cos => (
            real.cos() * imaginary.cosh(),
            -real.sin() * imaginary.sinh(),
        ),
        Func::Tan => {
            let sine = complex_apply(Func::Sin, real, imaginary)?;
            let cosine = complex_apply(Func::Cos, real, imaginary)?;
            complex_divide(sine, cosine)?
        }
        Func::Sqrt => {
            let modulus = real.hypot(imaginary);
            let real_part = ((modulus + real) / 2.0).sqrt();
            let imaginary_part = ((modulus - real) / 2.0).sqrt();
            if imaginary < 0.0 {
                (real_part, -imaginary_part)
            } else {
                (real_part, imaginary_part)
            }
        }
        Func::Sinh | Func::Cosh | Func::Tanh => {
            let positive = complex_apply(Func::Exp, real, imaginary)?;
            let negative = complex_apply(Func::Exp, -real, -imaginary)?;
            let sine = (
                (positive.0 - negative.0) / 2.0,
                (positive.1 - negative.1) / 2.0,
            );
            let cosine = (
                (positive.0 + negative.0) / 2.0,
                (positive.1 + negative.1) / 2.0,
            );
            match function {
                Func::Sinh => sine,
                Func::Cosh => cosine,
                _ => complex_divide(sine, cosine)?,
            }
        }
        Func::Abs => (real.hypot(imaginary), 0.0),
        Func::ArcTan | Func::ArcSin | Func::ArcCos => {
            return Err(NumericError::new(format!(
                "{} is not supported for complex evaluation",
                function.name()
            )));
        }
    };
    Ok(value)
}
