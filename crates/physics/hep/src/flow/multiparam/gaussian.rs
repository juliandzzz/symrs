//! Exact Gaussian rational scalars used by path coordinates and coefficients.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use symrs_algebra::{Polynomial, RationalFunction, Symbol};

use crate::flow::FlowError;
use crate::flow::de_system::derivative_rational;
use crate::flow::series::Complex64;

/// Exact complex-rational value `re + i im` with real rational components.
///
/// Both components are rational functions of the local path coordinate `t`.
/// Fields are private so exact components stay accessible through
/// [`Self::real`] and [`Self::imaginary`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ComplexRational {
    real: RationalFunction,
    imaginary: RationalFunction,
}

impl ComplexRational {
    /// Pairs exact real and imaginary components.
    pub fn new(real: RationalFunction, imaginary: RationalFunction) -> Self {
        Self { real, imaginary }
    }

    /// Builds a constant complex rational.
    pub fn from_rationals(real: BigRational, imaginary: BigRational) -> Self {
        Self {
            real: RationalFunction::from_rational(real),
            imaginary: RationalFunction::from_rational(imaginary),
        }
    }

    /// Builds a constant from finite f64 components.
    ///
    /// Dyadic values convert exactly through `BigRational::from_float`.
    pub fn from_f64(real: f64, imaginary: f64) -> Result<Self, FlowError> {
        Ok(Self {
            real: RationalFunction::from_rational(BigRational::from_float(real).ok_or_else(
                || FlowError::InvalidInput("complex path component must be finite".into()),
            )?),
            imaginary: RationalFunction::from_rational(
                BigRational::from_float(imaginary).ok_or_else(|| {
                    FlowError::InvalidInput("complex path component must be finite".into())
                })?,
            ),
        })
    }

    /// The exact real component.
    pub fn real(&self) -> &RationalFunction {
        &self.real
    }

    /// The exact imaginary component.
    pub fn imaginary(&self) -> &RationalFunction {
        &self.imaginary
    }

    /// Evaluates the component pair at a finite f64 `t`.
    pub fn evaluate(&self, t: f64) -> Result<Complex64, FlowError> {
        if !t.is_finite() {
            return Err(FlowError::InvalidInput(
                "path coordinate must be finite".into(),
            ));
        }
        Ok(Complex64::new(
            evaluate_rational_f64(self.real(), t)?,
            evaluate_rational_f64(self.imaginary(), t)?,
        ))
    }

    pub(super) fn zero() -> Self {
        Self::new(RationalFunction::zero(), RationalFunction::zero())
    }

    pub(super) fn add(&self, other: &Self) -> Result<Self, FlowError> {
        Ok(Self {
            real: self.real.add(&other.real)?,
            imaginary: self.imaginary.add(&other.imaginary)?,
        })
    }

    pub(super) fn sub(&self, other: &Self) -> Result<Self, FlowError> {
        Ok(Self {
            real: self.real.sub(&other.real)?,
            imaginary: self.imaginary.sub(&other.imaginary)?,
        })
    }

    pub(super) fn mul(&self, other: &Self) -> Result<Self, FlowError> {
        Ok(Self {
            real: self
                .real
                .mul(&other.real)?
                .sub(&self.imaginary.mul(&other.imaginary)?)?,
            imaginary: self
                .real
                .mul(&other.imaginary)?
                .add(&self.imaginary.mul(&other.real)?)?,
        })
    }

    pub(super) fn div(&self, other: &Self) -> Result<Self, FlowError> {
        let conjugate = Self::new(other.real.clone(), other.imaginary.neg());
        let numerator = self.mul(&conjugate)?;
        let modulus = other
            .real
            .mul(&other.real)?
            .add(&other.imaginary.mul(&other.imaginary)?)?;
        if modulus.is_zero() {
            return Err(FlowError::Numerical(
                "path segment maps through a coefficient pole".into(),
            ));
        }
        Ok(Self {
            real: numerator.real.div(&modulus)?,
            imaginary: numerator.imaginary.div(&modulus)?,
        })
    }

    pub(super) fn pow(&self, mut exponent: u32) -> Result<Self, FlowError> {
        let mut result = Self::new(RationalFunction::one(), RationalFunction::zero());
        let mut base = self.clone();
        while exponent > 0 {
            if exponent & 1 == 1 {
                result = result.mul(&base)?;
            }
            exponent >>= 1;
            if exponent > 0 {
                base = base.mul(&base)?;
            }
        }
        Ok(result)
    }

    pub(super) fn derivative(&self, parameter: &Symbol) -> Result<Self, FlowError> {
        Ok(Self {
            real: derivative_rational(&self.real, parameter)?,
            imaginary: derivative_rational(&self.imaginary, parameter)?,
        })
    }

    pub(super) fn substitute(
        &self,
        replacements: &HashMap<Symbol, RationalFunction>,
    ) -> Result<Self, FlowError> {
        Ok(Self {
            real: self.real.substitute(replacements)?,
            imaginary: self.imaginary.substitute(replacements)?,
        })
    }

    pub(super) fn evaluate_exact(
        &self,
        t: &BigRational,
        parameter: &Symbol,
    ) -> Result<(BigRational, BigRational), FlowError> {
        Ok((
            evaluate_rational_exact(self.real(), t, parameter)?,
            evaluate_rational_exact(self.imaginary(), t, parameter)?,
        ))
    }

    pub(super) fn validate(&self, parameter: &Symbol) -> Result<(), FlowError> {
        for polynomial in [
            self.real.numerator(),
            self.real.denominator(),
            self.imaginary.numerator(),
            self.imaginary.denominator(),
        ] {
            if let Some(symbol) = polynomial
                .variables()
                .iter()
                .find(|symbol| *symbol != parameter)
            {
                return Err(FlowError::InvalidInput(format!(
                    "path coordinate contains the unsupported symbol {}",
                    symbol.name()
                )));
            }
        }
        Ok(())
    }

    pub(super) fn is_zero(&self) -> bool {
        self.real.is_zero() && self.imaginary.is_zero()
    }

    pub(super) fn into_parts(self) -> (RationalFunction, RationalFunction) {
        (self.real, self.imaginary)
    }

    pub(super) fn linear(
        start: &(BigRational, BigRational),
        end: &(BigRational, BigRational),
        t: &RationalFunction,
    ) -> Result<Self, FlowError> {
        Ok(Self {
            real: linear_coordinate(&start.0, &end.0, t)?,
            imaginary: linear_coordinate(&start.1, &end.1, t)?,
        })
    }
}

/// Evaluates one complex-rational coefficient at a complex path point.
///
/// The real and imaginary rational components are evaluated independently;
/// `epsilon` remains a free symbol in the resulting rational functions.
pub(super) fn evaluate_rational(
    entry: &ComplexRational,
    parameters: &[Symbol],
    coordinates: &[ComplexRational],
    epsilon: &Symbol,
) -> Result<ComplexRational, FlowError> {
    let real = evaluate_real_rational(entry.real(), parameters, coordinates, epsilon)?;
    if entry.imaginary().is_zero() {
        return Ok(real);
    }
    let imaginary = evaluate_real_rational(entry.imaginary(), parameters, coordinates, epsilon)?;
    Ok(ComplexRational {
        real: real.real.sub(&imaginary.imaginary)?,
        imaginary: real.imaginary.add(&imaginary.real)?,
    })
}

fn evaluate_real_rational(
    value: &RationalFunction,
    parameters: &[Symbol],
    coordinates: &[ComplexRational],
    epsilon: &Symbol,
) -> Result<ComplexRational, FlowError> {
    let numerator = evaluate_polynomial(value.numerator(), parameters, coordinates, epsilon)?;
    let denominator = evaluate_polynomial(value.denominator(), parameters, coordinates, epsilon)?;
    numerator.div(&denominator)
}

fn evaluate_polynomial(
    polynomial: &Polynomial,
    parameters: &[Symbol],
    coordinates: &[ComplexRational],
    epsilon: &Symbol,
) -> Result<ComplexRational, FlowError> {
    let epsilon_value = RationalFunction::variable(epsilon.clone());
    let indices = polynomial
        .variables()
        .iter()
        .map(|symbol| {
            if symbol == epsilon {
                return Ok(None);
            }
            parameters
                .iter()
                .position(|parameter| parameter == symbol)
                .map(Some)
                .ok_or_else(|| {
                    FlowError::InvalidInput(format!(
                        "path pullback found the unsupported symbol {}",
                        symbol.name()
                    ))
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut sum = ComplexRational::zero();
    for (monomial, coefficient) in polynomial.terms() {
        let mut term = ComplexRational::from_rationals(coefficient.clone(), BigRational::zero());
        for (&exponent, index) in monomial.iter().zip(&indices) {
            if exponent == 0 {
                continue;
            }
            let factor = match index {
                Some(index) => coordinates[*index].pow(exponent)?,
                None => {
                    ComplexRational::new(epsilon_value.pow(exponent)?, RationalFunction::zero())
                }
            };
            term = term.mul(&factor)?;
        }
        sum = sum.add(&term)?;
    }
    Ok(sum)
}

fn evaluate_polynomial_f64(polynomial: &Polynomial, t: f64) -> Result<f64, FlowError> {
    let mut sum = 0.0_f64;
    for (monomial, coefficient) in polynomial.terms() {
        let value = coefficient
            .to_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| {
                FlowError::Numerical("path coefficient is outside the f64 range".into())
            })?;
        let exponent = monomial.first().copied().unwrap_or(0) as i32;
        sum += value * t.powi(exponent);
    }
    if sum.is_finite() {
        Ok(sum)
    } else {
        Err(FlowError::Numerical(
            "path evaluation produced a non-finite value".into(),
        ))
    }
}

fn evaluate_polynomial_exact(
    polynomial: &Polynomial,
    t: &BigRational,
    parameter: &Symbol,
) -> Result<BigRational, FlowError> {
    let mut sum = BigRational::zero();
    for (monomial, coefficient) in polynomial.terms() {
        let mut term = coefficient.clone();
        for (symbol, &exponent) in polynomial.variables().iter().zip(monomial) {
            if symbol != parameter {
                return Err(FlowError::InvalidInput(format!(
                    "path coordinate contains the unsupported symbol {}",
                    symbol.name()
                )));
            }
            term *= rational_pow(t, exponent);
        }
        sum += term;
    }
    Ok(sum)
}

fn rational_pow(base: &BigRational, mut exponent: u32) -> BigRational {
    let mut result = BigRational::from_integer(BigInt::from(1));
    let mut factor = base.clone();
    while exponent > 0 {
        if exponent & 1 == 1 {
            result *= &factor;
        }
        factor = &factor * &factor;
        exponent >>= 1;
    }
    result
}

fn linear_coordinate(
    start: &BigRational,
    end: &BigRational,
    t: &RationalFunction,
) -> Result<RationalFunction, FlowError> {
    let start = RationalFunction::from_rational(start.clone());
    let delta = RationalFunction::from_rational(end.clone()).sub(&start)?;
    Ok(start.add(&delta.mul(t)?)?)
}

fn evaluate_rational_f64(value: &RationalFunction, t: f64) -> Result<f64, FlowError> {
    let numerator = evaluate_polynomial_f64(value.numerator(), t)?;
    let denominator = evaluate_polynomial_f64(value.denominator(), t)?;
    if denominator == 0.0 {
        return Err(FlowError::Numerical(
            "path segment is undefined at the requested coordinate".into(),
        ));
    }
    let result = numerator / denominator;
    if result.is_finite() {
        Ok(result)
    } else {
        Err(FlowError::Numerical(
            "path evaluation produced a non-finite coordinate".into(),
        ))
    }
}

fn evaluate_rational_exact(
    value: &RationalFunction,
    t: &BigRational,
    parameter: &Symbol,
) -> Result<BigRational, FlowError> {
    let numerator = evaluate_polynomial_exact(value.numerator(), t, parameter)?;
    let denominator = evaluate_polynomial_exact(value.denominator(), t, parameter)?;
    if denominator.is_zero() {
        return Err(FlowError::Numerical(
            "path segment is undefined at an endpoint".into(),
        ));
    }
    Ok(numerator / denominator)
}
