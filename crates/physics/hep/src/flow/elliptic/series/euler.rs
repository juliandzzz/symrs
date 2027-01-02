//! Prepare denominator-cleared Picard–Fuchs data over the common coefficient field.

use crate::flow::de_system::spectator::polynomial_jet;
use num_rational::BigRational;
use num_traits::Zero;
use symrs::math::structures::algebraic_field::AlgebraicScalar;
use symrs_algebra::parametric::sparse::split_variable;
use symrs_algebra::series::frobenius::EulerEquation;
use symrs_algebra::{
    AlgExtElem, AlgebraicExtension, ParametricPolynomial, Polynomial, PolynomialConversionError,
    RationalFunction, UniPolynomial,
};
use symrs_core::Symbol;

use super::{EllipticError, FrobeniusCenter, FrobeniusLimits, Result, buffer};

/// Extract the lowest Euler row over Q(spectators) without constructing a
/// dense common denominator. At infinity x^j D^k acts as t^(k−j) (−θ)↓k.
pub(super) fn parametric_indicial<'a>(
    variable: &Symbol,
    mut coefficients: impl DoubleEndedIterator<Item = &'a RationalFunction> + ExactSizeIterator,
    point: Option<&RationalFunction>,
    max_input_degree: usize,
) -> Result<Vec<RationalFunction>> {
    symrs_core::check_cancelled()?;
    let sign = if point.is_some() { 1 } else { -1 };
    let initial = |k: usize, coefficient: &RationalFunction| -> Result<_> {
        let (n, numerator) =
            polynomial_edge(coefficient.numerator(), variable, point, max_input_degree)?;
        let (d, denominator) =
            polynomial_edge(coefficient.denominator(), variable, point, max_input_degree)?;
        Ok((
            i128::from(sign) * (n - d - k as i128),
            numerator.div(&denominator)?,
        ))
    };
    let leading = coefficients.next_back().expect("positive order");
    let (lowest, value) = initial(coefficients.len(), leading)?;
    let mut row = ParametricPolynomial::constant(variable.clone(), value);
    // Horner evaluation in the falling-factorial basis. The flow symbol is
    // free to denote the exponent once the x edge has been extracted.
    let slope = RationalFunction::from_rational(BigRational::from_integer(sign.into()));
    for (k, coefficient) in coefficients.enumerate().rev() {
        symrs_core::check_cancelled()?;
        let offset = RationalFunction::from_rational(-BigRational::from_integer(k.into()));
        let factor =
            ParametricPolynomial::from_coefficients(variable.clone(), vec![offset, slope.clone()])?;
        row = row.mul(&factor)?;
        if coefficient.is_zero() {
            continue;
        }
        let (power, value) = initial(k, coefficient)?;
        if power < lowest {
            return Err(EllipticError::IrregularPoint);
        }
        if power == lowest {
            row = row.add(&ParametricPolynomial::constant(variable.clone(), value))?;
        }
    }
    Ok(row.monic()?.into_coefficients())
}

fn polynomial_edge(
    polynomial: &Polynomial,
    variable: &Symbol,
    point: Option<&RationalFunction>,
    maximum: usize,
) -> Result<(i128, RationalFunction)> {
    let parts = split_variable::<u32>(polynomial, variable)?;
    let degree = *parts.last_key_value().expect("nonzero polynomial").0 as usize;
    if degree > maximum {
        return Err(PolynomialConversionError::DegreeLimit { degree, maximum }.into());
    }
    let (power, value, _) = polynomial_jet(&parts, point)?;
    Ok((i128::from(power), value))
}

pub(super) fn rational(
    variable: &Symbol,
    coefficients: &[RationalFunction],
    center: &FrobeniusCenter,
    order: usize,
    limits: FrobeniusLimits,
) -> Result<EulerEquation<BigRational>> {
    match center {
        FrobeniusCenter::Finite(point) => {
            at_center(variable, coefficients, point, false, None, order, limits)
        }
        FrobeniusCenter::Infinity => at_center(
            variable,
            coefficients,
            &BigRational::zero(),
            true,
            None,
            order,
            limits,
        ),
    }
}

pub(super) fn at_center<'a>(
    variable: &Symbol,
    coefficients: impl IntoIterator<Item = &'a RationalFunction>,
    center: &BigRational,
    infinity: bool,
    source: Option<&'a RationalFunction>,
    order: usize,
    limits: FrobeniusLimits,
) -> Result<EulerEquation<BigRational>> {
    limits.check::<BigRational>(order)?;
    let mut polynomials =
        clear_denominators(variable, coefficients.into_iter().chain(source), limits)?;
    let source = source.and_then(|_| polynomials.pop());
    let slices = polynomials
        .iter()
        .map(UniPolynomial::coefficients)
        .collect::<Vec<_>>();
    Ok(EulerEquation::from_polynomials(
        &slices,
        center,
        infinity,
        source.as_ref().map(UniPolynomial::coefficients),
        order,
    )?)
}
pub(super) fn algebraic<'a, T>(
    variable: &Symbol,
    coefficients: &'a [T],
    center: &AlgExtElem,
    infinity: bool,
    source: Option<&'a T>,
    order: usize,
    limits: FrobeniusLimits,
) -> Result<EulerEquation<AlgExtElem>>
where
    &'a T: Into<AlgebraicScalar>,
{
    limits.check::<AlgExtElem>(order)?;
    let values = coefficients.iter().chain(source).map(Into::into);
    let mut polynomials = algebraic_polynomials(variable, values, center.field(), limits)?;
    let source = source.and_then(|_| polynomials.pop());
    Ok(EulerEquation::from_polynomials(
        &polynomials,
        center,
        infinity,
        source.as_deref(),
        order,
    )?)
}

/// Clear one rational LCM across every power-basis coordinate, including the
/// source. Recombine before taking valuations: distinct coordinates can cancel
/// at an algebraic center even when none vanish separately.
pub(super) fn algebraic_polynomials(
    variable: &Symbol,
    values: impl Iterator<Item = AlgebraicScalar>,
    field: &AlgebraicExtension,
    limits: FrobeniusLimits,
) -> Result<Vec<Vec<AlgExtElem>>> {
    let mut coordinates = Vec::new();
    for value in values {
        symrs_core::check_cancelled()?;
        coordinates.extend(value.in_field(field)?);
    }
    let polynomials = clear_denominators(variable, &coordinates, limits)?;
    polynomials
        .chunks_exact(field.degree())
        .map(|components| {
            let count = components
                .iter()
                .map(|p| p.coefficients().len())
                .max()
                .unwrap_or_default();
            let mut coefficients = buffer(count)?;
            for j in 0..count {
                symrs_core::check_cancelled()?;
                coefficients
                    .push(field.from_coefficients(components.iter().map(|p| p.coefficient(j))));
            }
            Ok(coefficients)
        })
        .collect()
}

pub(super) fn clear_denominators<'a>(
    variable: &Symbol,
    coefficients: impl IntoIterator<Item = &'a RationalFunction>,
    limits: FrobeniusLimits,
) -> Result<Vec<UniPolynomial>> {
    let convert = |poly| -> Result<UniPolynomial> {
        Ok(UniPolynomial::from_polynomial(
            poly,
            variable,
            limits.max_input_degree,
        )?)
    };
    let mut fractions = Vec::new();
    let mut lcm = UniPolynomial::one();
    for coefficient in coefficients {
        symrs_core::check_cancelled()?;
        let denominator = convert(coefficient.denominator())?;
        if denominator.degree() != Some(0) {
            let gcd = lcm.gcd(&denominator);
            let factor = denominator
                .exact_quotient(&gcd)
                .expect("polynomial gcd divides denominator");
            let degree = (lcm.coefficients().len() - 1)
                .checked_add(factor.coefficients().len() - 1)
                .ok_or(EllipticError::LimitExceeded("common denominator degree"))?;
            if degree > limits.max_input_degree
                || std::alloc::Layout::array::<BigRational>(degree + 1).is_err()
            {
                return Err(EllipticError::LimitExceeded("common denominator degree"));
            }
            lcm *= factor;
        }
        fractions.push((convert(coefficient.numerator())?, denominator));
    }
    Ok(fractions
        .into_iter()
        .map(|(num, den)| {
            if den == lcm {
                num
            } else {
                num.mul(&lcm.exact_quotient(&den).expect("LCM is a common multiple"))
            }
        })
        .collect())
}

pub(super) fn parametric<'a>(
    variable: &Symbol,
    coefficients: impl IntoIterator<Item = &'a RationalFunction>,
    center: &RationalFunction,
    infinity: bool,
    source: Option<&'a RationalFunction>,
    order: usize,
    limits: FrobeniusLimits,
) -> Result<EulerEquation<RationalFunction>> {
    limits.check::<RationalFunction>(order)?;
    let mut polynomials =
        clear_parametric_denominators(variable, coefficients.into_iter().chain(source), limits)?;
    let source = source.and_then(|_| polynomials.pop());
    let slices = polynomials.iter().map(Vec::as_slice).collect::<Vec<_>>();
    Ok(EulerEquation::from_polynomials(
        &slices,
        center,
        infinity,
        source.as_deref(),
        order,
    )?)
}

fn clear_parametric_denominators<'a>(
    variable: &Symbol,
    coefficients: impl IntoIterator<Item = &'a RationalFunction>,
    limits: FrobeniusLimits,
) -> Result<Vec<Vec<RationalFunction>>> {
    let convert = |poly: &Polynomial| -> Result<ParametricPolynomial> {
        let converted = ParametricPolynomial::from_polynomial(poly, variable)?;
        if let Some(degree) = converted.degree()
            && degree > limits.max_input_degree
        {
            return Err(PolynomialConversionError::DegreeLimit {
                degree,
                maximum: limits.max_input_degree,
            }
            .into());
        }
        Ok(converted)
    };
    let mut fractions = Vec::new();
    let mut lcm = ParametricPolynomial::one(variable.clone());
    for coefficient in coefficients {
        symrs_core::check_cancelled()?;
        let denominator = convert(coefficient.denominator())?;
        if denominator.degree() != Some(0) {
            let gcd = lcm.gcd(&denominator)?;
            let factor = denominator.exact_quotient(&gcd)?;
            let degree = lcm
                .degree()
                .unwrap_or(0)
                .checked_add(factor.degree().unwrap_or(0))
                .ok_or(EllipticError::LimitExceeded("common denominator degree"))?;
            if degree > limits.max_input_degree
                || std::alloc::Layout::array::<RationalFunction>(degree + 1).is_err()
            {
                return Err(EllipticError::LimitExceeded("common denominator degree"));
            }
            lcm = lcm.mul(&factor)?;
        }
        fractions.push((convert(coefficient.numerator())?, denominator));
    }
    let mut cleared = Vec::with_capacity(fractions.len());
    for (numerator, denominator) in fractions {
        symrs_core::check_cancelled()?;
        let poly = if denominator == lcm {
            numerator
        } else {
            numerator.mul(&lcm.exact_quotient(&denominator)?)?
        };
        cleared.push(poly.into_coefficients());
    }
    Ok(cleared)
}
