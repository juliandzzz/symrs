//! Certified isolation over the real embedding of a coefficient field.

use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::extension::{
    AlgExtElem, AlgebraicExtension, AlgebraicRoot, ExtPoly, ExtensionError,
};
use thiserror::Error;

use crate::math::{
    FactorizationError, FactorizationOutcome, FactorizationResourceLimit,
    factor_univariate_polynomial,
};
use crate::{Polynomial, PolynomialError, Symbol};

use super::univariate::AlgebraicContext;
use super::{
    RealAlgebraic, RealAlgebraicError, RealAlgebraicLimits, real_roots_with_limits,
    real_roots_with_multiplicities,
};

/// An invalid expression or a failed exact coefficient-field or isolation computation.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum AlgebraicPolynomialRootError {
    #[error("expected a univariate polynomial with exact real radical coefficients")]
    UnsupportedExpression,
    #[error("polynomial uses undeclared variable {0}")]
    UndeclaredVariable(String),
    #[error("an algebraic coefficient is not defined over the reals")]
    UndefinedCoefficient,
    #[error("algebraic polynomial exceeds the {0} limit")]
    InputLimit(&'static str),
    #[error("coefficient-field factorization exceeded the {0:?} bound")]
    FactorizationLimit(FactorizationResourceLimit),
    #[error(transparent)]
    Factorization(#[from] FactorizationError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    RealAlgebraic(#[from] RealAlgebraicError),
    #[error(transparent)]
    Extension(#[from] ExtensionError),
}

pub(in crate::math::solving) fn specialize_and_isolate(
    polynomial: &Polynomial,
    variable: &Symbol,
    parameters: &[Symbol],
    parameterization: Option<(&RealAlgebraic, &[Polynomial])>,
) -> Result<Vec<(RealAlgebraic, u32)>, AlgebraicPolynomialRootError> {
    crate::check_cancelled().map_err(RealAlgebraicError::from)?;
    let Some((parameter, coordinates)) = parameterization else {
        return Ok(real_roots_with_multiplicities(polynomial)?);
    };
    let mut context = AlgebraicContext::new(RealAlgebraicLimits::default());
    let (field, mut embedding) = embedded_field(parameter, &mut context)?;
    let coordinates = coordinates
        .iter()
        .map(|coordinate| {
            let coordinate = context.dense(coordinate)?;
            Ok(field.from_coefficients(coordinate.coefficients().iter().cloned()))
        })
        .collect::<Result<Vec<_>, RealAlgebraicError>>()?;
    let input = specialize(polynomial, variable, &field, parameters, &coordinates)?;
    isolate_in_embedding(&input, variable, &field, &mut embedding, &mut context)
}

pub(crate) fn extension_for_real(
    value: &RealAlgebraic,
) -> Result<AlgebraicExtension, AlgebraicPolynomialRootError> {
    let mut context = AlgebraicContext::new(RealAlgebraicLimits::unbounded());
    Ok(embedded_field(value, &mut context)?.0)
}

fn embedded_field(
    parameter: &RealAlgebraic,
    context: &mut AlgebraicContext,
) -> Result<(AlgebraicExtension, RealAlgebraic), AlgebraicPolynomialRootError> {
    let factors = match factor_univariate_polynomial(parameter.defining_polynomial())? {
        FactorizationOutcome::Complete(result) => result,
        FactorizationOutcome::ResourceExhausted(limit) => {
            return Err(AlgebraicPolynomialRootError::FactorizationLimit(limit));
        }
        _ => unreachable!("a root certificate has a nonzero univariate polynomial"),
    };
    let interval = parameter.isolating_interval();
    for factor in factors.factors() {
        crate::check_cancelled().map_err(RealAlgebraicError::from)?;
        let dense = context.dense(factor.polynomial())?;
        let integer = context.integer(&dense)?;
        if integer.eval_sign_at_rational_with_meter(interval.lower(), context)?
            == integer.eval_sign_at_rational_with_meter(interval.upper(), context)?
        {
            continue;
        }
        for (index, root) in real_roots_with_limits(factor.polynomial(), context.limits)?
            .into_iter()
            .enumerate()
        {
            if parameter.equals_with_limits(&root, context.limits)? {
                let field = AlgebraicExtension::from_root(&AlgebraicRoot::new(
                    dense.coefficients().iter().cloned(),
                    index,
                )?);
                return Ok((field, root));
            }
        }
        break;
    }
    Err(RealAlgebraicError::InvariantViolation(
        "no irreducible factor for the coefficient embedding",
    )
    .into())
}

fn specialize(
    polynomial: &Polynomial,
    variable: &Symbol,
    field: &AlgebraicExtension,
    parameters: &[Symbol],
    coordinates: &[AlgExtElem],
) -> Result<ExtPoly, AlgebraicPolynomialRootError> {
    let input_position = polynomial
        .variables()
        .iter()
        .position(|name| name == variable);
    let images: Vec<_> = polynomial
        .variables()
        .iter()
        .map(|name| {
            (name != variable).then(|| {
                let index = parameters
                    .iter()
                    .position(|symbol| symbol == name)
                    .expect("lifted coefficient variable");
                &coordinates[index]
            })
        })
        .collect();
    let mut coefficients = Vec::new();
    for (exponents, coefficient) in polynomial.terms() {
        crate::check_cancelled().map_err(RealAlgebraicError::from)?;
        let mut scalar = field.from_rational(coefficient.clone());
        for (image, &exponent) in images.iter().zip(exponents) {
            if let Some(value) = image
                && exponent != 0
            {
                scalar = scalar.mul(&value.pow(i64::from(exponent))?)?;
            }
        }
        let degree = input_position.map_or(0, |index| exponents[index] as usize);
        if coefficients.len() <= degree {
            coefficients.resize_with(degree + 1, || field.zero());
        }
        coefficients[degree] = coefficients[degree].add(&scalar)?;
    }
    Ok(ExtPoly::new(field, coefficients)?)
}

fn isolate_in_embedding(
    polynomial: &ExtPoly,
    variable: &Symbol,
    field: &AlgebraicExtension,
    embedding: &mut RealAlgebraic,
    context: &mut AlgebraicContext,
) -> Result<Vec<(RealAlgebraic, u32)>, AlgebraicPolynomialRootError> {
    if polynomial.is_zero() {
        return Err(RealAlgebraicError::ZeroPolynomial.into());
    }
    let factors = polynomial.square_free()?;
    if factors.is_empty() {
        return Ok(Vec::new());
    }
    let degree = factors
        .iter()
        .map(|(factor, _)| factor.degree().expect("nonconstant factor"))
        .sum::<usize>();
    context.check_degree(degree.saturating_mul(field.degree()))?;
    let square_free = factors
        .iter()
        .try_fold(ExtPoly::one(field), |product, (factor, _)| {
            product.mul(factor)
        })?;
    let norm = square_free.norm()?.to_polynomial(variable);
    let candidates = real_roots_with_limits(&norm, context.limits)?;
    let mut roots = Vec::new();
    for root in candidates {
        crate::check_cancelled().map_err(RealAlgebraicError::from)?;
        let interval = root.isolating_interval();
        // All conjugate roots occur in the norm. Each square-free factor
        // changes sign across this interval exactly when the selected
        // embedding has a root of that factor inside it.
        for (factor, multiplicity) in &factors {
            let lower = factor.evaluate(&field.from_rational(interval.lower().clone()))?;
            let upper = factor.evaluate(&field.from_rational(interval.upper().clone()))?;
            if embedded_sign(&lower, field, embedding, context)?
                != embedded_sign(&upper, field, embedding, context)?
            {
                roots.push((root, *multiplicity));
                break;
            }
        }
    }
    Ok(roots)
}

fn embedded_sign(
    value: &AlgExtElem,
    field: &AlgebraicExtension,
    embedding: &mut RealAlgebraic,
    context: &mut AlgebraicContext,
) -> Result<Ordering, RealAlgebraicError> {
    if let Some(rational) = value.as_rational() {
        return Ok(rational.cmp(&BigRational::zero()));
    }
    // A nonzero field element cannot vanish at the embedded generator.
    let coefficients: Vec<_> = (0..field.degree()).map(|i| value.coefficient(i)).collect();
    loop {
        let interval = embedding.isolating_interval();
        let mut lower = BigRational::zero();
        let mut upper = BigRational::zero();
        for coefficient in coefficients.iter().rev() {
            context.bump_polynomial_step()?;
            let products = [
                &lower * interval.lower(),
                &lower * interval.upper(),
                &upper * interval.lower(),
                &upper * interval.upper(),
            ];
            lower = products.iter().min().expect("four endpoint products") + coefficient;
            upper = products.iter().max().expect("four endpoint products") + coefficient;
            context.check_rational(&lower)?;
            context.check_rational(&upper)?;
        }
        if lower.is_positive() {
            return Ok(Ordering::Greater);
        }
        if upper.is_negative() {
            return Ok(Ordering::Less);
        }
        context.bump_refinement()?;
        embedding.refine_with_limits(context.limits)?;
    }
}
