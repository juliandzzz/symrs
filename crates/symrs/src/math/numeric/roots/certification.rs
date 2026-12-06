//! Exact residual, root-matching, and certification helpers.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;

use crate::Symbol;
use crate::math::{
    BinaryPrecision, HighPrecisionComplex, HighPrecisionError, HighPrecisionReal, RealAlgebraic,
    RealAlgebraicLimits, refine_real_algebraic_to_width,
};

use super::polynomial::{PolynomialData, power_of_two_reciprocal};
use super::{
    ExactComplex, ExactComplexResidual, NumericalRootError, NumericalRootResult,
    ProvedGaussianRationalRoot, RootPrecisionEvidence, evaluate_exact_polynomial,
};

pub(super) enum RealRootMatch {
    None,
    One(RealAlgebraic),
    Several(usize),
}

pub(super) fn matching_real_root(
    roots: &[RealAlgebraic],
    candidate: &HighPrecisionReal,
    precision: BinaryPrecision,
    limits: RealAlgebraicLimits,
) -> Result<RealRootMatch, NumericalRootError> {
    let center = candidate.to_rational();
    let radius =
        BigRational::from_integer(BigInt::from(16)) * power_of_two_reciprocal(precision.bits());
    let lower = RealAlgebraic::from_rational_with_limits(center.clone() - &radius, limits)?;
    let upper = RealAlgebraic::from_rational_with_limits(center + radius, limits)?;
    let mut matches = Vec::new();
    for root in roots {
        let lower_order = root.compare_with_limits(&lower, limits)?;
        let upper_order = root.compare_with_limits(&upper, limits)?;
        if lower_order != Ordering::Less && upper_order != Ordering::Greater {
            matches.push(root.clone());
        }
    }
    Ok(match matches.len() {
        0 => RealRootMatch::None,
        1 => RealRootMatch::One(matches.pop().expect("one matching root")),
        count => RealRootMatch::Several(count),
    })
}

pub(super) fn nearby_proved_real_root(
    roots: &[RealAlgebraic],
    candidate: &HighPrecisionComplex,
    precision: BinaryPrecision,
    limits: RealAlgebraicLimits,
) -> Result<Option<NumericalRootResult>, NumericalRootError> {
    if !candidate.imaginary().is_zero() {
        return Ok(None);
    }
    match matching_real_root(roots, candidate.real(), precision, limits)? {
        RealRootMatch::None => Ok(None),
        RealRootMatch::One(mut root) => {
            let maximum_width = power_of_two_reciprocal(precision.bits());
            refine_real_algebraic_to_width(&mut root, &maximum_width, limits)?;
            Ok(Some(NumericalRootResult::ProvedReal(root)))
        }
        RealRootMatch::Several(count) => Err(
            NumericalRootError::InsufficientPrecisionToDistinguishRoots {
                requested_bits: precision.bits(),
                evidence: RootPrecisionEvidence::NearbyRealRoots { count },
            },
        ),
    }
}

pub(super) fn evaluate_high_precision(
    coefficients: &[BigRational],
    point: &HighPrecisionComplex,
    precision: BinaryPrecision,
) -> Result<HighPrecisionComplex, HighPrecisionError> {
    let Some(leading) = coefficients.last() else {
        return Ok(HighPrecisionComplex::zero(precision));
    };
    let mut result =
        HighPrecisionComplex::from_real(HighPrecisionReal::from_rational(leading, precision)?);
    for coefficient in coefficients[..coefficients.len() - 1].iter().rev() {
        let constant = HighPrecisionComplex::from_real(HighPrecisionReal::from_rational(
            coefficient,
            precision,
        )?);
        result = result.checked_mul(point)?.checked_add(&constant)?;
    }
    Ok(result)
}

pub(super) fn approximate_residual_is_small(
    value: &HighPrecisionComplex,
    tolerance: &BigRational,
) -> Result<bool, HighPrecisionError> {
    let real_squared = value.real().checked_mul(value.real())?;
    let imaginary_squared = value.imaginary().checked_mul(value.imaginary())?;
    let norm_squared = real_squared.checked_add(&imaginary_squared)?;
    let exact_threshold_squared = tolerance * tolerance;
    let threshold_squared =
        HighPrecisionReal::from_rational(&exact_threshold_squared, value.precision())?;
    Ok(norm_squared.compare(&threshold_squared)? != Ordering::Greater)
}

pub(super) fn exact_residual(
    coefficients: &[BigRational],
    value: &HighPrecisionComplex,
) -> ExactComplexResidual {
    let point = ExactComplex {
        real: value.real().to_rational(),
        imaginary: value.imaginary().to_rational(),
    };
    let residual = evaluate_exact_polynomial(coefficients, &point);
    ExactComplexResidual {
        real: residual.real,
        imaginary: residual.imaginary,
    }
}

pub(super) fn exact_rational_root(
    data: &PolynomialData,
    variable: &Symbol,
    value: &HighPrecisionComplex,
    limits: RealAlgebraicLimits,
) -> Result<Option<NumericalRootResult>, NumericalRootError> {
    let real = value.real().to_rational();
    let imaginary = value.imaginary().to_rational();
    let point = ExactComplex {
        real: real.clone(),
        imaginary: imaginary.clone(),
    };
    if !evaluate_exact_polynomial(&data.coefficients, &point).is_zero() {
        return Ok(None);
    }
    if imaginary.is_zero() {
        let root = RealAlgebraic::from_rational_with_limits(real, limits)?;
        Ok(Some(NumericalRootResult::ProvedReal(root)))
    } else {
        Ok(Some(NumericalRootResult::ProvedGaussianRational(
            ProvedGaussianRationalRoot {
                polynomial: data.polynomial.clone(),
                variable: variable.clone(),
                real,
                imaginary,
            },
        )))
    }
}
