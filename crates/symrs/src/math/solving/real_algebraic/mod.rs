//! Exact real algebraic values identified by polynomial-root certificates.

use std::{cmp::Ordering, fmt};

use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::math::{GroebnerBasisError, GroebnerLimits};
use crate::{Polynomial, Symbol};

use arithmetic::{BinaryOperation, arithmetic_eliminant, arithmetic_interval, rational_power};
use isolation::{
    cauchy_bound, refine_interval, roots_in_interval, split_nonroot_point, sturm_sequence,
};
use univariate::{AlgebraicContext, UniPoly};

pub mod certified_real_algebraic;

mod arithmetic;
mod isolation;
mod univariate;

#[cfg(test)]
mod tests;

/// Finite work limits for real-algebraic root isolation and exact operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RealAlgebraicLimits {
    /// Maximum degree of a dense univariate polynomial used internally.
    pub max_degree: usize,
    /// Maximum numerator or denominator bit length of a rational intermediate.
    pub max_coefficient_bits: u64,
    /// Maximum coefficient-level polynomial steps per operation.
    pub max_polynomial_steps: usize,
    /// Maximum intervals visited during real-root isolation.
    pub max_root_intervals: usize,
    /// Maximum exact interval split/refinement probes per operation.
    pub max_refinements: usize,
    /// Limits for Gröbner elimination used by exact algebraic arithmetic.
    pub groebner: GroebnerLimits,
}

impl Default for RealAlgebraicLimits {
    fn default() -> Self {
        Self {
            max_degree: 128,
            max_coefficient_bits: 16_384,
            max_polynomial_steps: 5_000_000,
            max_root_intervals: 100_000,
            max_refinements: 4_096,
            groebner: GroebnerLimits::default(),
        }
    }
}

/// A finite resource bound that stopped an exact computation.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum RealAlgebraicResource {
    /// A polynomial exceeded the degree limit.
    #[error("univariate degree")]
    Degree,
    /// A rational numerator or denominator exceeded its bit limit.
    #[error("coefficient bit length")]
    CoefficientBits,
    /// Polynomial arithmetic exceeded its step limit.
    #[error("polynomial step count")]
    PolynomialSteps,
    /// Isolation visited too many intervals.
    #[error("root-isolation interval count")]
    RootIntervals,
    /// Exact interval refinement exceeded its work limit.
    #[error("interval-refinement count")]
    Refinements,
}

/// Errors from exact real-algebraic number operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum RealAlgebraicError {
    /// A nonzero input polynomial had more than one variable.
    #[error("real-root isolation requires a univariate polynomial")]
    NotUnivariate,
    /// The zero polynomial has every real number as a root.
    #[error("the zero polynomial has infinitely many real roots")]
    ZeroPolynomial,
    /// A polynomial/interval pair did not certify exactly one root.
    #[error("invalid real-algebraic isolating interval")]
    InvalidIsolatingInterval,
    /// An exact algebraic operation attempted division by zero.
    #[error("division by zero in the real algebraic numbers")]
    DivisionByZero,
    /// A configured finite resource bound was reached.
    #[error("real-algebraic operation exceeded the {resource} limit ({limit})")]
    ResourceLimit {
        /// The resource bound that stopped the computation.
        resource: RealAlgebraicResource,
        /// The configured maximum.
        limit: u64,
    },
    /// Exact Gröbner elimination failed or reached one of its limits.
    #[error(transparent)]
    Groebner(#[from] GroebnerBasisError),
    /// An internal root or algebraic invariant was violated.
    #[error("real-algebraic invariant failed: {0}")]
    InvariantViolation(&'static str),
}

/// A rational open interval that identifies one real root exactly.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RationalInterval {
    lower: BigRational,
    upper: BigRational,
}

impl RationalInterval {
    fn new(lower: BigRational, upper: BigRational) -> Result<Self, RealAlgebraicError> {
        if lower >= upper {
            return Err(RealAlgebraicError::InvalidIsolatingInterval);
        }
        Ok(Self { lower, upper })
    }

    /// Returns the strict rational lower endpoint.
    pub fn lower(&self) -> &BigRational {
        &self.lower
    }

    /// Returns the strict rational upper endpoint.
    pub fn upper(&self) -> &BigRational {
        &self.upper
    }

    /// Returns whether the rational value lies strictly inside this interval.
    pub fn contains(&self, value: &BigRational) -> bool {
        self.lower < *value && *value < self.upper
    }
}

/// A structured RootOf-style descriptor containing a polynomial and an
/// isolating interval that selects one of its real roots.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RootOf {
    polynomial: Polynomial,
    interval: RationalInterval,
}

impl RootOf {
    /// Returns the exact defining polynomial.
    pub fn polynomial(&self) -> &Polynomial {
        &self.polynomial
    }

    /// Returns the exact interval selecting the root.
    pub fn isolating_interval(&self) -> &RationalInterval {
        &self.interval
    }
}

impl fmt::Display for RootOf {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "RootOf({}, ({}, {}))",
            self.polynomial.to_expr(),
            self.interval.lower,
            self.interval.upper
        )
    }
}

/// An exact real algebraic value represented by a square-free polynomial and
/// a rational interval containing exactly one of its real roots.
///
/// Equality and order are fallible exact procedures: their work is bounded by
/// RealAlgebraicLimits. The type does not hide unbounded computation inside
/// the standard equality or partial-order traits.
#[derive(Clone, Debug)]
pub struct RealAlgebraic {
    polynomial: Polynomial,
    interval: RationalInterval,
}

impl RealAlgebraic {
    /// Embeds a rational number using its linear defining polynomial.
    pub fn from_rational(value: BigRational) -> Result<Self, RealAlgebraicError> {
        Self::from_rational_with_limits(value, RealAlgebraicLimits::default())
    }

    /// Embeds a rational number using caller-selected finite work limits.
    pub fn from_rational_with_limits(
        value: BigRational,
        limits: RealAlgebraicLimits,
    ) -> Result<Self, RealAlgebraicError> {
        let context = AlgebraicContext::new(limits);
        context.check_rational(&value)?;
        let polynomial = UniPoly::new(vec![-value.clone(), BigRational::one()]);
        context.check_polynomial(&polynomial)?;
        let interval = RationalInterval::new(
            value.clone() - BigRational::one(),
            value + BigRational::one(),
        )?;
        context.check_interval(&interval)?;
        let result = Self {
            polynomial: polynomial.to_polynomial(Symbol::new("x")),
            interval,
        };
        result.verify_certificate_with_limits(limits)?;
        Ok(result)
    }

    /// Returns the square-free univariate polynomial defining this value.
    pub fn defining_polynomial(&self) -> &Polynomial {
        &self.polynomial
    }

    /// Returns the rational interval identifying this value.
    pub fn isolating_interval(&self) -> &RationalInterval {
        &self.interval
    }

    /// Returns a symbolic RootOf-style descriptor preserving this identity.
    pub fn to_root_of(&self) -> RootOf {
        RootOf {
            polynomial: self.polynomial.clone(),
            interval: self.interval.clone(),
        }
    }

    /// Rechecks square-freeness, non-root endpoints, and the one-root Sturm certificate.
    pub fn verify_certificate(&self) -> Result<(), RealAlgebraicError> {
        self.verify_certificate_with_limits(RealAlgebraicLimits::default())
    }

    /// Rechecks the root certificate using caller-selected limits.
    pub fn verify_certificate_with_limits(
        &self,
        limits: RealAlgebraicLimits,
    ) -> Result<(), RealAlgebraicError> {
        let mut context = AlgebraicContext::new(limits);
        let polynomial = UniPoly::from_polynomial(&self.polynomial, &mut context)?;
        if polynomial.degree().is_none_or(|degree| degree == 0) {
            return Err(RealAlgebraicError::InvalidIsolatingInterval);
        }
        let derivative = polynomial.derivative(&mut context)?;
        if polynomial.gcd(&derivative, &mut context)?.degree() != Some(0) {
            return Err(RealAlgebraicError::InvalidIsolatingInterval);
        }
        context.check_interval(&self.interval)?;
        let sturm = sturm_sequence(&polynomial, &mut context)?;
        if polynomial
            .evaluate(&self.interval.lower, &mut context)?
            .is_zero()
            || polynomial
                .evaluate(&self.interval.upper, &mut context)?
                .is_zero()
            || roots_in_interval(
                &polynomial,
                &sturm,
                &self.interval.lower,
                &self.interval.upper,
                &mut context,
            )? != 1
        {
            return Err(RealAlgebraicError::InvalidIsolatingInterval);
        }
        Ok(())
    }

    /// Returns whether the represented value is exactly zero.
    pub fn is_zero(&self) -> bool {
        if !self.interval.contains(&BigRational::zero()) {
            return false;
        }
        !self
            .polynomial
            .terms()
            .any(|(exponents, coefficient)| exponents[0] == 0 && !coefficient.is_zero())
    }

    /// Refines the stored interval while preserving its unique-root certificate.
    pub fn refine(&mut self) -> Result<(), RealAlgebraicError> {
        self.refine_with_limits(RealAlgebraicLimits::default())
    }

    /// Refines the stored interval using caller-selected finite work limits.
    pub fn refine_with_limits(
        &mut self,
        limits: RealAlgebraicLimits,
    ) -> Result<(), RealAlgebraicError> {
        let mut context = AlgebraicContext::new(limits);
        let polynomial = UniPoly::from_polynomial(&self.polynomial, &mut context)?;
        let sturm = sturm_sequence(&polynomial, &mut context)?;
        self.interval = refine_interval(&polynomial, &sturm, &self.interval, &mut context)?;
        Ok(())
    }

    /// Tests exact equality through a polynomial GCD and common-root counting
    /// in the overlap of the isolating intervals.
    pub fn equals(&self, other: &Self) -> Result<bool, RealAlgebraicError> {
        self.equals_with_limits(other, RealAlgebraicLimits::default())
    }

    /// Tests exact equality using caller-selected finite work limits.
    pub fn equals_with_limits(
        &self,
        other: &Self,
        limits: RealAlgebraicLimits,
    ) -> Result<bool, RealAlgebraicError> {
        let mut context = AlgebraicContext::new(limits);
        let lower = if self.interval.lower >= other.interval.lower {
            self.interval.lower.clone()
        } else {
            other.interval.lower.clone()
        };
        let upper = if self.interval.upper <= other.interval.upper {
            self.interval.upper.clone()
        } else {
            other.interval.upper.clone()
        };
        if lower >= upper {
            return Ok(false);
        }
        let left = UniPoly::from_polynomial(&self.polynomial, &mut context)?;
        let right = UniPoly::from_polynomial(&other.polynomial, &mut context)?;
        let gcd = left.gcd(&right, &mut context)?;
        if gcd.degree().is_none_or(|degree| degree == 0) {
            return Ok(false);
        }
        let gcd = gcd.square_free_part(&mut context)?;
        let sturm = sturm_sequence(&gcd, &mut context)?;
        Ok(roots_in_interval(&gcd, &sturm, &lower, &upper, &mut context)? > 0)
    }

    /// Compares two values exactly, refining intervals after ruling out equality.
    pub fn compare(&self, other: &Self) -> Result<Ordering, RealAlgebraicError> {
        self.compare_with_limits(other, RealAlgebraicLimits::default())
    }

    /// Compares two values using caller-selected finite work limits.
    pub fn compare_with_limits(
        &self,
        other: &Self,
        limits: RealAlgebraicLimits,
    ) -> Result<Ordering, RealAlgebraicError> {
        if self.equals_with_limits(other, limits)? {
            return Ok(Ordering::Equal);
        }
        let mut context = AlgebraicContext::new(limits);
        let left_polynomial = UniPoly::from_polynomial(&self.polynomial, &mut context)?;
        let right_polynomial = UniPoly::from_polynomial(&other.polynomial, &mut context)?;
        let left_sturm = sturm_sequence(&left_polynomial, &mut context)?;
        let right_sturm = sturm_sequence(&right_polynomial, &mut context)?;
        let mut left = self.interval.clone();
        let mut right = other.interval.clone();
        loop {
            if left.upper <= right.lower {
                return Ok(Ordering::Less);
            }
            if right.upper <= left.lower {
                return Ok(Ordering::Greater);
            }
            if context.refinements >= limits.max_refinements {
                return Err(context.resource_error(RealAlgebraicResource::Refinements));
            }
            let left_width = &left.upper - &left.lower;
            let right_width = &right.upper - &right.lower;
            if left_width >= right_width {
                left = refine_interval(&left_polynomial, &left_sturm, &left, &mut context)?;
            } else {
                right = refine_interval(&right_polynomial, &right_sturm, &right, &mut context)?;
            }
        }
    }

    /// Returns the exact additive inverse of this value.
    pub fn negate(&self) -> Result<Self, RealAlgebraicError> {
        self.negate_with_limits(RealAlgebraicLimits::default())
    }

    /// Returns the exact additive inverse using caller-selected finite limits.
    pub fn negate_with_limits(
        &self,
        limits: RealAlgebraicLimits,
    ) -> Result<Self, RealAlgebraicError> {
        self.scale_rational_with_limits(&-BigRational::one(), limits)
    }

    /// Multiplies this value by an exact rational number.
    pub fn scale_rational(&self, scalar: &BigRational) -> Result<Self, RealAlgebraicError> {
        self.scale_rational_with_limits(scalar, RealAlgebraicLimits::default())
    }

    /// Multiplies this value by a rational using a defining-polynomial change
    /// of variable, avoiding numerical approximation and Gröbner elimination.
    pub fn scale_rational_with_limits(
        &self,
        scalar: &BigRational,
        limits: RealAlgebraicLimits,
    ) -> Result<Self, RealAlgebraicError> {
        if scalar.is_zero() {
            return Self::from_rational_with_limits(BigRational::zero(), limits);
        }
        if scalar.is_one() {
            return Ok(self.clone());
        }
        let mut context = AlgebraicContext::new(limits);
        context.check_rational(scalar)?;
        let polynomial = UniPoly::from_polynomial(&self.polynomial, &mut context)?;
        let degree = polynomial
            .degree()
            .ok_or(RealAlgebraicError::InvalidIsolatingInterval)?;
        let mut coefficients = Vec::with_capacity(polynomial.coefficients.len());
        for (power, coefficient) in polynomial.coefficients.iter().enumerate() {
            context.bump_polynomial_step()?;
            let factor = rational_power(scalar, degree - power, &mut context)?;
            let transformed = coefficient * factor;
            context.check_rational(&transformed)?;
            coefficients.push(transformed);
        }
        let transformed = UniPoly::new(coefficients).square_free_part(&mut context)?;
        let first = &self.interval.lower * scalar;
        let second = &self.interval.upper * scalar;
        let interval = if first < second {
            RationalInterval::new(first, second)?
        } else {
            RationalInterval::new(second, first)?
        };
        context.check_interval(&interval)?;
        let variable = self
            .polynomial
            .variables()
            .first()
            .cloned()
            .unwrap_or_else(|| Symbol::new("x"));
        let result = Self {
            polynomial: transformed.to_polynomial(variable),
            interval,
        };
        result.verify_certificate_with_limits(limits)?;
        Ok(result)
    }

    /// Adds two real algebraic values exactly by elimination and interval selection.
    pub fn add(&self, other: &Self) -> Result<Self, RealAlgebraicError> {
        self.add_with_limits(other, RealAlgebraicLimits::default())
    }

    /// Adds two values using caller-selected finite polynomial and refinement limits.
    pub fn add_with_limits(
        &self,
        other: &Self,
        limits: RealAlgebraicLimits,
    ) -> Result<Self, RealAlgebraicError> {
        self.binary_arithmetic(other, BinaryOperation::Add, limits)
    }

    /// Subtracts two real algebraic values exactly by elimination and interval selection.
    pub fn subtract(&self, other: &Self) -> Result<Self, RealAlgebraicError> {
        self.subtract_with_limits(other, RealAlgebraicLimits::default())
    }

    /// Subtracts two values using caller-selected finite limits.
    pub fn subtract_with_limits(
        &self,
        other: &Self,
        limits: RealAlgebraicLimits,
    ) -> Result<Self, RealAlgebraicError> {
        self.binary_arithmetic(other, BinaryOperation::Subtract, limits)
    }

    /// Multiplies two real algebraic values exactly by elimination and interval selection.
    pub fn multiply(&self, other: &Self) -> Result<Self, RealAlgebraicError> {
        self.multiply_with_limits(other, RealAlgebraicLimits::default())
    }

    /// Multiplies two values using caller-selected finite limits.
    pub fn multiply_with_limits(
        &self,
        other: &Self,
        limits: RealAlgebraicLimits,
    ) -> Result<Self, RealAlgebraicError> {
        self.binary_arithmetic(other, BinaryOperation::Multiply, limits)
    }

    /// Divides two real algebraic values exactly, rejecting an exactly zero divisor.
    pub fn divide(&self, other: &Self) -> Result<Self, RealAlgebraicError> {
        self.divide_with_limits(other, RealAlgebraicLimits::default())
    }

    /// Divides two values using caller-selected finite limits.
    pub fn divide_with_limits(
        &self,
        other: &Self,
        limits: RealAlgebraicLimits,
    ) -> Result<Self, RealAlgebraicError> {
        if other.is_zero() {
            return Err(RealAlgebraicError::DivisionByZero);
        }
        self.binary_arithmetic(other, BinaryOperation::Divide, limits)
    }

    fn binary_arithmetic(
        &self,
        other: &Self,
        operation: BinaryOperation,
        limits: RealAlgebraicLimits,
    ) -> Result<Self, RealAlgebraicError> {
        let mut context = AlgebraicContext::new(limits);
        let left_polynomial = UniPoly::from_polynomial(&self.polynomial, &mut context)?;
        let right_polynomial = UniPoly::from_polynomial(&other.polynomial, &mut context)?;
        let result_polynomial = arithmetic_eliminant(
            &left_polynomial,
            &right_polynomial,
            operation,
            limits.groebner,
        )?;
        let result_polynomial = UniPoly::from_polynomial(&result_polynomial, &mut context)?;
        let candidates =
            real_roots_with_limits(&result_polynomial.to_polynomial(Symbol::new("z")), limits)?;
        if candidates.is_empty() {
            return Err(RealAlgebraicError::InvariantViolation(
                "arithmetic eliminant has no real root for the selected operands",
            ));
        }

        let left_defining = UniPoly::from_polynomial(&self.polynomial, &mut context)?;
        let right_defining = UniPoly::from_polynomial(&other.polynomial, &mut context)?;
        let left_sturm = sturm_sequence(&left_defining, &mut context)?;
        let right_sturm = sturm_sequence(&right_defining, &mut context)?;
        let mut left_interval = self.interval.clone();
        let mut right_interval = other.interval.clone();
        loop {
            if operation == BinaryOperation::Divide
                && right_interval.lower <= BigRational::zero()
                && BigRational::zero() <= right_interval.upper
            {
                right_interval =
                    refine_interval(&right_defining, &right_sturm, &right_interval, &mut context)?;
                continue;
            }
            let enclosure = arithmetic_interval(operation, &left_interval, &right_interval)?;
            let mut matches = Vec::new();
            for candidate in &candidates {
                let lower_order = candidate.compare_rational(&enclosure.lower, &mut context)?;
                let upper_order = candidate.compare_rational(&enclosure.upper, &mut context)?;
                if lower_order != Ordering::Less && upper_order != Ordering::Greater {
                    matches.push(candidate);
                }
            }
            if matches.len() == 1 {
                return Ok(matches[0].clone());
            }
            if matches.is_empty() {
                return Err(RealAlgebraicError::InvariantViolation(
                    "exact interval arithmetic excluded every eliminant root",
                ));
            }
            let left_width = &left_interval.upper - &left_interval.lower;
            let right_width = &right_interval.upper - &right_interval.lower;
            if left_width >= right_width {
                left_interval =
                    refine_interval(&left_defining, &left_sturm, &left_interval, &mut context)?;
            } else {
                right_interval =
                    refine_interval(&right_defining, &right_sturm, &right_interval, &mut context)?;
            }
        }
    }

    fn compare_rational(
        &self,
        value: &BigRational,
        context: &mut AlgebraicContext,
    ) -> Result<Ordering, RealAlgebraicError> {
        let polynomial = UniPoly::from_polynomial(&self.polynomial, context)?;
        let sturm = sturm_sequence(&polynomial, context)?;
        let mut interval = self.interval.clone();
        loop {
            if value <= &interval.lower {
                return Ok(Ordering::Greater);
            }
            if value >= &interval.upper {
                return Ok(Ordering::Less);
            }
            if polynomial.evaluate(value, context)?.is_zero() {
                return Ok(Ordering::Equal);
            }
            interval = refine_interval(&polynomial, &sturm, &interval, context)?;
        }
    }
}

impl fmt::Display for RealAlgebraic {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.to_root_of().fmt(formatter)
    }
}

/// Isolates every distinct real root of a nonzero univariate polynomial over Q.
/// The zero polynomial returns ZeroPolynomial, because its real root set is infinite.
pub fn real_roots(polynomial: &Polynomial) -> Result<Vec<RealAlgebraic>, RealAlgebraicError> {
    real_roots_with_limits(polynomial, RealAlgebraicLimits::default())
}

/// Isolates every distinct real root using caller-selected finite work limits.
pub fn real_roots_with_limits(
    polynomial: &Polynomial,
    limits: RealAlgebraicLimits,
) -> Result<Vec<RealAlgebraic>, RealAlgebraicError> {
    if polynomial.is_zero() {
        return Err(RealAlgebraicError::ZeroPolynomial);
    }
    if polynomial.variables().len() > 1 {
        return Err(RealAlgebraicError::NotUnivariate);
    }
    let mut context = AlgebraicContext::new(limits);
    let input = UniPoly::from_polynomial(polynomial, &mut context)?;
    let Some(degree) = input.degree() else {
        return Err(RealAlgebraicError::ZeroPolynomial);
    };
    if degree == 0 {
        return Ok(Vec::new());
    }
    let square_free = input.square_free_part(&mut context)?;
    let sturm = sturm_sequence(&square_free, &mut context)?;
    let bound = cauchy_bound(&square_free, &mut context)?;
    let initial = RationalInterval::new(-bound.clone(), bound)?;
    let root_count = roots_in_interval(
        &square_free,
        &sturm,
        &initial.lower,
        &initial.upper,
        &mut context,
    )?;
    if root_count == 0 {
        return Ok(Vec::new());
    }
    let variable = polynomial
        .variables()
        .first()
        .cloned()
        .unwrap_or_else(|| Symbol::new("x"));
    let mut pending = vec![(initial, root_count)];
    let mut roots = Vec::with_capacity(root_count);
    while let Some((interval, count)) = pending.pop() {
        context.bump_root_interval()?;
        if count == 1 {
            roots.push(RealAlgebraic {
                polynomial: square_free.to_polynomial(variable.clone()),
                interval,
            });
            continue;
        }
        let split = split_nonroot_point(&square_free, &interval, &mut context)?;
        let left_count =
            roots_in_interval(&square_free, &sturm, &interval.lower, &split, &mut context)?;
        let right_count =
            roots_in_interval(&square_free, &sturm, &split, &interval.upper, &mut context)?;
        if left_count + right_count != count {
            return Err(RealAlgebraicError::InvariantViolation(
                "Sturm root counts did not partition an interval",
            ));
        }
        if right_count > 0 {
            pending.push((
                RationalInterval::new(split.clone(), interval.upper)?,
                right_count,
            ));
        }
        if left_count > 0 {
            pending.push((RationalInterval::new(interval.lower, split)?, left_count));
        }
    }
    Ok(roots)
}
