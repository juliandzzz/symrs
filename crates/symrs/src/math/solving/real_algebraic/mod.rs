//! Exact real algebraic values identified by polynomial-root certificates.

use std::{cmp::Ordering, fmt};

use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::math::{GroebnerBasisError, GroebnerLimits};
use crate::{Polynomial, Symbol};

use arithmetic::{
    BinaryOperation, arithmetic_eliminant, arithmetic_interval, exact_rational_value,
    is_integer_value, nth_root_value, pow_integer_value, rational_power, rational_power_value,
};
use isolation::{
    cauchy_bound, refine_interval, roots_in_interval, split_nonroot_point, sturm_sequence,
};
use univariate::{AlgebraicContext, UniPoly};

pub mod certified_real_algebraic;

mod arithmetic;
mod isolation;
mod polynomial_roots;
mod univariate;

pub use polynomial_roots::AlgebraicPolynomialRootError;
pub(super) use polynomial_roots::specialize_and_isolate;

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

    /// Returns the exact rational value when the defining polynomial is linear.
    #[must_use]
    pub fn exact_rational(&self) -> Option<BigRational> {
        exact_rational_value(self)
    }

    /// Compares this value against an exact rational using caller-selected limits.
    pub fn compare_rational_with_limits(
        &self,
        value: &BigRational,
        limits: RealAlgebraicLimits,
    ) -> Result<Ordering, RealAlgebraicError> {
        let mut context = AlgebraicContext::new(limits);
        self.compare_rational(value, &mut context)
    }

    /// Returns whether this value is an exact integer.
    pub fn is_integer_with_limits(
        &self,
        limits: RealAlgebraicLimits,
    ) -> Result<bool, RealAlgebraicError> {
        is_integer_value(self, limits)
    }

    /// Raises this value to an integer power using caller-selected limits.
    pub fn pow_integer_with_limits(
        &self,
        exponent: i64,
        limits: RealAlgebraicLimits,
    ) -> Result<Self, RealAlgebraicError> {
        pow_integer_value(self, exponent, limits)
    }

    /// Computes the real `degree`-th root when it exists over the reals.
    pub fn nth_root_with_limits(
        &self,
        degree: u32,
        limits: RealAlgebraicLimits,
    ) -> Result<Option<Self>, RealAlgebraicError> {
        nth_root_value(self, degree, limits)
    }

    /// Computes the real rational power `self^exponent` when defined over the reals.
    pub fn rational_power_with_limits(
        &self,
        exponent: &BigRational,
        limits: RealAlgebraicLimits,
    ) -> Result<Option<Self>, RealAlgebraicError> {
        rational_power_value(self, exponent, limits)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Expr;
    use num_bigint::BigInt;

    fn polynomial(expression: Expr) -> Polynomial {
        Polynomial::from_expr(&expression).expect("test expression is a polynomial")
    }

    fn x() -> Expr {
        Expr::symbol("x")
    }

    fn pow(expression: Expr, exponent: u32) -> Expr {
        Expr::pow(expression, exponent).expect("nonnegative exponent")
    }

    fn rational(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).expect("nonzero test denominator")
    }

    fn roots(expression: Expr) -> Vec<RealAlgebraic> {
        real_roots(&polynomial(expression)).expect("root isolation succeeds")
    }

    #[test]
    fn isolates_distinct_roots_of_repeated_and_high_degree_polynomials() {
        let quadratic = Expr::add([pow(x(), 2), Expr::integer(-2)]);
        let repeated_roots = roots(pow(quadratic.clone(), 2));
        assert_eq!(repeated_roots.len(), 2);
        assert_eq!(
            repeated_roots[0].compare(&repeated_roots[1]).unwrap(),
            Ordering::Less
        );
        for root in &repeated_roots {
            root.verify_certificate().unwrap();
            assert_eq!(root.defining_polynomial().terms().count(), 2);
        }

        let cubic = roots(Expr::add([pow(x(), 3), Expr::integer(-2)]));
        assert_eq!(cubic.len(), 1);
        cubic[0].verify_certificate().unwrap();

        let quintic = roots(Expr::add([pow(x(), 5), Expr::integer(-2)]));
        assert_eq!(quintic.len(), 1);
        quintic[0].verify_certificate().unwrap();

        let no_real_roots = roots(Expr::add([pow(x(), 2), Expr::integer(1)]));
        assert!(no_real_roots.is_empty());
    }

    #[test]
    fn handles_close_rational_roots_large_coefficients_and_degenerate_inputs() {
        let first = Expr::add([x(), Expr::mul([Expr::integer(-1), rational(1, 1000)])]);
        let second = Expr::add([x(), Expr::mul([Expr::integer(-1), rational(1001, 1000)])]);
        let close_roots = roots(Expr::mul([first, second]));
        assert_eq!(close_roots.len(), 2);
        assert_eq!(
            close_roots[0].compare(&close_roots[1]).unwrap(),
            Ordering::Less
        );

        let large_factor = BigInt::from(1_000_000u32);
        let first_irrational_factor = Expr::add([pow(x(), 2), Expr::integer(-2)]);
        let second_irrational_factor = Expr::add([
            Expr::mul([Expr::integer(large_factor.clone()), pow(x(), 2)]),
            Expr::integer(-BigInt::from(2) * &large_factor - BigInt::from(1)),
        ]);
        let nearby_irrational_roots = roots(Expr::mul([
            first_irrational_factor,
            second_irrational_factor,
        ]));
        assert_eq!(nearby_irrational_roots.len(), 4);
        for pair in nearby_irrational_roots.windows(2) {
            assert_eq!(pair[0].compare(&pair[1]).unwrap(), Ordering::Less);
        }

        let large = BigInt::from(10u8).pow(30);
        let scaled_quadratic = polynomial(Expr::add([
            Expr::mul([Expr::integer(large.clone()), pow(x(), 2)]),
            Expr::integer(-BigInt::from(2) * large),
        ]));
        assert_eq!(real_roots(&scaled_quadratic).unwrap().len(), 2);

        let constant = polynomial(Expr::integer(17));
        assert!(real_roots(&constant).unwrap().is_empty());
        assert_eq!(
            real_roots(&Polynomial::zero()).unwrap_err(),
            RealAlgebraicError::ZeroPolynomial,
        );
    }

    #[test]
    fn reports_explicit_resource_exhaustion_without_partial_roots() {
        let polynomial = polynomial(Expr::add([pow(x(), 2), Expr::integer(-2)]));
        let limits = RealAlgebraicLimits {
            max_degree: 1,
            ..RealAlgebraicLimits::default()
        };
        assert!(matches!(
            real_roots_with_limits(&polynomial, limits),
            Err(RealAlgebraicError::ResourceLimit {
                resource: RealAlgebraicResource::Degree,
                ..
            })
        ));

        let roots = real_roots(&polynomial).unwrap();
        assert!(matches!(
            roots[1].add_with_limits(&roots[1], limits),
            Err(RealAlgebraicError::ResourceLimit {
                resource: RealAlgebraicResource::Degree,
                ..
            })
        ));
    }

    #[test]
    fn equality_comparison_and_all_exact_arithmetic_operations() {
        let sqrt_two_roots = roots(Expr::add([pow(x(), 2), Expr::integer(-2)]));
        let sqrt_two = sqrt_two_roots[1].clone();
        let alternate = roots(Expr::add([
            Expr::mul([Expr::integer(3), pow(x(), 2)]),
            Expr::integer(-6),
        ]))[1]
            .clone();
        assert!(sqrt_two.equals(&alternate).unwrap());
        assert_eq!(sqrt_two.compare(&alternate).unwrap(), Ordering::Equal);

        let two = RealAlgebraic::from_rational(BigRational::from_integer(BigInt::from(2))).unwrap();
        let one = RealAlgebraic::from_rational(BigRational::one()).unwrap();
        let zero = RealAlgebraic::from_rational(BigRational::zero()).unwrap();
        assert!(sqrt_two.multiply(&sqrt_two).unwrap().equals(&two).unwrap());
        assert!(
            sqrt_two
                .add(&sqrt_two)
                .unwrap()
                .equals(&roots(Expr::add([pow(x(), 2), Expr::integer(-8),]))[1])
                .unwrap()
        );
        assert!(sqrt_two.subtract(&sqrt_two).unwrap().equals(&zero).unwrap());
        assert!(sqrt_two.divide(&sqrt_two).unwrap().equals(&one).unwrap());
        assert!(
            sqrt_two
                .negate()
                .unwrap()
                .equals(&sqrt_two_roots[0])
                .unwrap()
        );

        let rational_scale = sqrt_two
            .scale_rational(&BigRational::new(BigInt::from(3), BigInt::from(2)))
            .unwrap();
        let expected = roots(Expr::add([
            Expr::mul([Expr::integer(4), pow(x(), 2)]),
            Expr::integer(-18),
        ]))[1]
            .clone();
        assert!(rational_scale.equals(&expected).unwrap());

        assert_eq!(
            sqrt_two.divide(&zero).unwrap_err(),
            RealAlgebraicError::DivisionByZero,
        );
    }

    #[test]
    fn division_saturates_zero_roots_from_reducible_defining_polynomials() {
        let reducible = roots(Expr::mul([x(), Expr::add([x(), Expr::integer(-1)])]));
        let one_root = reducible[1].clone();
        let quotient = one_root.divide(&one_root).unwrap();
        let one = RealAlgebraic::from_rational(BigRational::one()).unwrap();
        assert!(quotient.equals(&one).unwrap());
    }

    #[test]
    fn combines_roots_from_different_defining_polynomials_exactly() {
        let sqrt_two = roots(Expr::add([pow(x(), 2), Expr::integer(-2)]))[1].clone();
        let sqrt_three = roots(Expr::add([pow(x(), 2), Expr::integer(-3)]))[1].clone();
        let sum = sqrt_two.add(&sqrt_three).unwrap();
        let sum_roots = roots(Expr::add([
            pow(x(), 4),
            Expr::mul([Expr::integer(-10), pow(x(), 2)]),
            Expr::integer(1),
        ]));
        assert!(sum.equals(&sum_roots[3]).unwrap());

        let difference = sqrt_three.subtract(&sqrt_two).unwrap();
        assert!(difference.equals(&sum_roots[2]).unwrap());

        let product = sqrt_two.multiply(&sqrt_three).unwrap();
        let sqrt_six = roots(Expr::add([pow(x(), 2), Expr::integer(-6)]))[1].clone();
        assert!(product.equals(&sqrt_six).unwrap());

        let quotient = sqrt_two.divide(&sqrt_three).unwrap();
        let sqrt_two_thirds = roots(Expr::add([
            Expr::mul([Expr::integer(3), pow(x(), 2)]),
            Expr::integer(-2),
        ]))[1]
            .clone();
        assert!(quotient.equals(&sqrt_two_thirds).unwrap());
    }

    #[test]
    fn rational_powers_and_nth_roots_are_exact_and_domain_checked() {
        let limits = RealAlgebraicLimits::default();
        let two = RealAlgebraic::from_rational(BigRational::from_integer(2.into())).unwrap();
        let sqrt_two = two.nth_root_with_limits(2, limits).unwrap().unwrap();
        let expected_sqrt_two = roots(Expr::add([pow(x(), 2), Expr::integer(-2)]))[1].clone();
        assert!(sqrt_two.equals(&expected_sqrt_two).unwrap());
        assert!(!sqrt_two.is_integer_with_limits(limits).unwrap());

        let one = RealAlgebraic::from_rational(BigRational::one()).unwrap();
        let one_plus_sqrt_two = one.add(&sqrt_two).unwrap();
        let three_halves = BigRational::new(3.into(), 2.into());
        let powered = one_plus_sqrt_two
            .rational_power_with_limits(&three_halves, limits)
            .unwrap()
            .unwrap();
        let squared = powered.pow_integer_with_limits(2, limits).unwrap();
        let cubed = one_plus_sqrt_two
            .pow_integer_with_limits(3, limits)
            .unwrap();
        assert!(squared.equals(&cubed).unwrap());
        assert_eq!(
            powered
                .compare_rational_with_limits(&BigRational::zero(), limits)
                .unwrap(),
            Ordering::Greater
        );

        let neg_eight =
            RealAlgebraic::from_rational(BigRational::from_integer((-8).into())).unwrap();
        let cube_root = neg_eight.nth_root_with_limits(3, limits).unwrap().unwrap();
        assert_eq!(
            cube_root
                .compare_rational_with_limits(&BigRational::from_integer((-2).into()), limits)
                .unwrap(),
            Ordering::Equal
        );
        assert!(cube_root.is_integer_with_limits(limits).unwrap());
        assert!(neg_eight.nth_root_with_limits(2, limits).unwrap().is_none());
    }
}
