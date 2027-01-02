//! Exact real algebraic values identified by polynomial-root certificates.

use std::{cmp::Ordering, fmt};

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{
    UniPolynomial,
    rational::univariate_prs::{self as prs, IntUniPoly, PrsMeter},
};
use thiserror::Error;

use crate::math::{GroebnerBasisError, GroebnerLimits};
use crate::{Polynomial, Symbol};

use arithmetic::{
    BinaryOperation, arithmetic_eliminant, arithmetic_interval, exact_rational_value,
    is_integer_value, nth_root_value, pow_integer_value, rational_power, rational_power_value,
};
use isolation::{RootRefiner, roots_in_interval};
use univariate::AlgebraicContext;

pub mod certified_real_algebraic;

mod arithmetic;
mod isolation;
mod polynomial_roots;
mod univariate;

pub use polynomial_roots::AlgebraicPolynomialRootError;
pub(crate) use polynomial_roots::extension_for_real;
pub(super) use polynomial_roots::specialize_and_isolate;

pub(super) const UNBOUNDED_GROEBNER: GroebnerLimits = GroebnerLimits {
    max_generators: usize::MAX,
    max_variables: usize::MAX,
    max_critical_pairs: usize::MAX,
    max_reduction_steps: usize::MAX,
    max_terms_per_polynomial: usize::MAX,
    max_total_basis_terms: usize::MAX,
    max_matrix_terms: usize::MAX,
    max_coefficient_bits: u64::MAX,
};

/// Optional work limits for real-algebraic root isolation and exact operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RealAlgebraicLimits {
    /// Maximum degree of a dense univariate polynomial used internally.
    pub max_degree: usize,
    /// Maximum bit length of integer coefficients or rational numerators and denominators.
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
        Self::unbounded()
    }
}

impl RealAlgebraicLimits {
    /// Removes work limits, including those of nested solvers. Cancellation still applies.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_degree: usize::MAX,
            max_coefficient_bits: u64::MAX,
            max_polynomial_steps: usize::MAX,
            max_root_intervals: usize::MAX,
            max_refinements: usize::MAX,
            groebner: UNBOUNDED_GROEBNER,
        }
    }

    #[must_use]
    pub const fn with_max_degree(mut self, value: usize) -> Self {
        self.max_degree = value;
        self
    }

    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, value: u64) -> Self {
        self.max_coefficient_bits = value;
        self
    }

    #[must_use]
    pub const fn with_max_polynomial_steps(mut self, value: usize) -> Self {
        self.max_polynomial_steps = value;
        self
    }

    #[must_use]
    pub const fn with_max_root_intervals(mut self, value: usize) -> Self {
        self.max_root_intervals = value;
        self
    }

    #[must_use]
    pub const fn with_max_refinements(mut self, value: usize) -> Self {
        self.max_refinements = value;
        self
    }

    #[must_use]
    pub const fn with_groebner(mut self, value: GroebnerLimits) -> Self {
        self.groebner = value;
        self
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
    /// The active cancellation scope was interrupted or timed out.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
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
    pub(crate) fn from_isolating_interval(
        polynomial: Polynomial,
        lower: BigRational,
        upper: BigRational,
    ) -> Result<Self, RealAlgebraicError> {
        let root = Self {
            polynomial,
            interval: RationalInterval::new(lower, upper)?,
        };
        root.verify_certificate()?;
        Ok(root)
    }

    /// Embeds a rational number using its linear defining polynomial.
    pub fn from_rational(value: BigRational) -> Result<Self, RealAlgebraicError> {
        Self::from_rational_with_limits(value, RealAlgebraicLimits::default())
    }

    /// Embeds a rational number using caller-selected finite work limits.
    pub fn from_rational_with_limits(
        value: BigRational,
        limits: RealAlgebraicLimits,
    ) -> Result<Self, RealAlgebraicError> {
        crate::check_cancelled()?;
        let context = AlgebraicContext::new(limits);
        context.check_rational(&value)?;
        let polynomial = UniPolynomial::from_coefficients([-value.clone(), BigRational::one()]);
        context.check_polynomial(&polynomial)?;
        let interval = RationalInterval::new(
            value.clone() - BigRational::one(),
            value + BigRational::one(),
        )?;
        context.check_interval(&interval)?;
        let result = Self {
            polynomial: polynomial.to_polynomial(&Symbol::new("x")),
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
        let polynomial = context.dense(&self.polynomial)?;
        if polynomial.degree().is_none_or(|degree| degree == 0) {
            return Err(RealAlgebraicError::InvalidIsolatingInterval);
        }
        context.check_interval(&self.interval)?;
        let polynomial = context.integer(&polynomial)?;
        if roots_in_interval(
            polynomial,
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
        let polynomial = context.dense(&self.polynomial)?;
        let refiner = RootRefiner::new(&polynomial, &self.interval, &mut context)?;
        refiner.bisect(&mut self.interval, &mut context)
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
        crate::check_cancelled()?;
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
        let left = context.dense(&self.polynomial)?;
        let right = context.dense(&other.polynomial)?;
        let left = context.integer(&left)?;
        let right = context.integer(&right)?;
        let gcd = prs::primitive_gcd_with_meter(&left, &right, &mut context)?;
        // A divisor of a square-free defining polynomial is square-free.
        if gcd.degree() == Some(0) {
            return Ok(false);
        }
        Ok(roots_in_interval(gcd, &lower, &upper, &mut context)? > 0)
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
        let left_polynomial = context.dense(&self.polynomial)?;
        let right_polynomial = context.dense(&other.polynomial)?;
        let left_refiner = RootRefiner::new(&left_polynomial, &self.interval, &mut context)?;
        let right_refiner = RootRefiner::new(&right_polynomial, &other.interval, &mut context)?;
        let mut left = self.interval.clone();
        let mut right = other.interval.clone();
        loop {
            if left.upper <= right.lower {
                return Ok(Ordering::Less);
            }
            if right.upper <= left.lower {
                return Ok(Ordering::Greater);
            }
            let left_width = &left.upper - &left.lower;
            let right_width = &right.upper - &right.lower;
            if left_width >= right_width {
                left_refiner.bisect(&mut left, &mut context)?;
            } else {
                right_refiner.bisect(&mut right, &mut context)?;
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
        crate::check_cancelled()?;
        if scalar.is_zero() {
            return Self::from_rational_with_limits(BigRational::zero(), limits);
        }
        if scalar.is_one() {
            return Ok(self.clone());
        }
        let mut context = AlgebraicContext::new(limits);
        context.check_rational(scalar)?;
        let polynomial = context.dense(&self.polynomial)?;
        let degree = polynomial
            .degree()
            .ok_or(RealAlgebraicError::InvalidIsolatingInterval)?;
        let mut coefficients = Vec::with_capacity(polynomial.coefficients().len());
        for (power, coefficient) in polynomial.coefficients().iter().enumerate() {
            context.bump_polynomial_step()?;
            let factor = rational_power(scalar, degree - power, &mut context)?;
            let transformed = coefficient * factor;
            context.check_rational(&transformed)?;
            coefficients.push(transformed);
        }
        // Nonzero scaling preserves the monic square-free certificate.
        let transformed = UniPolynomial::from_coefficients(coefficients);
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
            polynomial: transformed.to_polynomial(&variable),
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
        crate::check_cancelled()?;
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
        let left_polynomial = context.dense(&self.polynomial)?;
        let right_polynomial = context.dense(&other.polynomial)?;
        let result_polynomial = arithmetic_eliminant(
            &left_polynomial,
            &right_polynomial,
            operation,
            limits.groebner,
        )?;
        let result_polynomial = context.dense(&result_polynomial)?;
        let candidates =
            real_roots_with_limits(&result_polynomial.to_polynomial(&Symbol::new("z")), limits)?;
        if candidates.is_empty() {
            return Err(RealAlgebraicError::InvariantViolation(
                "arithmetic eliminant has no real root for the selected operands",
            ));
        }

        let left_refiner = RootRefiner::new(&left_polynomial, &self.interval, &mut context)?;
        let right_refiner = RootRefiner::new(&right_polynomial, &other.interval, &mut context)?;
        let mut left_interval = self.interval.clone();
        let mut right_interval = other.interval.clone();
        loop {
            if operation == BinaryOperation::Divide
                && right_interval.lower <= BigRational::zero()
                && BigRational::zero() <= right_interval.upper
            {
                right_refiner.bisect(&mut right_interval, &mut context)?;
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
                left_refiner.bisect(&mut left_interval, &mut context)?;
            } else {
                right_refiner.bisect(&mut right_interval, &mut context)?;
            }
        }
    }

    fn compare_rational(
        &self,
        value: &BigRational,
        context: &mut AlgebraicContext,
    ) -> Result<Ordering, RealAlgebraicError> {
        crate::check_cancelled()?;
        if value <= &self.interval.lower {
            return Ok(Ordering::Greater);
        }
        if value >= &self.interval.upper {
            return Ok(Ordering::Less);
        }
        let polynomial = context.dense(&self.polynomial)?;
        let integer = context.integer(&polynomial)?;
        let probe = integer.eval_sign_at_rational_with_meter(value, context)?;
        if probe == num_bigint::Sign::NoSign {
            return Ok(Ordering::Equal);
        }
        let lower = integer.eval_sign_at_rational_with_meter(&self.interval.lower, context)?;
        Ok(if probe == lower {
            Ordering::Greater
        } else {
            Ordering::Less
        })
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
    let mut context = AlgebraicContext::new(limits);
    Ok(isolate(polynomial, &mut context)?.0)
}

/// Isolates the distinct real roots in ascending order, with each root’s
/// multiplicity in the original nonzero rational polynomial.
pub fn real_roots_with_multiplicities(
    polynomial: &Polynomial,
) -> Result<Vec<(RealAlgebraic, u32)>, RealAlgebraicError> {
    real_roots_with_multiplicities_with_limits(polynomial, RealAlgebraicLimits::default())
}

/// Isolates roots in ascending order, sharing the selected budget across
/// isolation and multiplicity certification.
pub fn real_roots_with_multiplicities_with_limits(
    polynomial: &Polynomial,
    limits: RealAlgebraicLimits,
) -> Result<Vec<(RealAlgebraic, u32)>, RealAlgebraicError> {
    let mut context = AlgebraicContext::new(limits);
    let (roots, repeated) = isolate(polynomial, &mut context)?;
    let mut result: Vec<_> = roots.into_iter().map(|root| (root, 1u32)).collect();
    let Some(repeated) = repeated else {
        return Ok(result);
    };

    // gcd(P,P′) contains each repeated factor one fewer time. Its Yun
    // layers are disjoint, and each strict bracket contains at most one root.
    for (layer, power) in prs::square_free_decomposition_with_meter(&repeated, &mut context)? {
        for (root, multiplicity) in &mut result {
            if layer.eval_sign_at_rational_with_meter(&root.interval.lower, &mut context)?
                != layer.eval_sign_at_rational_with_meter(&root.interval.upper, &mut context)?
            {
                *multiplicity =
                    power
                        .checked_add(1)
                        .ok_or(RealAlgebraicError::InvariantViolation(
                            "root multiplicity exceeds the input degree",
                        ))?;
            }
        }
    }
    Ok(result)
}

fn isolate(
    polynomial: &Polynomial,
    context: &mut AlgebraicContext,
) -> Result<(Vec<RealAlgebraic>, Option<IntUniPoly>), RealAlgebraicError> {
    let input = context.dense(polynomial)?;
    match input.degree() {
        None => return Err(RealAlgebraicError::ZeroPolynomial),
        Some(0) => return Ok((Vec::new(), None)),
        _ => {}
    }
    let isolation = isolation::isolate(context.integer(&input)?, context)?;
    let intervals = isolation.intervals;
    if intervals.is_empty() {
        return Ok((Vec::new(), None));
    }
    context.step(isolation.distinct.coefficients().len())?;
    let defining = isolation
        .distinct
        .to_monic()
        .to_polynomial(&polynomial.variables()[0]);
    let mut roots = Vec::with_capacity(intervals.len());
    for interval in intervals {
        crate::check_cancelled()?;
        roots.push(RealAlgebraic {
            polynomial: defining.clone(),
            interval,
        });
    }
    Ok((roots, isolation.repeated))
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
    fn dense_rational_isolation_and_refinement_stay_within_explicit_budgets() {
        use certified_real_algebraic::refine_real_algebraic_to_width;

        // Positive quadratics add coefficient height without changing the four
        // known roots. Unnormalized rational remainders exhaust the bit budget.
        let numerators = [-11_000, -5_900, 1_300, 1_500];
        let limits = RealAlgebraicLimits::default()
            .with_max_coefficient_bits(16_384)
            .with_max_polynomial_steps(20_000);
        let width = BigRational::new(1.into(), BigInt::one() << 256usize);
        for degree in [8, 16, 24, 32] {
            let linear = numerators.map(|n| x() - rational(n, 101));
            let positive = (1..=degree / 2 - 2)
                .map(|i| pow(x(), 2) + rational(2 * i - 1, i * i) * x() + rational(17, i));
            let input = polynomial(Expr::mul(linear.into_iter().chain(positive)));
            let mut roots =
                real_roots_with_limits(&input, limits.with_max_refinements(16)).unwrap();
            assert_eq!(roots.len(), numerators.len());
            for (root, numerator) in roots.iter_mut().zip(numerators) {
                let value = BigRational::new(numerator.into(), 101.into());
                assert!(root.interval.contains(&value));
                refine_real_algebraic_to_width(root, &width, limits).unwrap();
                assert!(root.interval.contains(&value));
                assert!(&root.interval.upper - &root.interval.lower <= width);
            }
            roots[0].verify_certificate_with_limits(limits).unwrap();
        }
    }

    #[test]
    fn repeated_factors_and_midpoint_roots_have_strict_ordered_certificates() {
        let input = polynomial(Expr::mul([
            Expr::integer(-7),
            pow(x() + Expr::integer(1), 3),
            x(),
            pow(x() - rational(1, 3), 2),
            pow(pow(x(), 2) + Expr::integer(2), 4),
        ]));
        let limits = RealAlgebraicLimits::unbounded().with_max_root_intervals(2);
        assert!(matches!(
            real_roots_with_multiplicities_with_limits(&input, limits),
            Err(RealAlgebraicError::ResourceLimit {
                resource: RealAlgebraicResource::RootIntervals,
                limit: 2
            })
        ));
        let roots = real_roots_with_multiplicities(&input).unwrap();
        assert_eq!(roots.len(), 3);
        for ((root, multiplicity), (n, d, expected)) in
            roots.iter().zip([(-1, 1, 3), (0, 1, 1), (1, 3, 2)])
        {
            assert_eq!(*multiplicity, expected);
            assert!(
                root.interval
                    .contains(&BigRational::new(n.into(), d.into()))
            );
            root.verify_certificate().unwrap();
        }
        for pair in roots.windows(2) {
            assert!(pair[0].0.interval.upper <= pair[1].0.interval.lower);
        }
        let mut invalid = roots[1].0.clone();
        invalid.interval.lower = BigRational::zero();
        assert_eq!(
            invalid.verify_certificate(),
            Err(RealAlgebraicError::InvalidIsolatingInterval)
        );
    }

    #[test]
    fn coefficient_height_is_unbounded_by_default_but_explicit_limits_are_exact() {
        let input = polynomial(
            Expr::integer(BigInt::one() << 65_536usize) * (pow(x(), 2) - Expr::integer(2)),
        );
        assert_eq!(real_roots(&input).unwrap().len(), 2);
        let limits = RealAlgebraicLimits::default();
        for (budget, resource, limit) in [
            (
                limits.with_max_coefficient_bits(65_536),
                RealAlgebraicResource::CoefficientBits,
                65_536,
            ),
            (
                limits.with_max_polynomial_steps(0),
                RealAlgebraicResource::PolynomialSteps,
                0,
            ),
            (
                limits.with_max_refinements(0),
                RealAlgebraicResource::Refinements,
                0,
            ),
        ] {
            assert_eq!(
                real_roots_with_limits(&input, budget).unwrap_err(),
                RealAlgebraicError::ResourceLimit { resource, limit }
            );
        }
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

    #[test]
    fn isolation_accepts_high_degrees_and_respects_the_selected_budget() {
        let input = polynomial(pow(x(), 257));
        const UNBOUNDED: RealAlgebraicLimits = RealAlgebraicLimits::unbounded();
        for limits in [RealAlgebraicLimits::default(), UNBOUNDED] {
            let roots = real_roots_with_limits(&input, limits).unwrap();
            assert_eq!(roots.len(), 1);
            assert!(roots[0].is_zero());
        }
        assert!(matches!(
            real_roots_with_limits(&input, UNBOUNDED.with_max_degree(128)),
            Err(RealAlgebraicError::ResourceLimit {
                resource: RealAlgebraicResource::Degree,
                limit: 128
            })
        ));
        assert!(matches!(
            real_roots_with_limits(&input, UNBOUNDED.with_max_root_intervals(0)),
            Err(RealAlgebraicError::ResourceLimit {
                resource: RealAlgebraicResource::RootIntervals,
                limit: 0
            })
        ));
    }

    #[test]
    fn isolation_and_refinement_propagate_cancellation_without_mutation() {
        let input = polynomial(pow(x(), 2) - Expr::integer(2));
        let mut root = real_roots(&input).unwrap().pop().unwrap();
        let original = root.isolating_interval().clone();
        let token = crate::CancellationToken::new();
        token.cancel();
        crate::with_cancellation(&token, || {
            assert_eq!(
                real_roots_with_limits(&input, RealAlgebraicLimits::unbounded()).unwrap_err(),
                RealAlgebraicError::Cancelled(crate::Cancelled::requested())
            );
            assert!(matches!(
                root.refine(),
                Err(RealAlgebraicError::Cancelled(_))
            ));
        });
        assert_eq!(root.isolating_interval(), &original);
    }
}
