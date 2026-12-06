//! Exact indefinite integration for rational functions over Q.

use std::time::Duration;

use num_bigint::BigInt;
use num_rational::BigRational;
use thiserror::Error;

use crate::math::{RationalFunctionError, RationalFunctionMatrixError, RealAlgebraicError};
use crate::{DomainCondition, Expr, Polynomial, RationalFunction, Symbol};

mod construction;
mod dense_poly;
mod partial_fractions;
mod pipeline;
mod quadratic;

use self::construction::{
    derivative_polynomial, differentiate_rational_function, polynomial_has_positive_degree,
};
use self::dense_poly::*;
use self::quadratic::{AlgebraicQuadraticPair, QuadraticPower, inverse_quadratic_radius_expr};

pub use self::pipeline::integrate_rational_with_limits_and_timings;

#[cfg(test)]
use self::partial_fractions::factor_rational_linear_denominator;
#[cfg(test)]
use self::quadratic::recognize_quadratic_power;
#[cfg(test)]
use num_traits::{One, Signed, Zero};

/// Largest input polynomial degree accepted by this backend.
pub const MAX_RATIONAL_INTEGRATION_DEGREE: usize = 256;
/// Largest partial-fraction coefficient system accepted by this backend.
pub const MAX_RATIONAL_PARTIAL_FRACTION_DIMENSION: usize = 66;
/// Largest numerator or denominator bit length accepted for exact coefficients.
pub const MAX_RATIONAL_INTEGRATION_COEFFICIENT_BITS: u64 = 16_384;

/// Elapsed wall-clock time spent in each integration stage.
///
/// The measurements are diagnostic rather than a stable performance
/// contract. Stages that do not apply to a particular input remain zero.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RationalIntegrationTimings {
    /// Input conversion, polynomial division, and logarithmic-derivative check.
    pub denominator_processing: Duration,
    /// Exact real-root isolation and rational-root reconstruction.
    pub factor_extraction: Duration,
    /// Construction of the exact partial-fraction coefficient system.
    pub partial_fraction_setup: Duration,
    /// Exact solve of the partial-fraction coefficient system.
    pub coefficient_solving: Duration,
    /// Polynomial and pole-term antiderivative construction.
    pub antiderivative_construction: Duration,
    /// Exact rational-function derivative certificate evaluation.
    pub derivative_certification: Duration,
}

/// Finite work limits for exact rational integration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RationalIntegrationLimits {
    /// Maximum degree of input numerator and denominator polynomials.
    pub max_degree: usize,
    /// Maximum size of the exact partial-fraction system.
    pub max_partial_fraction_dimension: usize,
    /// Maximum root-interval refinements per isolated real root.
    pub max_root_refinements: usize,
    /// Maximum numerator or denominator bit length of rational intermediates.
    pub max_coefficient_bits: u64,
}

impl Default for RationalIntegrationLimits {
    fn default() -> Self {
        Self {
            max_degree: MAX_RATIONAL_INTEGRATION_DEGREE,
            max_partial_fraction_dimension: MAX_RATIONAL_PARTIAL_FRACTION_DIMENSION,
            max_root_refinements: 4_096,
            max_coefficient_bits: MAX_RATIONAL_INTEGRATION_COEFFICIENT_BITS,
        }
    }
}

/// Resource whose explicit limit stopped integration.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum IntegrationResource {
    /// Input or intermediate polynomial degree.
    #[error("polynomial degree")]
    Degree,
    /// Rational coefficient numerator or denominator bits.
    #[error("coefficient bit length")]
    CoefficientBits,
    /// Partial-fraction linear-system dimension.
    #[error("partial-fraction dimension")]
    PartialFractionDimension,
    /// Rational-root interval refinement count.
    #[error("root refinements")]
    RootRefinements,
    /// Work inside exact real-root isolation.
    #[error("root-isolation work")]
    RootIsolationWork,
}

/// Errors from rational integration and exact certificate checking.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum IntegrationError {
    /// The function uses a symbol other than the requested integration variable.
    #[error("rational function is not univariate in {requested}; it also uses {found}")]
    VariableMismatch { requested: String, found: String },
    /// An internal polynomial representation is not univariate.
    #[error("rational integration requires univariate polynomials")]
    NotUnivariate,
    /// The denominator is outside the supported rational-linear, quadratic, or
    /// bounded conjugate-positive-quadratic classes.
    #[error(
        "rational integration supports denominators split over Q, powers <= 33 of one monic irreducible quadratic with positive rational squared radius, constant proper parts over products of two distinct positive even monic quadratics, and a constant-residue conjugate positive-quadratic quartic over a bounded quadratic real extension; recognized logarithmic derivatives are also supported"
    )]
    UnsupportedDenominator,
    /// A finite exact-work bound was reached.
    #[error("rational integration exceeded the {resource} limit ({limit})")]
    ResourceLimit {
        /// Resource which reached its bound.
        resource: IntegrationResource,
        /// Configured limit.
        limit: u64,
    },
    /// Caller-supplied bounds exceed supported maxima or are invalid.
    #[error("invalid rational-integration limits")]
    InvalidLimits,
    /// The exact coefficient system was singular or inconsistent.
    #[error("partial-fraction system was singular or inconsistent")]
    PartialFractionFailure,
    /// An internal exact polynomial division was not exact.
    #[error("exact polynomial division failed")]
    PolynomialDivisionFailure,
    /// An internal polynomial division received a zero divisor.
    #[error("polynomial division by zero")]
    PolynomialDivisionByZero,
    /// The derivative of a represented integral did not match the input exactly.
    #[error("exact derivative certificate does not equal the input function")]
    CertificateMismatch,
    /// An exact rational-function operation failed.
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    /// An exact matrix operation failed.
    #[error(transparent)]
    Matrix(#[from] RationalFunctionMatrixError),
    /// Root isolation failed for a non-resource reason.
    #[error(transparent)]
    RealAlgebraic(RealAlgebraicError),
}

/// A rational coefficient multiplying log|p(x)|.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LogAbsTerm {
    coefficient: BigRational,
    argument: Polynomial,
    positive_argument: bool,
}

impl LogAbsTerm {
    /// Exact rational multiplier before division by the radius.
    pub fn coefficient(&self) -> &BigRational {
        &self.coefficient
    }

    /// Polynomial argument of the log-absolute term.
    pub fn argument(&self) -> &Polynomial {
        &self.argument
    }
}

/// A rational coefficient multiplying a real principal ArcTan term.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArcTanTerm {
    /// Exact multiplier of the ArcTan term, including the inverse radius.
    coefficient: Expr,
    /// Rational numerator of the multiplier divided by the radius.
    rational_scale: BigRational,
    centered_variable: Polynomial,
    radius: Expr,
    radius_squared: BigRational,
    quadratic: Polynomial,
}

impl ArcTanTerm {
    /// Exact multiplier of the ArcTan term.
    pub fn coefficient(&self) -> &Expr {
        &self.coefficient
    }

    /// The affine polynomial x + h in ArcTan((x + h) / r).
    pub fn centered_variable(&self) -> &Polynomial {
        &self.centered_variable
    }

    /// The exact positive radius, rational or represented as a rational power.
    pub fn radius(&self) -> &Expr {
        &self.radius
    }

    /// The rational square of the radius.
    pub fn radius_squared(&self) -> &BigRational {
        &self.radius_squared
    }
}

/// Exact real antiderivative represented by rational, log-absolute, and ArcTan terms.
///
/// Domain requirements are explicit polynomials required to be nonzero after
/// applying any exact positivity evidence. This API accepts an algebraic
/// RationalFunction, not source Expr; source holes erased by RationalFunction
/// cancellation cannot be reconstructed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RationalIntegral {
    variable: Symbol,
    rational_part: Box<RationalFunction>,
    logarithmic_terms: Vec<LogAbsTerm>,
    arctangent_terms: Vec<ArcTanTerm>,
    domain_requirements: Vec<Polynomial>,
    positive_quadratic: Option<Box<QuadraticPower>>,
    algebraic_quadratic_pair: Option<AlgebraicQuadraticPair>,
}

impl RationalIntegral {
    /// Rational-function part of the antiderivative.
    pub fn rational_part(&self) -> &RationalFunction {
        self.rational_part.as_ref()
    }

    /// Exact coefficients and arguments of log-absolute terms.
    pub fn logarithmic_terms(&self) -> &[LogAbsTerm] {
        &self.logarithmic_terms
    }

    /// Exact coefficients and affine arguments of real principal ArcTan terms.
    pub fn arctangent_terms(&self) -> &[ArcTanTerm] {
        &self.arctangent_terms
    }

    /// Polynomials that must be nonzero on the represented real domain.
    pub fn domain_requirements(&self) -> &[Polynomial] {
        &self.domain_requirements
    }

    /// Converts the rational, log-absolute, and ArcTan terms to an expression.
    ///
    /// The returned expression retains the rational denominator and explicit
    /// logarithm-argument restrictions. Recognized positive quadratics use
    /// log-absolute terms without an unnecessary nonzero requirement. Source
    /// Expr conditions are not available here; callers that integrated an Expr
    /// must merge those conditions separately. ArcTan uses its real principal
    /// branch, and this representation has no separate component metadata.
    ///
    /// # Errors
    /// Returns a RationalFunctionError if converting the rational part fails.
    pub fn to_expr(&self) -> Result<Expr, RationalFunctionError> {
        let mut terms =
            Vec::with_capacity(self.logarithmic_terms.len() + self.arctangent_terms.len() + 1);
        terms.push(self.rational_part.to_expr()?);
        for term in &self.logarithmic_terms {
            let coefficient = Expr::from_normalized_rational(term.coefficient.clone());
            let argument = term.argument.to_expr();
            let logarithm = if term.positive_argument {
                // The quadratic path carries exact positivity evidence, so no
                // redundant nonzero guard is needed for log|Q|.
                Expr::apply("log_abs", [argument])
            } else {
                Expr::log_abs(argument)
            };
            terms.push(Expr::mul([coefficient, logarithm]));
        }
        for term in &self.arctangent_terms {
            let inverse_radius = inverse_quadratic_radius_expr(&term.radius_squared)?;
            let argument = Expr::mul([inverse_radius, term.centered_variable.to_expr()]);
            terms.push(Expr::mul([
                term.coefficient.clone(),
                Expr::arctan(argument),
            ]));
        }
        if let Some(pair) = &self.algebraic_quadratic_pair {
            terms.push(pair.to_expr(&self.variable)?);
        }

        let expression = Expr::add(terms);
        let requirements = self
            .domain_requirements
            .iter()
            .map(|polynomial| DomainCondition::NonZero(polynomial.to_expr()));
        Ok(expression.with_conditions(requirements))
    }

    /// Returns the exact rational function obtained by differentiating this representation.
    pub fn derivative(&self) -> Result<RationalFunction, IntegrationError> {
        if let Some(evidence) = &self.positive_quadratic
            && let Some(derivative) = self.differentiate_positive_quadratic(evidence)?
        {
            return Ok(derivative);
        }
        let mut result = differentiate_rational_function(&self.rational_part, &self.variable)?;
        for term in &self.logarithmic_terms {
            let derivative = derivative_polynomial(&term.argument, &self.variable)?;
            let logarithmic_derivative = RationalFunction::new(derivative, term.argument.clone())?;
            let scaled = logarithmic_derivative
                .mul(&RationalFunction::from_rational(term.coefficient.clone()))?;
            result = result.add(&scaled)?;
        }
        for term in &self.arctangent_terms {
            let numerator = polynomial_from_dense(
                &UniPoly::new(vec![term.rational_scale.clone()]),
                &self.variable,
            );
            result = result.add(&RationalFunction::new(numerator, term.quadratic.clone())?)?;
        }
        if let Some(pair) = &self.algebraic_quadratic_pair {
            result = result.add(&pair.derivative(&self.variable)?)?;
        }
        Ok(result)
    }

    fn differentiate_positive_quadratic(
        &self,
        evidence: &QuadraticPower,
    ) -> Result<Option<RationalFunction>, IntegrationError> {
        if !evidence.is_valid_shape() {
            return Ok(None);
        }
        let rational_denominator = dense_from_polynomial(
            self.rational_part.denominator(),
            &self.variable,
            RationalIntegrationLimits::default(),
        )?;
        let mut q_power = UniPoly::one();
        let mut rational_power = None;
        for power in 0..evidence.exponent {
            if q_power == rational_denominator {
                rational_power = Some(power);
                break;
            }
            q_power = q_power.mul(&evidence.quadratic)?;
        }
        if rational_power.is_none() && q_power == rational_denominator {
            rational_power = Some(evidence.exponent);
        }
        let Some(rational_power) = rational_power.filter(|power| *power < evidence.exponent) else {
            return Ok(None);
        };

        let rational_numerator = dense_from_polynomial(
            self.rational_part.numerator(),
            &self.variable,
            RationalIntegrationLimits::default(),
        )?;
        let q_derivative = evidence.quadratic.derivative();
        let (mut derivative_numerator, denominator_exponent) = if rational_power == 0 {
            (rational_numerator.derivative().mul(&evidence.quadratic)?, 1)
        } else {
            let power = BigRational::from_integer(BigInt::from(rational_power));
            let numerator = rational_numerator
                .derivative()
                .mul(&evidence.quadratic)?
                .sub(&rational_numerator.scale(&power).mul(&q_derivative)?);
            (numerator, rational_power + 1)
        };
        let common_multiplier = evidence.quadratic.pow(denominator_exponent - 1)?;
        let quadratic_polynomial = polynomial_from_dense(&evidence.quadratic, &self.variable);
        let centered_polynomial =
            polynomial_from_dense(&evidence.centered_variable, &self.variable);
        for term in &self.logarithmic_terms {
            if !term.positive_argument || term.argument != quadratic_polynomial {
                return Ok(None);
            }
            let logarithmic_numerator = q_derivative
                .scale(&term.coefficient)
                .mul(&common_multiplier)?;
            derivative_numerator = derivative_numerator.add(&logarithmic_numerator);
        }
        for term in &self.arctangent_terms {
            if term.quadratic != quadratic_polynomial
                || term.centered_variable != centered_polynomial
                || term.radius_squared != evidence.radius_squared
            {
                return Ok(None);
            }
            let tangent_numerator = common_multiplier.scale(&term.rational_scale);
            derivative_numerator = derivative_numerator.add(&tangent_numerator);
        }
        let derivative_denominator = evidence.quadratic.pow(denominator_exponent)?;
        check_dense_coefficients(&derivative_numerator, RationalIntegrationLimits::default())?;
        check_dense_coefficients(
            &derivative_denominator,
            RationalIntegrationLimits::default(),
        )?;
        Ok(Some(rational_function_from_dense(
            &derivative_numerator,
            &derivative_denominator,
            &self.variable,
        )?))
    }

    /// Verifies the algebraic derivative identity and the separately stored domain requirements.
    pub fn verify_derivative(&self, function: &RationalFunction) -> Result<(), IntegrationError> {
        if polynomial_has_positive_degree(function.denominator())
            && !self.domain_requirements.contains(function.denominator())
            && !self.positive_quadratic.as_ref().is_some_and(|evidence| {
                evidence.proves_denominator(function.denominator(), &self.variable)
            })
            && !self
                .algebraic_quadratic_pair
                .as_ref()
                .is_some_and(|evidence| {
                    evidence.proves_denominator(function.denominator(), &self.variable)
                })
        {
            return Err(IntegrationError::CertificateMismatch);
        }
        for term in &self.logarithmic_terms {
            if polynomial_has_positive_degree(&term.argument)
                && !self.domain_requirements.contains(&term.argument)
                && !(term.positive_argument
                    && self.positive_quadratic.as_ref().is_some_and(|evidence| {
                        polynomial_from_dense(&evidence.quadratic, &self.variable) == term.argument
                    }))
            {
                return Err(IntegrationError::CertificateMismatch);
            }
        }
        if self.derivative()? == *function {
            Ok(())
        } else {
            Err(IntegrationError::CertificateMismatch)
        }
    }
}

/// Integrates a univariate rational function using default exact-work limits.
pub fn integrate_rational(
    function: &RationalFunction,
    variable: &Symbol,
) -> Result<RationalIntegral, IntegrationError> {
    integrate_rational_with_limits(function, variable, RationalIntegrationLimits::default())
}

/// Integrates a univariate rational function using caller-selected exact-work limits.
///
/// Polynomial division handles the polynomial part. Rationally split denominators
/// use an exact partial-fraction solve; powers through 33 of a monic irreducible
/// quadratic with a positive rational squared radius use exact quotient/remainder
/// extraction and real log-absolute/ArcTan terms. Before factoring, c*Q'/Q is
/// recognized directly, including nonsplit Q.
pub fn integrate_rational_with_limits(
    function: &RationalFunction,
    variable: &Symbol,
    limits: RationalIntegrationLimits,
) -> Result<RationalIntegral, IntegrationError> {
    integrate_rational_with_limits_and_timings(function, variable, limits)
        .map(|(integral, _)| integral)
}

/// Integrates with default limits and returns per-stage elapsed times.
pub fn integrate_rational_with_timings(
    function: &RationalFunction,
    variable: &Symbol,
) -> Result<(RationalIntegral, RationalIntegrationTimings), IntegrationError> {
    integrate_rational_with_limits_and_timings(
        function,
        variable,
        RationalIntegrationLimits::default(),
    )
}

#[cfg(test)]
mod tests;
