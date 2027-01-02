//! Exact indefinite integration for rational functions over Q.

use std::time::Duration;

use num_bigint::BigInt;
use num_rational::BigRational;
use thiserror::Error;

use crate::math::{PolynomialConversionError, RationalFunctionError, RealAlgebraicError};
use crate::{
    DomainCondition, Expr, Polynomial, PolynomialError, RationalFunction, Symbol, UniPolynomial,
};

mod construction;
mod hermite;
mod lrt;
pub(super) mod parameters;
mod pipeline;
mod quadratic;
mod real_trace;

use self::construction::{
    derivative_polynomial, differentiate_rational_function, polynomial_has_positive_degree,
};
use self::quadratic::{AlgebraicQuadraticPair, QuadraticPower, inverse_quadratic_radius_expr};

pub use self::pipeline::integrate_rational_with_limits_and_timings;

#[cfg(test)]
use self::quadratic::recognize_quadratic_power;
#[cfg(test)]
use num_traits::{One, Signed, Zero};

/// Elapsed wall-clock time spent in each integration stage.
///
/// The measurements are diagnostic rather than a stable performance
/// contract. Stages that do not apply to a particular input remain zero.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RationalIntegrationTimings {
    /// Input conversion, polynomial division, and logarithmic-derivative check.
    pub denominator_processing: Duration,
    /// Recognition of special forms and square-free factorization.
    pub factor_extraction: Duration,
    /// Preparation of the exact square-free primary blocks.
    pub partial_fraction_setup: Duration,
    /// Hermite descent or direct partial-fraction coefficient extraction.
    pub coefficient_solving: Duration,
    /// Polynomial and pole-term antiderivative construction.
    pub antiderivative_construction: Duration,
    /// Exact rational-function derivative certificate evaluation.
    pub derivative_certification: Duration,
}

/// Optional work limits for exact rational integration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RationalIntegrationLimits {
    /// Maximum degree of input numerator and denominator polynomials.
    pub max_degree: usize,
    /// Maximum size of the exact partial-fraction system.
    pub max_partial_fraction_dimension: usize,
    /// Maximum root-interval refinements per isolated real root. Symbolic traces require none.
    pub max_root_refinements: usize,
    /// Maximum numerator or denominator bit length of rational intermediates.
    pub max_coefficient_bits: u64,
}

impl Default for RationalIntegrationLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl RationalIntegrationLimits {
    /// Removes optional work limits without disabling cancellation or workspace checks.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_degree: usize::MAX,
            max_partial_fraction_dimension: usize::MAX,
            max_root_refinements: usize::MAX,
            max_coefficient_bits: u64::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_degree(mut self, value: usize) -> Self {
        self.max_degree = value;
        self
    }

    #[must_use]
    pub const fn with_max_partial_fraction_dimension(mut self, value: usize) -> Self {
        self.max_partial_fraction_dimension = value;
        self
    }

    #[must_use]
    pub const fn with_max_root_refinements(mut self, value: usize) -> Self {
        self.max_root_refinements = value;
        self
    }

    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, value: u64) -> Self {
        self.max_coefficient_bits = value;
        self
    }

    fn check_bits(self, bits: u64) -> Result<(), IntegrationError> {
        if bits > self.max_coefficient_bits {
            return Err(resource_limit(
                IntegrationResource::CoefficientBits,
                self.max_coefficient_bits,
            ));
        }
        Ok(())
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
    /// The algebra kernel could not factor the residue or pole polynomial.
    #[error("rational integration could not factor a univariate polynomial")]
    UnsupportedDenominator,
    /// A finite exact-work bound was reached.
    #[error("rational integration exceeded the {resource} limit ({limit})")]
    ResourceLimit {
        /// Resource which reached its bound.
        resource: IntegrationResource,
        /// Configured limit.
        limit: u64,
    },
    /// The caller supplied an invalid coefficient-bit budget.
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
    /// Square-free partial fractions could not be certified.
    #[error(transparent)]
    Decomposition(#[from] symrs_algebra::RationalDecompositionError),
    /// Exact residue elimination failed.
    #[error(transparent)]
    Elimination(#[from] symrs_algebra::EliminationError),
    /// Univariate factorization failed.
    #[error(transparent)]
    Factorization(#[from] symrs_algebra::FactorizationError),
    /// Algebraic pole or residue isolation failed.
    #[error(transparent)]
    AlgebraicRoot(#[from] symrs_algebra::ExtensionError),
    /// Interval evaluation did not certify an enclosure.
    #[error(transparent)]
    Enclosure(#[from] symrs_algebra::ball::Error),
    /// Root isolation failed for a non-resource reason.
    #[error(transparent)]
    RealAlgebraic(RealAlgebraicError),
}

impl From<PolynomialError> for IntegrationError {
    fn from(error: PolynomialError) -> Self {
        match error {
            PolynomialError::ExponentOverflow => {
                resource_limit(IntegrationResource::Degree, u64::MAX)
            }
            other => RationalFunctionError::Polynomial(other).into(),
        }
    }
}

impl From<symrs_core::Cancelled> for IntegrationError {
    fn from(error: symrs_core::Cancelled) -> Self {
        PolynomialError::Cancelled(error).into()
    }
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

/// Exact real antiderivative represented by rational, log-absolute, ArcTan and algebraic trace terms.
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
    logarithmic_traces: Vec<lrt::LogarithmicTrace>,
}

impl RationalIntegral {
    /// The differentiation variable of this certificate.
    pub fn variable(&self) -> &Symbol {
        &self.variable
    }

    /// Rational-function part of the antiderivative.
    pub fn rational_part(&self) -> &RationalFunction {
        self.rational_part.as_ref()
    }

    /// Rational-residue log-absolute terms. Algebraic traces are included in `to_expr`.
    pub fn logarithmic_terms(&self) -> &[LogAbsTerm] {
        &self.logarithmic_terms
    }

    /// Direct quadratic ArcTan terms. Algebraic traces are included in `to_expr`.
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
        let mut expression = self.elementary_part()?;
        for trace in &self.logarithmic_traces {
            symrs_core::check_cancelled()?;
            expression += trace.to_expr(&self.variable)?;
        }
        Ok(expression)
    }

    fn elementary_part(&self) -> Result<Expr, RationalFunctionError> {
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
            && self.logarithmic_traces.is_empty()
            && self.algebraic_quadratic_pair.is_none()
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
            let numerator =
                UniPolynomial::constant(term.rational_scale.clone()).to_polynomial(&self.variable);
            result = result.add(&RationalFunction::new(numerator, term.quadratic.clone())?)?;
        }
        if let Some(pair) = &self.algebraic_quadratic_pair {
            result = result.add(&pair.derivative(&self.variable)?)?;
        }
        for trace in &self.logarithmic_traces {
            result = result.add(&trace.derivative(&self.variable)?)?;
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
        let Some(degree) = rational_denominator.degree() else {
            return Ok(None);
        };
        let rational_power = degree / 2;
        if !degree.is_multiple_of(2)
            || rational_power >= evidence.exponent
            || evidence.quadratic.try_pow(rational_power)? != rational_denominator
        {
            return Ok(None);
        }

        let rational_numerator = dense_from_polynomial(
            self.rational_part.numerator(),
            &self.variable,
            RationalIntegrationLimits::default(),
        )?;
        let q_derivative = evidence.quadratic.derivative();
        let mut derivative_numerator = rational_numerator
            .derivative()
            .try_mul(&evidence.quadratic)?;
        if rational_power != 0 {
            let power = BigRational::from_integer(BigInt::from(rational_power));
            derivative_numerator -= rational_numerator.scale(&power).try_mul(&q_derivative)?;
        }
        let quadratic_polynomial = evidence.quadratic.to_polynomial(&self.variable);
        let centered_polynomial = evidence.centered_variable.to_polynomial(&self.variable);
        for term in &self.logarithmic_terms {
            if !term.positive_argument || term.argument != quadratic_polynomial {
                return Ok(None);
            }
            let logarithmic_numerator = q_derivative
                .scale(&term.coefficient)
                .try_mul(&rational_denominator)?;
            derivative_numerator = derivative_numerator.add(&logarithmic_numerator);
        }
        for term in &self.arctangent_terms {
            if term.quadratic != quadratic_polynomial
                || term.centered_variable != centered_polynomial
                || term.radius_squared != evidence.radius_squared
            {
                return Ok(None);
            }
            let tangent_numerator = rational_denominator.scale(&term.rational_scale);
            derivative_numerator = derivative_numerator.add(&tangent_numerator);
        }
        let derivative_denominator = rational_denominator.try_mul(&evidence.quadratic)?;
        Ok(Some(derivative_numerator.to_rational_function(
            &derivative_denominator,
            &self.variable,
        )?))
    }

    /// Verifies the algebraic derivative identity and the separately stored domain requirements.
    pub fn verify_derivative(&self, function: &RationalFunction) -> Result<(), IntegrationError> {
        symrs_core::check_cancelled()?;
        if polynomial_has_positive_degree(function.denominator())
            && !self.domain_requirements.contains(function.denominator())
            && !self
                .positive_quadratic
                .as_ref()
                .map_or(Ok(false), |evidence| {
                    evidence.proves_denominator(function.denominator(), &self.variable)
                })?
            && !self
                .algebraic_quadratic_pair
                .as_ref()
                .map_or(Ok(false), |evidence| {
                    evidence.proves_denominator(function.denominator(), &self.variable)
                })?
        {
            return Err(IntegrationError::CertificateMismatch);
        }
        for term in &self.logarithmic_terms {
            if polynomial_has_positive_degree(&term.argument)
                && !self.domain_requirements.contains(&term.argument)
                && !(term.positive_argument
                    && self.positive_quadratic.as_ref().is_some_and(|evidence| {
                        evidence.quadratic.to_polynomial(&self.variable) == term.argument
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
/// Polynomial division separates the polynomial part. Hermite reduction lowers
/// repeated poles; Lazard–Rioboo–Trager groups simple poles by residue. Real
/// radicals and affine arctangents are emitted for quadratic and biquadratic
/// factors. Higher traces use a real `RootSum` body; [`RationalIntegral::enclose_at`]
/// evaluates these directly without relying on generic binder support.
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

fn dense_from_polynomial(
    polynomial: &Polynomial,
    variable: &Symbol,
    limits: RationalIntegrationLimits,
) -> Result<UniPolynomial, IntegrationError> {
    symrs_core::check_cancelled()?;
    let arity = polynomial.variables().len();
    if polynomial
        .terms()
        .any(|(exponents, _)| exponents.len() != arity)
    {
        return Err(IntegrationError::NotUnivariate);
    }
    let dense = UniPolynomial::from_polynomial(polynomial, variable, limits.max_degree).map_err(
        |error| match error {
            PolynomialConversionError::VariableMismatch(found) => {
                IntegrationError::VariableMismatch {
                    requested: variable.name().to_owned(),
                    found: found.0,
                }
            }
            PolynomialConversionError::DegreeLimit { maximum, .. } => {
                resource_limit(IntegrationResource::Degree, maximum as u64)
            }
        },
    )?;
    limits.check_bits(dense.coefficient_bits())?;
    Ok(dense)
}

fn check_coefficient(
    coefficient: &BigRational,
    limits: RationalIntegrationLimits,
) -> Result<(), IntegrationError> {
    limits.check_bits(coefficient.numer().bits().max(coefficient.denom().bits()))
}

fn resource_limit(resource: IntegrationResource, limit: u64) -> IntegrationError {
    IntegrationError::ResourceLimit { resource, limit }
}

#[cfg(test)]
mod tests;
