//! Deterministic goal-directed algebraic representation selection.
//!
//! This module's simplify function is deliberately separate from the existing
//! general rewrite driver at the crate root. Goals select an existing exact Math
//! algorithm, or compose existing rational normalization and univariate
//! factorization, then send one source-to-target candidate through the checked
//! transformation API.

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive};
use thiserror::Error;

use crate::math::{
    FactorizationError, FactorizationLimits, FactorizationOutcome, FactorizationResourceLimit,
    PolynomialFactorization, RationalFunction, factor_univariate_polynomial_with_limits,
};
pub use crate::math::{
    combine_fractional_powers, complex_conjugate, complex_expand, complex_im, complex_re,
    expand_log, logcombine, radsimp, simplify_full, sqrtdenest, trigsimp,
};
use crate::transform::{
    CheckedEvidence, CheckedTransformation, ResourceLimit, TransformCandidate, TransformError,
    TransformLimits, UnsupportedFeature, check_transform_candidate_with_limits, preflight_endpoint,
    propose_rational_cancellation_with_limits,
};
use crate::{DomainCondition, Expr, ExprView, Polynomial, PolynomialError};

/// Preferred algebraic representation. A goal never changes the equality relation.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SimplifyGoal {
    /// Distribute products and nonnegative powers into canonical polynomial form.
    Expand,
    /// Produce the complete canonical univariate factorization over Q.
    Factor,
    /// Cancel rational-polynomial common factors and retain source restrictions.
    Cancel,
    /// Produce the reduced canonical rational-function expression.
    RationalCanonical,
    /// Cancel rational factors, then factor a univariate numerator and denominator.
    ///
    /// Unlike Factor, this accepts a rational expression. Unlike Cancel, its
    /// result preserves the factorized numerator and denominator representation.
    /// The existing rational-function normalizer and univariate Q factorizer are
    /// used; functions and multivariate polynomial components remain unsupported.
    FactorRational,
}

/// Resource limits shared by expression transformations and Q factorization.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SimplifyLimits {
    /// Bounds expression growth and independent checking work.
    pub transformation: TransformLimits,
    /// Bounds the existing exact univariate factorization algorithm.
    pub factorization: FactorizationLimits,
}

impl SimplifyLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            transformation: TransformLimits::unbounded(),
            factorization: FactorizationLimits::unbounded(),
        }
    }

    #[must_use]
    pub const fn with_transformation(mut self, value: TransformLimits) -> Self {
        self.transformation = value;
        self
    }

    #[must_use]
    pub const fn with_factorization(mut self, value: FactorizationLimits) -> Self {
        self.factorization = value;
        self
    }
}

impl Default for SimplifyLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

/// Unsupported semantics or input classes for a requested goal.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SimplifyUnsupported {
    /// The value is not a rational polynomial for Expand or Factor.
    #[error("goal requires a rational-polynomial expression")]
    NonPolynomialValue,
    /// An uninterpreted function occurs in the expression or a guard.
    #[error("function application is unsupported: {0}")]
    Function(String),
    /// An opaque domain predicate has no semantics in this checker.
    #[error("opaque domain predicate is unsupported: {0}")]
    Predicate(String),
    /// Exact Q factorization currently supports a single polynomial variable.
    #[error("multivariate factorization is not supported")]
    MultivariateFactorization,
    /// The exact factorizer has no finite factorization for zero.
    #[error("zero polynomial has no finite factorization")]
    ZeroPolynomialFactorization,
}

/// Exact work bound reached while preparing a requested representation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SimplifyResource {
    /// Expression expansion or checking reached a transformation limit.
    #[error("transformation resource limit reached: {0}")]
    Transformation(ResourceLimit),
    /// The exact univariate factorizer reached one of its own limits.
    #[error("factorization resource limit reached: {0:?}")]
    Factorization(FactorizationResourceLimit),
}

/// Failure to produce and check a requested algebraic representation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SimplificationError {
    /// The requested goal is outside the supported semantic class.
    #[error("unsupported simplification goal: {0}")]
    Unsupported(#[from] SimplifyUnsupported),
    /// A finite resource bound prevented a complete result.
    #[error("simplification resource exhausted: {0}")]
    ResourceLimited(#[from] SimplifyResource),
    /// The independent transformation checker rejected the candidate.
    #[error("checked transformation failed: {0}")]
    Transformation(TransformError),
    /// Existing exact arithmetic reported an invariant or construction failure.
    #[error("simplification candidate generation failed: {0}")]
    CandidateGeneration(String),
    /// A generated expression did not retain the representation required by goal.
    #[error("generated expression does not satisfy goal {0:?}")]
    GoalNotSatisfied(SimplifyGoal),
}

/// A goal-satisfying result backed by a checked conditional transformation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SimplificationResult {
    goal: SimplifyGoal,
    transformation: CheckedTransformation,
}

impl SimplificationResult {
    /// The representation goal that was completed.
    pub fn goal(&self) -> SimplifyGoal {
        self.goal
    }

    /// The original expression.
    pub fn source(&self) -> &Expr {
        self.transformation.source()
    }

    /// The requested expanded, factored, cancelled, canonical, or rational-factored target.
    pub fn target(&self) -> &Expr {
        self.transformation.target()
    }

    /// All source, target, and caller-supplied conditions for the equality.
    pub fn required_conditions(&self) -> &[DomainCondition] {
        self.transformation.required_conditions()
    }

    /// Checker-created exact identity evidence.
    pub fn evidence(&self) -> &CheckedEvidence {
        self.transformation.evidence()
    }

    /// The complete checked transformation, reusable by the composition API.
    pub fn transformation(&self) -> &CheckedTransformation {
        &self.transformation
    }
}

/// Produces one goal-directed candidate and independently checks its identity.
///
/// Caller assumptions are retained as conditions; this function does not prove
/// or discharge them. Each strategy constructs its target from the selected
/// normal-form algorithm (or composite rational normalization and factorization),
/// then the independent checker validates source-target identity. There is no
/// fallback from an unsupported or resource-limited goal.
pub fn simplify(
    expression: &Expr,
    assumptions: &[DomainCondition],
    goal: SimplifyGoal,
    limits: SimplifyLimits,
) -> Result<SimplificationResult, SimplificationError> {
    let target = match goal {
        SimplifyGoal::Expand => {
            let polynomial = polynomial_value(expression, limits.transformation)?;
            polynomial.to_expr()
        }
        SimplifyGoal::Factor => {
            let polynomial = polynomial_value(expression, limits.transformation)?;
            let factorization = factor_polynomial(&polynomial, limits.factorization)?;
            factorization_to_expr(&factorization)?
        }
        SimplifyGoal::Cancel | SimplifyGoal::RationalCanonical => {
            let proposal =
                propose_rational_cancellation_with_limits(expression, limits.transformation)
                    .map_err(map_transform_error)?;
            proposal.target().clone()
        }
        SimplifyGoal::FactorRational => factor_rational_value(expression, assumptions, limits)?,
    };
    let target = preserve_conditions(expression, target);

    let required_conditions = expression
        .domain_conditions()
        .iter()
        .chain(target.domain_conditions())
        .chain(assumptions)
        .cloned()
        .collect::<Vec<_>>();
    let candidate = TransformCandidate::new(expression.clone(), target, required_conditions);
    let transformation = check_transform_candidate_with_limits(&candidate, limits.transformation)
        .map_err(map_transform_error)?;

    Ok(SimplificationResult {
        goal,
        transformation,
    })
}

/// Expands a rational polynomial expression within `limits` while retaining all source
/// domain conditions (including opaque or real-domain predicates).
pub fn expand_polynomial_preserving_domain(
    expression: &Expr,
    limits: TransformLimits,
) -> Result<Expr, SimplificationError> {
    let expanded = polynomial_value(expression, limits)?.to_expr();
    Ok(preserve_conditions(expression, expanded))
}

fn polynomial_value(
    expression: &Expr,
    limits: TransformLimits,
) -> Result<Polynomial, SimplificationError> {
    let actual_nodes = expression.node_count();
    if actual_nodes > limits.max_expression_nodes {
        return Err(
            SimplifyResource::Transformation(ResourceLimit::ExpressionNodes {
                limit: limits.max_expression_nodes,
                actual: actual_nodes,
            })
            .into(),
        );
    }
    let value = polynomial_value_without_conditions(expression)?;
    let estimate = estimate_polynomial(&value, limits)?;
    check_estimate(estimate, limits)?;
    let polynomial = Polynomial::from_expr(&value).map_err(map_polynomial_error)?;
    check_polynomial(&polynomial, limits)?;
    Ok(polynomial)
}

fn polynomial_value_without_conditions(expression: &Expr) -> Result<Expr, SimplificationError> {
    match expression.view() {
        ExprView::Rational(value) => Expr::from_rational(value.clone())
            .map_err(|error| SimplificationError::CandidateGeneration(error.to_string())),
        ExprView::Symbol(symbol) => Ok(Expr::symbol(symbol.name())),
        ExprView::Add(terms) => Ok(Expr::add(
            terms
                .iter()
                .map(polynomial_value_without_conditions)
                .collect::<Result<Vec<_>, _>>()?,
        )),
        ExprView::Mul(factors) => Ok(Expr::mul(
            factors
                .iter()
                .map(polynomial_value_without_conditions)
                .collect::<Result<Vec<_>, _>>()?,
        )),
        ExprView::Pow { base, exponent } if !exponent.is_negative() => {
            let base = polynomial_value_without_conditions(base)?;
            Expr::pow(base, exponent.clone())
                .map_err(|error| SimplificationError::CandidateGeneration(error.to_string()))
        }
        ExprView::Pow { .. } => Err(SimplifyUnsupported::NonPolynomialValue.into()),
        ExprView::RationalPow { .. } => Err(SimplifyUnsupported::NonPolynomialValue.into()),
        ExprView::Function { function, .. } => {
            Err(SimplifyUnsupported::Function(function.name().to_owned()).into())
        }
    }
}

#[derive(Clone, Copy)]
struct PolynomialEstimate {
    terms: u64,
    degree: u64,
    coefficient_bits: u64,
}

fn estimate_polynomial(
    expression: &Expr,
    limits: TransformLimits,
) -> Result<PolynomialEstimate, SimplificationError> {
    let estimate = match expression.view() {
        ExprView::Rational(value) => PolynomialEstimate {
            terms: 1,
            degree: 0,
            coefficient_bits: value.numer().bits().max(value.denom().bits()),
        },
        ExprView::Symbol(_) => PolynomialEstimate {
            terms: 1,
            degree: 1,
            coefficient_bits: 1,
        },
        ExprView::Add(terms) => {
            let mut result = PolynomialEstimate {
                terms: 0,
                degree: 0,
                coefficient_bits: 0,
            };
            for term in terms {
                let next = estimate_polynomial(term, limits)?;
                result.terms = result.terms.saturating_add(next.terms);
                result.degree = result.degree.max(next.degree);
                result.coefficient_bits = result
                    .coefficient_bits
                    .saturating_add(next.coefficient_bits);
                check_estimate(result, limits)?;
            }
            result
        }
        ExprView::Mul(factors) => {
            let mut result = PolynomialEstimate {
                terms: 1,
                degree: 0,
                coefficient_bits: 1,
            };
            for factor in factors {
                let next = estimate_polynomial(factor, limits)?;
                let products = result.terms.saturating_mul(next.terms);
                result = PolynomialEstimate {
                    terms: products,
                    degree: result.degree.saturating_add(next.degree),
                    coefficient_bits: result
                        .coefficient_bits
                        .saturating_add(next.coefficient_bits)
                        .saturating_mul(products.max(1)),
                };
                check_estimate(result, limits)?;
            }
            result
        }
        ExprView::Pow { base, exponent } if !exponent.is_negative() => {
            let magnitude = exponent.abs().to_u64().unwrap_or(u64::MAX);
            if magnitude > u64::from(limits.max_power_exponent) {
                return Err(
                    SimplifyResource::Transformation(ResourceLimit::PowerExponent {
                        limit: limits.max_power_exponent,
                        actual: magnitude,
                    })
                    .into(),
                );
            }
            let exponent = u32::try_from(magnitude).map_err(|_| {
                SimplificationError::ResourceLimited(SimplifyResource::Transformation(
                    ResourceLimit::PowerExponent {
                        limit: limits.max_power_exponent,
                        actual: magnitude,
                    },
                ))
            })?;
            let base = estimate_polynomial(base, limits)?;
            PolynomialEstimate {
                terms: saturating_pow(base.terms, exponent),
                degree: base.degree.saturating_mul(u64::from(exponent)),
                coefficient_bits: base
                    .coefficient_bits
                    .saturating_mul(u64::from(exponent))
                    .saturating_mul(saturating_pow(base.terms, exponent).max(1)),
            }
        }
        ExprView::Pow { .. } => return Err(SimplifyUnsupported::NonPolynomialValue.into()),
        ExprView::RationalPow { .. } => return Err(SimplifyUnsupported::NonPolynomialValue.into()),
        ExprView::Function { function, .. } => {
            return Err(SimplifyUnsupported::Function(function.name().to_owned()).into());
        }
    };
    check_estimate(estimate, limits)?;
    Ok(estimate)
}

fn saturating_pow(mut base: u64, mut exponent: u32) -> u64 {
    let mut result = 1_u64;
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = result.saturating_mul(base);
        }
        exponent >>= 1;
        if exponent > 0 {
            base = base.saturating_mul(base);
        }
    }
    result
}

fn check_estimate(
    estimate: PolynomialEstimate,
    limits: TransformLimits,
) -> Result<(), SimplificationError> {
    if estimate.terms > limits.max_polynomial_terms {
        return Err(
            SimplifyResource::Transformation(ResourceLimit::PolynomialTerms {
                limit: limits.max_polynomial_terms,
                estimated: estimate.terms,
            })
            .into(),
        );
    }
    if estimate.degree > limits.max_total_degree {
        return Err(
            SimplifyResource::Transformation(ResourceLimit::TotalDegree {
                limit: limits.max_total_degree,
                estimated: estimate.degree,
            })
            .into(),
        );
    }
    if estimate.coefficient_bits > limits.max_coefficient_bits {
        return Err(
            SimplifyResource::Transformation(ResourceLimit::CoefficientBits {
                limit: limits.max_coefficient_bits,
                estimated: estimate.coefficient_bits,
            })
            .into(),
        );
    }
    Ok(())
}

fn check_polynomial(
    polynomial: &Polynomial,
    limits: TransformLimits,
) -> Result<(), SimplificationError> {
    let terms = u64::try_from(polynomial.term_count()).unwrap_or(u64::MAX);
    let degree = polynomial
        .terms()
        .map(|(exponents, _)| {
            exponents.iter().fold(0_u64, |sum, exponent| {
                sum.saturating_add(u64::from(*exponent))
            })
        })
        .max()
        .unwrap_or(0);
    let coefficient_bits = polynomial
        .terms()
        .map(|(_, coefficient)| coefficient.numer().bits().max(coefficient.denom().bits()))
        .max()
        .unwrap_or(0);
    check_estimate(
        PolynomialEstimate {
            terms,
            degree,
            coefficient_bits,
        },
        limits,
    )
}

fn factor_polynomial(
    polynomial: &Polynomial,
    limits: FactorizationLimits,
) -> Result<PolynomialFactorization, SimplificationError> {
    match factor_univariate_polynomial_with_limits(polynomial, limits)
        .map_err(map_factorization_error)?
    {
        FactorizationOutcome::Complete(value) => Ok(value),
        FactorizationOutcome::Zero => Err(SimplifyUnsupported::ZeroPolynomialFactorization.into()),
        FactorizationOutcome::Unsupported(_) => {
            Err(SimplifyUnsupported::MultivariateFactorization.into())
        }
        FactorizationOutcome::ResourceExhausted(resource) => {
            Err(SimplifyResource::Factorization(resource).into())
        }
    }
}

fn factor_rational_value(
    expression: &Expr,
    assumptions: &[DomainCondition],
    limits: SimplifyLimits,
) -> Result<Expr, SimplificationError> {
    let required_conditions = expression
        .domain_conditions()
        .iter()
        .chain(assumptions)
        .cloned()
        .collect::<Vec<_>>();
    preflight_endpoint(expression, &required_conditions, limits.transformation)
        .map_err(map_transform_error)?;

    let rational =
        RationalFunction::from_expr_algebraic(expression).map_err(map_rational_function_error)?;
    factor_rational_function(&rational, limits)
}

fn factor_rational_function(
    rational: &RationalFunction,
    limits: SimplifyLimits,
) -> Result<Expr, SimplificationError> {
    check_polynomial(rational.numerator(), limits.transformation)?;
    check_polynomial(rational.denominator(), limits.transformation)?;

    let numerator = if rational.numerator().is_zero() {
        Expr::integer(0)
    } else {
        factorization_to_expr(&factor_polynomial(
            rational.numerator(),
            limits.factorization,
        )?)?
    };
    let denominator = factorization_to_expr(&factor_polynomial(
        rational.denominator(),
        limits.factorization,
    )?)?;
    let inverse_denominator = Expr::pow(denominator, BigInt::from(-1))
        .map_err(|error| SimplificationError::CandidateGeneration(error.to_string()))?;
    Ok(Expr::mul([numerator, inverse_denominator]))
}

fn factorization_to_expr(
    factorization: &PolynomialFactorization,
) -> Result<Expr, SimplificationError> {
    let unit = Expr::from_rational(factorization.unit().clone())
        .map_err(|error| SimplificationError::CandidateGeneration(error.to_string()))?;
    let mut factors = vec![unit];
    for factor in factorization.factors() {
        let base = factor.polynomial().to_expr();
        let power = Expr::pow(base, BigInt::from(factor.multiplicity()))
            .map_err(|error| SimplificationError::CandidateGeneration(error.to_string()))?;
        factors.push(power);
    }
    Ok(Expr::mul(factors))
}

fn preserve_conditions(source: &Expr, target: Expr) -> Expr {
    source
        .domain_conditions()
        .iter()
        .cloned()
        .fold(target, |target, condition| {
            target.with_domain_condition(condition)
        })
}

fn map_polynomial_error(error: PolynomialError) -> SimplificationError {
    match error {
        PolynomialError::DomainRestricted => SimplificationError::CandidateGeneration(
            "value-only polynomial projection retained a domain restriction".to_owned(),
        ),
        PolynomialError::UnsupportedExpression(message) => {
            SimplifyUnsupported::Function(message).into()
        }
        PolynomialError::ExponentOverflow => {
            SimplifyResource::Transformation(ResourceLimit::ArithmeticOverflow).into()
        }
        other => SimplificationError::CandidateGeneration(other.to_string()),
    }
}

fn map_factorization_error(error: FactorizationError) -> SimplificationError {
    SimplificationError::CandidateGeneration(error.to_string())
}

fn map_rational_function_error(error: crate::math::RationalFunctionError) -> SimplificationError {
    match error {
        crate::math::RationalFunctionError::UnsupportedExpression(message) => {
            SimplifyUnsupported::Function(message).into()
        }
        other => SimplificationError::CandidateGeneration(other.to_string()),
    }
}

fn map_transform_error(error: TransformError) -> SimplificationError {
    match error {
        TransformError::Unsupported(UnsupportedFeature::Function(name)) => {
            SimplifyUnsupported::Function(name).into()
        }
        TransformError::Unsupported(UnsupportedFeature::Predicate(name)) => {
            SimplifyUnsupported::Predicate(name).into()
        }
        TransformError::ResourceLimited(resource) => {
            SimplifyResource::Transformation(resource).into()
        }
        other => SimplificationError::Transformation(other),
    }
}

#[cfg(test)]
mod tests;
