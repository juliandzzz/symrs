//! Independently checked conditional transformations for rational-polynomial expressions.
//!
//! Candidate generation uses the existing rational-function normalizer. Acceptance
//! does not trust that normalization: the checker builds unreduced polynomial
//! numerator/denominator pairs and verifies their cross-products exactly.
#![allow(clippy::mutable_key_type)] // Expr hashing ignores its derived OnceLock cache.

use std::collections::{BTreeSet, HashMap, HashSet};

use num_traits::{Signed, ToPrimitive, Zero};
use thiserror::Error;

use crate::math::{RationalFunction, RationalFunctionError};
use crate::{DomainCondition, Expr, ExprView, Polynomial, PolynomialError};

/// Conservative limits applied before candidate generation and evidence checking.
///
/// Estimates may reject an expression before its exact result exceeds a limit.
/// A resource-limit result means the checker did not finish; it is not evidence
/// that an identity is false.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TransformLimits {
    /// Maximum distinct expression and condition-value nodes per endpoint.
    pub max_expression_nodes: usize,
    /// Maximum estimated or observed terms in any intermediate polynomial.
    pub max_polynomial_terms: u64,
    /// Maximum total degree of an intermediate polynomial.
    pub max_total_degree: u64,
    /// Maximum absolute integer exponent handled in a power node.
    pub max_power_exponent: u32,
    /// Maximum estimated or observed bits in an intermediate coefficient.
    pub max_coefficient_bits: u64,
}

impl TransformLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_expression_nodes: usize::MAX,
            max_polynomial_terms: u64::MAX,
            max_total_degree: u64::MAX,
            max_power_exponent: u32::MAX,
            max_coefficient_bits: u64::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_expression_nodes(mut self, value: usize) -> Self {
        self.max_expression_nodes = value;
        self
    }

    #[must_use]
    pub const fn with_max_polynomial_terms(mut self, value: u64) -> Self {
        self.max_polynomial_terms = value;
        self
    }

    #[must_use]
    pub const fn with_max_total_degree(mut self, value: u64) -> Self {
        self.max_total_degree = value;
        self
    }

    #[must_use]
    pub const fn with_max_power_exponent(mut self, value: u32) -> Self {
        self.max_power_exponent = value;
        self
    }

    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, value: u64) -> Self {
        self.max_coefficient_bits = value;
        self
    }
}

impl Default for TransformLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

/// A proposed rewrite. Its conditions are untrusted until checked.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TransformCandidate {
    source: Expr,
    target: Expr,
    required_conditions: Box<[DomainCondition]>,
}

impl TransformCandidate {
    /// Creates an unverified candidate with an explicit conjunction of conditions.
    ///
    /// This constructor does not establish the identity or discharge the conditions.
    pub fn new(
        source: Expr,
        target: Expr,
        required_conditions: impl IntoIterator<Item = DomainCondition>,
    ) -> Self {
        let required_conditions = required_conditions
            .into_iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            source,
            target,
            required_conditions,
        }
    }

    /// The proposed source expression.
    pub fn source(&self) -> &Expr {
        &self.source
    }

    /// The proposed target expression.
    pub fn target(&self) -> &Expr {
        &self.target
    }

    /// Conditions that the checker must preserve as assumptions.
    pub fn required_conditions(&self) -> &[DomainCondition] {
        &self.required_conditions
    }
}

/// Reasons a candidate is structurally invalid rather than merely unproved.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum InvalidCandidateReason {
    /// An endpoint's definedness condition was omitted from the assumptions.
    #[error("required condition is missing: {0:?}")]
    MissingRequiredCondition(DomainCondition),
    /// A negative-power operation is missing its nonzero obligation.
    #[error("negative-power denominator condition is missing: {0:?}")]
    MissingDenominatorCondition(DomainCondition),
}

/// A feature whose semantics are outside the supported checker fragment.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum UnsupportedFeature {
    /// An uninterpreted function occurs in an endpoint or guard.
    #[error("function application is unsupported: {0}")]
    Function(String),
    /// An opaque package predicate occurs among the assumptions.
    #[error("opaque domain predicate is unsupported: {0}")]
    Predicate(String),
}

/// A resource guard that stopped candidate generation or checking.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ResourceLimit {
    /// An endpoint exceeded its node budget.
    #[error("expression node count {actual} exceeds limit {limit}")]
    ExpressionNodes { limit: usize, actual: usize },
    /// A power exceeds the configured exponent budget.
    #[error("power exponent {actual} exceeds limit {limit}")]
    PowerExponent { limit: u32, actual: u64 },
    /// An intermediate polynomial exceeds its term budget.
    #[error("polynomial term estimate {estimated} exceeds limit {limit}")]
    PolynomialTerms { limit: u64, estimated: u64 },
    /// An intermediate polynomial exceeds its degree budget.
    #[error("polynomial degree estimate {estimated} exceeds limit {limit}")]
    TotalDegree { limit: u64, estimated: u64 },
    /// An intermediate coefficient exceeds its bit-size budget.
    #[error("coefficient bit estimate {estimated} exceeds limit {limit}")]
    CoefficientBits { limit: u64, estimated: u64 },
    /// Existing checked arithmetic detected an exponent or size overflow.
    #[error("exact polynomial arithmetic exceeded its representable range")]
    ArithmeticOverflow,
}

/// The outcome of attempting to validate or generate a transformation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum TransformError {
    /// The candidate's assumptions are insufficient or structurally incomplete.
    #[error("invalid transformation candidate: {0}")]
    InvalidCandidate(#[from] InvalidCandidateReason),
    /// The expression or condition needs unsupported semantics.
    #[error("unsupported transformation semantics: {0}")]
    Unsupported(#[from] UnsupportedFeature),
    /// Exact cross-multiplication did not establish the claimed identity.
    #[error("candidate identity is unproved")]
    UnprovedIdentity {
        /// Source numerator multiplied by target denominator.
        source_cross_product: Polynomial,
        /// Target numerator multiplied by source denominator.
        target_cross_product: Polynomial,
    },
    /// A configured work limit prevented a complete result.
    #[error("transformation work limit reached: {0}")]
    ResourceLimited(#[from] ResourceLimit),
    /// The candidate generator encountered an existing algebraic-kernel error.
    #[error("candidate generation failed: {0}")]
    CandidateGeneration(String),
    /// The first target is not exactly the second source.
    #[error("transformations have incompatible intermediate expressions")]
    IncompatibleIntermediate,
}

/// Exact polynomial identity evidence returned only by the checker.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RationalPolynomialEvidence {
    source_cross_product: Polynomial,
    target_cross_product: Polynomial,
}

impl RationalPolynomialEvidence {
    /// Source numerator times target denominator.
    pub fn source_cross_product(&self) -> &Polynomial {
        &self.source_cross_product
    }

    /// Target numerator times source denominator.
    pub fn target_cross_product(&self) -> &Polynomial {
        &self.target_cross_product
    }
}

/// Evidence attached to an accepted transformation.
///
/// Only the candidate checker and composition of already checked values can
/// place evidence inside a CheckedTransformation.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum CheckedEvidence {
    /// Independently verified exact rational-polynomial cross multiplication.
    RationalPolynomialIdentity(RationalPolynomialEvidence),
    /// Transitivity from two checked steps on the same intermediate expression.
    Composition {
        /// Evidence for the source-to-intermediate step.
        first: Box<CheckedEvidence>,
        /// Evidence for the intermediate-to-target step.
        second: Box<CheckedEvidence>,
    },
}

/// A conditionally valid transformation that cannot be forged through its API.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckedTransformation {
    candidate: TransformCandidate,
    evidence: CheckedEvidence,
}

impl CheckedTransformation {
    /// The source expression.
    pub fn source(&self) -> &Expr {
        self.candidate.source()
    }

    /// The target expression.
    pub fn target(&self) -> &Expr {
        self.candidate.target()
    }

    /// The conjunction of conditions under which both endpoints are defined
    /// and their rational-polynomial values agree.
    pub fn required_conditions(&self) -> &[DomainCondition] {
        self.candidate.required_conditions()
    }

    /// The checker-created exact evidence or composed evidence.
    pub fn evidence(&self) -> &CheckedEvidence {
        &self.evidence
    }
}

/// Proposes cancellation using the existing rational-function normalizer.
///
/// The returned candidate is not certified; pass it to the checker before
/// consuming it as a checked rewrite.
pub fn propose_rational_cancellation(source: &Expr) -> Result<TransformCandidate, TransformError> {
    propose_rational_cancellation_with_limits(source, TransformLimits::default())
}

/// Proposes cancellation with caller-selected exact-work limits.
pub fn propose_rational_cancellation_with_limits(
    source: &Expr,
    limits: TransformLimits,
) -> Result<TransformCandidate, TransformError> {
    preflight_endpoint(source, source.domain_conditions(), limits)?;
    let target = RationalFunction::simplify_expr_preserving_domain(source)
        .map_err(map_rational_function_error)?;
    preflight_endpoint(&target, target.domain_conditions(), limits)?;
    let required_conditions = source
        .domain_conditions()
        .iter()
        .chain(target.domain_conditions())
        .cloned()
        .collect::<Vec<_>>();
    Ok(TransformCandidate::new(
        source.clone(),
        target,
        required_conditions,
    ))
}

/// Generates and independently checks one rational cancellation.
pub fn rational_cancellation(source: &Expr) -> Result<CheckedTransformation, TransformError> {
    let candidate = propose_rational_cancellation(source)?;
    check_transform_candidate(&candidate)
}

/// Generates and independently checks one rational cancellation with limits.
pub fn rational_cancellation_with_limits(
    source: &Expr,
    limits: TransformLimits,
) -> Result<CheckedTransformation, TransformError> {
    let candidate = propose_rational_cancellation_with_limits(source, limits)?;
    check_transform_candidate_with_limits(&candidate, limits)
}

/// Independently validates a candidate using exact polynomial cross-multiplication.
pub fn check_transform_candidate(
    candidate: &TransformCandidate,
) -> Result<CheckedTransformation, TransformError> {
    check_transform_candidate_with_limits(candidate, TransformLimits::default())
}

/// Independently validates a candidate with caller-selected exact-work limits.
pub fn check_transform_candidate_with_limits(
    candidate: &TransformCandidate,
    limits: TransformLimits,
) -> Result<CheckedTransformation, TransformError> {
    check_endpoint_conditions(candidate.source(), candidate.required_conditions())?;
    check_endpoint_conditions(candidate.target(), candidate.required_conditions())?;

    let required = candidate
        .required_conditions()
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>();
    check_assumption_conditions(&required, limits)?;
    check_negative_power_conditions(candidate.source(), &required)?;
    check_negative_power_conditions(candidate.target(), &required)?;

    let source = rational_pair(candidate.source(), limits)?;
    let target = rational_pair(candidate.target(), limits)?;
    let source_cross_product =
        checked_polynomial_mul(&source.numerator, &target.denominator, limits)?;
    let target_cross_product =
        checked_polynomial_mul(&target.numerator, &source.denominator, limits)?;
    if source_cross_product != target_cross_product {
        return Err(TransformError::UnprovedIdentity {
            source_cross_product,
            target_cross_product,
        });
    }

    Ok(CheckedTransformation {
        candidate: candidate.clone(),
        evidence: CheckedEvidence::RationalPolynomialIdentity(RationalPolynomialEvidence {
            source_cross_product,
            target_cross_product,
        }),
    })
}

/// Composes two checked steps and intersects their assumptions.
///
/// Composition requires exact equality between the first target and second
/// source. Conditions are unioned to denote conjunction/intersection of domains;
/// no condition is discharged or weakened.
pub fn compose_checked_transformations(
    first: &CheckedTransformation,
    second: &CheckedTransformation,
) -> Result<CheckedTransformation, TransformError> {
    if first.target() != second.source() {
        return Err(TransformError::IncompatibleIntermediate);
    }
    let required_conditions = first
        .required_conditions()
        .iter()
        .chain(second.required_conditions())
        .cloned();
    Ok(CheckedTransformation {
        candidate: TransformCandidate::new(
            first.source().clone(),
            second.target().clone(),
            required_conditions,
        ),
        evidence: CheckedEvidence::Composition {
            first: Box::new(first.evidence().clone()),
            second: Box::new(second.evidence().clone()),
        },
    })
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TransformProfile {
    pub(crate) condition_validation: std::time::Duration,
    pub(crate) endpoint_conversion: std::time::Duration,
    pub(crate) exact_cross_products: std::time::Duration,
    pub(crate) evidence_assembly: std::time::Duration,
    pub(crate) total: std::time::Duration,
}

/// Repeats the checker's exact stages with test-only timing around each stage.
///
/// The profiling test compares this result with the public checker, so this
/// instrumentation does not become an alternate acceptance path.
#[cfg(test)]
pub(crate) fn profile_transform_candidate(
    candidate: &TransformCandidate,
    limits: TransformLimits,
) -> Result<(CheckedTransformation, TransformProfile), TransformError> {
    let total_start = std::time::Instant::now();
    let stage_start = std::time::Instant::now();
    check_endpoint_conditions(candidate.source(), candidate.required_conditions())?;
    check_endpoint_conditions(candidate.target(), candidate.required_conditions())?;

    let required = candidate
        .required_conditions()
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>();
    check_assumption_conditions(&required, limits)?;
    check_negative_power_conditions(candidate.source(), &required)?;
    check_negative_power_conditions(candidate.target(), &required)?;
    let condition_validation = stage_start.elapsed();

    let stage_start = std::time::Instant::now();
    let source = rational_pair(candidate.source(), limits)?;
    let target = rational_pair(candidate.target(), limits)?;
    let endpoint_conversion = stage_start.elapsed();

    let stage_start = std::time::Instant::now();
    let source_cross_product =
        checked_polynomial_mul(&source.numerator, &target.denominator, limits)?;
    let target_cross_product =
        checked_polynomial_mul(&target.numerator, &source.denominator, limits)?;
    let exact_cross_products = stage_start.elapsed();

    let stage_start = std::time::Instant::now();
    if source_cross_product != target_cross_product {
        return Err(TransformError::UnprovedIdentity {
            source_cross_product,
            target_cross_product,
        });
    }
    let transformation = CheckedTransformation {
        candidate: candidate.clone(),
        evidence: CheckedEvidence::RationalPolynomialIdentity(RationalPolynomialEvidence {
            source_cross_product,
            target_cross_product,
        }),
    };
    let evidence_assembly = stage_start.elapsed();
    let total = total_start.elapsed();

    Ok((
        transformation,
        TransformProfile {
            condition_validation,
            endpoint_conversion,
            exact_cross_products,
            evidence_assembly,
            total,
        },
    ))
}

#[derive(Clone)]
struct RationalPair {
    numerator: Polynomial,
    denominator: Polynomial,
}

pub(crate) fn preflight_endpoint(
    expression: &Expr,
    conditions: &[DomainCondition],
    limits: TransformLimits,
) -> Result<(), TransformError> {
    let required = conditions.iter().cloned().collect::<BTreeSet<_>>();
    check_assumption_conditions(&required, limits)?;
    check_negative_power_conditions(expression, &required)?;
    let _ = rational_pair(expression, limits)?;
    Ok(())
}

fn strip_domain_condition(condition: &DomainCondition) -> DomainCondition {
    match condition {
        DomainCondition::NonZero(value) => DomainCondition::NonZero(value.without_conditions()),
        DomainCondition::Predicate { name, args } => DomainCondition::Predicate {
            name: name.clone(),
            args: args
                .iter()
                .map(Expr::without_conditions)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        },
    }
}

fn condition_covered(condition: &DomainCondition, required: &BTreeSet<DomainCondition>) -> bool {
    if required.contains(condition) {
        return true;
    }
    let stripped = strip_domain_condition(condition);
    if !required.contains(&stripped) {
        return false;
    }
    let mut all_covered = true;
    let mut check_expr = |expr: &Expr| {
        expr.visit_unique(|node| {
            for inherited in node.domain_conditions() {
                if !required.contains(inherited)
                    && !required.contains(&strip_domain_condition(inherited))
                {
                    all_covered = false;
                }
            }
        });
    };
    match condition {
        DomainCondition::NonZero(value) => check_expr(value),
        DomainCondition::Predicate { args, .. } => {
            for arg in args.iter() {
                check_expr(arg);
            }
        }
    }
    all_covered
}

fn check_endpoint_conditions(
    expression: &Expr,
    required: &[DomainCondition],
) -> Result<(), TransformError> {
    let required = required.iter().cloned().collect::<BTreeSet<_>>();
    for condition in expression.domain_conditions() {
        if !condition_covered(condition, &required) {
            return Err(InvalidCandidateReason::MissingRequiredCondition(condition.clone()).into());
        }
    }
    Ok(())
}

fn check_assumption_conditions(
    required: &BTreeSet<DomainCondition>,
    limits: TransformLimits,
) -> Result<(), TransformError> {
    for condition in required {
        match condition {
            DomainCondition::Predicate { name, .. } => {
                return Err(UnsupportedFeature::Predicate(name.to_string()).into());
            }
            DomainCondition::NonZero(expression) => {
                for inherited in expression.domain_conditions() {
                    if !condition_covered(inherited, required) {
                        return Err(InvalidCandidateReason::MissingRequiredCondition(
                            inherited.clone(),
                        )
                        .into());
                    }
                }
                check_negative_power_conditions(expression, required)?;
                let _ = rational_pair(expression, limits)?;
            }
        }
    }
    Ok(())
}

fn check_negative_power_conditions(
    expression: &Expr,
    required: &BTreeSet<DomainCondition>,
) -> Result<(), TransformError> {
    let mut pending = vec![expression];
    let mut seen = HashSet::new();
    while let Some(node) = pending.pop() {
        if node.shared_node_id().is_some_and(|id| !seen.insert(id)) {
            continue;
        }
        if let ExprView::Pow { base, exponent } = node.view()
            && exponent.is_negative()
            && !matches!(base.view(), ExprView::Rational(value) if !value.is_zero())
        {
            for condition in DomainCondition::canonical_nonzero(base) {
                if !condition_covered(&condition, required) {
                    return Err(
                        InvalidCandidateReason::MissingDenominatorCondition(condition).into(),
                    );
                }
            }
        }
        pending.extend(node.children());
    }
    Ok(())
}

fn rational_pair(
    expression: &Expr,
    limits: TransformLimits,
) -> Result<RationalPair, TransformError> {
    let actual_nodes = expression.node_count();
    if actual_nodes > limits.max_expression_nodes {
        return Err(ResourceLimit::ExpressionNodes {
            limit: limits.max_expression_nodes,
            actual: actual_nodes,
        }
        .into());
    }
    rational_pair_inner(expression, limits, &mut HashMap::new())
}

fn rational_pair_inner(
    expression: &Expr,
    limits: TransformLimits,
    memo: &mut HashMap<Expr, RationalPair>,
) -> Result<RationalPair, TransformError> {
    if let Some(pair) = memo.get(expression) {
        return Ok(pair.clone());
    }
    let pair = match expression.view() {
        ExprView::Rational(value) => {
            let constant = Expr::from_rational(value.clone())
                .map_err(|error| TransformError::CandidateGeneration(error.to_string()))?;
            RationalPair {
                numerator: polynomial_from_total_expression(&constant)?,
                denominator: Polynomial::one(),
            }
        }
        ExprView::Symbol(symbol) => {
            let variable = Expr::symbol(symbol.name());
            RationalPair {
                numerator: polynomial_from_total_expression(&variable)?,
                denominator: Polynomial::one(),
            }
        }
        ExprView::Add(terms) => {
            let mut result = RationalPair {
                numerator: Polynomial::zero(),
                denominator: Polynomial::one(),
            };
            for term in terms {
                let right = rational_pair_inner(term, limits, memo)?;
                let left_num =
                    checked_polynomial_mul(&result.numerator, &right.denominator, limits)?;
                let right_num =
                    checked_polynomial_mul(&right.numerator, &result.denominator, limits)?;
                result = RationalPair {
                    numerator: checked_polynomial_add(&left_num, &right_num, limits)?,
                    denominator: checked_polynomial_mul(
                        &result.denominator,
                        &right.denominator,
                        limits,
                    )?,
                };
            }
            result
        }
        ExprView::Mul(factors) => {
            let mut result = RationalPair {
                numerator: Polynomial::one(),
                denominator: Polynomial::one(),
            };
            for factor in factors {
                let right = rational_pair_inner(factor, limits, memo)?;
                result = RationalPair {
                    numerator: checked_polynomial_mul(&result.numerator, &right.numerator, limits)?,
                    denominator: checked_polynomial_mul(
                        &result.denominator,
                        &right.denominator,
                        limits,
                    )?,
                };
            }
            result
        }
        ExprView::Pow { base, exponent } => {
            let is_negative = exponent.is_negative();
            let magnitude = exponent.abs().to_u64().unwrap_or(u64::MAX);
            if magnitude > u64::from(limits.max_power_exponent) {
                return Err(ResourceLimit::PowerExponent {
                    limit: limits.max_power_exponent,
                    actual: magnitude,
                }
                .into());
            }
            let exponent = u32::try_from(magnitude).map_err(|_| {
                TransformError::ResourceLimited(ResourceLimit::PowerExponent {
                    limit: limits.max_power_exponent,
                    actual: magnitude,
                })
            })?;
            let base_pair = rational_pair_inner(base, limits, memo)?;
            let (numerator, denominator) = if is_negative {
                (base_pair.denominator, base_pair.numerator)
            } else {
                (base_pair.numerator, base_pair.denominator)
            };
            if denominator.is_zero() {
                return Err(TransformError::CandidateGeneration(
                    "negative power has an identically zero base".to_owned(),
                ));
            }
            RationalPair {
                numerator: checked_polynomial_pow(&numerator, exponent, limits)?,
                denominator: checked_polynomial_pow(&denominator, exponent, limits)?,
            }
        }
        ExprView::RationalPow { .. } => {
            return Err(
                UnsupportedFeature::Function("non-integer rational power".to_owned()).into(),
            );
        }
        ExprView::Function { function, .. } => {
            return Err(UnsupportedFeature::Function(function.name().to_owned()).into());
        }
    };
    check_polynomial(&pair.numerator, limits)?;
    check_polynomial(&pair.denominator, limits)?;
    memo.insert(expression.clone(), pair.clone());
    Ok(pair)
}

fn polynomial_from_total_expression(expression: &Expr) -> Result<Polynomial, TransformError> {
    Polynomial::from_expr(expression).map_err(|error| match error {
        PolynomialError::UnsupportedExpression(message) => {
            UnsupportedFeature::Function(message).into()
        }
        PolynomialError::ExponentOverflow => ResourceLimit::ArithmeticOverflow.into(),
        other => TransformError::CandidateGeneration(other.to_string()),
    })
}

fn checked_polynomial_add(
    left: &Polynomial,
    right: &Polynomial,
    limits: TransformLimits,
) -> Result<Polynomial, TransformError> {
    if left.is_zero() {
        return Ok(right.clone());
    }
    if right.is_zero() {
        return Ok(left.clone());
    }
    let estimated_terms = term_count(left).saturating_add(term_count(right));
    check_term_limit(estimated_terms, limits)?;
    let estimated_bits = max_coefficient_bits(left)
        .saturating_add(max_coefficient_bits(right))
        .saturating_add(1);
    check_coefficient_limit(estimated_bits, limits)?;
    let result = left + right;
    check_polynomial(&result, limits)?;
    Ok(result)
}

fn checked_polynomial_mul(
    left: &Polynomial,
    right: &Polynomial,
    limits: TransformLimits,
) -> Result<Polynomial, TransformError> {
    if left.is_zero() || right.is_zero() {
        return Ok(Polynomial::zero());
    }
    let products = term_count(left).saturating_mul(term_count(right));
    check_term_limit(products, limits)?;
    let estimated_degree = max_total_degree(left).saturating_add(max_total_degree(right));
    check_degree_limit(estimated_degree, limits)?;
    let coefficient_bits = max_coefficient_bits(left)
        .saturating_add(max_coefficient_bits(right))
        .saturating_mul(products.max(1))
        .saturating_add(ceil_log2(products).saturating_add(1));
    check_coefficient_limit(coefficient_bits, limits)?;
    let result = left.mul(right).map_err(map_polynomial_error)?;
    check_polynomial(&result, limits)?;
    Ok(result)
}

fn checked_polynomial_pow(
    base: &Polynomial,
    exponent: u32,
    limits: TransformLimits,
) -> Result<Polynomial, TransformError> {
    let mut result = Polynomial::one();
    let mut factor = base.clone();
    let mut remaining = exponent;
    while remaining > 0 {
        if remaining & 1 == 1 {
            result = checked_polynomial_mul(&result, &factor, limits)?;
        }
        remaining >>= 1;
        if remaining > 0 {
            factor = checked_polynomial_mul(&factor, &factor, limits)?;
        }
    }
    Ok(result)
}

fn check_polynomial(
    polynomial: &Polynomial,
    limits: TransformLimits,
) -> Result<(), TransformError> {
    check_term_limit(term_count(polynomial), limits)?;
    check_degree_limit(max_total_degree(polynomial), limits)?;
    check_coefficient_limit(max_coefficient_bits(polynomial), limits)
}

fn check_term_limit(estimated: u64, limits: TransformLimits) -> Result<(), TransformError> {
    if estimated > limits.max_polynomial_terms {
        return Err(ResourceLimit::PolynomialTerms {
            limit: limits.max_polynomial_terms,
            estimated,
        }
        .into());
    }
    Ok(())
}

fn check_degree_limit(estimated: u64, limits: TransformLimits) -> Result<(), TransformError> {
    if estimated > limits.max_total_degree {
        return Err(ResourceLimit::TotalDegree {
            limit: limits.max_total_degree,
            estimated,
        }
        .into());
    }
    Ok(())
}

fn check_coefficient_limit(estimated: u64, limits: TransformLimits) -> Result<(), TransformError> {
    if estimated > limits.max_coefficient_bits {
        return Err(ResourceLimit::CoefficientBits {
            limit: limits.max_coefficient_bits,
            estimated,
        }
        .into());
    }
    Ok(())
}

fn term_count(polynomial: &Polynomial) -> u64 {
    u64::try_from(polynomial.term_count()).unwrap_or(u64::MAX)
}

fn max_total_degree(polynomial: &Polynomial) -> u64 {
    polynomial
        .terms()
        .map(|(exponents, _)| {
            exponents.iter().fold(0_u64, |degree, exponent| {
                degree.saturating_add(u64::from(*exponent))
            })
        })
        .max()
        .unwrap_or(0)
}

fn max_coefficient_bits(polynomial: &Polynomial) -> u64 {
    polynomial
        .terms()
        .map(|(_, coefficient)| coefficient.numer().bits().max(coefficient.denom().bits()))
        .max()
        .unwrap_or(0)
}

fn ceil_log2(value: u64) -> u64 {
    if value <= 1 {
        0
    } else {
        u64::from(u64::BITS - (value - 1).leading_zeros())
    }
}

fn map_polynomial_error(error: PolynomialError) -> TransformError {
    match error {
        PolynomialError::ExponentOverflow => ResourceLimit::ArithmeticOverflow.into(),
        other => TransformError::CandidateGeneration(other.to_string()),
    }
}

fn map_rational_function_error(error: RationalFunctionError) -> TransformError {
    match error {
        RationalFunctionError::UnsupportedExpression(message) => {
            UnsupportedFeature::Function(message).into()
        }
        RationalFunctionError::ExponentOverflow => ResourceLimit::PowerExponent {
            limit: TransformLimits::default().max_power_exponent,
            actual: u64::MAX,
        }
        .into(),
        RationalFunctionError::Polynomial(PolynomialError::ExponentOverflow) => {
            ResourceLimit::ArithmeticOverflow.into()
        }
        other => TransformError::CandidateGeneration(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::integrate_rational;
    use crate::{Polynomial, Symbol};
    use num_bigint::BigInt;

    fn x() -> Expr {
        Expr::symbol("x")
    }

    fn inverse(expression: Expr) -> Expr {
        Expr::pow(expression, BigInt::from(-1)).expect("symbolic inverse is representable")
    }

    fn checked(source: &Expr) -> CheckedTransformation {
        rational_cancellation(source).expect("rational cancellation should check")
    }

    #[test]
    fn composite_denominator_requires_every_nonzero_factor() {
        let y = Expr::symbol("y");
        let source = inverse(2 * x() * &y).without_conditions();
        let mut required = BTreeSet::from([DomainCondition::NonZero(x())]);
        assert!(matches!(
            check_negative_power_conditions(&source, &required),
            Err(TransformError::InvalidCandidate(
                InvalidCandidateReason::MissingDenominatorCondition(DomainCondition::NonZero(missing))
            )) if missing == y
        ));
        required.insert(DomainCondition::NonZero(y));
        check_negative_power_conditions(&source, &required).unwrap();
    }

    #[test]
    fn rational_cancellation_checks_shared_dag_denominators_once() {
        let x = x();
        let complement = Expr::integer(1) - &x;
        let mut numerator = x.clone();
        for depth in 1..=32 {
            // Each step preserves x while doubling its number of unfolded occurrences.
            numerator = &x * &numerator + &complement * &numerator;
            if matches!(depth, 8 | 16 | 32) {
                let source = &numerator * inverse(x.clone());
                let checked =
                    rational_cancellation_with_limits(&source, TransformLimits::default()).unwrap();
                assert_eq!(checked.target().without_conditions(), Expr::integer(1));
                assert!(
                    checked
                        .required_conditions()
                        .contains(&DomainCondition::NonZero(x.clone()))
                );
                assert!(matches!(
                    check_negative_power_conditions(&source, &BTreeSet::new()),
                    Err(TransformError::InvalidCandidate(
                        InvalidCandidateReason::MissingDenominatorCondition(_)
                    ))
                ));
            }
        }
    }

    #[test]
    fn cancels_polynomials_and_keeps_removable_holes() {
        let x = x();
        let x_squared = Expr::pow(x.clone(), 2).expect("positive power");
        let numerator = Expr::add([x_squared, Expr::integer(-1)]);
        let denominator = Expr::add([x.clone(), Expr::integer(-1)]);
        let quotient = Expr::mul([numerator, inverse(denominator.clone())]);
        let result = checked(&quotient);
        let expected = Expr::add([x.clone(), Expr::integer(1)])
            .with_domain_condition(DomainCondition::NonZero(denominator.clone()));
        assert_eq!(result.target(), &expected);
        assert_eq!(
            result.required_conditions(),
            &[DomainCondition::NonZero(denominator)]
        );
        let CheckedEvidence::RationalPolynomialIdentity(evidence) = result.evidence() else {
            panic!("direct cancellation should have polynomial evidence")
        };
        assert_eq!(
            evidence.source_cross_product(),
            evidence.target_cross_product()
        );

        let parameter = Expr::symbol("a");
        let difference = Expr::add([x.clone(), Expr::mul([Expr::integer(-1), parameter])]);
        let ratio = Expr::mul([difference.clone(), inverse(difference.clone())]);
        let parameter_result = checked(&ratio);
        assert_eq!(
            parameter_result.target(),
            &Expr::integer(1).with_domain_condition(DomainCondition::NonZero(difference),)
        );

        let sum_of_squares =
            Expr::add([Expr::pow(x, 2).expect("positive power"), Expr::integer(1)]);
        let square_ratio = Expr::mul([sum_of_squares.clone(), inverse(sum_of_squares.clone())]);
        let square_result = checked(&square_ratio);
        assert_eq!(
            square_result.target(),
            &Expr::integer(1).with_domain_condition(DomainCondition::NonZero(sum_of_squares),)
        );
    }

    #[test]
    fn x_over_x_retains_the_nonzero_assumption() {
        let x = x();
        let source = Expr::mul([x.clone(), inverse(x.clone())]);
        let result = checked(&source);
        let nonzero = DomainCondition::NonZero(x);
        assert_eq!(
            source,
            Expr::integer(1).with_domain_condition(nonzero.clone())
        );
        assert_eq!(result.required_conditions(), std::slice::from_ref(&nonzero));
        assert_eq!(
            result.target(),
            &Expr::integer(1).with_domain_condition(nonzero)
        );
    }

    #[test]
    fn candidates_evidence_and_requirements_are_deterministic() {
        let x = x();
        let denominator = Expr::add([x.clone(), Expr::integer(-1)]);
        let numerator = Expr::add([
            Expr::pow(x.clone(), 2).expect("positive power"),
            Expr::integer(-1),
        ]);
        let source = Expr::mul([numerator, inverse(denominator)]);
        let first = propose_rational_cancellation(&source).expect("candidate");
        let second = propose_rational_cancellation(&source).expect("same candidate");
        assert_eq!(first, second);
        assert_eq!(
            check_transform_candidate(&first).expect("checked result"),
            check_transform_candidate(&second).expect("same checked result"),
        );
    }

    #[test]
    fn rejects_wrong_identities_missing_guards_and_unsupported_predicates() {
        let x = x();
        let wrong =
            TransformCandidate::new(x.clone(), Expr::add([x.clone(), Expr::integer(1)]), []);
        assert!(matches!(
            check_transform_candidate(&wrong),
            Err(TransformError::UnprovedIdentity { .. })
        ));

        let denominator = Expr::add([x.clone(), Expr::integer(-1)]);
        let quotient = Expr::mul([
            Expr::add([
                Expr::pow(x.clone(), 2).expect("positive power"),
                Expr::integer(-1),
            ]),
            inverse(denominator),
        ]);
        let missing_guard =
            TransformCandidate::new(quotient, Expr::add([x.clone(), Expr::integer(1)]), []);
        assert!(matches!(
            check_transform_candidate(&missing_guard),
            Err(TransformError::InvalidCandidate(
                InvalidCandidateReason::MissingRequiredCondition(_)
            ))
        ));

        let opaque = x.with_domain_condition(DomainCondition::predicate("opaque", []));
        assert!(matches!(
            rational_cancellation(&opaque),
            Err(TransformError::Unsupported(UnsupportedFeature::Predicate(name))) if name == "opaque"
        ));

        let function = Expr::apply("f", [Expr::symbol("x")]);
        assert!(matches!(
            rational_cancellation(&function),
            Err(TransformError::Unsupported(UnsupportedFeature::Function(_)))
        ));
    }

    #[test]
    fn composition_intersects_assumptions_and_requires_shared_syntax() {
        let x = x();
        let denominator = Expr::add([x.clone(), Expr::integer(-1)]);
        let numerator = Expr::add([
            Expr::pow(x.clone(), 2).expect("positive power"),
            Expr::integer(-1),
        ]);
        let source = Expr::mul([numerator, inverse(denominator.clone())]);
        let first = checked(&source);
        let middle = first.target().clone();

        let x_over_x = Expr::mul([x.clone(), inverse(x.clone())]);
        let second_target = Expr::add([x.clone(), x_over_x])
            .with_domain_condition(DomainCondition::NonZero(denominator.clone()));
        let second_conditions = middle
            .domain_conditions()
            .iter()
            .chain(second_target.domain_conditions())
            .cloned()
            .collect::<Vec<_>>();
        let second_candidate =
            TransformCandidate::new(middle.clone(), second_target, second_conditions);
        let second = check_transform_candidate(&second_candidate)
            .expect("second transformation is valid under its own guard");
        let composed = compose_checked_transformations(&first, &second).expect("shared middle");
        let conditions = composed.required_conditions();
        assert!(conditions.contains(&DomainCondition::NonZero(denominator.clone())));
        assert!(conditions.contains(&DomainCondition::NonZero(x.clone())));
        assert_eq!(composed.source(), &source);
        assert_eq!(composed.target(), second.target());
        assert!(matches!(
            composed.evidence(),
            CheckedEvidence::Composition { .. }
        ));

        let unrelated = check_transform_candidate(&TransformCandidate::new(
            Expr::integer(0),
            Expr::integer(0),
            [],
        ))
        .expect("constant identity");
        assert_eq!(
            compose_checked_transformations(&first, &unrelated),
            Err(TransformError::IncompatibleIntermediate),
        );
    }

    #[test]
    fn work_limits_are_distinct_from_failed_proofs() {
        let source = Expr::add([x(), Expr::integer(1)]);
        let limits = TransformLimits {
            max_expression_nodes: 1,
            ..TransformLimits::default()
        };
        assert!(matches!(
            propose_rational_cancellation_with_limits(&source, limits),
            Err(TransformError::ResourceLimited(
                ResourceLimit::ExpressionNodes { .. }
            ))
        ));
    }

    #[test]
    fn integration_client_checks_the_derivative_identity() {
        let x = Expr::symbol("x");
        let x_squared = Expr::pow(x.clone(), 2).expect("positive power");
        let integrand = RationalFunction::new(
            Polynomial::one(),
            Polynomial::from_expr(&x_squared).expect("polynomial denominator"),
        )
        .expect("nonzero polynomial denominator");
        let integral = integrate_rational(&integrand, &Symbol::new("x"))
            .expect("x^-2 has a rational antiderivative");
        let derivative = integral.derivative().expect("differentiate antiderivative");
        let derivative_expression = derivative
            .to_expr()
            .expect("rational derivative expression");
        let product = Expr::mul([x_squared, derivative_expression]);
        let result = checked(&product);
        assert_eq!(
            result.target(),
            &Expr::integer(1).with_domain_condition(DomainCondition::NonZero(x))
        );
    }
}
