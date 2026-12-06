#![allow(clippy::mutable_key_type)] // Expr keys only use a derived hash cache.

//! Exact, locally certified real limits at zero and transformed real targets.

use num_rational::BigRational;
use thiserror::Error;

use crate::math::{MAX_DOMAIN_REASONING_CONDITIONS, MAX_TAYLOR_SERIES_ORDER};
use crate::{DomainCondition, Expr, ExprError, Symbol};

mod asymptotic;
mod continuity;
mod domain;
mod evaluation;
mod general;
mod gruntz;
mod local;
mod quotient;
mod smooth;
mod target;

pub use evaluation::{limit_at, limit_at_with_assumptions};
pub use target::{LimitCoordinateChange, LimitTarget};

use domain::{DomainProof, Side, certify_conditions, expression_domain_conditions};
use local::{combine_sides, computation_outcome, finish_one_side, limit_one_side, proof_outcome};
use quotient::analyze_quotient;

/// Maximum series order accepted by local-limit evaluation.
pub const MAX_LIMIT_TAYLOR_ORDER: usize = MAX_TAYLOR_SERIES_ORDER;

/// Default maximum number of expression nodes constructed while normalizing a quotient.
pub const DEFAULT_LIMIT_EXPRESSION_NODE_LIMIT: usize = 8_192;

/// Direction of approach to zero.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LimitDirection {
    /// Approach through negative real values.
    Left,
    /// Approach through positive real values.
    Right,
    /// Require both real sides to exist and agree.
    Both,
}

/// Deterministic work bounds for exact local-limit evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LimitLimits {
    /// Largest Taylor order considered while searching for a leading term.
    pub max_taylor_order: usize,
    /// Largest intermediate quotient size and asymptotic expansion work budget.
    pub max_expression_nodes: usize,
}

impl Default for LimitLimits {
    fn default() -> Self {
        Self {
            max_taylor_order: MAX_LIMIT_TAYLOR_ORDER,
            max_expression_nodes: DEFAULT_LIMIT_EXPRESSION_NODE_LIMIT,
        }
    }
}

/// Exact result of a certified real limit at zero.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LimitOutcome {
    /// A finite rational value. It does not assert that the source is defined at zero.
    Finite(Expr),
    /// The one-sided limit is positive infinity.
    PositiveInfinity,
    /// The one-sided limit is negative infinity.
    NegativeInfinity,
    /// The two sides are unequal or one side has no domain points approaching zero.
    NoTwoSidedLimit,
    /// The requested one-sided domain contains no points sufficiently near zero.
    NoApproach,
    /// Available coefficients or domain facts do not determine a result.
    Unknown,
    /// The expression is outside the certified analytic grammar.
    Unsupported,
    /// A documented expression or Taylor-power resource bound was reached.
    ResourceLimit,
}

/// Sign of a certified infinite limit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LimitSign {
    /// Positive infinity.
    Positive,
    /// Negative infinity.
    Negative,
}

/// Exact outcome of a limit at a rational point or real infinity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GeneralLimitOutcome {
    /// A decided value or non-limit result together with its exact evidence.
    Certified(CertifiedLimit),
    /// The requested approach has no source-domain points arbitrarily close to the target.
    NoApproach(LimitCertificate),
    /// The series order or domain facts do not determine a result.
    Unknown,
    /// The expression is outside the documented certified class.
    Unsupported,
    /// A documented work bound was reached.
    ResourceLimit,
}

/// A mathematical value established by the bounded limit evaluator.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LimitValue {
    /// Exact finite expression value; source definedness at the target is separate.
    Finite(Expr),
    /// Signed infinite limit.
    Infinite(LimitSign),
    /// The requested one-sided limit does not exist, with a certified oscillation witness.
    Divergent,
}

/// A decided limit value paired with its inspectable proof data.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CertifiedLimit {
    /// Certified value or certified failure to have a one-sided limit.
    pub value: LimitValue,
    /// Exact coordinate map and local evidence used by the evaluator.
    pub certificate: LimitCertificate,
}

/// Coordinate transformation and evidence for one limit query.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LimitCertificate {
    /// Original target requested by the caller.
    pub target: LimitTarget,
    /// The local coordinate used to reduce the target to zero.
    pub coordinate_change: LimitCoordinateChange,
    /// Exact local proof data.
    pub evidence: LimitCertificateEvidence,
}

/// Direct function head accepted by the rational-point continuity grammar.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RationalContinuityHead {
    /// The real exponential function, continuous on all of R.
    Exponential,
    /// The real natural logarithm, continuous on the strictly positive reals.
    NaturalLogarithm,
}

/// Exact domain-membership fact used by a rational-point continuity certificate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RationalContinuityDomainCheck {
    /// exp's exact rational argument value lies in its all-real domain.
    ExponentialArgumentIsReal { value: BigRational },
    /// log's exact rational argument value is strictly positive.
    LogarithmArgumentIsStrictlyPositive { value: BigRational },
}

/// Exact leading-term information for one quotient component.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LimitLeadingTerm {
    /// The component is identically zero after exact normalization.
    ExactZero,
    /// The first nonzero Taylor coefficient and the truncation that found it.
    Nonzero {
        /// Degree of the first nonzero term.
        order: usize,
        /// Exact rational coefficient at the leading order.
        coefficient: BigRational,
        /// Taylor expansion was computed through this degree.
        expanded_through: usize,
    },
}

/// Evidence accompanying a decided general limit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LimitCertificateEvidence {
    /// A ratio's exact numerator and denominator leading terms determine its limit.
    DominantTermComparison {
        /// Side of the local zero coordinate used in the comparison.
        local_side: LimitDirection,
        /// Numerator leading term.
        numerator: LimitLeadingTerm,
        /// Denominator leading term.
        denominator: LimitLeadingTerm,
        /// Source and function-domain conditions proved on this punctured side.
        checked_domain_conditions: Vec<DomainCondition>,
    },
    /// Exact asymptotic comparison in t = 1/|h|, with h the local zero coordinate.
    AsymptoticComparison {
        /// Side of the local zero coordinate before applying t = 1/|h|.
        local_side: LimitDirection,
        /// Symbol used for t in the leading term and remainder order.
        parameter: Symbol,
        /// First retained term, absent when only a remainder bound (or exact zero) remains.
        leading_term: Option<Expr>,
        /// The positive monomial bounding the discarded terms in big-O notation.
        remainder_order: Option<Expr>,
        /// Maximum Taylor degree used for analytic corrections to comparison monomials.
        expanded_through: usize,
        /// Source and function-domain conditions proved on this punctured side.
        checked_domain_conditions: Vec<DomainCondition>,
    },
    /// Direct exp(u) or log(u) continuity at a rational point for the tiny
    /// grammar u = the selected variable or an exact rational literal.
    ContinuityAtRationalPoint {
        /// Continuous real function head.
        head: RationalContinuityHead,
        /// The exact supported argument expression (the variable or a rational).
        argument: Expr,
        /// Exact domain-membership fact for the argument value at the target.
        domain_check: RationalContinuityDomainCheck,
    },
    /// Exact evaluation of a real composition proved continuous on an open neighborhood.
    CompositionContinuityAtRationalPoint {
        /// Original expression whose value and domain were certified.
        expression: Expr,
        /// Variable replaced by the rational target.
        variable: Symbol,
        /// Source and function-domain conditions proved on the neighborhood.
        checked_domain_conditions: Vec<DomainCondition>,
    },
    /// A signed infinite argument determines the limit of its exponential.
    ExponentialGrowth {
        /// Asymptotic comparison establishing the signed argument growth.
        argument_comparison: Box<LimitCertificateEvidence>,
    },
    /// The exact one-sided results agree and therefore establish a two-sided result.
    TwoSidedAgreement {
        /// Certificate for approaching from the left.
        left: Box<LimitCertificate>,
        /// Certificate for approaching from the right.
        right: Box<LimitCertificate>,
    },
    /// Both sides have certified non-limits, so the two-sided limit does not exist.
    TwoSidedNonLimit {
        /// Certificate for approaching from the left.
        left: Box<LimitCertificate>,
        /// Certificate for approaching from the right.
        right: Box<LimitCertificate>,
    },
    /// A Laurent pole in sin's argument certifies oscillation on the local side.
    OscillatoryLaurentPole {
        /// Side of the local zero coordinate.
        local_side: LimitDirection,
        /// Lowest Laurent exponent, which is negative for a pole.
        leading_order: i32,
        /// Exact nonzero coefficient at the leading order.
        leading_coefficient: BigRational,
        /// Laurent series was retained through this exponent.
        expanded_through: usize,
        /// Source and function-domain conditions proved for the Laurent expansion.
        checked_domain_conditions: Vec<DomainCondition>,
    },
    /// Local Taylor leading terms of a smooth quotient (allowing algebraic-constant
    /// coefficients) determine the limit on this punctured side.
    SmoothQuotientComparison {
        /// Side of the local zero coordinate used in the comparison.
        local_side: LimitDirection,
        /// Leading vanishing order of the numerator, absent if identically zero.
        numerator_order: Option<usize>,
        /// Exact leading numerator coefficient at `numerator_order`.
        numerator_coefficient: Expr,
        /// Leading vanishing order of the denominator, absent if identically zero.
        denominator_order: Option<usize>,
        /// Exact leading denominator coefficient at `denominator_order`.
        denominator_coefficient: Expr,
        /// Highest derivative order computed during extraction.
        expanded_through: usize,
        /// Source and function-domain conditions proved on this punctured side.
        checked_domain_conditions: Vec<DomainCondition>,
    },
    /// A source-domain guard or identically zero denominator excludes the side.
    NoApproach {
        /// Side of the local zero coordinate with no source-domain approach.
        local_side: LimitDirection,
        /// A top-level condition proved false, if a source guard caused failure.
        failed_condition: Option<DomainCondition>,
        /// Exact numerator leading term, when denominator analysis caused failure.
        numerator: Option<LimitLeadingTerm>,
        /// Exact denominator leading term, when denominator analysis caused failure.
        denominator: Option<LimitLeadingTerm>,
    },
    /// One side of a two-sided query is outside the source domain arbitrarily close.
    TwoSidedNoApproach {
        /// Left-side exclusion certificate, when present.
        left: Option<Box<LimitCertificate>>,
        /// Right-side exclusion certificate, when present.
        right: Option<Box<LimitCertificate>>,
    },
}

/// Invalid caller-supplied work limits.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum LimitError {
    /// The requested Taylor order exceeds the series engine's maximum.
    #[error("limit Taylor order {requested} exceeds the supported maximum {maximum}")]
    TaylorOrderLimitExceeded {
        /// Requested order.
        requested: usize,
        /// Largest accepted order.
        maximum: usize,
    },
    /// An expression-node budget must allow at least one node.
    #[error("limit expression-node budget must be greater than zero")]
    EmptyExpressionNodeLimit,
    /// A coordinate substitution made a stored integer power undefined.
    #[error("limit coordinate substitution failed: {0}")]
    CoordinateSubstitution(#[from] ExprError),
    /// The certified one-sided limits disagree; both values and certificates are retained.
    #[error("two-sided limit mismatch: left={left:?}, right={right:?}")]
    TwoSidedMismatch {
        /// Certified left-hand result.
        left: Box<CertifiedLimit>,
        /// Certified right-hand result.
        right: Box<CertifiedLimit>,
    },
}

/// Computes an exact real limit at zero when local analyticity and source-domain
/// conditions can be certified from the supported Taylor grammar.
///
/// The result preserves the distinction between an algebraic limit value and
/// source definedness: a finite outcome contains the value, while the original
/// expression and its domain conditions are left untouched. The order budget
/// is adaptive; only order zero and then geometrically increasing truncations
/// are requested until both leading terms are found or the budget is exhausted.
pub fn limit(
    expression: &Expr,
    variable: &Symbol,
    direction: LimitDirection,
    limits: LimitLimits,
) -> Result<LimitOutcome, LimitError> {
    validate_limits(limits)?;
    if expression.node_count() > limits.max_expression_nodes {
        return Ok(LimitOutcome::ResourceLimit);
    }
    if expression.domain_conditions().len() > MAX_DOMAIN_REASONING_CONDITIONS {
        return Ok(LimitOutcome::ResourceLimit);
    }

    match direction {
        LimitDirection::Left => limit_one_side(expression, variable, Side::Left, limits),
        LimitDirection::Right => limit_one_side(expression, variable, Side::Right, limits),
        LimitDirection::Both => {
            let source_conditions = expression_domain_conditions(expression);
            let source_conditions = source_conditions.into_iter().collect::<Vec<_>>();
            let left_domain = certify_conditions(&source_conditions, variable, Side::Left, limits);
            let right_domain =
                certify_conditions(&source_conditions, variable, Side::Right, limits);
            if left_domain == DomainProof::Invalid || right_domain == DomainProof::Invalid {
                return Ok(LimitOutcome::NoTwoSidedLimit);
            }
            if left_domain != DomainProof::Valid || right_domain != DomainProof::Valid {
                return Ok(proof_outcome(left_domain)
                    .or_else(|| proof_outcome(right_domain))
                    .unwrap_or(LimitOutcome::Unknown));
            }

            let analysis = match analyze_quotient(expression, variable, limits) {
                Ok(analysis) => analysis,
                Err(error) => return Ok(computation_outcome(error)),
            };
            let left = finish_one_side(&analysis, expression, variable, Side::Left, limits);
            let right = finish_one_side(&analysis, expression, variable, Side::Right, limits);
            Ok(combine_sides(left, right))
        }
    }
}

fn validate_limits(limits: LimitLimits) -> Result<(), LimitError> {
    if limits.max_taylor_order > MAX_LIMIT_TAYLOR_ORDER {
        return Err(LimitError::TaylorOrderLimitExceeded {
            requested: limits.max_taylor_order,
            maximum: MAX_LIMIT_TAYLOR_ORDER,
        });
    }
    if limits.max_expression_nodes == 0 {
        return Err(LimitError::EmptyExpressionNodeLimit);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
