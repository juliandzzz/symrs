#![allow(clippy::mutable_key_type)] // Expr keys only use a derived hash cache.

//! Exact, locally certified real limits at zero and transformed real targets.

use std::collections::HashMap;

use num_rational::BigRational;
use thiserror::Error;

use crate::math::{MAX_DOMAIN_REASONING_CONDITIONS, MAX_TAYLOR_SERIES_ORDER};
use crate::{DomainCondition, Expr, ExprError, Symbol, substitute};

mod domain;
mod general;
mod gruntz;
mod local;
mod quotient;

use domain::{DomainProof, Side, certify_conditions, expression_domain_conditions};
use general::{
    asymptotic_side, certify_direct_rational_continuity, combine_two_sides, taylor_local_side,
};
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

/// Local coordinate map used by a limit certificate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LimitCoordinateChange {
    /// x = point + h, with h tending to zero.
    RationalShift { point: BigRational },
    /// x = 1/h, with h tending to the indicated side of zero.
    ReciprocalAtInfinity { direction: LimitSign },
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

/// Target for a real one-sided or two-sided limit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LimitTarget {
    /// Approach a rational point from the requested side(s).
    AtRational {
        /// Exact rational point.
        point: BigRational,
        /// Direction(s) of approach to the point.
        direction: LimitDirection,
    },
    /// Approach positive infinity along the real axis.
    PositiveInfinity,
    /// Approach negative infinity along the real axis.
    NegativeInfinity,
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

/// Computes a bounded exact real limit at a rational point or either infinity.
///
/// Finite points are translated to zero using x = a + h. Infinite targets use
/// x = 1/h, mapping positive infinity to h -> 0+ and negative infinity to
/// h -> 0-. The transformed expression is analyzed by the local exact limit
/// engine, and source domain conditions are structurally substituted and
/// checked on the requested punctured side(s). If the local Taylor comparison
/// is inconclusive, a bounded asymptotic comparison can resolve expressions
/// mixing exponential, power, and logarithmic scales.
///
/// The result is deliberately typed: exact finite values, signed infinity,
/// proven divergence, missing approaches, unresolved cases, unsupported
/// expressions, and resource exhaustion are distinct. An oscillatory
/// sin(g(t)) is called Divergent only when a Laurent certificate proves g has
/// a pole; other unsupported singularities are not guessed.
pub fn limit_at(
    expression: &Expr,
    variable: &Symbol,
    target: LimitTarget,
    limits: LimitLimits,
) -> Result<GeneralLimitOutcome, LimitError> {
    validate_limits(limits)?;
    if expression.node_count() > limits.max_expression_nodes {
        return Ok(GeneralLimitOutcome::ResourceLimit);
    }
    if expression.domain_conditions().len() > MAX_DOMAIN_REASONING_CONDITIONS {
        return Ok(GeneralLimitOutcome::ResourceLimit);
    }

    let variable_expr = Expr::symbol(variable.name());
    let (replacement, local_direction, coordinate_change) = match &target {
        LimitTarget::AtRational { point, direction } => (
            Expr::add([
                Expr::from_normalized_rational(point.clone()),
                variable_expr.clone(),
            ]),
            *direction,
            LimitCoordinateChange::RationalShift {
                point: point.clone(),
            },
        ),
        LimitTarget::PositiveInfinity => (
            Expr::pow(variable_expr.clone(), -1)?,
            LimitDirection::Right,
            LimitCoordinateChange::ReciprocalAtInfinity {
                direction: LimitSign::Positive,
            },
        ),
        LimitTarget::NegativeInfinity => (
            Expr::pow(variable_expr.clone(), -1)?,
            LimitDirection::Left,
            LimitCoordinateChange::ReciprocalAtInfinity {
                direction: LimitSign::Negative,
            },
        ),
    };
    let transformed = substitute(expression, &HashMap::from([(variable_expr, replacement)]))?;
    if transformed.node_count() > limits.max_expression_nodes {
        return Ok(GeneralLimitOutcome::ResourceLimit);
    }
    if transformed.domain_conditions().len() > MAX_DOMAIN_REASONING_CONDITIONS {
        return Ok(GeneralLimitOutcome::ResourceLimit);
    }

    let continuity_target = target.clone();
    let continuity_coordinate_change = coordinate_change.clone();
    let continuity = certify_direct_rational_continuity(expression, variable, &target);
    let source_conditions = expression_domain_conditions(&transformed)
        .into_iter()
        .collect::<Vec<_>>();
    let evaluate_side = |side, target: LimitTarget, coordinate_change: LimitCoordinateChange| {
        let local = taylor_local_side(
            &transformed,
            variable,
            side,
            target.clone(),
            coordinate_change.clone(),
            limits,
            &source_conditions,
        )?;
        if continuity.is_none()
            && matches!(
                local,
                GeneralLimitOutcome::Unknown | GeneralLimitOutcome::Unsupported
            )
        {
            Ok(asymptotic_side(
                &transformed,
                variable,
                side,
                target,
                coordinate_change,
                limits,
                &source_conditions,
            )
            .unwrap_or(local))
        } else {
            Ok(local)
        }
    };
    let outcome = match local_direction {
        LimitDirection::Both => {
            let LimitTarget::AtRational { point, .. } = &target else {
                unreachable!("infinity targets have a single local direction");
            };
            let left_target = LimitTarget::AtRational {
                point: point.clone(),
                direction: LimitDirection::Left,
            };
            let right_target = LimitTarget::AtRational {
                point: point.clone(),
                direction: LimitDirection::Right,
            };
            let left = evaluate_side(Side::Left, left_target, coordinate_change.clone())?;
            let right = evaluate_side(Side::Right, right_target, coordinate_change.clone())?;
            combine_two_sides(left, right, target, coordinate_change)
        }
        LimitDirection::Left => evaluate_side(Side::Left, target, coordinate_change),
        LimitDirection::Right => evaluate_side(Side::Right, target, coordinate_change),
    }?;

    if matches!(
        &outcome,
        GeneralLimitOutcome::Unknown | GeneralLimitOutcome::Unsupported
    ) && let Some((value, evidence)) = continuity
    {
        return Ok(GeneralLimitOutcome::Certified(CertifiedLimit {
            value: LimitValue::Finite(value),
            certificate: LimitCertificate {
                target: continuity_target,
                coordinate_change: continuity_coordinate_change,
                evidence,
            },
        }));
    }

    Ok(outcome)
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
