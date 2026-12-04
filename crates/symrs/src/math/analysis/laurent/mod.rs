mod data;
mod evaluator;
mod powers;
mod puiseux;

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use thiserror::Error;

use crate::math::{MAX_TAYLOR_SERIES_ORDER, SeriesError};
use crate::{DomainCondition, Expr, Symbol};

use evaluator::LaurentEvaluator;
pub use puiseux::puiseux_power_series;

/// Largest nonnegative exponent retained by a Laurent expansion.
pub const MAX_LAURENT_SERIES_ORDER: usize = 256;
/// Largest expression DAG evaluated by one Laurent-series request.
pub const MAX_LAURENT_EXPRESSION_NODES: usize = 4096;
/// Largest number of nonzero terms held by one intermediate expansion.
pub const MAX_LAURENT_SERIES_TERMS: usize = 4096;
/// Largest absolute exponent represented by the Laurent recurrence.
pub const MAX_LAURENT_EXPONENT_MAGNITUDE: i64 = 65_536;

/// Error returned when a sound two-sided Laurent expansion cannot be certified.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum LaurentError {
    /// An expression contains a symbol other than the expansion variable.
    #[error("symbol {symbol} is not a rational coefficient or the expansion variable")]
    UnsupportedSymbol { symbol: String },
    /// A function has no supported rule in the analytic grammar.
    #[error("no Laurent-series rule is defined for function {function}")]
    UnsupportedFunction { function: String },
    /// A supported Taylor recurrence rejected a constant term or function rule.
    #[error(transparent)]
    Taylor(#[from] SeriesError),
    /// A function of a pole is not in the supported meromorphic grammar.
    #[error(
        "{function} of a pole has an unsupported essential singularity (valuation {valuation})"
    )]
    UnsupportedEssentialSingularity { function: String, valuation: i32 },
    /// The real logarithm of a vanishing or unbounded argument is unsupported.
    #[error("logarithmic singularity is unsupported (argument valuation {valuation:?})")]
    UnsupportedLogarithmicSingularity { valuation: Option<i32> },
    /// The requested retained order exceeds the documented maximum.
    #[error("Laurent-series order {requested} exceeds the supported maximum {maximum}")]
    OrderLimitExceeded { requested: usize, maximum: usize },
    /// An integer power exceeds the existing exact recurrence bound.
    #[error("absolute power exponent {requested} exceeds the supported maximum {maximum}")]
    PowerLimitExceeded { requested: BigInt, maximum: u32 },
    /// The source expression DAG exceeds the deterministic node bound.
    #[error("expression has {requested} nodes; Laurent expansion supports at most {maximum}")]
    ExpressionLimitExceeded { requested: usize, maximum: usize },
    /// A resulting Laurent exponent exceeds the supported magnitude.
    #[error("Laurent exponent {requested} exceeds the supported magnitude {maximum}")]
    ExponentLimitExceeded { requested: i64, maximum: i64 },
    /// A sparse intermediate exceeds the deterministic coefficient-count bound.
    #[error("intermediate Laurent expansion exceeds the {maximum}-term limit")]
    TermLimitExceeded { maximum: usize },
    /// A downstream recurrence needs more coefficients than its input certifies.
    #[error(
        "need coefficients through exponent {requested}, but expansion is known only through {maximum}"
    )]
    InsufficientExpansionOrder { requested: i32, maximum: i32 },
    /// No nonzero coefficient was found before the finite recurrence limit.
    #[error("could not determine a nonzero leading coefficient through exponent {through}")]
    LeadingTermUndetermined { through: i32 },
    /// A source restriction is not known to hold on both sides near zero.
    #[error(
        "cannot certify source-domain condition on a two-sided punctured neighborhood: {condition}"
    )]
    UncertifiedDomainCondition { condition: String },
    /// A source predicate has no local real semantics known to this feature.
    #[error("unsupported source-domain predicate {name}")]
    UnsupportedDomainPredicate { name: String },
    /// The common ramification scale exceeds the expansion budget.
    #[error("Puiseux ramification scale exceeds the supported maximum {maximum}")]
    RamificationLimitExceeded { maximum: usize },
    /// The input to the Puiseux power expansion was not a fractional power.
    #[error("expected an expression with a fractional power for Puiseux expansion")]
    ExpectedRationalPower,
    /// An even root has a negative radicand on both sides, or a zero base is inverted.
    #[error("rational power has no real branch near zero")]
    NoRealPowerBranch,
    /// A nested power would require algebraic (not rational) Laurent coefficients.
    #[error("the leading coefficient of a nested rational power is not rational")]
    NonRationalPowerCoefficient,
}

/// Domain certified for every successful Laurent expansion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LaurentDomain {
    /// The source is defined for all real x with 0 < |x| < delta for some delta.
    BothSidesPuncturedNeighborhood,
}

/// Exact sparse coefficients of a convergent Laurent expansion through order.
///
/// Absent exponents between lowest_exponent and order have coefficient zero.
/// The omitted tail is O(x^(order + 1)) as x tends to zero from either side.
/// The existence, but not the size, of a two-sided puncture radius is certified.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LaurentSeries {
    variable: Symbol,
    order: usize,
    lowest_exponent: i32,
    coefficients: BTreeMap<i32, BigRational>,
    source_domain_conditions: Vec<DomainCondition>,
    function_domain_conditions: Vec<DomainCondition>,
    domain_conditions: Vec<DomainCondition>,
}

impl LaurentSeries {
    /// Nonzero exact coefficients indexed by signed exponent.
    pub fn coefficients(&self) -> &BTreeMap<i32, BigRational> {
        &self.coefficients
    }

    /// Coefficient in the represented interval; sparse omissions are zero.
    pub fn coefficient(&self, exponent: i32) -> Option<BigRational> {
        if exponent < self.lowest_exponent || exponent > self.order as i32 {
            return None;
        }
        Some(
            self.coefficients
                .get(&exponent)
                .cloned()
                .unwrap_or_else(BigRational::zero),
        )
    }

    /// Largest exponent retained in the expansion.
    pub fn order(&self) -> usize {
        self.order
    }
    /// Lowest represented exponent; this can have a zero coefficient after cancellation.
    pub fn lowest_exponent(&self) -> i32 {
        self.lowest_exponent
    }
    /// Power in the certified remainder statement O(x^remainder_order()).
    pub fn remainder_order(&self) -> usize {
        self.order + 1
    }
    /// Certified local real domain for this expansion.
    pub fn domain(&self) -> LaurentDomain {
        LaurentDomain::BothSidesPuncturedNeighborhood
    }
    /// Original restrictions attached to the input expression.
    pub fn source_domain_conditions(&self) -> &[DomainCondition] {
        &self.source_domain_conditions
    }
    /// Additional local conditions induced by supported real functions.
    pub fn function_domain_conditions(&self) -> &[DomainCondition] {
        &self.function_domain_conditions
    }
    /// Canonical union of source and function-domain requirements.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.domain_conditions
    }

    /// Converts retained terms to an expression and reattaches all conditions.
    pub fn to_expr(&self) -> Expr {
        let variable = Expr::symbol(self.variable.name());
        let terms = self.coefficients.iter().map(|(&exponent, coefficient)| {
            let coefficient = Expr::from_normalized_rational(coefficient.clone());
            if exponent == 0 {
                coefficient
            } else {
                let power = Expr::pow(variable.clone(), BigInt::from(exponent))
                    .expect("a symbolic variable has defined integer powers");
                Expr::mul([coefficient, power])
            }
        });
        self.domain_conditions
            .iter()
            .cloned()
            .fold(Expr::add(terms), |expr, condition| {
                expr.with_domain_condition(condition)
            })
    }
}

/// An asymptotic expansion with a certified two-sided punctured domain.
///
/// Its omitted tail is O(x^(order + 1)); retained coefficients may include a
/// finite principal part.
pub type AsymptoticSeries = LaurentSeries;

/// Computes a sound Laurent expansion at zero through a nonnegative exponent.
///
/// Supported expressions are rational constants, the selected variable,
/// addition, multiplication, signed integer powers, nonvanishing rational powers
/// with rational constant terms, and the existing exp, sin, cos, and log Taylor
/// rules. Function arguments must be regular at zero; exp, sin, or cos of a pole
/// are rejected as essential singularities, while log of a zero or pole is
/// rejected as logarithmic. Negative powers require a determined nonzero
/// leading Laurent coefficient.
///
/// Successful results certify that inherited restrictions hold on both sides
/// for some unspecified puncture radius. Supported sign and nonzero conditions
/// are checked from exact local leading terms; arbitrary opaque predicates are
/// rejected. Coefficients are exact rationals and the omitted tail is
/// O(x^(order + 1)) on both sides. No convergence radius or error constant is
/// computed. The requested order is capped at 256, expression size at 4096
/// nodes, and intermediate nonzero terms at 4096. Power magnitude and Taylor
/// recurrence order use the existing limits 4096 and 512. The Taylor precision
/// grows on demand up to min(512, requested order + 256); pole valuations can
/// lower the certified output order and produce an InsufficientExpansionOrder error.
pub fn laurent_series(
    expression: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<LaurentSeries, LaurentError> {
    with_laurent_precision(expression, variable, order, |evaluator| {
        evaluator.evaluate_series(expression, order, expression.domain_conditions().to_vec())
    })
}

/// Computes an exact asymptotic expansion at zero through order.
///
/// The supported grammar, domain certification, resource bounds, and remainder
/// semantics are identical to laurent_series.
pub fn asymptotic_series(
    expression: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<AsymptoticSeries, LaurentError> {
    laurent_series(expression, variable, order)
}

fn with_laurent_precision<T>(
    expression: &Expr,
    variable: &Symbol,
    order: usize,
    expand: impl Fn(LaurentEvaluator<'_>) -> Result<T, LaurentError>,
) -> Result<T, LaurentError> {
    if order > MAX_LAURENT_SERIES_ORDER {
        return Err(LaurentError::OrderLimitExceeded {
            requested: order,
            maximum: MAX_LAURENT_SERIES_ORDER,
        });
    }
    let nodes = expression.node_count();
    if nodes > MAX_LAURENT_EXPRESSION_NODES {
        return Err(LaurentError::ExpressionLimitExceeded {
            requested: nodes,
            maximum: MAX_LAURENT_EXPRESSION_NODES,
        });
    }

    let max_recurrence_order = (order + MAX_LAURENT_SERIES_ORDER).min(MAX_INTERNAL_ORDER);
    let mut recurrence_order = order.max(8);
    loop {
        let result = expand(LaurentEvaluator::new(variable, recurrence_order));
        if recurrence_order == max_recurrence_order
            || !result.as_ref().is_err_and(can_extend_precision)
        {
            return result;
        }
        recurrence_order = (recurrence_order * 2).min(max_recurrence_order);
    }
}

fn can_extend_precision(error: &LaurentError) -> bool {
    matches!(
        error,
        LaurentError::InsufficientExpansionOrder { .. }
            | LaurentError::LeadingTermUndetermined { .. }
            | LaurentError::UncertifiedDomainCondition { .. }
            // A not-yet-known leading term can be reported with these
            // placeholder valuations when testing regularity at zero.
            | LaurentError::UnsupportedEssentialSingularity { valuation: -1, .. }
            | LaurentError::UnsupportedLogarithmicSingularity { valuation: None }
    )
}

const MAX_INTERNAL_ORDER: usize = MAX_TAYLOR_SERIES_ORDER;
fn canonical_domain_conditions(
    conditions: impl IntoIterator<Item = DomainCondition>,
) -> Vec<DomainCondition> {
    let mut pending = conditions.into_iter().collect::<Vec<_>>();
    let mut result = BTreeSet::new();
    while let Some(condition) = pending.pop() {
        if result.insert(condition.clone()) {
            match &condition {
                DomainCondition::NonZero(expr) => {
                    pending.extend(expr.domain_conditions().iter().cloned())
                }
                DomainCondition::Predicate { args, .. } => {
                    for arg in args.iter() {
                        pending.extend(arg.domain_conditions().iter().cloned());
                    }
                }
            }
        }
    }
    result.into_iter().collect()
}

#[cfg(test)]
mod tests;
