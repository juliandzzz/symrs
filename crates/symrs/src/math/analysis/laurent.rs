#![allow(clippy::mutable_key_type)] // Expr caches a derived hash without affecting equality.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, HashMap},
};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use thiserror::Error;

use crate::{DomainCondition, Expr, ExprView, FunctionSymbol, Symbol};

use crate::math::{
    MAX_TAYLOR_SERIES_ORDER, MAX_TAYLOR_SERIES_POWER_EXPONENT,
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    REAL_POWER_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE, SeriesError, TaylorSeries,
    taylor_series,
};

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
    /// The input to the Puiseux power expansion was not a fractional power.
    #[error("expected a fractional power for Puiseux expansion")]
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

/// Expands a real fractional power of a base with a rational Laurent expansion at zero.
/// Retains terms whose exponent from zero is at most `order`, without an
/// explicit remainder. The base must be certified on a two-sided punctured neighborhood;
/// remainder. The base must be certified on a two-sided punctured neighborhood;
/// the result represents the power on its locally valid real side(s), and retains
/// source and function domain conditions. The `real_power` head additionally
/// requires a strictly positive base even when its exponent is an exact fraction.
/// An algebraic leading coefficient is kept exact.
pub fn puiseux_power_series(
    expression: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<Expr, LaurentError> {
    let (base, exponent, domain) = match expression.view() {
        ExprView::RationalPow { base, exponent } => (base, exponent, None),
        ExprView::Function {
            function,
            args: [base, exponent],
        } if function.name() == "real_power"
            && let Some(value) = exponent.as_rational()
            && !value.is_integer() =>
        {
            let positive_base = DomainCondition::predicate(
                REAL_POWER_DOMAIN_PREDICATE,
                [base.clone(), exponent.clone()],
            );
            (base, value, Some(positive_base))
        }
        _ => return Err(LaurentError::ExpectedRationalPower),
    };
    check_rational_power_magnitude(exponent)?;
    with_laurent_precision(expression, variable, order, |mut evaluator| {
        let data = evaluator.evaluate(base)?;
        let mut pending = base.domain_conditions().to_vec();
        evaluator.verify_domain_conditions(&mut pending)?;
        let result = puiseux_power(&data, exponent, domain.is_some(), variable, order)?;
        Ok(result.with_conditions(
            expression
                .domain_conditions()
                .iter()
                .cloned()
                .chain(evaluator.function_domain_conditions)
                .chain(domain.clone()),
        ))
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
const MAX_EXPONENT_MAGNITUDE: i64 = MAX_LAURENT_EXPONENT_MAGNITUDE;
const INFINITY: i64 = i64::MAX;

#[derive(Clone)]
struct LaurentData {
    lower_bound: i64,
    known_through: i64,
    coefficients: BTreeMap<i64, BigRational>,
}

impl LaurentData {
    fn rational(value: BigRational) -> Self {
        let coefficients = if value.is_zero() {
            BTreeMap::new()
        } else {
            BTreeMap::from([(0, value)])
        };
        Self {
            lower_bound: coefficients
                .first_key_value()
                .map_or(INFINITY, |(&degree, _)| degree),
            known_through: INFINITY,
            coefficients,
        }
    }
    fn variable() -> Self {
        Self {
            lower_bound: 1,
            known_through: INFINITY,
            coefficients: BTreeMap::from([(1, BigRational::one())]),
        }
    }
    fn zero() -> Self {
        Self::rational(BigRational::zero())
    }
    fn one() -> Self {
        Self::rational(BigRational::one())
    }
    fn coefficient(&self, degree: i64) -> BigRational {
        self.coefficients
            .get(&degree)
            .cloned()
            .unwrap_or_else(BigRational::zero)
    }
    fn valuation(&self) -> Option<(i64, BigRational)> {
        self.coefficients
            .first_key_value()
            .map(|(&degree, c)| (degree, c.clone()))
    }
    fn two_sided_sign(&self) -> Result<Option<Ordering>, LaurentError> {
        match self.valuation() {
            Some((valuation, _)) if valuation % 2 != 0 => Ok(None),
            Some((_, leading)) => Ok(Some(leading.cmp(&BigRational::zero()))),
            None if self.exact() => Ok(Some(Ordering::Equal)),
            None => Err(self.undetermined_leading_term()),
        }
    }
    fn undetermined_leading_term(&self) -> LaurentError {
        LaurentError::LeadingTermUndetermined {
            through: i32::try_from(self.known_through).expect("bounded finite precision"),
        }
    }
    fn exact(&self) -> bool {
        self.known_through == INFINITY
    }
    fn exact_constant(&self) -> bool {
        self.exact() && self.coefficients.keys().all(|degree| *degree == 0)
    }
}

struct LaurentEvaluator<'a> {
    variable: &'a Symbol,
    recurrence_order: usize,
    memo: HashMap<Expr, LaurentData>,
    function_domain_conditions: BTreeSet<DomainCondition>,
}

impl<'a> LaurentEvaluator<'a> {
    fn new(variable: &'a Symbol, recurrence_order: usize) -> Self {
        Self {
            variable,
            recurrence_order,
            memo: HashMap::new(),
            function_domain_conditions: BTreeSet::new(),
        }
    }
    fn evaluate_series(
        mut self,
        expression: &Expr,
        order: usize,
        source_domain_conditions: Vec<DomainCondition>,
    ) -> Result<LaurentSeries, LaurentError> {
        let expansion = self.evaluate(expression)?;
        let mut pending = source_domain_conditions.clone();
        pending.extend(self.function_domain_conditions.iter().cloned());
        self.verify_domain_conditions(&mut pending)?;

        let order_i32 = i32::try_from(order).expect("bounded order fits i32");
        if expansion.known_through != INFINITY && expansion.known_through < i64::from(order_i32) {
            return Err(LaurentError::InsufficientExpansionOrder {
                requested: order_i32,
                maximum: to_i32(expansion.known_through)?,
            });
        }
        let lowest_exponent = if expansion.lower_bound == INFINITY {
            0
        } else {
            to_i32(expansion.lower_bound.min(0))?
        };
        let coefficients = expansion
            .coefficients
            .into_iter()
            .filter_map(|(exponent, coefficient)| {
                (exponent >= i64::from(lowest_exponent) && exponent <= i64::from(order_i32))
                    .then(|| Ok((to_i32(exponent)?, coefficient)))
            })
            .collect::<Result<_, LaurentError>>()?;
        let function_domain_conditions = self
            .function_domain_conditions
            .into_iter()
            .collect::<Vec<_>>();
        let domain_conditions = canonical_domain_conditions(
            source_domain_conditions
                .iter()
                .chain(function_domain_conditions.iter())
                .cloned(),
        );
        Ok(LaurentSeries {
            variable: self.variable.clone(),
            order,
            lowest_exponent,
            coefficients,
            source_domain_conditions,
            function_domain_conditions,
            domain_conditions,
        })
    }
    fn evaluate(&mut self, expr: &Expr) -> Result<LaurentData, LaurentError> {
        if let Some(value) = self.memo.get(expr) {
            return Ok(value.clone());
        }
        let result = match expr.view() {
            ExprView::Rational(value) => LaurentData::rational(value.clone()),
            ExprView::Symbol(symbol) if symbol == self.variable => LaurentData::variable(),
            ExprView::Symbol(symbol) => {
                return Err(LaurentError::UnsupportedSymbol {
                    symbol: symbol.name().to_owned(),
                });
            }
            ExprView::Add(terms) => {
                let mut result = LaurentData::zero();
                for term in terms {
                    result = add_laurent(&result, &self.evaluate(term)?)?;
                }
                result
            }
            ExprView::Mul(factors) => {
                let mut result = LaurentData::one();
                for factor in factors {
                    result = multiply_laurent(&result, &self.evaluate(factor)?)?;
                }
                result
            }
            ExprView::Pow { base, exponent } => {
                power_laurent(&self.evaluate(base)?, exponent, self.recurrence_order)?
            }
            ExprView::RationalPow { base, exponent } => {
                regular_rational_power(&self.evaluate(base)?, exponent, self.recurrence_order)?
            }
            ExprView::Function { function, args } => self.evaluate_function(function, args)?,
        };
        self.memo.insert(expr.clone(), result.clone());
        Ok(result)
    }

    fn evaluate_function(
        &mut self,
        function: &FunctionSymbol,
        args: &[Expr],
    ) -> Result<LaurentData, LaurentError> {
        let name = function.name();
        if !matches!(name, "exp" | "log" | "sin" | "cos") {
            return Err(LaurentError::UnsupportedFunction {
                function: name.to_owned(),
            });
        }
        if args.len() != 1 {
            return Err(LaurentError::Taylor(
                SeriesError::UnsupportedFunctionArity {
                    function: name.to_owned(),
                    expected: 1,
                    actual: args.len(),
                },
            ));
        }
        let argument = &args[0];
        let data = self.evaluate(argument)?;
        let regular =
            (data.exact() || data.known_through >= 0) && !data.coefficients.keys().any(|&e| e < 0);
        if !regular {
            let valuation = data
                .valuation()
                .map(|(v, _)| v)
                .and_then(|v| i32::try_from(v).ok());
            if name == "log" {
                return Err(LaurentError::UnsupportedLogarithmicSingularity { valuation });
            }
            return Err(LaurentError::UnsupportedEssentialSingularity {
                function: name.to_owned(),
                valuation: valuation.unwrap_or(-1),
            });
        }
        if name == "log" && data.coefficient(0).is_zero() {
            return Err(LaurentError::UnsupportedLogarithmicSingularity {
                valuation: data.valuation().and_then(|(v, _)| i32::try_from(v).ok()),
            });
        }
        let order = if data.exact() {
            self.recurrence_order
        } else {
            usize::try_from(data.known_through.max(0).min(self.recurrence_order as i64))
                .expect("bounded order")
        };
        let polynomial = expansion_to_polynomial(&data, self.variable, order);
        let function_expr = Expr::apply(name, [polynomial]);
        let series = taylor_series(&function_expr, self.variable, order)?;
        if name == "log" {
            self.function_domain_conditions
                .insert(DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [argument.clone()],
                ));
        }
        Ok(function_data(name, &data, &series))
    }

    fn verify_domain_conditions(
        &mut self,
        pending: &mut Vec<DomainCondition>,
    ) -> Result<(), LaurentError> {
        let mut checked = BTreeSet::new();
        loop {
            while let Some(condition) = pending.pop() {
                if !checked.insert(condition.clone()) {
                    continue;
                }
                match &condition {
                    DomainCondition::NonZero(expr) => {
                        let data = self.evaluate(expr).map_err(|_| uncertified(&condition))?;
                        if data.valuation().is_none() {
                            return Err(uncertified(&condition));
                        }
                        pending.extend(expr.domain_conditions().iter().cloned());
                    }
                    DomainCondition::Predicate { name, args }
                        if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE && args.len() == 1 =>
                    {
                        let data = self
                            .evaluate(&args[0])
                            .map_err(|_| uncertified(&condition))?;
                        let positive = data
                            .valuation()
                            .is_some_and(|(v, c)| v % 2 == 0 && c.is_positive());
                        if !positive {
                            return Err(uncertified(&condition));
                        }
                        pending.extend(args[0].domain_conditions().iter().cloned());
                    }
                    DomainCondition::Predicate { name, args }
                        if name.as_ref() == RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE
                            && args.len() == 1 =>
                    {
                        let sign = self.evaluate(&args[0])?.two_sided_sign()?;
                        if !matches!(sign, Some(Ordering::Equal | Ordering::Greater)) {
                            return Err(uncertified(&condition));
                        }
                        pending.extend(args[0].domain_conditions().iter().cloned());
                    }
                    DomainCondition::Predicate { name, args }
                        if name.as_ref() == REAL_RATIONAL_POWER_DOMAIN_PREDICATE
                            && args.len() == 2
                            && args[1].as_rational().is_some() =>
                    {
                        let exponent = args[1].as_rational().expect("matched rational exponent");
                        let valid = match self.evaluate(&args[0])?.two_sided_sign()? {
                            Some(Ordering::Equal) => exponent.is_positive(),
                            Some(Ordering::Greater) => true,
                            Some(Ordering::Less) | None => !even_denominator(exponent),
                        };
                        if !valid {
                            return Err(uncertified(&condition));
                        }
                        pending.extend(args[0].domain_conditions().iter().cloned());
                        pending.extend(args[1].domain_conditions().iter().cloned());
                    }
                    DomainCondition::Predicate { name, .. } => {
                        return Err(LaurentError::UnsupportedDomainPredicate {
                            name: name.to_string(),
                        });
                    }
                }
                pending.extend(self.function_domain_conditions.iter().cloned());
            }
            let new = self
                .function_domain_conditions
                .iter()
                .filter(|c| !checked.contains(*c))
                .cloned()
                .collect::<Vec<_>>();
            if new.is_empty() {
                return Ok(());
            }
            pending.extend(new);
        }
    }
}

fn function_data(name: &str, argument: &LaurentData, series: &TaylorSeries) -> LaurentData {
    let coefficients = series
        .coefficients()
        .iter()
        .enumerate()
        .filter(|(_, coefficient)| !coefficient.is_zero())
        .map(|(degree, coefficient)| (degree as i64, coefficient.clone()))
        .collect::<BTreeMap<_, _>>();
    let exact = argument.exact_constant();
    let lower = if exact {
        coefficients
            .first_key_value()
            .map_or(INFINITY, |(&degree, _)| degree)
    } else {
        match name {
            "sin" => argument.lower_bound.max(1),
            "log" => 1,
            _ => 0,
        }
    };
    normalized_data(
        lower,
        if exact {
            INFINITY
        } else {
            series.order() as i64
        },
        coefficients,
    )
}

fn expansion_to_polynomial(data: &LaurentData, variable: &Symbol, order: usize) -> Expr {
    let x = Expr::symbol(variable.name());
    let terms = data
        .coefficients
        .iter()
        .filter(|(degree, _)| **degree >= 0 && **degree <= order as i64)
        .map(|(&degree, c)| {
            let coeff = Expr::from_normalized_rational(c.clone());
            if degree == 0 {
                coeff
            } else {
                let power = Expr::pow(x.clone(), BigInt::from(degree)).expect("positive power");
                Expr::mul([coeff, power])
            }
        });
    Expr::add(terms)
}

fn add_laurent(a: &LaurentData, b: &LaurentData) -> Result<LaurentData, LaurentError> {
    if a.lower_bound == INFINITY {
        return Ok(b.clone());
    }
    if b.lower_bound == INFINITY {
        return Ok(a.clone());
    }
    let known = a.known_through.min(b.known_through);
    let mut terms = BTreeMap::new();
    for (degree, coefficient) in a.coefficients.iter().chain(b.coefficients.iter()) {
        if *degree > known {
            continue;
        }
        let entry = terms.entry(*degree).or_insert_with(BigRational::zero);
        *entry += coefficient;
        if entry.is_zero() {
            terms.remove(degree);
        }
    }
    if terms.len() > MAX_LAURENT_SERIES_TERMS {
        return Err(LaurentError::TermLimitExceeded {
            maximum: MAX_LAURENT_SERIES_TERMS,
        });
    }
    let exact = a.exact() && b.exact();
    Ok(normalized_data(
        a.lower_bound.min(b.lower_bound),
        if exact { INFINITY } else { known },
        terms,
    ))
}

fn multiply_laurent(a: &LaurentData, b: &LaurentData) -> Result<LaurentData, LaurentError> {
    if a.lower_bound == INFINITY || b.lower_bound == INFINITY {
        return Ok(LaurentData::zero());
    }
    let lower = checked_exp_add(a.lower_bound, b.lower_bound)?;
    let known =
        bound_add(a.known_through, b.lower_bound).min(bound_add(b.known_through, a.lower_bound));
    let exact = a.exact() && b.exact();
    let mut terms = BTreeMap::new();
    for (&i, x) in &a.coefficients {
        for (&j, y) in &b.coefficients {
            let degree = checked_exp_add(i, j)?;
            if degree > known {
                continue;
            }
            let product = x * y;
            let entry = terms.entry(degree).or_insert_with(BigRational::zero);
            *entry += product;
            if entry.is_zero() {
                terms.remove(&degree);
            }
            if terms.len() > MAX_LAURENT_SERIES_TERMS {
                return Err(LaurentError::TermLimitExceeded {
                    maximum: MAX_LAURENT_SERIES_TERMS,
                });
            }
        }
    }
    Ok(normalized_data(
        lower,
        if exact { INFINITY } else { known },
        terms,
    ))
}

fn power_laurent(
    base: &LaurentData,
    exponent: &BigInt,
    recurrence_order: usize,
) -> Result<LaurentData, LaurentError> {
    let magnitude = exponent.abs();
    if magnitude > BigInt::from(MAX_TAYLOR_SERIES_POWER_EXPONENT) {
        return Err(LaurentError::PowerLimitExceeded {
            requested: magnitude,
            maximum: MAX_TAYLOR_SERIES_POWER_EXPONENT,
        });
    }
    let n = magnitude.to_u32().expect("bounded exponent fits u32");
    if exponent.is_zero() {
        return Ok(LaurentData::one());
    }
    if exponent.is_positive() {
        let mut result = LaurentData::one();
        let mut factor = base.clone();
        let mut remaining = n;
        while remaining > 0 {
            if remaining & 1 == 1 {
                result = multiply_laurent(&result, &factor)?;
            }
            remaining >>= 1;
            if remaining > 0 {
                factor = multiply_laurent(&factor, &factor)?;
            }
        }
        return Ok(result);
    }
    let (valuation, leading) =
        base.valuation()
            .ok_or_else(|| LaurentError::LeadingTermUndetermined {
                through: to_i32(base.known_through).unwrap_or(recurrence_order as i32),
            })?;
    let signed = -i64::from(n);
    let result_valuation = checked_exp_mul(valuation, signed)?;
    if base.exact() && base.coefficients.len() == 1 {
        return Ok(normalized_data(
            result_valuation,
            INFINITY,
            BTreeMap::from([(result_valuation, rational_power(leading, signed)?)]),
        ));
    }
    let available = if base.known_through == INFINITY {
        recurrence_order
    } else {
        usize::try_from(
            (base.known_through - valuation)
                .max(0)
                .min(recurrence_order as i64),
        )
        .expect("bounded recurrence order")
    };
    let unit = (0..=available)
        .map(|degree| base.coefficient(valuation + degree as i64))
        .collect::<Vec<_>>();
    let coefficients = power_regular_series(&unit, signed, available)?;
    let known = checked_exp_add(result_valuation, available as i64)?;
    let terms = coefficients
        .into_iter()
        .enumerate()
        .filter_map(|(degree, c)| {
            (!c.is_zero()).then(|| Ok((checked_exp_add(result_valuation, degree as i64)?, c)))
        })
        .collect::<Result<BTreeMap<_, _>, LaurentError>>()?;
    Ok(normalized_data(result_valuation, known, terms))
}

fn puiseux_power(
    base: &LaurentData,
    exponent: &BigRational,
    positive_base_only: bool,
    variable: &Symbol,
    order: usize,
) -> Result<Expr, LaurentError> {
    let Some((valuation, leading)) = base.valuation() else {
        if base.exact() && positive_base_only {
            return Err(LaurentError::NoRealPowerBranch);
        }
        return zero_base_power(base, exponent).map(|()| Expr::integer(0));
    };
    let shift = exponent * BigInt::from(valuation);
    if positive_base_only && leading.is_negative() && valuation % 2 == 0 {
        return Err(LaurentError::NoRealPowerBranch);
    }
    let x = Expr::symbol(variable.name());
    let monomial = power_monomial(&x, valuation, &leading, &shift, exponent)?;
    let remaining = BigRational::from_integer(BigInt::from(order)) - &shift;
    if remaining.is_negative() {
        return Ok(Expr::integer(0));
    }
    let order = remaining
        .to_integer()
        .to_usize()
        .expect("bounded relative order");
    let unit = unit_rational_power(base, valuation, &leading, exponent, order)?;
    let unit = Expr::add(unit.into_iter().enumerate().filter_map(|(degree, c)| {
        if c.is_zero() {
            None
        } else if degree == 0 {
            Some(Expr::from_normalized_rational(c))
        } else {
            let power = Expr::pow(x.clone(), BigInt::from(degree)).expect("positive power");
            Some(Expr::mul([Expr::from_normalized_rational(c), power]))
        }
    }));
    Ok(Expr::mul([monomial, unit]))
}

fn power_monomial(
    x: &Expr,
    valuation: i64,
    leading: &BigRational,
    shift: &BigRational,
    exponent: &BigRational,
) -> Result<Expr, LaurentError> {
    let even = even_denominator(exponent);
    if even && leading.is_negative() && valuation % 2 == 0 {
        return Err(LaurentError::NoRealPowerBranch);
    }
    let (coordinate, degree) = if even && valuation != 0 && valuation % 2 == 0 {
        // A reduced exponent alone can lose the absolute value (e.g. sqrt(x²)).
        let square = Expr::pow(x.clone(), 2).expect("positive power");
        (square, shift / BigInt::from(2))
    } else if even && leading.is_negative() {
        (Expr::mul([Expr::integer(-1), x.clone()]), shift.clone())
    } else {
        (x.clone(), shift.clone())
    };
    let constant = if even { leading.abs() } else { leading.clone() };
    let constant = Expr::pow_rational(Expr::from_normalized_rational(constant), exponent.clone())
        .expect("nonzero constant on its real branch");
    if degree.is_zero() {
        Ok(constant)
    } else {
        let coordinate = Expr::pow_rational(coordinate, degree).expect("symbolic coordinate");
        Ok(Expr::mul([constant, coordinate]))
    }
}

fn regular_rational_power(
    base: &LaurentData,
    exponent: &BigRational,
    order: usize,
) -> Result<LaurentData, LaurentError> {
    check_rational_power_magnitude(exponent)?;
    let Some((valuation, leading)) = base.valuation() else {
        return zero_base_power(base, exponent).map(|()| LaurentData::zero());
    };
    if valuation != 0 {
        return Err(LaurentError::UnsupportedFunction {
            function: "rational power of a zero or pole".to_owned(),
        });
    }
    if leading.is_negative() && even_denominator(exponent) {
        return Err(LaurentError::NoRealPowerBranch);
    }
    let constant = Expr::pow_rational(
        Expr::from_normalized_rational(leading.clone()),
        exponent.clone(),
    )
    .expect("nonzero constant on its real branch");
    let constant = constant
        .as_rational()
        .ok_or(LaurentError::NonRationalPowerCoefficient)?;
    if base.exact_constant() {
        return Ok(LaurentData::rational(constant.clone()));
    }
    let order = base.known_through.min(order as i64);
    let terms = unit_rational_power(base, 0, &leading, exponent, order as usize)?
        .into_iter()
        .enumerate()
        .map(|(degree, coefficient)| (degree as i64, coefficient * constant))
        .collect();
    Ok(normalized_data(0, order, terms))
}

fn zero_base_power(base: &LaurentData, exponent: &BigRational) -> Result<(), LaurentError> {
    if !base.exact() {
        return Err(base.undetermined_leading_term());
    }
    if exponent.is_positive() {
        Ok(())
    } else {
        Err(LaurentError::NoRealPowerBranch)
    }
}

fn unit_rational_power(
    base: &LaurentData,
    valuation: i64,
    leading: &BigRational,
    exponent: &BigRational,
    order: usize,
) -> Result<Vec<BigRational>, LaurentError> {
    if base.exact() && base.coefficients.len() == 1 {
        return Ok(vec![BigRational::one()]);
    }
    if order > MAX_INTERNAL_ORDER {
        return Err(LaurentError::OrderLimitExceeded {
            requested: order,
            maximum: MAX_INTERNAL_ORDER,
        });
    }
    let needed = valuation + order as i64;
    if needed > base.known_through {
        return Err(LaurentError::InsufficientExpansionOrder {
            requested: to_i32(needed)?,
            maximum: to_i32(base.known_through)?,
        });
    }
    let normalized = (1..=order)
        .map(|degree| base.coefficient(valuation + degree as i64) / leading)
        .collect::<Vec<_>>();
    let mut result = Vec::with_capacity(order + 1);
    result.push(BigRational::one());
    // The generalized binomial coefficients satisfy U (U^a)' = a U' U^a.
    let exponent_plus_one = exponent + BigRational::one();
    for degree in 1..=order {
        let n = BigInt::from(degree);
        let coefficient: BigRational = (1..=degree)
            .filter(|&j| !normalized[j - 1].is_zero())
            .map(|j| {
                let weight = &exponent_plus_one * BigInt::from(j) - &n;
                weight * &normalized[j - 1] * &result[degree - j]
            })
            .sum();
        result.push(coefficient / n);
    }
    Ok(result)
}

fn even_denominator(exponent: &BigRational) -> bool {
    (exponent.denom() % 2u8).is_zero()
}

fn check_rational_power_magnitude(exponent: &BigRational) -> Result<(), LaurentError> {
    let magnitude = exponent.numer().abs();
    if magnitude > BigInt::from(MAX_TAYLOR_SERIES_POWER_EXPONENT) {
        return Err(LaurentError::PowerLimitExceeded {
            requested: magnitude,
            maximum: MAX_TAYLOR_SERIES_POWER_EXPONENT,
        });
    }
    Ok(())
}

fn power_regular_series(
    input: &[BigRational],
    exponent: i64,
    order: usize,
) -> Result<Vec<BigRational>, LaurentError> {
    let mut factor = if exponent < 0 {
        inverse_series(input, order)?
    } else {
        input.to_vec()
    };
    let mut result = vec![BigRational::zero(); order + 1];
    result[0] = BigRational::one();
    let mut remaining = exponent.unsigned_abs();
    while remaining > 0 {
        if remaining & 1 == 1 {
            result = multiply_series(&result, &factor, order);
        }
        remaining >>= 1;
        if remaining > 0 {
            factor = multiply_series(&factor, &factor, order);
        }
    }
    Ok(result)
}

fn inverse_series(input: &[BigRational], order: usize) -> Result<Vec<BigRational>, LaurentError> {
    let constant = input[0].clone();
    if constant.is_zero() {
        return Err(LaurentError::LeadingTermUndetermined {
            through: order as i32,
        });
    }
    let mut result = vec![BigRational::zero(); order + 1];
    result[0] = BigRational::one() / &constant;
    for degree in 1..=order {
        let mut sum = BigRational::zero();
        for j in 1..=degree {
            sum += &input[j] * &result[degree - j];
        }
        result[degree] = -sum / &constant;
    }
    Ok(result)
}

fn multiply_series(a: &[BigRational], b: &[BigRational], order: usize) -> Vec<BigRational> {
    let mut result = vec![BigRational::zero(); order + 1];
    for (i, x) in a.iter().enumerate().take(order + 1) {
        if !x.is_zero() {
            for (j, y) in b.iter().enumerate().take(order + 1 - i) {
                if !y.is_zero() {
                    result[i + j] += x * y;
                }
            }
        }
    }
    result
}

fn rational_power(value: BigRational, exponent: i64) -> Result<BigRational, LaurentError> {
    if value.is_zero() {
        return Err(LaurentError::LeadingTermUndetermined { through: 0 });
    }
    let mut factor = if exponent < 0 {
        BigRational::one() / value
    } else {
        value
    };
    let mut result = BigRational::one();
    let mut remaining = exponent.unsigned_abs();
    while remaining > 0 {
        if remaining & 1 == 1 {
            result *= &factor;
        }
        remaining >>= 1;
        if remaining > 0 {
            factor = &factor * &factor;
        }
    }
    Ok(result)
}

fn normalized_data(
    mut lower: i64,
    known: i64,
    mut terms: BTreeMap<i64, BigRational>,
) -> LaurentData {
    terms.retain(|degree, c| !c.is_zero() && (known == INFINITY || *degree <= known));
    if let Some((&leading, _)) = terms.first_key_value() {
        lower = leading;
    } else if known == INFINITY {
        lower = INFINITY;
    }
    LaurentData {
        lower_bound: lower,
        known_through: known,
        coefficients: terms,
    }
}

fn bound_add(bound: i64, amount: i64) -> i64 {
    if bound == INFINITY {
        INFINITY
    } else {
        bound.saturating_add(amount)
    }
}
fn checked_exp_add(a: i64, b: i64) -> Result<i64, LaurentError> {
    let n = a
        .checked_add(b)
        .ok_or(LaurentError::ExponentLimitExceeded {
            requested: i64::MAX,
            maximum: MAX_EXPONENT_MAGNITUDE,
        })?;
    check_exp(n)
}
fn checked_exp_mul(a: i64, b: i64) -> Result<i64, LaurentError> {
    let n = a
        .checked_mul(b)
        .ok_or(LaurentError::ExponentLimitExceeded {
            requested: i64::MAX,
            maximum: MAX_EXPONENT_MAGNITUDE,
        })?;
    check_exp(n)
}
fn check_exp(n: i64) -> Result<i64, LaurentError> {
    if n.abs() > MAX_EXPONENT_MAGNITUDE {
        Err(LaurentError::ExponentLimitExceeded {
            requested: n,
            maximum: MAX_EXPONENT_MAGNITUDE,
        })
    } else {
        Ok(n)
    }
}
fn to_i32(n: i64) -> Result<i32, LaurentError> {
    i32::try_from(n).map_err(|_| LaurentError::ExponentLimitExceeded {
        requested: n,
        maximum: MAX_EXPONENT_MAGNITUDE,
    })
}
fn uncertified(condition: &DomainCondition) -> LaurentError {
    LaurentError::UncertifiedDomainCondition {
        condition: format!("{condition:?}"),
    }
}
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
#[path = "laurent_tests.rs"]
mod tests;
