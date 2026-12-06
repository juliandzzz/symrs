#![allow(clippy::mutable_key_type)] // Expr's derived OnceLock hash cache does not affect equality or hashing.

use std::{
    collections::{BTreeSet, HashMap},
    mem::size_of,
    sync::Arc,
};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use thiserror::Error;

use crate::math::REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE;
use crate::{DomainCondition, Expr, ExprView, FunctionSymbol, Symbol};

/// Largest order accepted by the exact quadratic-time series algorithms.
pub const MAX_TAYLOR_SERIES_ORDER: usize = 512;

/// Largest absolute signed integer exponent accepted by series powering.
pub const MAX_TAYLOR_SERIES_POWER_EXPONENT: u32 = 4096;

const MAX_POLYLOG_COMPOSITION_ORDER: usize = 64;
const MAX_POLYLOG_SERIES_WEIGHT: u32 = 128;

/// Errors returned by exact formal Taylor-series construction.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SeriesError {
    /// The expression contains a symbol other than the expansion variable.
    #[error("symbol {symbol} is not a rational coefficient or the expansion variable")]
    UnsupportedSymbol { symbol: String },
    /// A function head has no series rule in the supported grammar.
    #[error("no formal Taylor-series rule is defined for function {function}")]
    UnsupportedFunction { function: String },
    /// A supported function was called with the wrong number of arguments.
    #[error("function {function} expects {expected} argument, received {actual}")]
    UnsupportedFunctionArity {
        /// Name of the malformed function application.
        function: String,
        /// Required argument count.
        expected: usize,
        /// Supplied argument count.
        actual: usize,
    },
    /// A composition would require a non-rational constant such as exp(1).
    #[error("formal {function} composition requires constant term {expected}, received {actual}")]
    UnsupportedConstantTerm {
        /// Function whose rational formal-series precondition was violated.
        function: String,
        /// Required constant term.
        expected: Box<BigRational>,
        /// Actual constant term.
        actual: Box<BigRational>,
    },
    /// A negative power attempted to invert a series with zero constant term.
    #[error("cannot compute {operation}: the series constant term is zero")]
    NonInvertibleConstantTerm {
        /// Operation that required the inverse.
        operation: String,
    },
    /// Requested work exceeds a documented deterministic resource bound.
    #[error("Taylor-series order {requested} exceeds the supported maximum {maximum}")]
    OrderLimitExceeded {
        /// Requested truncation order.
        requested: usize,
        /// Maximum supported truncation order.
        maximum: usize,
    },
    /// The absolute power exponent exceeds the documented work bound.
    #[error("absolute power exponent {requested} exceeds the supported maximum {maximum}")]
    PowerLimitExceeded {
        /// Requested absolute exponent.
        requested: BigInt,
        /// Maximum supported absolute exponent.
        maximum: u32,
    },
}

/// Work and coefficient-storage estimates from one formal series computation.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TaylorSeriesStatistics {
    /// Number of distinct expression nodes evaluated and memoized.
    pub evaluated_nodes: usize,
    /// Number of expression lookups served by the DAG memo.
    pub memo_hits: usize,
    /// Estimated BigRational coefficient payload held in memoized intermediates.
    /// This excludes map/Arc overhead and transient arithmetic allocations.
    pub estimated_memo_coefficient_bytes: usize,
    /// Maximum numerator-or-denominator bit length among memoized coefficients.
    pub maximum_intermediate_coefficient_bits: u64,
}

/// Exact coefficients of a univariate formal series modulo `(x - center)^(order + 1)`.
///
/// Coefficients are stored from degree zero through the requested order.
/// Domain conditions describe the source expression and function-domain
/// requirements; they do not assert that the source is defined at the center.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TaylorSeries {
    variable: Symbol,
    center: BigRational,
    order: usize,
    coefficients: Vec<BigRational>,
    source_domain_conditions: Vec<DomainCondition>,
    function_domain_conditions: Vec<DomainCondition>,
    domain_conditions: Vec<DomainCondition>,
    statistics: TaylorSeriesStatistics,
}

impl TaylorSeries {
    /// The exact rational expansion center.
    pub fn center(&self) -> &BigRational {
        &self.center
    }

    /// Exact coefficients indexed by degree, including zero coefficients.
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    /// Coefficient at degree d, or None when d exceeds the truncation order.
    pub fn coefficient(&self, degree: usize) -> Option<&BigRational> {
        self.coefficients.get(degree)
    }

    /// Highest represented degree.
    pub fn order(&self) -> usize {
        self.order
    }

    /// Original restrictions attached to the input expression.
    pub fn source_domain_conditions(&self) -> &[DomainCondition] {
        &self.source_domain_conditions
    }

    /// Additional requirements induced by supported real function semantics.
    pub fn function_domain_conditions(&self) -> &[DomainCondition] {
        &self.function_domain_conditions
    }

    /// Canonical union of source and function-domain requirements.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.domain_conditions
    }

    /// Evaluation counts and approximate intermediate coefficient storage.
    pub fn statistics(&self) -> &TaylorSeriesStatistics {
        &self.statistics
    }

    /// Converts the retained coefficients to a polynomial Expr and attaches
    /// the full domain-condition set to that expression.
    pub fn to_expr(&self) -> Expr {
        let displacement = Expr::add([
            Expr::symbol(self.variable.name()),
            Expr::from_normalized_rational(-&self.center),
        ]);
        let terms = self
            .coefficients
            .iter()
            .enumerate()
            .filter(|(_, coefficient)| !coefficient.is_zero())
            .map(|(degree, coefficient)| {
                let coefficient = Expr::from_normalized_rational(coefficient.clone());
                if degree == 0 {
                    coefficient
                } else {
                    let power = Expr::pow(displacement.clone(), BigInt::from(degree))
                        .expect("positive polynomial degree is defined");
                    Expr::mul([coefficient, power])
                }
            });
        Expr::add(terms).with_conditions(self.domain_conditions.iter().cloned())
    }
}

/// Computes an exact formal Taylor series at zero, truncated modulo
/// x^(order + 1).
///
/// Supported values are rational constants, the expansion variable, addition,
/// multiplication, signed integer powers, exp(u), sin(u), and cos(u) when
/// u(0) = 0, plus log(v) when v(0) = 1. Other symbols/functions and function
/// compositions requiring non-rational constants are rejected. Negative powers
/// require an invertible series (a nonzero constant term). The order is capped
/// at [MAX_TAYLOR_SERIES_ORDER], and absolute power exponents at
/// [MAX_TAYLOR_SERIES_POWER_EXPONENT].
///
/// Coefficients establish only formal equality in Q[x]/(x^(order + 1)); they
/// do not claim convergence, pointwise equality, or a remainder estimate.
/// Source domain conditions are preserved. Each supported log adds a
/// REAL_POSITIVE_DOMAIN_PREDICATE requirement on its original argument, without
/// attempting to prove or discharge it.
pub fn taylor_series(
    expression: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<TaylorSeries, SeriesError> {
    taylor_series_with_center(expression, variable, BigRational::zero(), order)
}

pub(crate) fn taylor_series_with_center(
    expression: &Expr,
    variable: &Symbol,
    center: BigRational,
    order: usize,
) -> Result<TaylorSeries, SeriesError> {
    if order > MAX_TAYLOR_SERIES_ORDER {
        return Err(SeriesError::OrderLimitExceeded {
            requested: order,
            maximum: MAX_TAYLOR_SERIES_ORDER,
        });
    }

    SeriesEvaluator::new(variable, center, order).evaluate_series(expression)
}

struct SeriesEvaluator<'a> {
    variable: &'a Symbol,
    center: BigRational,
    order: usize,
    memo: HashMap<Expr, Arc<[BigRational]>>,
    function_domain_conditions: BTreeSet<DomainCondition>,
    memo_hits: usize,
}

impl<'a> SeriesEvaluator<'a> {
    fn new(variable: &'a Symbol, center: BigRational, order: usize) -> Self {
        Self {
            variable,
            center,
            order,
            memo: HashMap::new(),
            function_domain_conditions: BTreeSet::new(),
            memo_hits: 0,
        }
    }

    fn evaluate_series(mut self, expression: &Expr) -> Result<TaylorSeries, SeriesError> {
        let coefficients = self.evaluate(expression)?;
        let source_domain_conditions = expression.domain_conditions().to_vec();
        let statistics = self.statistics();
        let function_domain_conditions: Vec<DomainCondition> =
            self.function_domain_conditions.into_iter().collect();
        let domain_conditions = canonical_domain_conditions(
            source_domain_conditions
                .iter()
                .chain(function_domain_conditions.iter())
                .cloned(),
        );
        Ok(TaylorSeries {
            variable: self.variable.clone(),
            center: self.center,
            order: self.order,
            coefficients: coefficients.to_vec(),
            source_domain_conditions,
            function_domain_conditions,
            domain_conditions,
            statistics,
        })
    }

    fn evaluate(&mut self, expression: &Expr) -> Result<Arc<[BigRational]>, SeriesError> {
        if let Some(coefficients) = self.memo.get(expression) {
            self.memo_hits += 1;
            return Ok(Arc::clone(coefficients));
        }

        let coefficients = match expression.view() {
            ExprView::Rational(value) => {
                let mut result = zero_series(self.order);
                result[0] = value.clone();
                result
            }
            ExprView::Symbol(symbol) if symbol == self.variable => {
                let mut result = zero_series(self.order);
                result[0] = self.center.clone();
                if self.order > 0 {
                    result[1] = BigRational::one();
                }
                result
            }
            ExprView::Symbol(symbol) => {
                return Err(SeriesError::UnsupportedSymbol {
                    symbol: symbol.name().to_owned(),
                });
            }
            ExprView::Add(terms) => {
                let mut result = zero_series(self.order);
                for term in terms {
                    let term = self.evaluate(term)?;
                    result = add_series(&result, &term);
                }
                result
            }
            ExprView::Mul(factors) => {
                let mut result = one_series(self.order);
                for factor in factors {
                    let factor = self.evaluate(factor)?;
                    result = multiply_series(&result, &factor, self.order);
                }
                result
            }
            ExprView::Pow { base, exponent } => {
                let base = self.evaluate(base)?;
                power_series(&base, exponent, self.order)?
            }
            ExprView::RationalPow { .. } => {
                return Err(SeriesError::UnsupportedFunction {
                    function: "rational power".to_owned(),
                });
            }
            ExprView::Function { function, args } => self.evaluate_function(function, args)?,
        };

        let coefficients: Arc<[BigRational]> = Arc::from(coefficients);
        self.memo
            .insert(expression.clone(), Arc::clone(&coefficients));
        Ok(coefficients)
    }

    fn evaluate_function(
        &mut self,
        function: &FunctionSymbol,
        arguments: &[Expr],
    ) -> Result<Vec<BigRational>, SeriesError> {
        let name = function.name();
        if name == "PolyLog" {
            return self.evaluate_polylog(arguments);
        }
        if !matches!(name, "exp" | "log" | "sin" | "cos" | "tan") {
            return Err(SeriesError::UnsupportedFunction {
                function: name.to_owned(),
            });
        }
        if arguments.len() != 1 {
            return Err(SeriesError::UnsupportedFunctionArity {
                function: name.to_owned(),
                expected: 1,
                actual: arguments.len(),
            });
        }

        let argument = &arguments[0];
        let argument_series = self.evaluate(argument)?;
        match name {
            "exp" => {
                require_constant_term(name, &argument_series[0], BigRational::zero())?;
                Ok(exp_series(&argument_series, self.order))
            }
            "log" => {
                require_constant_term(name, &argument_series[0], BigRational::one())?;
                self.function_domain_conditions
                    .insert(DomainCondition::predicate(
                        crate::math::REAL_POSITIVE_DOMAIN_PREDICATE,
                        [argument.clone()],
                    ));
                log_series(&argument_series, self.order)
            }
            "sin" => {
                require_constant_term(name, &argument_series[0], BigRational::zero())?;
                Ok(trig_series(&argument_series, self.order).0)
            }
            "cos" => {
                require_constant_term(name, &argument_series[0], BigRational::zero())?;
                Ok(trig_series(&argument_series, self.order).1)
            }
            "tan" => {
                require_constant_term(name, &argument_series[0], BigRational::zero())?;
                let (sine, cosine) = trig_series(&argument_series, self.order);
                self.function_domain_conditions
                    .insert(DomainCondition::NonZero(Expr::apply(
                        "cos",
                        [argument.clone()],
                    )));
                let inverse = inverse_series(&cosine, self.order, "formal tangent")?;
                Ok(multiply_series(&sine, &inverse, self.order))
            }
            _ => unreachable!("function name was checked above"),
        }
    }

    fn evaluate_polylog(&mut self, arguments: &[Expr]) -> Result<Vec<BigRational>, SeriesError> {
        let [weight, argument] = arguments else {
            return Err(SeriesError::UnsupportedFunctionArity {
                function: "PolyLog".into(),
                expected: 2,
                actual: arguments.len(),
            });
        };
        let Some(weight) = weight
            .as_rational()
            .and_then(|value| {
                value
                    .is_integer()
                    .then(|| value.to_integer().to_u32())
                    .flatten()
            })
            .filter(|weight| (2..=MAX_POLYLOG_SERIES_WEIGHT).contains(weight))
        else {
            return Err(SeriesError::UnsupportedFunction {
                function: "PolyLog of this weight".into(),
            });
        };
        if self.order > MAX_POLYLOG_COMPOSITION_ORDER {
            return Err(SeriesError::OrderLimitExceeded {
                requested: self.order,
                maximum: MAX_POLYLOG_COMPOSITION_ORDER,
            });
        }
        let inner = self.evaluate(argument)?;
        require_constant_term("PolyLog", &inner[0], BigRational::zero())?;
        self.function_domain_conditions
            .insert(DomainCondition::predicate(
                REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [argument.clone()],
            ));
        let mut composed = zero_series(self.order);
        for degree in (1..=self.order).rev() {
            composed[0] = BigRational::new(BigInt::one(), BigInt::from(degree).pow(weight));
            composed = multiply_series(&composed, &inner, self.order);
        }
        Ok(composed)
    }

    fn statistics(&self) -> TaylorSeriesStatistics {
        let mut estimated_memo_coefficient_bytes = 0usize;
        let mut maximum_intermediate_coefficient_bits = 0u64;
        for coefficients in self.memo.values() {
            estimated_memo_coefficient_bytes = estimated_memo_coefficient_bytes
                .saturating_add(coefficient_storage_bytes(coefficients));
            maximum_intermediate_coefficient_bits = maximum_intermediate_coefficient_bits
                .max(coefficients.iter().map(coefficient_bits).max().unwrap_or(0));
        }
        TaylorSeriesStatistics {
            evaluated_nodes: self.memo.len(),
            memo_hits: self.memo_hits,
            estimated_memo_coefficient_bytes,
            maximum_intermediate_coefficient_bits,
        }
    }
}

fn zero_series(order: usize) -> Vec<BigRational> {
    vec![BigRational::zero(); order + 1]
}

fn one_series(order: usize) -> Vec<BigRational> {
    let mut result = zero_series(order);
    result[0] = BigRational::one();
    result
}

fn add_series(left: &[BigRational], right: &[BigRational]) -> Vec<BigRational> {
    left.iter().zip(right).map(|(a, b)| a + b).collect()
}

fn multiply_series(left: &[BigRational], right: &[BigRational], order: usize) -> Vec<BigRational> {
    let mut result = zero_series(order);
    for (left_degree, left_coefficient) in left.iter().enumerate().take(order + 1) {
        if left_coefficient.is_zero() {
            continue;
        }
        for (right_degree, right_coefficient) in
            right.iter().enumerate().take(order + 1 - left_degree)
        {
            if !right_coefficient.is_zero() {
                result[left_degree + right_degree] += left_coefficient * right_coefficient;
            }
        }
    }
    result
}

fn inverse_series(
    series: &[BigRational],
    order: usize,
    operation: &str,
) -> Result<Vec<BigRational>, SeriesError> {
    if series[0].is_zero() {
        return Err(SeriesError::NonInvertibleConstantTerm {
            operation: operation.to_owned(),
        });
    }

    let mut result = zero_series(order);
    result[0] = BigRational::one() / &series[0];
    for degree in 1..=order {
        let mut sum = BigRational::zero();
        for input_degree in 1..=degree {
            sum += &series[input_degree] * &result[degree - input_degree];
        }
        result[degree] = -sum / &series[0];
    }
    Ok(result)
}

fn power_series(
    series: &[BigRational],
    exponent: &BigInt,
    order: usize,
) -> Result<Vec<BigRational>, SeriesError> {
    let magnitude = exponent.abs();
    if magnitude > BigInt::from(MAX_TAYLOR_SERIES_POWER_EXPONENT) {
        return Err(SeriesError::PowerLimitExceeded {
            requested: magnitude,
            maximum: MAX_TAYLOR_SERIES_POWER_EXPONENT,
        });
    }

    let mut remaining = magnitude.to_u32().expect("bounded exponent fits in u32");
    let mut factor = if exponent.is_negative() {
        inverse_series(series, order, "negative integer power")?
    } else {
        series.to_vec()
    };
    let mut result = one_series(order);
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

fn require_constant_term(
    function: &str,
    actual: &BigRational,
    expected: BigRational,
) -> Result<(), SeriesError> {
    if actual == &expected {
        return Ok(());
    }
    Err(SeriesError::UnsupportedConstantTerm {
        function: function.to_owned(),
        expected: Box::new(expected),
        actual: Box::new(actual.clone()),
    })
}

fn derivative_coefficients(series: &[BigRational], order: usize) -> Vec<BigRational> {
    let mut derivative = zero_series(order);
    for degree in 1..=order {
        derivative[degree - 1] = &series[degree] * BigRational::from_integer(BigInt::from(degree));
    }
    derivative
}

fn convolution_coefficient(
    left: &[BigRational],
    right: &[BigRational],
    degree: usize,
) -> BigRational {
    let mut result = BigRational::zero();
    for left_degree in 0..=degree {
        result += &left[left_degree] * &right[degree - left_degree];
    }
    result
}

fn divide_by_degree(value: BigRational, degree: usize) -> BigRational {
    value / BigRational::from_integer(BigInt::from(degree))
}

fn exp_series(argument: &[BigRational], order: usize) -> Vec<BigRational> {
    let derivative = derivative_coefficients(argument, order);
    let mut result = one_series(order);
    for degree in 1..=order {
        let (known_coefficients, current_and_future) = result.split_at_mut(degree);
        current_and_future[0] = divide_by_degree(
            convolution_coefficient(&derivative, known_coefficients, degree - 1),
            degree,
        );
    }
    result
}

fn log_series(argument: &[BigRational], order: usize) -> Result<Vec<BigRational>, SeriesError> {
    let inverse = inverse_series(argument, order, "formal logarithm")?;
    let derivative = derivative_coefficients(argument, order);
    let mut result = zero_series(order);
    for (degree, coefficient) in result.iter_mut().enumerate().skip(1) {
        *coefficient = divide_by_degree(
            convolution_coefficient(&derivative, &inverse, degree - 1),
            degree,
        );
    }
    Ok(result)
}

fn trig_series(argument: &[BigRational], order: usize) -> (Vec<BigRational>, Vec<BigRational>) {
    let derivative = derivative_coefficients(argument, order);
    let mut sine = zero_series(order);
    let mut cosine = one_series(order);
    for degree in 1..=order {
        sine[degree] = divide_by_degree(
            convolution_coefficient(&derivative, &cosine, degree - 1),
            degree,
        );
        cosine[degree] = -divide_by_degree(
            convolution_coefficient(&derivative, &sine, degree - 1),
            degree,
        );
    }
    (sine, cosine)
}

fn canonical_domain_conditions(
    conditions: impl IntoIterator<Item = DomainCondition>,
) -> Vec<DomainCondition> {
    let mut pending = conditions.into_iter().collect::<Vec<_>>();
    let mut normalized = BTreeSet::new();
    while let Some(condition) = pending.pop() {
        if normalized.insert(condition.clone()) {
            match &condition {
                DomainCondition::NonZero(expression) => {
                    pending.extend(expression.domain_conditions().iter().cloned());
                }
                DomainCondition::Predicate { args, .. } => {
                    for argument in args.iter() {
                        pending.extend(argument.domain_conditions().iter().cloned());
                    }
                }
            }
        }
    }
    normalized.into_iter().collect()
}

fn coefficient_bits(coefficient: &BigRational) -> u64 {
    coefficient.numer().bits().max(coefficient.denom().bits())
}

fn coefficient_storage_bytes(coefficients: &[BigRational]) -> usize {
    let limb_bytes = coefficients.iter().fold(0usize, |total, coefficient| {
        total
            .saturating_add(integer_storage_bytes(coefficient.numer().bits()))
            .saturating_add(integer_storage_bytes(coefficient.denom().bits()))
    });
    coefficients
        .len()
        .saturating_mul(size_of::<BigRational>())
        .saturating_add(limb_bytes)
}

fn integer_storage_bytes(bits: u64) -> usize {
    usize::try_from(bits.saturating_add(7) / 8).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use crate::{DomainCondition, Expr, Symbol};

    use super::{
        MAX_TAYLOR_SERIES_ORDER, MAX_TAYLOR_SERIES_POWER_EXPONENT, SeriesError, inverse_series,
        multiply_series, taylor_series,
    };

    use crate::math::REAL_POSITIVE_DOMAIN_PREDICATE;

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    fn rational_expr(numerator: i64, denominator: i64) -> Expr {
        Expr::from_rational(rational(numerator, denominator)).expect("nonzero test denominator")
    }

    fn power(base: Expr, exponent: i64) -> Expr {
        Expr::pow(base, exponent).expect("test power is defined")
    }

    fn positive(argument: Expr) -> DomainCondition {
        DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [argument])
    }

    fn assert_coefficients(
        expression: &Expr,
        variable: &Symbol,
        order: usize,
        expected: &[(i64, i64)],
    ) {
        let series = taylor_series(expression, variable, order).expect("supported series");
        let expected = expected
            .iter()
            .map(|(numerator, denominator)| rational(*numerator, *denominator))
            .collect::<Vec<_>>();
        assert_eq!(series.coefficients(), expected.as_slice());
    }

    #[test]
    fn tangent_and_polylogarithm_use_exact_local_coefficients() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        assert_coefficients(
            &Expr::apply("tan", [x.clone()]),
            &variable,
            3,
            &[(0, 1), (1, 1), (0, 1), (1, 3)],
        );
        let li = crate::math::special::polylog::polylog(2, x.clone()).unwrap();
        assert_coefficients(&li, &variable, 3, &[(0, 1), (1, 1), (1, 4), (1, 9)]);
        let li = crate::math::special::polylog::polylog(3, x.clone() + &Expr::pow(x, 2).unwrap())
            .unwrap();
        assert_coefficients(&li, &variable, 3, &[(0, 1), (1, 1), (9, 8), (31, 108)]);
    }

    #[test]
    fn basic_rational_series_match_exact_known_coefficients() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");

        let exp_x = Expr::apply("exp", [x.clone()]);
        let exp = taylor_series(&exp_x, &variable, 3).expect("exp series");
        assert_coefficients(&exp_x, &variable, 3, &[(1, 1), (1, 1), (1, 2), (1, 6)]);
        assert_eq!(exp.order(), 3);
        assert_eq!(exp.coefficient(3), Some(&rational(1, 6)));
        assert_eq!(exp.coefficient(4), None);
        assert_eq!(
            exp.to_expr(),
            Expr::add([
                Expr::integer(1),
                x.clone(),
                Expr::mul([rational_expr(1, 2), power(x.clone(), 2)]),
                Expr::mul([rational_expr(1, 6), power(x.clone(), 3)]),
            ])
        );

        let one_plus_x = Expr::add([Expr::integer(1), x.clone()]);
        let log = Expr::apply("log", [one_plus_x.clone()]);
        let log_series = taylor_series(&log, &variable, 4).expect("log series");
        assert_eq!(
            log_series.coefficients(),
            &[
                rational(0, 1),
                rational(1, 1),
                rational(-1, 2),
                rational(1, 3),
                rational(-1, 4),
            ]
        );
        let log_guard = positive(one_plus_x.clone());
        assert!(log_series.source_domain_conditions().is_empty());
        assert_eq!(
            log_series.function_domain_conditions(),
            std::slice::from_ref(&log_guard)
        );
        assert_eq!(
            log_series.domain_conditions(),
            std::slice::from_ref(&log_guard)
        );
        assert_eq!(
            log_series.to_expr().domain_conditions(),
            std::slice::from_ref(&log_guard)
        );

        let sin = Expr::apply("sin", [x.clone()]);
        assert_coefficients(
            &sin,
            &variable,
            5,
            &[(0, 1), (1, 1), (0, 1), (-1, 6), (0, 1), (1, 120)],
        );

        let cos = Expr::apply("cos", [x.clone()]);
        assert_coefficients(
            &cos,
            &variable,
            4,
            &[(1, 1), (0, 1), (-1, 2), (0, 1), (1, 24)],
        );

        let one_minus_x = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), x])]);
        let geometric = power(one_minus_x, -1);
        assert_coefficients(
            &geometric,
            &variable,
            4,
            &[(1, 1), (1, 1), (1, 1), (1, 1), (1, 1)],
        );
    }

    #[test]
    fn nested_compositions_and_rational_functions_are_exact() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");

        let exp_square = Expr::apply("exp", [power(x.clone(), 2)]);
        assert_coefficients(
            &exp_square,
            &variable,
            6,
            &[(1, 1), (0, 1), (1, 1), (0, 1), (1, 2), (0, 1), (1, 6)],
        );

        let exp_sin = Expr::apply("exp", [Expr::apply("sin", [x.clone()])]);
        assert_coefficients(
            &exp_sin,
            &variable,
            5,
            &[(1, 1), (1, 1), (1, 2), (0, 1), (-1, 8), (-1, 15)],
        );

        let log_square = Expr::apply("log", [Expr::add([Expr::integer(1), power(x.clone(), 2)])]);
        assert_coefficients(
            &log_square,
            &variable,
            6,
            &[(0, 1), (0, 1), (1, 1), (0, 1), (-1, 2), (0, 1), (1, 3)],
        );

        let sin_cos = Expr::mul([
            Expr::apply("sin", [x.clone()]),
            Expr::apply("cos", [x.clone()]),
        ]);
        assert_coefficients(
            &sin_cos,
            &variable,
            5,
            &[(0, 1), (1, 1), (0, 1), (-2, 3), (0, 1), (2, 15)],
        );

        let one_plus_x = Expr::add([Expr::integer(1), x.clone()]);
        let numerator = power(one_plus_x, 2);
        let denominator = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), x])]);
        let rational_function = Expr::mul([numerator, power(denominator, -1)]);
        assert_coefficients(
            &rational_function,
            &variable,
            5,
            &[(1, 1), (3, 1), (4, 1), (4, 1), (4, 1), (4, 1)],
        );
    }

    #[test]
    fn nested_logarithms_require_one_at_each_composition_point() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        let inner_argument = Expr::add([Expr::integer(1), x]);
        let inner_log = Expr::apply("log", [inner_argument.clone()]);
        let outer_argument = Expr::add([Expr::integer(1), inner_log]);
        let nested = Expr::apply("log", [outer_argument.clone()]);
        let series = taylor_series(&nested, &variable, 4).expect("nested formal logarithm");

        assert_eq!(series.function_domain_conditions().len(), 2);
        assert!(
            series
                .function_domain_conditions()
                .contains(&positive(inner_argument))
        );
        assert!(
            series
                .function_domain_conditions()
                .contains(&positive(outer_argument))
        );
        assert_eq!(series.coefficients().len(), 5);
    }

    #[test]
    fn formal_identities_hold_in_the_truncated_ring() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        let negative_x = Expr::mul([Expr::integer(-1), x.clone()]);

        let exp_pair = Expr::mul([
            Expr::apply("exp", [x.clone()]),
            Expr::apply("exp", [negative_x]),
        ]);
        assert_coefficients(
            &exp_pair,
            &variable,
            8,
            &[
                (1, 1),
                (0, 1),
                (0, 1),
                (0, 1),
                (0, 1),
                (0, 1),
                (0, 1),
                (0, 1),
                (0, 1),
            ],
        );

        let sin_cos_identity = Expr::add([
            power(Expr::apply("sin", [x.clone()]), 2),
            power(Expr::apply("cos", [x.clone()]), 2),
        ]);
        assert_coefficients(
            &sin_cos_identity,
            &variable,
            8,
            &[
                (1, 1),
                (0, 1),
                (0, 1),
                (0, 1),
                (0, 1),
                (0, 1),
                (0, 1),
                (0, 1),
                (0, 1),
            ],
        );

        let v = Expr::add([Expr::integer(1), x.clone(), power(x, 2)]);
        let v_series = taylor_series(&v, &variable, 8).expect("invertible v");
        let inverse = inverse_series(v_series.coefficients(), 8, "test inverse")
            .expect("v has nonzero constant term");
        let product = multiply_series(v_series.coefficients(), &inverse, 8);
        assert_eq!(product[0], BigRational::one());
        assert!(product.iter().skip(1).all(Zero::is_zero));
    }

    #[test]
    fn zero_order_and_polynomial_conversion_preserve_domains() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        let exp_x = Expr::apply("exp", [x.clone()]);
        let order_zero = taylor_series(&exp_x, &variable, 0).expect("order zero");
        assert_eq!(order_zero.coefficients(), &[BigRational::one()]);
        assert_eq!(order_zero.to_expr(), Expr::integer(1));

        let removable = Expr::mul([x.clone(), power(x.clone(), -1)]);
        let series = taylor_series(&removable, &variable, 3).expect("formal removable series");
        assert_eq!(
            series.coefficients(),
            &[
                BigRational::one(),
                BigRational::zero(),
                BigRational::zero(),
                BigRational::zero()
            ]
        );
        assert_eq!(
            series.source_domain_conditions(),
            removable.domain_conditions()
        );
        assert_eq!(
            series.to_expr().domain_conditions(),
            removable.domain_conditions()
        );

        let guarded_x = x.with_domain_condition(DomainCondition::predicate(
            "test::opaque_domain",
            [Expr::symbol("x")],
        ));
        let guarded_log = Expr::apply("log", [Expr::add([Expr::integer(1), guarded_x])]);
        let guarded_series = taylor_series(&guarded_log, &variable, 3).expect("guarded log");
        assert_eq!(guarded_series.source_domain_conditions().len(), 1);
        assert_eq!(guarded_series.function_domain_conditions().len(), 1);
        assert_eq!(guarded_series.to_expr().domain_conditions().len(), 2);
    }

    #[test]
    fn dag_subexpressions_are_memoized_and_storage_is_reported() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        let shared = Expr::apply("sin", [x]);
        let expression = Expr::add([
            Expr::apply("exp", [shared.clone()]),
            Expr::apply("cos", [shared]),
        ]);
        let series = taylor_series(&expression, &variable, 8).expect("shared expression");

        assert_eq!(series.statistics().memo_hits, 1);
        assert_eq!(series.statistics().evaluated_nodes, expression.node_count());
        assert!(series.statistics().estimated_memo_coefficient_bytes > 0);
        assert!(series.statistics().maximum_intermediate_coefficient_bits > 0);
    }

    #[test]
    fn unsupported_domains_functions_and_resource_limits_are_typed() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");

        assert_eq!(
            taylor_series(&Expr::symbol("y"), &variable, 3),
            Err(SeriesError::UnsupportedSymbol {
                symbol: "y".to_owned()
            })
        );
        assert_eq!(
            taylor_series(&Expr::apply("cot", [x.clone()]), &variable, 3),
            Err(SeriesError::UnsupportedFunction {
                function: "cot".to_owned()
            })
        );
        assert_eq!(
            taylor_series(&Expr::apply("exp", [x.clone(), x.clone()]), &variable, 3),
            Err(SeriesError::UnsupportedFunctionArity {
                function: "exp".to_owned(),
                expected: 1,
                actual: 2,
            })
        );

        let log_x = Expr::apply("log", [x.clone()]);
        assert_eq!(
            taylor_series(&log_x, &variable, 3),
            Err(SeriesError::UnsupportedConstantTerm {
                function: "log".to_owned(),
                expected: Box::new(BigRational::one()),
                actual: Box::new(BigRational::zero()),
            })
        );
        let log_two = Expr::apply("log", [Expr::integer(2)]);
        assert_eq!(
            taylor_series(&log_two, &variable, 3),
            Err(SeriesError::UnsupportedConstantTerm {
                function: "log".to_owned(),
                expected: Box::new(BigRational::one()),
                actual: Box::new(BigRational::from_integer(BigInt::from(2))),
            })
        );
        let exp_one_plus_x = Expr::apply("exp", [Expr::add([Expr::integer(1), x.clone()])]);
        assert!(matches!(
            taylor_series(&exp_one_plus_x, &variable, 3),
            Err(SeriesError::UnsupportedConstantTerm { function, .. }) if function == "exp"
        ));

        let inverse_x = power(x.clone(), -1);
        assert_eq!(
            taylor_series(&inverse_x, &variable, 3),
            Err(SeriesError::NonInvertibleConstantTerm {
                operation: "negative integer power".to_owned()
            })
        );

        assert_eq!(
            taylor_series(&x, &variable, MAX_TAYLOR_SERIES_ORDER + 1),
            Err(SeriesError::OrderLimitExceeded {
                requested: MAX_TAYLOR_SERIES_ORDER + 1,
                maximum: MAX_TAYLOR_SERIES_ORDER,
            })
        );
        let excessive_power = power(
            Expr::add([Expr::integer(1), x]),
            i64::from(MAX_TAYLOR_SERIES_POWER_EXPONENT) + 1,
        );
        assert!(matches!(
            taylor_series(&excessive_power, &variable, 3),
            Err(SeriesError::PowerLimitExceeded { maximum, .. })
                if maximum == MAX_TAYLOR_SERIES_POWER_EXPONENT
        ));
    }
}
