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

use crate::{DomainCondition, Expr, ExprView, FunctionSymbol, Symbol};

/// Largest order accepted by the exact quadratic-time series algorithms.
pub const MAX_TAYLOR_SERIES_ORDER: usize = 512;

/// Largest absolute signed integer exponent accepted by series powering.
pub const MAX_TAYLOR_SERIES_POWER_EXPONENT: u32 = 4096;

/// Errors returned by exact formal Taylor-series construction.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SeriesError {
    /// The expression contains a symbol other than the expansion variable.
    #[error("symbol {symbol} is not a rational coefficient or the expansion variable")]
    UnsupportedSymbol { symbol: String },
    /// A function head has no series rule in the supported grammar.
    #[error("no formal Taylor-series rule is defined for function {function}")]
    UnsupportedFunction { function: String },
    /// A supported unary function was called with the wrong number of arguments.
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
        if !matches!(name, "exp" | "log" | "sin" | "cos") {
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
            _ => unreachable!("function name was checked above"),
        }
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
#[path = "series_tests.rs"]
mod tests;
