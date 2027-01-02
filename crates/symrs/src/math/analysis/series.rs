#![allow(clippy::mutable_key_type)] // Expr's derived OnceLock hash cache does not affect equality or hashing.

use std::{
    collections::{BTreeSet, HashMap},
    convert::Infallible,
    mem::size_of,
    sync::Arc,
};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::linear::{CanonicalField, CanonicalRing};
use symrs_algebra::series::{
    SeriesError as KernelError, TruncatedPowerSeries, product_coefficient,
};
use thiserror::Error;

use crate::math::REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE;
use crate::{DomainCondition, Expr, ExprView, FunctionSymbol, Symbol};

/// Largest order whose inclusive coefficient buffer fits in a `Vec`.
pub const MAX_TAYLOR_SERIES_ORDER: usize = isize::MAX as usize / size_of::<BigRational>() - 1;

/// Magnitude representable by the signed rational-power recurrence.
pub const MAX_TAYLOR_SERIES_POWER_EXPONENT: u32 = i32::MAX as u32;

/// Errors returned by exact formal Taylor-series construction.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SeriesError {
    /// Computation interrupted by the caller or a deadline.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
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
    /// The dense coefficient buffer could not be allocated.
    #[error("cannot reserve {coefficients} Taylor coefficients")]
    AllocationFailed { coefficients: usize },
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

    pub(super) fn into_coefficients_and_statistics(
        self,
    ) -> (Vec<BigRational>, TaylorSeriesStatistics) {
        (self.coefficients, self.statistics)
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
/// require an invertible series (a nonzero constant term). The dense coefficient
/// array must be addressable and signed powers must fit the recurrence.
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
    crate::check_cancelled()?;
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
    memo: HashMap<Expr, Arc<TruncatedPowerSeries<BigRational>>>,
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
        let statistics = self.statistics()?;
        drop(self.memo);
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
            coefficients: Arc::unwrap_or_clone(coefficients).into_coefficients(),
            source_domain_conditions,
            function_domain_conditions,
            domain_conditions,
            statistics,
        })
    }

    fn evaluate(
        &mut self,
        expression: &Expr,
    ) -> Result<Arc<TruncatedPowerSeries<BigRational>>, SeriesError> {
        crate::check_cancelled()?;
        if let Some(coefficients) = self.memo.get(expression) {
            self.memo_hits += 1;
            return Ok(Arc::clone(coefficients));
        }

        let coefficients = match expression.view() {
            ExprView::Rational(value) => {
                let mut result = zero_series(self.order)?;
                result[0] = value.clone();
                TruncatedPowerSeries::new(result)
            }
            ExprView::Symbol(symbol) if symbol == self.variable => {
                let mut result = zero_series(self.order)?;
                result[0] = self.center.clone();
                if self.order > 0 {
                    result[1] = BigRational::one();
                }
                TruncatedPowerSeries::new(result)
            }
            ExprView::Symbol(symbol) => {
                return Err(SeriesError::UnsupportedSymbol {
                    symbol: symbol.name().to_owned(),
                });
            }
            ExprView::Add(terms) => {
                let mut result = TruncatedPowerSeries::new(zero_series(self.order)?);
                for term in terms {
                    let term = self.evaluate(term)?;
                    result = result
                        .add(&term, &CanonicalRing)
                        .map_err(kernel_error(self.order))?;
                }
                result
            }
            ExprView::Mul(factors) => {
                let mut result = TruncatedPowerSeries::new(one_series(self.order)?);
                for factor in factors {
                    let factor = self.evaluate(factor)?;
                    result = result
                        .mul(&factor, &CanonicalRing)
                        .map_err(kernel_error(self.order))?;
                }
                result
            }
            ExprView::Pow { base, exponent } => {
                let base = self.evaluate(base)?;
                power_series(&base, exponent)?
            }
            ExprView::RationalPow { base, exponent } => {
                let base = self.evaluate(base)?;
                TruncatedPowerSeries::new(rational_power_series(&base, exponent)?)
            }
            ExprView::Function { function, args } => {
                TruncatedPowerSeries::new(self.evaluate_function(function, args)?)
            }
        };

        let coefficients = Arc::new(coefficients);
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
        if !matches!(name, "exp" | "log" | "sin" | "cos" | "tan" | "sqrt") {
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
        let constant = &argument_series.coefficients()[0];
        match name {
            "log" => require_constant_term(name, constant, BigRational::one())?,
            "sqrt" => {}
            _ => require_constant_term(name, constant, BigRational::zero())?,
        }
        match name {
            "exp" => Ok(argument_series
                .exp(&CanonicalField::new())
                .map_err(kernel_error(self.order))?
                .into_coefficients()),
            "log" => {
                self.function_domain_conditions
                    .insert(DomainCondition::predicate(
                        crate::math::REAL_POSITIVE_DOMAIN_PREDICATE,
                        [argument.clone()],
                    ));
                Ok(argument_series
                    .log(&CanonicalField::new())
                    .map_err(kernel_error(self.order))?
                    .into_coefficients())
            }
            "sin" => Ok(trig_series(&argument_series)?.0),
            "sqrt" => {
                self.function_domain_conditions
                    .insert(DomainCondition::predicate(
                        crate::math::REAL_NONNEGATIVE_DOMAIN_PREDICATE,
                        [argument.clone()],
                    ));
                rational_power_series(
                    &argument_series,
                    &BigRational::new(BigInt::one(), BigInt::from(2u8)),
                )
            }
            "cos" => Ok(trig_series(&argument_series)?.1),
            "tan" => {
                let (sine, cosine) = trig_series(&argument_series)?;
                self.function_domain_conditions
                    .insert(DomainCondition::NonZero(Expr::apply(
                        "cos",
                        [argument.clone()],
                    )));
                Ok(TruncatedPowerSeries::new(sine)
                    .div(&TruncatedPowerSeries::new(cosine), &CanonicalField::new())
                    .map_err(kernel_error(self.order))?
                    .into_coefficients())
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
            .filter(|&weight| weight >= 2)
        else {
            return Err(SeriesError::UnsupportedFunction {
                function: "PolyLog of this weight".into(),
            });
        };
        let inner = self.evaluate(argument)?;
        require_constant_term("PolyLog", &inner.coefficients()[0], BigRational::zero())?;
        self.function_domain_conditions
            .insert(DomainCondition::predicate(
                REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [argument.clone()],
            ));
        let mut outer = zero_series(self.order)?;
        for (degree, coefficient) in outer.iter_mut().enumerate().skip(1) {
            crate::check_cancelled()?;
            *coefficient = BigRational::new(BigInt::one(), BigInt::from(degree).pow(weight));
        }
        if argument.as_symbol() == Some(self.variable) && self.center.is_zero() {
            return Ok(outer);
        }
        Ok(TruncatedPowerSeries::new(outer)
            .compose(&inner, &CanonicalRing)
            .map_err(kernel_error(self.order))?
            .into_coefficients())
    }

    fn statistics(&self) -> Result<TaylorSeriesStatistics, SeriesError> {
        let mut estimated_memo_coefficient_bytes = 0usize;
        let mut maximum_intermediate_coefficient_bits = 0u64;
        for coefficient in self.memo.values().flat_map(|series| series.coefficients()) {
            crate::check_cancelled()?;
            let numerator = coefficient.numer().bits();
            let denominator = coefficient.denom().bits();
            estimated_memo_coefficient_bytes = estimated_memo_coefficient_bytes
                .saturating_add(size_of::<BigRational>())
                .saturating_add(integer_storage_bytes(numerator))
                .saturating_add(integer_storage_bytes(denominator));
            maximum_intermediate_coefficient_bits = maximum_intermediate_coefficient_bits
                .max(numerator)
                .max(denominator);
        }
        Ok(TaylorSeriesStatistics {
            evaluated_nodes: self.memo.len(),
            memo_hits: self.memo_hits,
            estimated_memo_coefficient_bytes,
            maximum_intermediate_coefficient_bits,
        })
    }
}

fn zero_series(order: usize) -> Result<Vec<BigRational>, SeriesError> {
    let coefficients = order + 1;
    let mut result = Vec::new();
    result
        .try_reserve_exact(coefficients)
        .map_err(|_| SeriesError::AllocationFailed { coefficients })?;
    for _ in 0..coefficients {
        crate::check_cancelled()?;
        result.push(BigRational::zero());
    }
    Ok(result)
}

fn one_series(order: usize) -> Result<Vec<BigRational>, SeriesError> {
    let mut result = zero_series(order)?;
    result[0] = BigRational::one();
    Ok(result)
}

pub(super) fn kernel_error(order: usize) -> impl Fn(KernelError<Infallible>) -> SeriesError {
    move |error| match error {
        KernelError::Cancelled(cause) => SeriesError::Cancelled(cause),
        KernelError::Overflow => SeriesError::AllocationFailed {
            coefficients: order + 1,
        },
        KernelError::Scalar(never) => match never {},
        _ => unreachable!("Taylor constant terms and inverses are validated before arithmetic"),
    }
}

pub(super) fn power_series(
    series: &TruncatedPowerSeries<BigRational>,
    exponent: &BigInt,
) -> Result<TruncatedPowerSeries<BigRational>, SeriesError> {
    let magnitude = exponent.abs();
    if magnitude > BigInt::from(MAX_TAYLOR_SERIES_POWER_EXPONENT) {
        return Err(SeriesError::PowerLimitExceeded {
            requested: magnitude,
            maximum: MAX_TAYLOR_SERIES_POWER_EXPONENT,
        });
    }
    let power = magnitude.to_usize().expect("bounded exponent fits usize");
    let error = kernel_error(series.precision() - 1);
    if exponent.is_negative() {
        if series.coefficients()[0].is_zero() {
            return Err(SeriesError::NonInvertibleConstantTerm {
                operation: "negative integer power".to_owned(),
            });
        }
        let inverse = series.inv(&CanonicalField::new()).map_err(&error)?;
        inverse.pow(power, &CanonicalRing).map_err(error)
    } else {
        series.pow(power, &CanonicalRing).map_err(error)
    }
}

fn rational_power_series(
    base: &TruncatedPowerSeries<BigRational>,
    exponent: &BigRational,
) -> Result<Vec<BigRational>, SeriesError> {
    let series = base.coefficients();
    let order = base.precision() - 1;
    let max_exp = BigInt::from(MAX_TAYLOR_SERIES_POWER_EXPONENT);
    let p_mag = exponent.numer().abs();
    if p_mag > max_exp {
        return Err(SeriesError::PowerLimitExceeded {
            requested: p_mag,
            maximum: MAX_TAYLOR_SERIES_POWER_EXPONENT,
        });
    }
    let q_big = exponent.denom();
    if *q_big > max_exp {
        return Err(SeriesError::PowerLimitExceeded {
            requested: q_big.clone(),
            maximum: MAX_TAYLOR_SERIES_POWER_EXPONENT,
        });
    }
    if exponent.is_integer() {
        return Ok(power_series(base, exponent.numer())?.into_coefficients());
    }

    let c0 = &series[0];
    if c0.is_zero() {
        if exponent.is_negative() || exponent.is_zero() {
            return Err(SeriesError::NonInvertibleConstantTerm {
                operation: "formal rational power".to_owned(),
            });
        }
        let Some(first_nz) = (1..=order).find(|&k| !series[k].is_zero()) else {
            return zero_series(order);
        };
        let q_usize = q_big.to_usize().expect("bounded denominator fits in usize");
        if !first_nz.is_multiple_of(q_usize) {
            return Err(SeriesError::NonInvertibleConstantTerm {
                operation: "formal rational power".to_owned(),
            });
        }
        let p_usize = exponent
            .numer()
            .to_usize()
            .expect("positive bounded numerator fits in usize");
        let shift = (first_nz / q_usize).checked_mul(p_usize);
        // Verify leading coefficient has an exact rational power before truncating.
        exact_rational_power(&series[first_nz], exponent).ok_or_else(|| {
            SeriesError::UnsupportedConstantTerm {
                function: "rational power".to_owned(),
                expected: Box::new(BigRational::one()),
                actual: Box::new(series[first_nz].clone()),
            }
        })?;
        let Some(shift) = shift.filter(|&shift| shift <= order) else {
            return zero_series(order);
        };
        let sub_order = order - shift;
        let mut shifted_base = zero_series(sub_order)?;
        for k in 0..=sub_order {
            crate::check_cancelled()?;
            if first_nz + k <= order {
                shifted_base[k] = series[first_nz + k].clone();
            }
        }
        let sub = rational_power_series(&TruncatedPowerSeries::new(shifted_base), exponent)?;
        let mut result = zero_series(order)?;
        for (k, coeff) in sub.into_iter().enumerate() {
            crate::check_cancelled()?;
            result[shift + k] = coeff;
        }
        return Ok(result);
    }

    let a0 =
        exact_rational_power(c0, exponent).ok_or_else(|| SeriesError::UnsupportedConstantTerm {
            function: "rational power".to_owned(),
            expected: Box::new(BigRational::one()),
            actual: Box::new(c0.clone()),
        })?;

    let normalized = if c0.is_one() {
        base
    } else {
        &base
            .scale(&c0.recip(), &CanonicalRing)
            .map_err(kernel_error(order))?
    };
    let power = normalized
        .unit_pow(exponent, &CanonicalField::new())
        .map_err(kernel_error(order))?;
    if a0.is_one() {
        return Ok(power.into_coefficients());
    }
    Ok(power
        .scale(&a0, &CanonicalRing)
        .map_err(kernel_error(order))?
        .into_coefficients())
}

fn exact_rational_power(base: &BigRational, exponent: &BigRational) -> Option<BigRational> {
    let q = exponent.denom().to_u32()?;
    let p = exponent.numer().to_i32()?;
    if q == 0 {
        return None;
    }
    if base.is_one() {
        return Some(BigRational::one());
    }
    if base.is_negative() && q.is_multiple_of(2) {
        return None;
    }
    let rn = exact_bigint_nth_root(base.numer(), q)?;
    let rd = exact_bigint_nth_root(base.denom(), q)?;
    Some(BigRational::new(rn, rd).pow(p))
}

fn exact_bigint_nth_root(value: &BigInt, q: u32) -> Option<BigInt> {
    if q == 1 {
        return Some(value.clone());
    }
    if value.is_zero() {
        return Some(BigInt::zero());
    }
    let neg = value.is_negative();
    if neg && q.is_multiple_of(2) {
        return None;
    }
    let mag = value.abs();
    let root = mag.nth_root(q);
    if root.pow(q) != mag {
        return None;
    }
    Some(if neg { -root } else { root })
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

fn divide_by_degree(value: BigRational, degree: usize) -> BigRational {
    value / BigRational::from_integer(BigInt::from(degree))
}

fn trig_series(
    argument: &TruncatedPowerSeries<BigRational>,
) -> Result<(Vec<BigRational>, Vec<BigRational>), SeriesError> {
    let order = argument.precision() - 1;
    let derivative = argument.diff(&CanonicalRing).map_err(kernel_error(order))?;
    let mut sine = zero_series(order)?;
    let mut cosine = one_series(order)?;
    for degree in 1..=order {
        sine[degree] = divide_by_degree(
            product_coefficient(
                derivative.coefficients(),
                &cosine,
                degree - 1,
                &CanonicalRing,
            )
            .map_err(kernel_error(order))?,
            degree,
        );
        cosine[degree] = -divide_by_degree(
            product_coefficient(derivative.coefficients(), &sine, degree - 1, &CanonicalRing)
                .map_err(kernel_error(order))?,
            degree,
        );
    }
    Ok((sine, cosine))
}

pub(super) fn canonical_domain_conditions(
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
        MAX_TAYLOR_SERIES_ORDER, MAX_TAYLOR_SERIES_POWER_EXPONENT, SeriesError, taylor_series,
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
        let li = crate::math::special::polylog::polylog(2, Expr::symbol("x")).unwrap();
        assert_eq!(
            taylor_series(&li, &variable, 65).unwrap().coefficient(65),
            Some(&rational(1, 65 * 65))
        );
        let li = Expr::apply("PolyLog", [Expr::integer(129), Expr::symbol("x")]);
        assert_eq!(
            taylor_series(&li, &variable, 2).unwrap().coefficient(2),
            Some(&BigRational::new(BigInt::one(), BigInt::one() << 129usize))
        );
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
        let inverse =
            taylor_series(&power(v, -1), &variable, 8).expect("v has nonzero constant term");
        let product = symrs_algebra::series::convolve(
            v_series.coefficients(),
            inverse.coefficients(),
            9,
            &symrs_algebra::linear::CanonicalRing,
        )
        .unwrap();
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

        let jet = taylor_series(&power(x.clone(), 513), &variable, 513).unwrap();
        assert_eq!(jet.coefficient(513), Some(&BigRational::one()));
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

    #[test]
    fn rational_power_binomial_series_handles_negative_fractional_and_nested_powers() {
        let variable = Symbol::new("x");
        let x = Expr::from(&variable);
        let one_minus_x = Expr::add([Expr::integer(1), -x.clone()]);

        // Bethe G22 reproducer: (1 - x)^(-3/2) = 1 + 3/2 x + 15/8 x^2 + 35/16 x^3 + ...
        let neg_three_halves = Expr::pow_rational(one_minus_x.clone(), rational(-3, 2)).unwrap();
        assert_coefficients(
            &neg_three_halves,
            &variable,
            3,
            &[(1, 1), (3, 2), (15, 8), (35, 16)],
        );

        // Exact non-unit constant term: (4 + x)^(1/2) = 2 + x/4 - x^2/64 + x^3/512.
        let four_plus_x = Expr::add([Expr::integer(4), x.clone()]);
        let sqrt_four_plus_x = Expr::pow_rational(four_plus_x, rational(1, 2)).unwrap();
        assert_coefficients(
            &sqrt_four_plus_x,
            &variable,
            3,
            &[(2, 1), (1, 4), (-1, 64), (1, 512)],
        );

        // Odd root of negative constant: (-8 + x)^(1/3) = -2 + x/12 + x^2/288 + ...
        let neg_eight_plus_x = Expr::add([Expr::integer(-8), x.clone()]);
        let cbrt = Expr::pow_rational(neg_eight_plus_x, rational(1, 3)).unwrap();
        assert_coefficients(&cbrt, &variable, 2, &[(-2, 1), (1, 12), (1, 288)]);

        // Nested rational power: ((1 + x)^(1/2))^(2/3) = (1 + x)^(1/3) = 1 + x/3 - x^2/9 + 5/81 x^3.
        let nested = Expr::pow_rational(
            Expr::pow_rational(Expr::add([Expr::integer(1), x.clone()]), rational(1, 2)).unwrap(),
            rational(2, 3),
        )
        .unwrap();
        assert_coefficients(&nested, &variable, 3, &[(1, 1), (1, 3), (-1, 9), (5, 81)]);

        // sqrt() function head matches (1 - x)^(1/2).
        let sqrt_fn = Expr::apply("sqrt", [one_minus_x]);
        assert_coefficients(
            &sqrt_fn,
            &variable,
            3,
            &[(1, 1), (-1, 2), (-1, 8), (-1, 16)],
        );

        // Irrational constant term (2 + x)^(1/2) is rejected cleanly.
        let irrational =
            Expr::pow_rational(Expr::add([Expr::integer(2), x.clone()]), rational(1, 2)).unwrap();
        assert!(matches!(
            taylor_series(&irrational, &variable, 2),
            Err(SeriesError::UnsupportedConstantTerm { .. })
        ));

        // Zero constant term with negative fractional exponent is rejected cleanly.
        let singular = Expr::pow_rational(x, rational(-1, 2)).unwrap();
        assert!(matches!(
            taylor_series(&singular, &variable, 2),
            Err(SeriesError::NonInvertibleConstantTerm { .. })
        ));
    }
}
