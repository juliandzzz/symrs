#![allow(clippy::mutable_key_type)] // Expr equality and hashing ignore its derived cache.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::ball::{
    self, BallEvalLimits, ComplexBall, RealBall, evaluate_complex_expr_with_limits,
};

use crate::math::{
    BinaryPrecision, GroebnerLimits, HighPrecisionComplex, HighPrecisionError,
    MAX_NUMERIC_POWER_EXPONENT, REAL_POWER_DOMAIN_PREDICATE, RealAlgebraic, RealAlgebraicError,
    RealAlgebraicLimits,
};
use crate::{Expr, ExprView, Symbol};

use super::{
    MAX_NUMERIC_EVALUATION_DEPTH, MAX_NUMERIC_EVALUATION_NODES, NumericEvaluationError,
    PRODUCT_LOG_HEADS,
};

/// Conservative exact-algebraic budget for numeric domain guards.
pub(super) fn guard_algebraic_limits() -> RealAlgebraicLimits {
    RealAlgebraicLimits {
        max_degree: 32,
        max_coefficient_bits: 4_096,
        max_polynomial_steps: 200_000,
        max_root_intervals: 4_096,
        max_refinements: 512,
        groebner: GroebnerLimits::default(),
    }
}

/// Real value certified as an exact rational, exact real algebraic root, or rigorous ball.
pub(super) enum ExactRealValue {
    Rational(BigRational),
    Algebraic(RealAlgebraic),
    Ball(RealBall),
}

impl ExactRealValue {
    pub(super) fn sign(&self, predicate: &str) -> Result<Ordering, NumericEvaluationError> {
        self.compare_rational(&BigRational::zero(), predicate)
    }

    pub(super) fn is_positive(&self, predicate: &str) -> Result<bool, NumericEvaluationError> {
        Ok(self.sign(predicate)? == Ordering::Greater)
    }

    pub(super) fn is_negative(&self, predicate: &str) -> Result<bool, NumericEvaluationError> {
        Ok(self.sign(predicate)? == Ordering::Less)
    }

    pub(super) fn is_zero_checked(&self, predicate: &str) -> Result<bool, NumericEvaluationError> {
        Ok(self.sign(predicate)? == Ordering::Equal)
    }

    pub(super) fn compare_rational(
        &self,
        rhs: &BigRational,
        predicate: &str,
    ) -> Result<Ordering, NumericEvaluationError> {
        match self {
            Self::Rational(value) => Ok(value.cmp(rhs)),
            Self::Algebraic(value) => value
                .compare_rational_with_limits(rhs, guard_algebraic_limits())
                .map_err(|_| {
                    NumericEvaluationError::UndeterminedDomainPredicate(predicate.to_owned())
                }),
            Self::Ball(ball) => {
                if &ball.lower() > rhs {
                    Ok(Ordering::Greater)
                } else if &ball.upper() < rhs {
                    Ok(Ordering::Less)
                } else {
                    Err(NumericEvaluationError::UndeterminedDomainPredicate(
                        predicate.to_owned(),
                    ))
                }
            }
        }
    }

    pub(super) fn compare_ball(
        &self,
        rhs: &RealBall,
        predicate: &str,
    ) -> Result<Ordering, NumericEvaluationError> {
        if self.compare_rational(&rhs.lower(), predicate)? == Ordering::Less {
            Ok(Ordering::Less)
        } else if self.compare_rational(&rhs.upper(), predicate)? == Ordering::Greater {
            Ok(Ordering::Greater)
        } else {
            Err(NumericEvaluationError::UndeterminedDomainPredicate(
                predicate.to_owned(),
            ))
        }
    }

    pub(super) fn is_integer(&self, predicate: &str) -> Result<bool, NumericEvaluationError> {
        match self {
            Self::Rational(value) => Ok(value.is_integer()),
            Self::Algebraic(value) => value
                .is_integer_with_limits(guard_algebraic_limits())
                .map_err(|_| {
                    NumericEvaluationError::UndeterminedDomainPredicate(predicate.to_owned())
                }),
            Self::Ball(ball) => {
                let lo = ball.lower();
                let hi = ball.upper();
                let lo_floor = lo.floor();
                let hi_floor = hi.floor();
                if lo_floor == hi_floor && lo > lo_floor {
                    Ok(false)
                } else {
                    Err(NumericEvaluationError::UndeterminedDomainPredicate(
                        predicate.to_owned(),
                    ))
                }
            }
        }
    }
}

pub(super) struct ExactRealAlgebraicEvaluator<'a> {
    bindings: &'a BTreeMap<Symbol, HighPrecisionComplex>,
    nodes: usize,
    memo: HashMap<Expr, Option<RealAlgebraic>>,
    limits: RealAlgebraicLimits,
}

impl<'a> ExactRealAlgebraicEvaluator<'a> {
    pub(super) fn new(bindings: &'a BTreeMap<Symbol, HighPrecisionComplex>) -> Self {
        Self {
            bindings,
            nodes: 0,
            memo: HashMap::new(),
            limits: guard_algebraic_limits(),
        }
    }

    pub(super) fn evaluate(
        &mut self,
        expression: &Expr,
    ) -> Result<Option<RealAlgebraic>, NumericEvaluationError> {
        self.evaluate_inner(expression, 0)
    }

    fn evaluate_inner(
        &mut self,
        expression: &Expr,
        depth: usize,
    ) -> Result<Option<RealAlgebraic>, NumericEvaluationError> {
        if depth > MAX_NUMERIC_EVALUATION_DEPTH {
            return Err(NumericEvaluationError::ResourceLimit {
                resource: "exact algebraic guard depth",
                limit: MAX_NUMERIC_EVALUATION_DEPTH,
            });
        }
        if let Some(value) = self.memo.get(expression) {
            return Ok(value.clone());
        }
        self.nodes += 1;
        if self.nodes > MAX_NUMERIC_EVALUATION_NODES {
            return Err(NumericEvaluationError::ResourceLimit {
                resource: "exact algebraic guard nodes",
                limit: MAX_NUMERIC_EVALUATION_NODES,
            });
        }
        let result = match expression.view() {
            ExprView::Rational(value) => map_algebraic_opt(
                RealAlgebraic::from_rational_with_limits(value.clone(), self.limits),
            )?,
            ExprView::Symbol(symbol) => {
                let value = self.bindings.get(symbol).ok_or_else(|| {
                    NumericEvaluationError::UnboundSymbol(symbol.name().to_owned())
                })?;
                if !value.imaginary().is_zero() {
                    None
                } else {
                    map_algebraic_opt(RealAlgebraic::from_rational_with_limits(
                        value.real().to_rational(),
                        self.limits,
                    ))?
                }
            }
            ExprView::Add(terms) => self.eval_sum(terms, depth + 1)?,
            ExprView::Mul(factors) => self.eval_product(factors, depth + 1)?,
            ExprView::Pow { base, exponent } => self.eval_int_pow(base, exponent, depth + 1)?,
            ExprView::RationalPow { base, exponent } => {
                self.eval_rational_pow(base, exponent, depth + 1)?
            }
            ExprView::Function { function, args } => {
                self.eval_function(function.name(), args, depth + 1)?
            }
        };
        self.memo.insert(expression.clone(), result.clone());
        Ok(result)
    }

    fn eval_sum(
        &mut self,
        terms: &[Expr],
        depth: usize,
    ) -> Result<Option<RealAlgebraic>, NumericEvaluationError> {
        let mut sum = match map_algebraic_opt(RealAlgebraic::from_rational_with_limits(
            BigRational::zero(),
            self.limits,
        ))? {
            Some(zero) => zero,
            None => return Ok(None),
        };
        for term in terms {
            let Some(value) = self.evaluate_inner(term, depth)? else {
                return Ok(None);
            };
            let Some(next) = map_algebraic_opt(sum.add_with_limits(&value, self.limits))? else {
                return Ok(None);
            };
            sum = next;
        }
        Ok(Some(sum))
    }

    fn eval_product(
        &mut self,
        factors: &[Expr],
        depth: usize,
    ) -> Result<Option<RealAlgebraic>, NumericEvaluationError> {
        let mut product = match map_algebraic_opt(RealAlgebraic::from_rational_with_limits(
            BigRational::one(),
            self.limits,
        ))? {
            Some(one) => one,
            None => return Ok(None),
        };
        for factor in factors {
            let Some(value) = self.evaluate_inner(factor, depth)? else {
                return Ok(None);
            };
            let next = if let Some(rational) = value.exact_rational() {
                map_algebraic_opt(product.scale_rational_with_limits(&rational, self.limits))?
            } else if let Some(rational) = product.exact_rational() {
                map_algebraic_opt(value.scale_rational_with_limits(&rational, self.limits))?
            } else {
                map_algebraic_opt(product.multiply_with_limits(&value, self.limits))?
            };
            let Some(next) = next else {
                return Ok(None);
            };
            product = next;
        }
        Ok(Some(product))
    }

    fn eval_int_pow(
        &mut self,
        base: &Expr,
        exponent: &BigInt,
        depth: usize,
    ) -> Result<Option<RealAlgebraic>, NumericEvaluationError> {
        if exponent.abs() > BigInt::from(MAX_NUMERIC_POWER_EXPONENT) {
            return Ok(None);
        }
        let Some(exp_i64) = exponent.to_i64() else {
            return Ok(None);
        };
        let Some(value) = self.evaluate_inner(base, depth)? else {
            return Ok(None);
        };
        map_algebraic_opt(value.pow_integer_with_limits(exp_i64, self.limits))
    }

    fn eval_rational_pow(
        &mut self,
        base: &Expr,
        exponent: &BigRational,
        depth: usize,
    ) -> Result<Option<RealAlgebraic>, NumericEvaluationError> {
        let Some(value) = self.evaluate_inner(base, depth)? else {
            return Ok(None);
        };
        match value.rational_power_with_limits(exponent, self.limits) {
            Ok(Some(powered)) => Ok(Some(powered)),
            Ok(None) => Err(NumericEvaluationError::DomainViolation(
                "rational power base".to_owned(),
            )),
            Err(RealAlgebraicError::DivisionByZero) => {
                Err(HighPrecisionError::DivisionByZero.into())
            }
            Err(_) => Ok(None),
        }
    }

    fn eval_function(
        &mut self,
        name: &str,
        args: &[Expr],
        depth: usize,
    ) -> Result<Option<RealAlgebraic>, NumericEvaluationError> {
        match (name, args) {
            ("sqrt" | "Sqrt", [arg]) => {
                let Some(value) = self.evaluate_inner(arg, depth)? else {
                    return Ok(None);
                };
                match value.nth_root_with_limits(2, self.limits) {
                    Ok(Some(root)) => Ok(Some(root)),
                    Ok(None) => Err(HighPrecisionError::NegativeSquareRoot.into()),
                    Err(RealAlgebraicError::DivisionByZero) => {
                        Err(HighPrecisionError::DivisionByZero.into())
                    }
                    Err(_) => Ok(None),
                }
            }
            ("real_power" | "RealPower", [base, exponent]) => {
                let Some(exp_val) = self.evaluate_inner(exponent, depth)? else {
                    return Ok(None);
                };
                let Some(exp_rat) = exp_val.exact_rational() else {
                    return Ok(None);
                };
                let Some(base_val) = self.evaluate_inner(base, depth)? else {
                    return Ok(None);
                };
                let Some(sign) = map_algebraic_opt(
                    base_val.compare_rational_with_limits(&BigRational::zero(), self.limits),
                )?
                else {
                    return Ok(None);
                };
                if sign != Ordering::Greater {
                    return Err(NumericEvaluationError::DomainViolation(
                        REAL_POWER_DOMAIN_PREDICATE.to_owned(),
                    ));
                }
                match base_val.rational_power_with_limits(&exp_rat, self.limits) {
                    Ok(Some(powered)) => Ok(Some(powered)),
                    Ok(None) => Err(NumericEvaluationError::DomainViolation(
                        REAL_POWER_DOMAIN_PREDICATE.to_owned(),
                    )),
                    Err(RealAlgebraicError::DivisionByZero) => {
                        Err(HighPrecisionError::DivisionByZero.into())
                    }
                    Err(_) => Ok(None),
                }
            }
            _ if PRODUCT_LOG_HEADS.contains(&name) => {
                let arg = match args {
                    [x] => Some(x),
                    [n, x] => self
                        .evaluate_inner(n, depth)?
                        .filter(RealAlgebraic::is_zero)
                        .map(|_| x),
                    _ => None,
                };
                match arg {
                    Some(x) => Ok(self
                        .evaluate_inner(x, depth)?
                        .filter(RealAlgebraic::is_zero)),
                    None => Ok(None),
                }
            }
            _ => Ok(None),
        }
    }
}

fn map_algebraic_opt<T>(
    result: Result<T, RealAlgebraicError>,
) -> Result<Option<T>, NumericEvaluationError> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(RealAlgebraicError::DivisionByZero) => Err(HighPrecisionError::DivisionByZero.into()),
        Err(_) => Ok(None),
    }
}

/// Nonzero guards use both coordinates. Ordered predicates require an exactly real rectangle.
pub(super) struct BallGuardEvaluator<'a> {
    bindings: &'a BTreeMap<Symbol, HighPrecisionComplex>,
    ball_bindings: Option<BTreeMap<Symbol, ComplexBall>>,
    precision: BinaryPrecision,
    memo: HashMap<Expr, Option<ComplexBall>>,
}

impl<'a> BallGuardEvaluator<'a> {
    pub(super) fn new(bindings: &'a BTreeMap<Symbol, HighPrecisionComplex>) -> Self {
        Self {
            bindings,
            ball_bindings: None,
            precision: BinaryPrecision::new(96).expect("96-bit ball guard precision is valid"),
            memo: HashMap::new(),
        }
    }

    pub(super) fn real(
        &mut self,
        expression: &Expr,
    ) -> Result<Option<RealBall>, NumericEvaluationError> {
        Ok(self
            .evaluate(expression)?
            .filter(ComplexBall::is_real)
            .map(|ball| ball.real().clone()))
    }

    pub(super) fn evaluate(
        &mut self,
        expression: &Expr,
    ) -> Result<Option<ComplexBall>, NumericEvaluationError> {
        if let Some(cached) = self.memo.get(expression) {
            return Ok(cached.clone());
        }
        let bindings = self.ball_bindings.get_or_insert_with(|| {
            self.bindings
                .iter()
                .map(|(symbol, value)| {
                    (
                        symbol.clone(),
                        ComplexBall::from_rationals(
                            &value.real().to_rational(),
                            &value.imaginary().to_rational(),
                            self.precision,
                        ),
                    )
                })
                .collect()
        });
        let result = match evaluate_complex_expr_with_limits(
            &expression.without_conditions(),
            self.precision,
            bindings,
            BallEvalLimits::default(),
        ) {
            Ok(value) => Some(value),
            Err(ball::Error::Cancelled(e)) => return Err(e.into()),
            Err(_) => None,
        };
        self.memo.insert(expression.clone(), result.clone());
        Ok(result)
    }
}

pub(super) fn neg_inv_e_ball(precision: BinaryPrecision) -> Option<RealBall> {
    let prec = BinaryPrecision::new(precision.bits().max(96)).ok()?;
    Some(RealBall::e(prec).ok()?.recip().ok()?.neg())
}
