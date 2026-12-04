#![allow(clippy::mutable_key_type)] // Expr equality and hashing ignore its derived cache.

use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::super::special_eval::{
    SpecialEvalError, SpecialFunction, eval_exp_integral_e_f64, eval_product_log_f64,
    product_log_domain,
};
use super::exact::{ExactComplex, ExactEvaluator};
use super::power::{rational_power, rational_power_sign};
use super::{
    MAX_NUMERIC_EVALUATION_DEPTH, MAX_NUMERIC_EVALUATION_NODES, NumericEvaluationError,
    NumericFunction, SpecialHead, SpecialKernel,
};

use crate::math::primitives::domain_predicates::{
    REAL_POLYGAMMA_DOMAIN_PREDICATE, REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE,
    REAL_PRODUCT_LOG_DOMAIN_PREDICATE,
};
use crate::math::{
    BinaryPrecision, HighPrecisionComplex, HighPrecisionError, HighPrecisionReal,
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_ERF_DOMAIN_PREDICATE,
    REAL_GAMMA_DOMAIN_PREDICATE, REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
    REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    REAL_POWER_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
};
use crate::{DomainCondition, Expr, ExprView, FunctionSymbol, Symbol};

pub(super) struct NumericEvaluator<'a> {
    bindings: &'a BTreeMap<Symbol, HighPrecisionComplex>,
    precision: BinaryPrecision,
    visited: usize,
    memo: HashMap<Expr, HighPrecisionComplex>,
    realness_visited: usize,
    realness_memo: HashMap<Expr, bool>,
    exact_evaluator: ExactEvaluator<'a>,
}

impl<'a> NumericEvaluator<'a> {
    pub(super) fn new(
        bindings: &'a BTreeMap<Symbol, HighPrecisionComplex>,
        precision: BinaryPrecision,
    ) -> Self {
        Self {
            bindings,
            precision,
            visited: 0,
            memo: HashMap::new(),
            realness_visited: 0,
            realness_memo: HashMap::new(),
            exact_evaluator: ExactEvaluator::new(bindings),
        }
    }

    pub(super) fn evaluate(
        &mut self,
        expression: &Expr,
        depth: usize,
    ) -> Result<HighPrecisionComplex, NumericEvaluationError> {
        if depth > MAX_NUMERIC_EVALUATION_DEPTH {
            return Err(NumericEvaluationError::ResourceLimit {
                resource: "expression depth",
                limit: MAX_NUMERIC_EVALUATION_DEPTH,
            });
        }
        if let Some(value) = self.memo.get(expression) {
            return Ok(value.clone());
        }
        self.visited += 1;
        if self.visited > MAX_NUMERIC_EVALUATION_NODES {
            return Err(NumericEvaluationError::ResourceLimit {
                resource: "expression nodes",
                limit: MAX_NUMERIC_EVALUATION_NODES,
            });
        }
        let value = match expression.view() {
            ExprView::Rational(value) => HighPrecisionComplex::from_real(
                HighPrecisionReal::from_rational(value, self.precision)?,
            ),
            ExprView::Symbol(symbol) => {
                self.bindings.get(symbol).cloned().ok_or_else(|| {
                    NumericEvaluationError::UnboundSymbol(symbol.name().to_owned())
                })?
            }
            ExprView::Add(terms) => {
                let mut sum = HighPrecisionComplex::zero(self.precision);
                for term in terms {
                    sum = sum.checked_add(&self.evaluate(term, depth + 1)?)?;
                }
                sum
            }
            ExprView::Mul(factors) => {
                let mut product = HighPrecisionComplex::one(self.precision);
                for factor in factors {
                    product = product.checked_mul(&self.evaluate(factor, depth + 1)?)?;
                }
                product
            }
            ExprView::Pow { base, exponent } => {
                self.evaluate(base, depth + 1)?.checked_pow(exponent)?
            }
            ExprView::RationalPow { base, exponent } => {
                let base = self.evaluate(base, depth + 1)?;
                if !base.imaginary().is_zero() {
                    return Err(NumericEvaluationError::NonRealFunctionArgument(
                        "rational power".to_owned(),
                    ));
                }
                HighPrecisionComplex::from_real(rational_power(base.real(), exponent)?)
            }
            ExprView::Function { function, args } => {
                self.evaluate_function(function, args, depth + 1)?
            }
        };
        self.memo.insert(expression.clone(), value.clone());
        Ok(value)
    }

    fn evaluate_function(
        &mut self,
        function: &FunctionSymbol,
        args: &[Expr],
        depth: usize,
    ) -> Result<HighPrecisionComplex, NumericEvaluationError> {
        let name = function.name();
        let head = NumericFunction::parse(name, args.len())?;
        if matches!(head, NumericFunction::RealPower) {
            self.check_predicate(REAL_POWER_DOMAIN_PREDICATE, args)?;
            let base = self.evaluate(&args[0], depth)?;
            let exponent = self.evaluate(&args[1], depth)?;
            let result = base.real().ln()?.checked_mul(exponent.real())?.exp()?;
            return Ok(HighPrecisionComplex::from_real(result));
        }
        let Some(argument) = args.last() else {
            return Ok(HighPrecisionComplex::from_real(HighPrecisionReal::pi(
                self.precision,
            )?));
        };
        if !self.is_real_expression(argument, 0)? {
            return Err(NumericEvaluationError::NonRealFunctionArgument(
                name.to_owned(),
            ));
        }
        if let NumericFunction::Special(special) = head {
            return self.evaluate_special(name, special, args, argument, depth);
        }
        if matches!(
            head,
            NumericFunction::Log | NumericFunction::LogAbs | NumericFunction::Sqrt
        ) {
            let exact = self.exact_value(argument)?.ok_or_else(|| {
                NumericEvaluationError::UndeterminedDomainPredicate(format!("domain of {name}"))
            })?;
            if !exact.imaginary.is_zero() {
                return Err(NumericEvaluationError::NonRealFunctionArgument(
                    name.to_owned(),
                ));
            }
            match head {
                NumericFunction::Log if !exact.real.is_positive() => {
                    return Err(NumericEvaluationError::DomainViolation(
                        "real logarithm requires a positive argument".to_owned(),
                    ));
                }
                NumericFunction::LogAbs if exact.real.is_zero() => {
                    return Err(NumericEvaluationError::DomainViolation(
                        "log_abs requires a nonzero argument".to_owned(),
                    ));
                }
                NumericFunction::Sqrt if exact.real.is_negative() => {
                    return Err(HighPrecisionError::NegativeSquareRoot.into());
                }
                _ => {}
            }
        }
        let argument = self.evaluate(argument, depth)?;
        let real = argument.real();
        let value = match head {
            NumericFunction::Exp => real.exp()?,
            NumericFunction::Log => real.ln()?,
            NumericFunction::LogAbs => real.abs().ln()?,
            NumericFunction::Sqrt => real.sqrt()?,
            NumericFunction::Sin => real.sin()?,
            NumericFunction::Cos => real.cos()?,
            _ => unreachable!("elementary arity and head validated above"),
        };
        Ok(HighPrecisionComplex::from_real(value))
    }

    fn evaluate_special(
        &mut self,
        name: &str,
        head: SpecialHead,
        args: &[Expr],
        argument: &Expr,
        depth: usize,
    ) -> Result<HighPrecisionComplex, NumericEvaluationError> {
        if self.precision.bits() > f64::MANTISSA_DIGITS {
            return Err(NumericEvaluationError::SpecialFunctionPrecision {
                function: name.to_owned(),
                requested: self.precision.bits(),
            });
        }
        let special_error = |source| NumericEvaluationError::SpecialFunction {
            function: name.to_owned(),
            source,
        };
        let function = match head {
            SpecialHead::Unary(function) => SpecialKernel::Standard(function),
            SpecialHead::ProductLog if args.len() == 1 => SpecialKernel::ProductLog,
            ordered => {
                let order = self.exact_value(&args[0])?.and_then(|value| {
                    (value.imaginary.is_zero() && value.real.is_integer())
                        .then(|| value.real.to_integer())
                });
                let invalid = || special_error(SpecialEvalError::Domain);
                match ordered {
                    SpecialHead::Bessel(make) => SpecialKernel::Standard(make(
                        order.and_then(|n| n.to_i32()).ok_or_else(invalid)?,
                    )),
                    SpecialHead::PolyGamma => SpecialKernel::Standard(SpecialFunction::PolyGamma(
                        order.and_then(|n| n.to_u32()).ok_or_else(invalid)?,
                    )),
                    SpecialHead::PolyLog
                        if order.as_ref().is_some_and(|n| n == &BigInt::from(2)) =>
                    {
                        SpecialKernel::Standard(SpecialFunction::Dilog)
                    }
                    SpecialHead::PolyLog => {
                        return Err(NumericEvaluationError::UnsupportedFunction(format!(
                            "{name} of order other than 2"
                        )));
                    }
                    SpecialHead::ExpIntegralE => SpecialKernel::ExpIntegralE(
                        order.and_then(|n| n.to_u32()).ok_or_else(invalid)?,
                    ),
                    SpecialHead::ProductLog => match order {
                        Some(branch) if branch.is_zero() => SpecialKernel::ProductLog,
                        Some(_) => {
                            return Err(NumericEvaluationError::UnsupportedFunction(format!(
                                "{name} of branch other than 0"
                            )));
                        }
                        None => return Err(invalid()),
                    },
                    SpecialHead::Unary(_) => unreachable!("unary case matched above"),
                }
            }
        };
        let exact_domain: Option<fn(&BigRational) -> Option<bool>> = match function {
            SpecialKernel::Standard(
                SpecialFunction::EllipticK | SpecialFunction::EllipticE | SpecialFunction::Dilog,
            ) => Some(|value| Some(*value <= BigRational::one())),
            SpecialKernel::ExpIntegralE(_) => Some(|value| Some(!value.is_negative())),
            SpecialKernel::ProductLog => Some(product_log_domain),
            SpecialKernel::Standard(_) => None,
        };
        if let Some(check) = exact_domain
            && let Some(value) = self.exact_value(argument)?
        {
            let valid = check(&value.real).ok_or_else(|| {
                NumericEvaluationError::UndeterminedDomainPredicate(
                    REAL_PRODUCT_LOG_DOMAIN_PREDICATE.to_owned(),
                )
            })?;
            if !valid {
                return Err(special_error(SpecialEvalError::Domain));
            }
        }
        let argument = self.evaluate(argument, depth)?;
        let x = argument
            .real()
            .to_f64()
            .ok_or_else(|| special_error(SpecialEvalError::Domain))?;
        let value = match function {
            SpecialKernel::Standard(function) => function.evaluate(x),
            SpecialKernel::ExpIntegralE(order) => eval_exp_integral_e_f64(order, x),
            SpecialKernel::ProductLog => eval_product_log_f64(x),
        }
        .map_err(special_error)?;
        Ok(HighPrecisionComplex::from_real(
            HighPrecisionReal::from_f64(value, self.precision)?,
        ))
    }

    pub(super) fn check_source_domain(
        &mut self,
        expression: &Expr,
    ) -> Result<(), NumericEvaluationError> {
        for condition in expression.domain_conditions() {
            match condition {
                DomainCondition::NonZero(argument) => {
                    let mut argument = argument;
                    while let ExprView::RationalPow { base, .. } = argument.view() {
                        argument = base;
                    }
                    let value = self.exact_value(argument)?.ok_or_else(|| {
                        NumericEvaluationError::UndeterminedDomainPredicate("nonzero".to_owned())
                    })?;
                    if value.is_zero() {
                        return Err(NumericEvaluationError::DomainViolation(
                            "nonzero condition".to_owned(),
                        ));
                    }
                }
                DomainCondition::Predicate { name, args } => {
                    self.check_predicate(name, args)?;
                }
            }
        }
        Ok(())
    }

    fn check_predicate(&mut self, name: &str, args: &[Expr]) -> Result<(), NumericEvaluationError> {
        let undetermined = || NumericEvaluationError::UndeterminedDomainPredicate(name.to_owned());
        let violation = || NumericEvaluationError::DomainViolation(name.to_owned());
        let arg = match (name, args) {
            (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                let base = self.exact_real_predicate_arg(name, base)?;
                let exponent = self.exact_real_predicate_arg(name, exponent)?;
                return if rational_power_sign(base.cmp(&BigRational::zero()), &exponent).is_some() {
                    Ok(())
                } else {
                    Err(violation())
                };
            }
            (REAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                let base = self.exact_real_predicate_arg(name, base)?;
                return if base.is_positive() && self.is_real_expression(exponent, 0)? {
                    Ok(())
                } else {
                    Err(violation())
                };
            }
            (REAL_POLYGAMMA_DOMAIN_PREDICATE, [order, x]) => {
                let order = self.exact_real_predicate_arg(name, order)?;
                if !order.is_integer() || order.is_negative() {
                    return Err(violation());
                }
                x
            }
            (
                REAL_POSITIVE_DOMAIN_PREDICATE
                | RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE
                | REAL_ERF_DOMAIN_PREDICATE
                | REAL_GAMMA_DOMAIN_PREDICATE
                | REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE
                | REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE
                | REAL_PRODUCT_LOG_DOMAIN_PREDICATE
                | REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE,
                [x],
            ) => x,
            _ => return Err(undetermined()),
        };
        let value = self.exact_real_predicate_arg(name, arg)?;
        let valid = match name {
            REAL_POSITIVE_DOMAIN_PREDICATE | REAL_POLYGAMMA_DOMAIN_PREDICATE => value.is_positive(),
            RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE => !value.is_negative(),
            REAL_ERF_DOMAIN_PREDICATE => true,
            REAL_GAMMA_DOMAIN_PREDICATE => value.is_positive() || !value.is_integer(),
            REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE => value.abs() < BigRational::one(),
            REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE => value.abs() > BigRational::one(),
            REAL_PRODUCT_LOG_DOMAIN_PREDICATE | REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE => {
                // An exact rational argument cannot equal the transcendental branch point.
                product_log_domain(&value).ok_or_else(undetermined)?
            }
            _ => unreachable!("predicate and arity validated above"),
        };
        if valid { Ok(()) } else { Err(violation()) }
    }

    fn exact_real_predicate_arg(
        &mut self,
        name: &str,
        argument: &Expr,
    ) -> Result<BigRational, NumericEvaluationError> {
        let value = self
            .exact_value(argument)?
            .ok_or_else(|| NumericEvaluationError::UndeterminedDomainPredicate(name.to_owned()))?;
        if !value.imaginary.is_zero() {
            return Err(NumericEvaluationError::NonRealDomainPredicate(
                name.to_owned(),
            ));
        }
        Ok(value.real)
    }

    fn exact_value(
        &mut self,
        expression: &Expr,
    ) -> Result<Option<ExactComplex>, NumericEvaluationError> {
        self.exact_evaluator.evaluate(expression)
    }

    fn is_real_expression(
        &mut self,
        expression: &Expr,
        depth: usize,
    ) -> Result<bool, NumericEvaluationError> {
        if depth > MAX_NUMERIC_EVALUATION_DEPTH {
            return Err(NumericEvaluationError::ResourceLimit {
                resource: "realness-check depth",
                limit: MAX_NUMERIC_EVALUATION_DEPTH,
            });
        }
        if let Some(value) = self.realness_memo.get(expression) {
            return Ok(*value);
        }
        self.realness_visited += 1;
        if self.realness_visited > MAX_NUMERIC_EVALUATION_NODES {
            return Err(NumericEvaluationError::ResourceLimit {
                resource: "realness-check nodes",
                limit: MAX_NUMERIC_EVALUATION_NODES,
            });
        }
        let result = match expression.view() {
            ExprView::Rational(_) => true,
            ExprView::Symbol(symbol) => self
                .bindings
                .get(symbol)
                .ok_or_else(|| NumericEvaluationError::UnboundSymbol(symbol.name().to_owned()))?
                .imaginary()
                .is_zero(),
            ExprView::Add(terms) | ExprView::Mul(terms) => {
                let mut real = true;
                for term in terms {
                    real &= self.is_real_expression(term, depth + 1)?;
                }
                real
            }
            ExprView::Pow { base, .. } => self.is_real_expression(base, depth + 1)?,
            ExprView::RationalPow { base, .. } => self.is_real_expression(base, depth + 1)?,
            ExprView::Function { function, args } => {
                NumericFunction::parse(function.name(), args.len())?;
                let mut real = true;
                for argument in args {
                    real &= self.is_real_expression(argument, depth + 1)?;
                }
                real
            }
        };
        self.realness_memo.insert(expression.clone(), result);
        Ok(result)
    }
}
