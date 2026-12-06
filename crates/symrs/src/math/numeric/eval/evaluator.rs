#![allow(clippy::mutable_key_type)] // Expr equality and hashing ignore its derived cache.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::super::special_eval::{
    SpecialEvalError, SpecialFunction, eval_exp_integral_e_f64, eval_product_log_branch_f64,
    product_log_domain, product_log_minus_one_domain,
};
use super::algebraic::{
    ExactRealAlgebraicEvaluator, ExactRealValue, RealBallGuardEvaluator, neg_inv_e_ball,
};
use super::exact::{ExactComplex, ExactEvaluator};
use super::power::{rational_power, rational_power_sign};
use super::{
    MAX_NUMERIC_EVALUATION_DEPTH, MAX_NUMERIC_EVALUATION_NODES, NumericEvaluationError,
    NumericFunction, SpecialHead, SpecialKernel,
};

use crate::math::primitives::domain_predicates::{
    HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE, REAL_POLYGAMMA_DOMAIN_PREDICATE,
    REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE, REAL_PRODUCT_LOG_DOMAIN_PREDICATE,
    SYMBOL_ASSUMPTION_DOMAIN_PREDICATE, SymbolAssumptionKind, decode_symbol_assumption_code,
};
use crate::math::solving::transcendental_solver::REAL_VALUE_PREDICATE;
use crate::math::{
    BinaryPrecision, COMPLEX_LOG_BRANCH_PREDICATE, COMPLEX_SQRT_BRANCH_PREDICATE,
    ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE, ELLIPTIC_PI_REAL_DOMAIN_PREDICATE,
    GAMMA_DUPLICATION_DOMAIN_PREDICATE, GAMMA_REFLECTION_DOMAIN_PREDICATE, HighPrecisionComplex,
    HighPrecisionError, HighPrecisionReal, INVERSE_HYPERBOLIC_REAL_POSITIVE_DOMAIN_PREDICATE,
    LAPLACE_TIME_DOMAIN_PREDICATE, RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
    REAL_ARCCOSH_DOMAIN_PREDICATE, REAL_ARCSEC_DOMAIN_PREDICATE, REAL_ARCSECH_DOMAIN_PREDICATE,
    REAL_ARCSINH_DOMAIN_PREDICATE, REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE,
    REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_ERF_DOMAIN_PREDICATE,
    REAL_GAMMA_DOMAIN_PREDICATE, REAL_LOG_INTEGRAL_DOMAIN_PREDICATE,
    REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
    REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE, REAL_POWER_DOMAIN_PREDICATE,
    REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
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
    exact_algebraic_evaluator: ExactRealAlgebraicEvaluator<'a>,
    ball_guard_evaluator: RealBallGuardEvaluator<'a>,
    binary64_specials: bool,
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
            exact_algebraic_evaluator: ExactRealAlgebraicEvaluator::new(bindings),
            ball_guard_evaluator: RealBallGuardEvaluator::new(bindings),
            binary64_specials: false,
        }
    }

    pub(super) fn for_binary64(mut self) -> Self {
        self.binary64_specials = true;
        self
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
        if matches!(head, NumericFunction::Power | NumericFunction::RealPower) {
            if matches!(head, NumericFunction::Power)
                && let Some(exp_exact) = self.exact_value(&args[1])?
                && exp_exact.imaginary.is_zero()
            {
                if exp_exact.real.is_integer() {
                    if !exp_exact.real.is_positive() {
                        self.check_nonzero(&args[0])?;
                    }
                    let base = self.evaluate(&args[0], depth)?;
                    return Ok(base.checked_pow(&exp_exact.real.to_integer())?);
                }
                self.check_predicate(REAL_RATIONAL_POWER_DOMAIN_PREDICATE, args)?;
                let base = self.evaluate(&args[0], depth)?;
                return Ok(HighPrecisionComplex::from_real(rational_power(
                    base.real(),
                    &exp_exact.real,
                )?));
            }
            self.check_predicate(REAL_POWER_DOMAIN_PREDICATE, args)?;
            let base = self.evaluate(&args[0], depth)?;
            let exponent = self.evaluate(&args[1], depth)?;
            let result = base.real().ln()?.checked_mul(exponent.real())?.exp()?;
            return Ok(HighPrecisionComplex::from_real(result));
        }
        if matches!(
            head,
            NumericFunction::ArcTan2XY | NumericFunction::ArcTan2YX
        ) {
            if !self.is_real_expression(&args[0], 0)? || !self.is_real_expression(&args[1], 0)? {
                return Err(NumericEvaluationError::NonRealFunctionArgument(
                    name.to_owned(),
                ));
            }
            let (x_expr, y_expr) = if matches!(head, NumericFunction::ArcTan2XY) {
                (&args[0], &args[1])
            } else {
                (&args[1], &args[0])
            };
            let x = self.evaluate(x_expr, depth)?;
            let y = self.evaluate(y_expr, depth)?;
            let xr = x.real();
            let yr = y.real();
            let pi = HighPrecisionReal::pi(self.precision)?;
            let one = HighPrecisionReal::one(self.precision);
            let two = one.checked_add(&one)?;
            let half_pi = pi.checked_div(&two)?;
            let result = if xr.is_positive() {
                high_precision_atan(&yr.checked_div(xr)?, self.precision)?
            } else if xr.is_negative() {
                let base = high_precision_atan(&yr.checked_div(xr)?, self.precision)?;
                if yr.is_negative() {
                    base.checked_sub(&pi)?
                } else {
                    base.checked_add(&pi)?
                }
            } else if yr.is_positive() {
                half_pi
            } else if yr.is_negative() {
                half_pi.negated()
            } else {
                return Err(NumericEvaluationError::DomainViolation(
                    "ArcTan(0, 0) is undefined".to_owned(),
                ));
            };
            return Ok(HighPrecisionComplex::from_real(result));
        }
        if args.is_empty() {
            return match head {
                NumericFunction::Pi => Ok(HighPrecisionComplex::from_real(HighPrecisionReal::pi(
                    self.precision,
                )?)),
                NumericFunction::E => Ok(HighPrecisionComplex::from_real(
                    HighPrecisionReal::one(self.precision).exp()?,
                )),
                NumericFunction::ImaginaryUnit => Ok(HighPrecisionComplex::new(
                    HighPrecisionReal::zero(self.precision),
                    HighPrecisionReal::one(self.precision),
                )?),
                _ => unreachable!("0-arity head validated above"),
            };
        }
        let argument = args.last().expect("non-empty args checked above");
        if !self.is_real_expression(argument, 0)? {
            return Err(NumericEvaluationError::NonRealFunctionArgument(
                name.to_owned(),
            ));
        }
        if let NumericFunction::Special(special) = head {
            return self.evaluate_special(name, special, args, argument, depth);
        }
        match head {
            NumericFunction::ArcTanh => {
                self.check_predicate(REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, args)?;
            }
            NumericFunction::ArcSin | NumericFunction::ArcCos => {
                self.check_predicate(REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, args)?;
            }
            NumericFunction::ArcCosh => {
                self.check_predicate(REAL_ARCCOSH_DOMAIN_PREDICATE, args)?;
            }
            NumericFunction::ArcCoth => {
                self.check_predicate(REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, args)?;
            }
            NumericFunction::ArcSec | NumericFunction::ArcCsc => {
                self.check_predicate(REAL_ARCSEC_DOMAIN_PREDICATE, args)?;
            }
            NumericFunction::ArcSech => {
                self.check_predicate(REAL_ARCSECH_DOMAIN_PREDICATE, args)?;
            }
            NumericFunction::ArcCsch => {
                self.check_nonzero(argument)?;
            }
            NumericFunction::Log | NumericFunction::LogAbs | NumericFunction::Sqrt => {
                let domain_label = format!("domain of {name}");
                let exact = self.exact_real_function_arg(name, &domain_label, argument)?;
                match head {
                    NumericFunction::Log if !exact.is_positive(&domain_label)? => {
                        return Err(NumericEvaluationError::DomainViolation(
                            "real logarithm requires a positive argument".to_owned(),
                        ));
                    }
                    NumericFunction::LogAbs if exact.is_zero_checked(&domain_label)? => {
                        return Err(NumericEvaluationError::DomainViolation(
                            "log_abs requires a nonzero argument".to_owned(),
                        ));
                    }
                    NumericFunction::Sqrt if exact.is_negative(&domain_label)? => {
                        return Err(HighPrecisionError::NegativeSquareRoot.into());
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        if matches!(head, NumericFunction::Heaviside) {
            let sign = if let Some(exact) = self.exact_value(argument)? {
                exact.real.cmp(&BigRational::zero())
            } else {
                self.evaluate(argument, depth)?
                    .real()
                    .to_rational()
                    .cmp(&BigRational::zero())
            };
            let result = match sign {
                std::cmp::Ordering::Less => HighPrecisionReal::zero(self.precision),
                std::cmp::Ordering::Equal => HighPrecisionReal::from_f64(0.5, self.precision)?,
                std::cmp::Ordering::Greater => HighPrecisionReal::one(self.precision),
            };
            return Ok(HighPrecisionComplex::from_real(result));
        }
        let argument = self.evaluate(argument, depth)?;
        let real = argument.real();
        let one = HighPrecisionReal::one(self.precision);
        let two = one.checked_add(&one)?;
        let value = match head {
            NumericFunction::Abs => real.abs(),
            NumericFunction::Exp => real.exp()?,
            NumericFunction::Log => real.ln()?,
            NumericFunction::LogAbs => real.abs().ln()?,
            NumericFunction::Sqrt => real.sqrt()?,
            NumericFunction::Sin => real.sin()?,
            NumericFunction::Cos => real.cos()?,
            NumericFunction::Tan => real.sin()?.checked_div(&real.cos()?)?,
            NumericFunction::Cot => real.cos()?.checked_div(&real.sin()?)?,
            NumericFunction::Sec => one.checked_div(&real.cos()?)?,
            NumericFunction::Csc => one.checked_div(&real.sin()?)?,
            NumericFunction::Sinh => {
                let ex = real.exp()?;
                let emx = real.negated().exp()?;
                ex.checked_sub(&emx)?.checked_div(&two)?
            }
            NumericFunction::Cosh => {
                let ex = real.exp()?;
                let emx = real.negated().exp()?;
                ex.checked_add(&emx)?.checked_div(&two)?
            }
            NumericFunction::Tanh => high_precision_tanh(real, self.precision)?,
            NumericFunction::Coth => {
                one.checked_div(&high_precision_tanh(real, self.precision)?)?
            }
            NumericFunction::Sech => {
                let ex = real.exp()?;
                let emx = real.negated().exp()?;
                two.checked_div(&ex.checked_add(&emx)?)?
            }
            NumericFunction::Csch => {
                let ex = real.exp()?;
                let emx = real.negated().exp()?;
                two.checked_div(&ex.checked_sub(&emx)?)?
            }
            NumericFunction::ArcSin => high_precision_asin(real, self.precision)?,
            NumericFunction::ArcCos => high_precision_acos(real, self.precision)?,
            NumericFunction::ArcTan => high_precision_atan(real, self.precision)?,
            NumericFunction::ArcCot => {
                let half_pi = HighPrecisionReal::pi(self.precision)?.checked_div(&two)?;
                half_pi.checked_sub(&high_precision_atan(real, self.precision)?)?
            }
            NumericFunction::ArcSec => {
                high_precision_acos(&one.checked_div(real)?, self.precision)?
            }
            NumericFunction::ArcCsc => {
                high_precision_asin(&one.checked_div(real)?, self.precision)?
            }
            NumericFunction::ArcSinh => high_precision_asinh(real, self.precision)?,
            NumericFunction::ArcCosh => {
                let sq = real.checked_mul(real)?.checked_sub(&one)?.sqrt()?;
                real.checked_add(&sq)?.ln()?
            }
            NumericFunction::ArcTanh => one
                .checked_add(real)?
                .ln()?
                .checked_sub(&one.checked_sub(real)?.ln()?)?
                .checked_div(&two)?,
            NumericFunction::ArcCoth => real
                .checked_add(&one)?
                .checked_div(&real.checked_sub(&one)?)?
                .ln()?
                .checked_div(&two)?,
            NumericFunction::ArcSech => {
                let inv = one.checked_div(real)?;
                let sq = inv.checked_mul(&inv)?.checked_sub(&one)?.sqrt()?;
                inv.checked_add(&sq)?.ln()?
            }
            NumericFunction::ArcCsch => {
                high_precision_asinh(&one.checked_div(real)?, self.precision)?
            }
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
        if !self.binary64_specials && self.precision.bits() > f64::MANTISSA_DIGITS {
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
            SpecialHead::ProductLog if args.len() == 1 => SpecialKernel::ProductLog(0),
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
                    SpecialHead::ProductLog => match order.and_then(|n| n.to_i32()) {
                        Some(0) => SpecialKernel::ProductLog(0),
                        Some(-1) => SpecialKernel::ProductLog(-1),
                        Some(_) => {
                            return Err(NumericEvaluationError::UnsupportedFunction(format!(
                                "{name} of branch other than 0 or -1"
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
            SpecialKernel::ProductLog(0) => Some(product_log_domain),
            SpecialKernel::ProductLog(-1) => Some(product_log_minus_one_domain),
            SpecialKernel::ProductLog(_) => None,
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
            SpecialKernel::ProductLog(branch) => eval_product_log_branch_f64(branch, x),
        }
        .map_err(special_error)?;
        Ok(HighPrecisionComplex::from_real(
            HighPrecisionReal::from_f64(value, self.precision)?,
        ))
    }

    pub(super) fn check_conditions(
        &mut self,
        conditions: &[DomainCondition],
    ) -> Result<(), NumericEvaluationError> {
        let mut pending: Vec<DomainCondition> = conditions.to_vec();
        let mut seen = std::collections::HashSet::new();
        while let Some(condition) = pending.pop() {
            if !seen.insert(condition.clone()) {
                continue;
            }
            match &condition {
                DomainCondition::NonZero(argument) => {
                    pending.extend(argument.domain_conditions().iter().cloned());
                    self.check_nonzero(argument)?;
                }
                DomainCondition::Predicate { name, args } => {
                    for argument in args.iter() {
                        pending.extend(argument.domain_conditions().iter().cloned());
                    }
                    self.check_predicate(name, args)?;
                }
            }
        }
        Ok(())
    }

    fn check_nonzero(&mut self, argument: &Expr) -> Result<(), NumericEvaluationError> {
        let mut current = argument;
        while let ExprView::RationalPow { base, .. } | ExprView::Pow { base, .. } = current.view() {
            current = base;
        }
        if let ExprView::Mul(factors) = current.view() {
            return self.check_nonzero_factors(factors);
        }
        if let ExprView::Function {
            function,
            args: [input],
        } = current.view()
            && let Some(x) = self.exact_value(input)?
            && x.imaginary.is_zero()
        {
            match function.name() {
                "cos" | "Cos" | "exp" | "Exp" | "cosh" | "Cosh" => {
                    // cos has only irrational real zeros; exp and cosh have no real zeros.
                    return Ok(());
                }
                "sin" | "Sin" | "sinh" | "Sinh" => {
                    // Nonzero real zeros of sin are irrational multiples of π; sinh vanishes only at 0.
                    return if x.real.is_zero() {
                        Err(NumericEvaluationError::DomainViolation(
                            "nonzero condition".to_owned(),
                        ))
                    } else {
                        Ok(())
                    };
                }
                _ => {}
            }
        }
        if let Some(value) = self.exact_value(current)? {
            if value.is_zero() {
                return Err(NumericEvaluationError::DomainViolation(
                    "nonzero condition".to_owned(),
                ));
            }
            return Ok(());
        }
        if let Some(value) = self.exact_algebraic_evaluator.evaluate(current)? {
            if value.is_zero() {
                return Err(NumericEvaluationError::DomainViolation(
                    "nonzero condition".to_owned(),
                ));
            }
            return Ok(());
        }
        if let ExprView::Add(terms) = current.view()
            && let Some(factors) = Self::factor_common_add_factors(terms)
        {
            return self.check_nonzero_factors(&factors);
        }
        if let Some(ball) = self.ball_guard_evaluator.evaluate(current)
            && !ball.contains_zero()
        {
            return Ok(());
        }
        Err(NumericEvaluationError::UndeterminedDomainPredicate(
            "nonzero".to_owned(),
        ))
    }

    fn check_nonzero_factors(&mut self, factors: &[Expr]) -> Result<(), NumericEvaluationError> {
        let mut undetermined = None;
        for factor in factors {
            match self.check_nonzero(factor) {
                Ok(()) => {}
                Err(err @ NumericEvaluationError::DomainViolation(_)) => return Err(err),
                Err(err) => {
                    if undetermined.is_none() {
                        undetermined = Some(err);
                    }
                }
            }
        }
        match undetermined {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn factor_common_add_factors(terms: &[Expr]) -> Option<Vec<Expr>> {
        if terms.len() < 2 {
            return None;
        }
        let mut parsed = Vec::with_capacity(terms.len());
        for term in terms {
            let slice: &[Expr] = match term.view() {
                ExprView::Mul(factors) => factors,
                _ => std::slice::from_ref(term),
            };
            let mut coeffs = Vec::new();
            let mut powers: Vec<(Expr, u32)> = Vec::new();
            for factor in slice {
                if matches!(factor.view(), ExprView::Rational(_)) {
                    coeffs.push(factor.without_conditions());
                    continue;
                }
                let (base, exp) = match factor.view() {
                    ExprView::Pow { base, exponent } => match exponent.to_u32() {
                        Some(exp) if exp > 0 => (base.without_conditions(), exp),
                        _ => (factor.without_conditions(), 1),
                    },
                    _ => (factor.without_conditions(), 1),
                };
                if let Some((_, existing)) = powers.iter_mut().find(|(b, _)| *b == base) {
                    *existing = existing.checked_add(exp)?;
                } else {
                    powers.push((base, exp));
                }
            }
            parsed.push((coeffs, powers));
        }
        let mut common = parsed[0].1.clone();
        for (_, powers) in &parsed[1..] {
            common.retain_mut(|(base, min_exp)| {
                if let Some((_, exp)) = powers.iter().find(|(b, _)| b == base) {
                    *min_exp = (*min_exp).min(*exp);
                    true
                } else {
                    false
                }
            });
            if common.is_empty() {
                return None;
            }
        }
        let mut residual_terms = Vec::with_capacity(parsed.len());
        for (mut term_factors, powers) in parsed {
            for (base, exp) in powers {
                let subtract = common
                    .iter()
                    .find(|(b, _)| *b == base)
                    .map_or(0, |(_, min_exp)| *min_exp);
                let rem = exp - subtract;
                if rem == 1 {
                    term_factors.push(base);
                } else if rem > 1 {
                    term_factors.push(Expr::pow(base, BigInt::from(rem)).ok()?);
                }
            }
            residual_terms.push(if term_factors.is_empty() {
                Expr::integer(1)
            } else {
                Expr::mul(term_factors)
            });
        }
        let mut out: Vec<Expr> = common.into_iter().map(|(base, _)| base).collect();
        out.push(Expr::add(residual_terms));
        Some(out)
    }

    fn check_predicate(&mut self, name: &str, args: &[Expr]) -> Result<(), NumericEvaluationError> {
        let undetermined = || NumericEvaluationError::UndeterminedDomainPredicate(name.to_owned());
        let violation = || NumericEvaluationError::DomainViolation(name.to_owned());
        let arg = match (name, args) {
            (COMPLEX_LOG_BRANCH_PREDICATE | COMPLEX_SQRT_BRANCH_PREDICATE, [argument]) => {
                if let Some(value) = self.exact_value(argument)? {
                    return if value.imaginary.is_zero() && !value.real.is_positive() {
                        Err(violation())
                    } else {
                        Ok(())
                    };
                }
                if self.is_real_expression(argument, 0)? {
                    let real = self.exact_real_predicate_value(name, argument)?;
                    return if !real.is_positive(name)? {
                        Err(violation())
                    } else {
                        Ok(())
                    };
                }
                return Err(undetermined());
            }
            (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                let base = self.exact_real_predicate_value(name, base)?;
                let exponent = self.exact_real_predicate_arg(name, exponent)?;
                return if rational_power_sign(base.sign(name)?, &exponent).is_some() {
                    Ok(())
                } else {
                    Err(violation())
                };
            }
            (REAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                let base = self.exact_real_predicate_value(name, base)?;
                let _ = self.exact_real_predicate_value(name, exponent)?;
                return if base.is_positive(name)? {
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
            (REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE, [x, y]) => {
                let x_val = self.exact_real_predicate_value(name, x)?;
                let y_val = self.exact_real_predicate_value(name, y)?;
                let y_nonzero = matches!(y_val.sign(name), Ok(Ordering::Less | Ordering::Greater));
                let x_positive = matches!(x_val.sign(name), Ok(Ordering::Greater));
                if y_nonzero || x_positive {
                    return Ok(());
                }
                if y_val.is_zero_checked(name)? && !x_val.is_positive(name)? {
                    return Err(violation());
                }
                return Err(undetermined());
            }
            (ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE, [phi, k]) => {
                let _ = self.exact_real_predicate_value(name, phi)?;
                let k_val = self.exact_real_predicate_value(name, k)?;
                let neg_one = -BigRational::one();
                let one = BigRational::one();
                let valid = k_val.compare_rational(&neg_one, name)? == Ordering::Greater
                    && k_val.compare_rational(&one, name)? == Ordering::Less;
                return if valid { Ok(()) } else { Err(violation()) };
            }
            (ELLIPTIC_PI_REAL_DOMAIN_PREDICATE, [n, phi, k]) => {
                let _ = self.exact_real_predicate_value(name, phi)?;
                let n_val = self.exact_real_predicate_value(name, n)?;
                let k_val = self.exact_real_predicate_value(name, k)?;
                let neg_one = -BigRational::one();
                let one = BigRational::one();
                let valid = n_val.compare_rational(&one, name)? == Ordering::Less
                    && k_val.compare_rational(&neg_one, name)? == Ordering::Greater
                    && k_val.compare_rational(&one, name)? == Ordering::Less;
                return if valid { Ok(()) } else { Err(violation()) };
            }
            (HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE, params) => {
                for param in params {
                    let val = self.exact_real_predicate_value(name, param)?;
                    if !val.is_positive(name)? && val.is_integer(name)? {
                        return Err(violation());
                    }
                }
                return Ok(());
            }
            (SYMBOL_ASSUMPTION_DOMAIN_PREDICATE, [target, code_expr]) => {
                let code_rat = self.exact_real_predicate_arg(name, code_expr)?;
                let Some((kind, truth)) = code_rat
                    .is_integer()
                    .then(|| code_rat.to_integer().to_usize())
                    .flatten()
                    .and_then(decode_symbol_assumption_code)
                else {
                    return Err(undetermined());
                };
                let satisfied = match kind {
                    SymbolAssumptionKind::Real => {
                        if truth {
                            let _ = self.exact_real_predicate_value(name, target)?;
                            true
                        } else if let Some(exact) = self.exact_value(target)? {
                            !exact.imaginary.is_zero()
                        } else if !self.is_real_expression(target, 0)? {
                            true
                        } else {
                            return Err(violation());
                        }
                    }
                    _ => {
                        let val = self.exact_real_predicate_value(name, target)?;
                        let holds = match kind {
                            SymbolAssumptionKind::Positive => val.is_positive(name)?,
                            SymbolAssumptionKind::Negative => val.is_negative(name)?,
                            SymbolAssumptionKind::NonNegative => !val.is_negative(name)?,
                            SymbolAssumptionKind::NonPositive => !val.is_positive(name)?,
                            SymbolAssumptionKind::NonZero => !val.is_zero_checked(name)?,
                            SymbolAssumptionKind::Integer => val.is_integer(name)?,
                            SymbolAssumptionKind::Real => unreachable!(),
                        };
                        holds == truth
                    }
                };
                return if satisfied { Ok(()) } else { Err(violation()) };
            }
            (
                REAL_ERF_DOMAIN_PREDICATE | REAL_ARCSINH_DOMAIN_PREDICATE | REAL_VALUE_PREDICATE,
                [x],
            ) => {
                let _ = self.exact_real_predicate_value(name, x)?;
                return Ok(());
            }
            (
                REAL_POSITIVE_DOMAIN_PREDICATE
                | INVERSE_HYPERBOLIC_REAL_POSITIVE_DOMAIN_PREDICATE
                | RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE
                | REAL_NONNEGATIVE_DOMAIN_PREDICATE
                | LAPLACE_TIME_DOMAIN_PREDICATE
                | "real.negative"
                | "real.nonpositive"
                | "real.zero"
                | "real.nonzero"
                | REAL_GAMMA_DOMAIN_PREDICATE
                | GAMMA_REFLECTION_DOMAIN_PREDICATE
                | GAMMA_DUPLICATION_DOMAIN_PREDICATE
                | REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE
                | REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE
                | REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE
                | REAL_ARCCOSH_DOMAIN_PREDICATE
                | REAL_ARCSEC_DOMAIN_PREDICATE
                | REAL_ARCSECH_DOMAIN_PREDICATE
                | REAL_LOG_INTEGRAL_DOMAIN_PREDICATE
                | REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE
                | REAL_PRODUCT_LOG_DOMAIN_PREDICATE
                | REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE,
                [x],
            ) => x,
            _ => return Err(undetermined()),
        };
        let value = self.exact_real_predicate_value(name, arg)?;
        let neg_one = -BigRational::one();
        let one = BigRational::one();
        let valid = match name {
            REAL_POSITIVE_DOMAIN_PREDICATE
            | INVERSE_HYPERBOLIC_REAL_POSITIVE_DOMAIN_PREDICATE
            | REAL_POLYGAMMA_DOMAIN_PREDICATE => value.is_positive(name)?,
            RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE
            | REAL_NONNEGATIVE_DOMAIN_PREDICATE
            | LAPLACE_TIME_DOMAIN_PREDICATE => !value.is_negative(name)?,
            "real.negative" => value.is_negative(name)?,
            "real.nonpositive" => !value.is_positive(name)?,
            "real.zero" => value.is_zero_checked(name)?,
            "real.nonzero" => !value.is_zero_checked(name)?,
            REAL_GAMMA_DOMAIN_PREDICATE => value.is_positive(name)? || !value.is_integer(name)?,
            GAMMA_REFLECTION_DOMAIN_PREDICATE => !value.is_integer(name)?,
            GAMMA_DUPLICATION_DOMAIN_PREDICATE => {
                let doubled = Expr::mul([Expr::integer(2), arg.clone()]);
                let dval = self.exact_real_predicate_value(name, &doubled)?;
                dval.is_positive(name)? || !dval.is_integer(name)?
            }
            REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE | REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE => {
                value.compare_rational(&neg_one, name)? == Ordering::Greater
                    && value.compare_rational(&one, name)? == Ordering::Less
            }
            REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE => {
                value.compare_rational(&neg_one, name)? != Ordering::Less
                    && value.compare_rational(&one, name)? != Ordering::Greater
            }
            REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE => {
                value.compare_rational(&neg_one, name)? == Ordering::Less
                    || value.compare_rational(&one, name)? == Ordering::Greater
            }
            REAL_ARCCOSH_DOMAIN_PREDICATE => value.compare_rational(&one, name)? != Ordering::Less,
            REAL_ARCSEC_DOMAIN_PREDICATE => {
                value.compare_rational(&neg_one, name)? != Ordering::Greater
                    || value.compare_rational(&one, name)? != Ordering::Less
            }
            REAL_ARCSECH_DOMAIN_PREDICATE => {
                value.is_positive(name)? && value.compare_rational(&one, name)? != Ordering::Greater
            }
            REAL_LOG_INTEGRAL_DOMAIN_PREDICATE => {
                value.is_positive(name)? && value.compare_rational(&one, name)? != Ordering::Equal
            }
            REAL_PRODUCT_LOG_DOMAIN_PREDICATE | REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE => {
                match value {
                    ExactRealValue::Rational(rational) => {
                        product_log_domain(&rational).ok_or_else(undetermined)?
                    }
                    other => {
                        let threshold = neg_inv_e_ball().ok_or_else(undetermined)?;
                        other.compare_ball(&threshold, name)? == Ordering::Greater
                    }
                }
            }
            _ => unreachable!("predicate and arity validated above"),
        };
        if valid { Ok(()) } else { Err(violation()) }
    }

    fn exact_real_function_arg(
        &mut self,
        function_name: &str,
        domain_label: &str,
        argument: &Expr,
    ) -> Result<ExactRealValue, NumericEvaluationError> {
        if let Some(value) = self.exact_value(argument)? {
            if !value.imaginary.is_zero() {
                return Err(NumericEvaluationError::NonRealFunctionArgument(
                    function_name.to_owned(),
                ));
            }
            return Ok(ExactRealValue::Rational(value.real));
        }
        if !self.is_real_expression(argument, 0)? {
            return Err(NumericEvaluationError::NonRealFunctionArgument(
                function_name.to_owned(),
            ));
        }
        if let Some(value) = self.exact_algebraic_evaluator.evaluate(argument)? {
            return Ok(ExactRealValue::Algebraic(value));
        }
        if let Some(ball) = self.ball_guard_evaluator.evaluate(argument) {
            return Ok(ExactRealValue::Ball(ball));
        }
        Err(NumericEvaluationError::UndeterminedDomainPredicate(
            domain_label.to_owned(),
        ))
    }

    fn exact_real_predicate_value(
        &mut self,
        name: &str,
        argument: &Expr,
    ) -> Result<ExactRealValue, NumericEvaluationError> {
        if let Some(value) = self.exact_value(argument)? {
            if !value.imaginary.is_zero() {
                return Err(NumericEvaluationError::NonRealDomainPredicate(
                    name.to_owned(),
                ));
            }
            return Ok(ExactRealValue::Rational(value.real));
        }
        if !self.is_real_expression(argument, 0)? {
            return Err(NumericEvaluationError::NonRealDomainPredicate(
                name.to_owned(),
            ));
        }
        self.exact_algebraic_evaluator
            .evaluate(argument)?
            .map(ExactRealValue::Algebraic)
            .or_else(|| {
                self.ball_guard_evaluator
                    .evaluate(argument)
                    .map(ExactRealValue::Ball)
            })
            .ok_or_else(|| NumericEvaluationError::UndeterminedDomainPredicate(name.to_owned()))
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

    pub(super) fn exact_value(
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
                let head = NumericFunction::parse(function.name(), args.len())?;
                if matches!(head, NumericFunction::ImaginaryUnit) {
                    false
                } else {
                    let mut real = true;
                    for argument in args {
                        real &= self.is_real_expression(argument, depth + 1)?;
                    }
                    real
                }
            }
        };
        self.realness_memo.insert(expression.clone(), result);
        Ok(result)
    }
}

fn high_precision_acos(
    x: &HighPrecisionReal,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal, NumericEvaluationError> {
    use std::cmp::Ordering;
    let one = HighPrecisionReal::one(precision);
    let neg_one = one.negated();
    if x.compare(&neg_one)? == Ordering::Less || x.compare(&one)? == Ordering::Greater {
        return Err(NumericEvaluationError::DomainViolation(
            "ArcCos requires argument in [-1, 1]".to_owned(),
        ));
    }
    if x == &one {
        return Ok(HighPrecisionReal::zero(precision));
    }
    let pi = HighPrecisionReal::pi(precision)?;
    if x == &neg_one {
        return Ok(pi);
    }
    let two = one.checked_add(&one)?;
    if x.is_zero() {
        return Ok(pi.checked_div(&two)?);
    }
    let mut lo = HighPrecisionReal::zero(precision);
    let mut hi = pi;
    let mut y = match x.to_f64() {
        Some(val) if val.is_finite() => {
            let seed = val.clamp(-1.0, 1.0).acos();
            if seed.is_finite() {
                let candidate = HighPrecisionReal::from_f64(seed, precision)?;
                if candidate.compare(&lo)? == Ordering::Greater
                    && candidate.compare(&hi)? == Ordering::Less
                {
                    candidate
                } else {
                    lo.checked_add(&hi)?.checked_div(&two)?
                }
            } else {
                lo.checked_add(&hi)?.checked_div(&two)?
            }
        }
        _ => lo.checked_add(&hi)?.checked_div(&two)?,
    };
    let max_iters = (precision.bits() as usize).saturating_add(16);
    for _ in 0..max_iters {
        let cos_y = y.cos()?;
        let diff = cos_y.checked_sub(x)?;
        if diff.is_zero() {
            return Ok(y);
        }
        if cos_y.compare(x)? == Ordering::Greater {
            lo = y.clone();
        } else {
            hi = y.clone();
        }
        let sin_y = y.sin()?;
        let next = if !sin_y.is_zero() {
            let newton = y.checked_add(&diff.checked_div(&sin_y)?)?;
            if newton.compare(&lo)? == Ordering::Greater && newton.compare(&hi)? == Ordering::Less {
                newton
            } else {
                lo.checked_add(&hi)?.checked_div(&two)?
            }
        } else {
            lo.checked_add(&hi)?.checked_div(&two)?
        };
        if next == y {
            return Ok(y);
        }
        y = next;
    }
    Ok(y)
}

fn high_precision_asin(
    x: &HighPrecisionReal,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal, NumericEvaluationError> {
    let one = HighPrecisionReal::one(precision);
    let two = one.checked_add(&one)?;
    let half_pi = HighPrecisionReal::pi(precision)?.checked_div(&two)?;
    let acos_x = high_precision_acos(x, precision)?;
    Ok(half_pi.checked_sub(&acos_x)?)
}

fn high_precision_atan(
    x: &HighPrecisionReal,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal, NumericEvaluationError> {
    if x.is_zero() {
        return Ok(HighPrecisionReal::zero(precision));
    }
    let one = HighPrecisionReal::one(precision);
    let two = one.checked_add(&one)?;
    let half_pi = HighPrecisionReal::pi(precision)?.checked_div(&two)?;
    let negative = x.is_negative();
    let abs_x = x.abs();
    let (u, complement) = if abs_x.compare(&one)? == Ordering::Greater {
        (one.checked_div(&abs_x)?, true)
    } else {
        (abs_x, false)
    };
    let mut lo = HighPrecisionReal::zero(precision);
    let mut hi = half_pi.checked_div(&two)?;
    let mut y = match u.to_f64() {
        Some(v) if v.is_finite() => {
            let cand = HighPrecisionReal::from_f64(v.atan(), precision)?;
            if cand.compare(&lo)? == Ordering::Greater && cand.compare(&hi)? == Ordering::Less {
                cand
            } else {
                lo.checked_add(&hi)?.checked_div(&two)?
            }
        }
        _ => lo.checked_add(&hi)?.checked_div(&two)?,
    };
    let max_iters = (precision.bits() as usize).saturating_add(16);
    for _ in 0..max_iters {
        let sin_y = y.sin()?;
        let cos_y = y.cos()?;
        let residual = sin_y.checked_sub(&u.checked_mul(&cos_y)?)?;
        if residual.is_zero() {
            break;
        }
        if residual.is_negative() {
            lo = y.clone();
        } else {
            hi = y.clone();
        }
        let deriv = cos_y.checked_add(&u.checked_mul(&sin_y)?)?;
        let next = if !deriv.is_zero() {
            let newton = y.checked_sub(&residual.checked_div(&deriv)?)?;
            if newton.compare(&lo)? == Ordering::Greater && newton.compare(&hi)? == Ordering::Less {
                newton
            } else {
                lo.checked_add(&hi)?.checked_div(&two)?
            }
        } else {
            lo.checked_add(&hi)?.checked_div(&two)?
        };
        if next == y {
            break;
        }
        y = next;
    }
    let mag = if complement {
        half_pi.checked_sub(&y)?
    } else {
        y
    };
    Ok(if negative { mag.negated() } else { mag })
}

fn high_precision_tanh(
    x: &HighPrecisionReal,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal, NumericEvaluationError> {
    let one = HighPrecisionReal::one(precision);
    let two = one.checked_add(&one)?;
    let two_abs = x.abs().checked_mul(&two)?;
    let e_neg = two_abs.negated().exp()?;
    let mag = one
        .checked_sub(&e_neg)?
        .checked_div(&one.checked_add(&e_neg)?)?;
    Ok(if x.is_negative() { mag.negated() } else { mag })
}

fn high_precision_asinh(
    x: &HighPrecisionReal,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal, NumericEvaluationError> {
    let one = HighPrecisionReal::one(precision);
    let abs_x = x.abs();
    let sq = abs_x.checked_mul(&abs_x)?.checked_add(&one)?.sqrt()?;
    let mag = abs_x.checked_add(&sq)?.ln()?;
    Ok(if x.is_negative() { mag.negated() } else { mag })
}
