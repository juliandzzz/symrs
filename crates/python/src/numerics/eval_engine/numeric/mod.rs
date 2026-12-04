//! Arbitrary-precision real and complex evaluation of symbolic expressions.
//!
//! Values are exact rationals carried at the requested binary precision.
//! Elementary transcendental functions round through the kernel HighPrecisionReal
//! routines, which keep 32 guard bits above the requested precision. The supported
//! real special functions use native binary64 kernels.

mod elementary;
mod value;

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs::{BinaryPrecision, Expr, ExprView};

use super::ir::Func;
use super::power::PowerBranch;
use super::precision::{NumericError, decimal_exp, decimal_pi, round_decimal};
use crate::special::numeric::Binary64Special;

pub(crate) use value::Num;
use value::binary_pair;

type Result<T> = std::result::Result<T, NumericError>;

/// Receiver for Python numeric callbacks.
pub(crate) trait CustomCallbacks {
    fn call(&self, name: &str, arguments: &[Num]) -> std::result::Result<Num, String>;
}

/// Rejects expressions that use Python numeric callbacks.
pub(crate) struct NoCallbacks;

impl CustomCallbacks for NoCallbacks {
    fn call(&self, name: &str, _arguments: &[Num]) -> std::result::Result<Num, String> {
        Err(format!("numeric callback {name} is not registered"))
    }
}

/// Outcome of to_float.
pub(crate) enum FloatOutcome {
    /// A fully numeric value.
    Value(Num),
    /// An expression whose constant subtrees were folded.
    Expression(Expr),
}

/// Evaluates an expression at the requested precision.
pub(crate) fn evaluate(
    expression: &Expr,
    bindings: &HashMap<Expr, Num>,
    precision: BinaryPrecision,
    decimal_digits: Option<usize>,
    callbacks: &dyn CustomCallbacks,
) -> Result<Num> {
    let mut evaluator = Evaluator {
        bindings,
        precision,
        decimal_digits,
        callbacks,
    };
    evaluator.evaluate(expression, 0)
}

/// Folds the constant part of an expression, or evaluates it completely.
pub(crate) fn to_float(
    expression: &Expr,
    precision: BinaryPrecision,
    digits: usize,
) -> Result<FloatOutcome> {
    let empty = HashMap::new();
    let mut evaluator = Evaluator {
        bindings: &empty,
        precision,
        decimal_digits: Some(digits),
        callbacks: &NoCallbacks,
    };
    if contains_only_constants(expression) {
        return evaluator.evaluate(expression, 0).map(FloatOutcome::Value);
    }
    Ok(FloatOutcome::Expression(
        evaluator.fold_constants(expression, digits, 0)?,
    ))
}

struct Evaluator<'a> {
    bindings: &'a HashMap<Expr, Num>,
    precision: BinaryPrecision,
    decimal_digits: Option<usize>,
    callbacks: &'a dyn CustomCallbacks,
}

impl Evaluator<'_> {
    fn evaluate(&mut self, expression: &Expr, depth: usize) -> Result<Num> {
        if depth > 512 {
            return Err(NumericError::new(
                "expression nesting exceeds the evaluation limit".to_owned(),
            ));
        }
        if let Some(value) = self.bindings.get(expression) {
            return Ok(value.clone());
        }
        match expression.view() {
            ExprView::Rational(value) => {
                if self.decimal_digits.is_some() {
                    Ok(Num::decimal(value.clone()))
                } else {
                    Ok(Num::real(value.to_f64().unwrap_or(f64::NAN)))
                }
            }
            ExprView::Symbol(symbol) => match symbol.name() {
                "Pi" | "pi" => self.pi(),
                "E" | "e" => self.euler(),
                "I" => {
                    if self.decimal_digits.is_some() {
                        Ok(Num::DecimalComplex(BigRational::zero(), BigRational::one()))
                    } else {
                        Ok(Num::Complex(0.0, 1.0))
                    }
                }
                other => Err(NumericError::new(format!("unbound symbol {other}"))),
            },
            ExprView::Add(terms) => {
                let mut total = self.zero();
                for term in terms {
                    let value = self.evaluate(term, depth + 1)?;
                    total = self.add(total, value);
                }
                Ok(total)
            }
            ExprView::Mul(factors) => {
                let mut product = self.one();
                for factor in factors {
                    let value = self.evaluate(factor, depth + 1)?;
                    product = self.multiply(product, value);
                }
                Ok(product)
            }
            ExprView::Pow { base, exponent } => {
                let base = self.evaluate(base, depth + 1)?;
                let exponent = i32::try_from(exponent.clone()).map_err(|_| {
                    NumericError::new("power exponent is outside the supported range".to_owned())
                })?;
                self.power(base, exponent)
            }
            ExprView::RationalPow { base, exponent } => {
                let base = self.evaluate(base, depth + 1)?;
                let branch = PowerBranch::for_rational(exponent);
                let exponent = if self.decimal_digits.is_some() {
                    Num::Decimal(exponent.clone())
                } else {
                    Num::Real(exponent.to_f64().ok_or_else(|| {
                        NumericError::new(
                            "rational exponent is outside the binary64 range".to_owned(),
                        )
                    })?)
                };
                self.branch_power(base, exponent, branch)
            }
            ExprView::Function { function, args } => self.apply(function.name(), args, depth),
        }
    }

    fn zero(&self) -> Num {
        if self.decimal_digits.is_some() {
            Num::decimal(BigRational::zero())
        } else {
            Num::real(0.0)
        }
    }

    fn one(&self) -> Num {
        if self.decimal_digits.is_some() {
            Num::decimal(BigRational::one())
        } else {
            Num::real(1.0)
        }
    }

    fn pi(&self) -> Result<Num> {
        if self.decimal_digits.is_some() {
            Ok(Num::Decimal(decimal_pi(self.precision)?.to_rational()))
        } else {
            Ok(Num::real(std::f64::consts::PI))
        }
    }

    fn euler(&self) -> Result<Num> {
        if self.decimal_digits.is_some() {
            Ok(Num::Decimal(decimal_exp(
                &BigRational::one(),
                self.precision,
            )?))
        } else {
            Ok(Num::real(std::f64::consts::E))
        }
    }

    fn apply(&mut self, name: &str, args: &[Expr], depth: usize) -> Result<Num> {
        if name == "if" {
            if args.len() != 3 {
                return Err(NumericError::new(
                    "if requires exactly three arguments".to_owned(),
                ));
            }
            let condition = self.evaluate(&args[0], depth + 1)?;
            let truth = match condition {
                Num::Real(real) => real != 0.0,
                Num::Complex(real, imag) => real != 0.0 || imag != 0.0,
                Num::Decimal(real) => !real.is_zero(),
                Num::DecimalComplex(real, imag) => !real.is_zero() || !imag.is_zero(),
            };
            return if truth {
                self.evaluate(&args[1], depth + 1)
            } else {
                self.evaluate(&args[2], depth + 1)
            };
        }
        if args.is_empty() {
            match name {
                "Pi" | "pi" => return self.pi(),
                "E" | "e" => return self.euler(),
                "I" => {
                    return if self.decimal_digits.is_some() {
                        Ok(Num::DecimalComplex(BigRational::zero(), BigRational::one()))
                    } else {
                        Ok(Num::Complex(0.0, 1.0))
                    };
                }
                _ => {}
            }
        }
        if let Some(branch) = PowerBranch::for_head(name, args.get(1).and_then(Expr::as_rational)) {
            let [base, exponent] = args else {
                return Err(NumericError::new(format!(
                    "function {name} expects exactly two arguments"
                )));
            };
            let base = self.evaluate(base, depth + 1)?;
            let exponent = self.evaluate(exponent, depth + 1)?;
            return self.branch_power(base, exponent, branch);
        }
        if let Some(function) = Func::from_name(name) {
            if args.len() != 1 {
                return Err(NumericError::new(format!(
                    "function {name} expects exactly one argument"
                )));
            }
            let argument = self.evaluate(&args[0], depth + 1)?;
            return self.apply_function(function, argument);
        }
        if let Some(resolved) = Binary64Special::from_expression(name, args) {
            let (function, argument) = resolved?;
            let argument = self.evaluate(argument, depth + 1)?;
            return self.apply_special(function, name, &argument);
        }
        let mut values = Vec::with_capacity(args.len());
        for argument in args {
            values.push(self.evaluate(argument, depth + 1)?);
        }
        self.callbacks
            .call(name, &values)
            .map_err(NumericError::from)
    }

    fn fold_constants(&mut self, expression: &Expr, digits: usize, depth: usize) -> Result<Expr> {
        if depth > 512 {
            return Err(NumericError::new(
                "expression nesting exceeds the folding limit".to_owned(),
            ));
        }
        if contains_only_constants(expression) {
            let value = self.evaluate(expression, depth + 1)?;
            let (real, imaginary) = match value {
                Num::Decimal(real) => (real, BigRational::zero()),
                Num::DecimalComplex(real, imaginary) => (real, imaginary),
                other => {
                    let ((real, imaginary), _) = binary_pair(other, Num::Real(0.0));
                    (
                        BigRational::from_float(real).unwrap_or_else(BigRational::zero),
                        BigRational::from_float(imaginary).unwrap_or_else(BigRational::zero),
                    )
                }
            };
            let real = round_decimal(&real, digits);
            if imaginary.is_zero() {
                return Ok(Expr::from_rational(real)?);
            }
            let imaginary = round_decimal(&imaginary, digits);
            Ok(Expr::add([
                Expr::from_rational(real)?,
                Expr::mul([Expr::from_rational(imaginary)?, Expr::symbol("I")]),
            ]))
        } else {
            match expression.view() {
                ExprView::Add(terms) => {
                    let mut folded = Vec::with_capacity(terms.len());
                    for term in terms {
                        folded.push(self.fold_constants(term, digits, depth + 1)?);
                    }
                    Ok(Expr::add(folded))
                }
                ExprView::Mul(factors) => {
                    let mut folded = Vec::with_capacity(factors.len());
                    for factor in factors {
                        folded.push(self.fold_constants(factor, digits, depth + 1)?);
                    }
                    Ok(Expr::mul(folded))
                }
                ExprView::Pow { base, exponent } => {
                    let base = self.fold_constants(base, digits, depth + 1)?;
                    Ok(Expr::pow(base, exponent.clone())?)
                }
                ExprView::RationalPow { base, exponent } => {
                    let base = self.fold_constants(base, digits, depth + 1)?;
                    Ok(Expr::pow_rational(base, exponent.clone())?)
                }
                ExprView::Function { function, args } => {
                    let mut folded = Vec::with_capacity(args.len());
                    for argument in args {
                        folded.push(self.fold_constants(argument, digits, depth + 1)?);
                    }
                    Ok(Expr::apply(function.name(), folded))
                }
                ExprView::Rational(_) | ExprView::Symbol(_) => Ok(expression.clone()),
            }
        }
    }
}

/// Rounds a rational to a fixed number of decimal places.
pub(super) fn contains_only_constants(expression: &Expr) -> bool {
    match expression.view() {
        ExprView::Rational(_) => true,
        ExprView::Symbol(symbol) => matches!(symbol.name(), "Pi" | "pi" | "E" | "e" | "I"),
        ExprView::Add(terms) | ExprView::Mul(terms) => terms.iter().all(contains_only_constants),
        ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => {
            contains_only_constants(base)
        }
        ExprView::Function { args, .. } => args.iter().all(contains_only_constants),
    }
}
