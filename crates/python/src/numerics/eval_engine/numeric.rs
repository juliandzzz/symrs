//! Arbitrary-precision real and complex evaluation of symbolic expressions.
//!
//! Values are exact rationals carried at the requested binary precision.
//! Elementary transcendental functions round through the kernel HighPrecisionReal
//! routines, which keep 32 guard bits above the requested precision. The supported
//! real special functions use native binary64 kernels.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_complex::Complex64;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs::{BinaryPrecision, Expr, ExprView, HighPrecisionComplex, HighPrecisionReal};

use super::execute;
use super::ir::Func;
use super::power::{self, PowerBranch};
use super::precision::{
    NumericError, arctan, arctan2, decimal_cos, decimal_cosh, decimal_exp, decimal_ln, decimal_pi,
    decimal_sin, decimal_sinh, decimal_sqrt, halve, halve_rational, real_at, round_decimal,
};
use crate::special::numeric::{Binary64Special, MAX_SPECIAL_DECIMAL_DIGITS};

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

/// A numeric value produced by symbolic evaluation.
#[derive(Clone, Debug)]
pub(crate) enum Num {
    /// Binary64 real.
    Real(f64),
    /// Binary64 complex.
    Complex(f64, f64),
    /// Exact rational carried at the requested precision.
    Decimal(BigRational),
    /// Exact rational real and imaginary parts.
    DecimalComplex(BigRational, BigRational),
}

impl Num {
    pub(crate) fn real(value: f64) -> Self {
        Self::Real(value)
    }

    pub(crate) fn decimal(value: BigRational) -> Self {
        Self::Decimal(value)
    }

    /// Converts to a Python-facing binary64 real.
    pub(crate) fn to_f64(&self) -> Option<f64> {
        match self {
            Self::Real(value) => Some(*value),
            Self::Decimal(value) => value.to_f64(),
            Self::Complex(real, imaginary) if *imaginary == 0.0 => Some(*real),
            Self::DecimalComplex(real, imaginary) if imaginary.is_zero() => real.to_f64(),
            Self::Complex(..) | Self::DecimalComplex(..) => None,
        }
    }

    /// Real and imaginary binary64 parts.
    pub(crate) fn parts(&self) -> (f64, f64) {
        match self {
            Self::Real(value) => (*value, 0.0),
            Self::Complex(real, imaginary) => (*real, *imaginary),
            other => {
                let (real, imaginary) = other.clone().into_decimal_complex();
                (
                    real.to_f64().unwrap_or(f64::NAN),
                    imaginary.to_f64().unwrap_or(f64::NAN),
                )
            }
        }
    }

    pub(crate) fn real_part(&self) -> Option<BigRational> {
        match self {
            Self::Decimal(value) => Some(value.clone()),
            Self::DecimalComplex(real, _) => Some(real.clone()),
            _ => None,
        }
    }

    pub(crate) fn imaginary_part(&self) -> Option<BigRational> {
        match self {
            Self::DecimalComplex(_, imaginary) => Some(imaginary.clone()),
            Self::Decimal(_) => Some(BigRational::zero()),
            _ => None,
        }
    }

    fn into_decimal_complex(self) -> (BigRational, BigRational) {
        match self {
            Self::Real(value) => (
                BigRational::from_float(value).unwrap_or_else(BigRational::zero),
                BigRational::zero(),
            ),
            Self::Complex(real, imaginary) => (
                BigRational::from_float(real).unwrap_or_else(BigRational::zero),
                BigRational::from_float(imaginary).unwrap_or_else(BigRational::zero),
            ),
            Self::Decimal(value) => (value, BigRational::zero()),
            Self::DecimalComplex(real, imaginary) => (real, imaginary),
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

    fn add(&self, left: Num, right: Num) -> Num {
        match (left, right) {
            (Num::Real(left), Num::Real(right)) => Num::Real(left + right),
            (Num::Decimal(left), Num::Decimal(right)) => Num::Decimal(left + right),
            (Num::DecimalComplex(lr, li), other) | (other, Num::DecimalComplex(lr, li)) => {
                let (rr, ri) = other.into_decimal_complex();
                Num::DecimalComplex(lr + rr, li + ri)
            }
            (left, right) => {
                let (left, right) = binary_pair(left, right);
                Num::Complex(left.0 + right.0, left.1 + right.1)
            }
        }
    }

    fn multiply(&self, left: Num, right: Num) -> Num {
        match (left, right) {
            (Num::Real(left), Num::Real(right)) => Num::Real(left * right),
            (Num::Decimal(left), Num::Decimal(right)) => Num::Decimal(left * right),
            (Num::DecimalComplex(lr, li), other) | (other, Num::DecimalComplex(lr, li)) => {
                let (rr, ri) = other.into_decimal_complex();
                Num::DecimalComplex(&lr * &rr - &li * &ri, lr * ri + li * rr)
            }
            (left, right) => {
                let (left, right) = binary_pair(left, right);
                Num::Complex(
                    left.0 * right.0 - left.1 * right.1,
                    left.0 * right.1 + left.1 * right.0,
                )
            }
        }
    }

    fn power(&self, base: Num, exponent: i32) -> Result<Num> {
        if exponent == 0 {
            return Ok(Num::decimal(BigRational::one()));
        }
        match base {
            Num::Decimal(value) => Ok(Num::Decimal(value.pow(exponent))),
            Num::DecimalComplex(real, imaginary) => {
                if real.is_zero() && imaginary.is_zero() {
                    return if exponent > 0 {
                        Ok(Num::DecimalComplex(
                            BigRational::zero(),
                            BigRational::zero(),
                        ))
                    } else {
                        Err(NumericError::new(
                            "zero cannot be raised to a negative power".to_owned(),
                        ))
                    };
                }
                let mut count = exponent.unsigned_abs();
                let (mut base_r, mut base_i) = if exponent < 0 {
                    let denom = &real * &real + &imaginary * &imaginary;
                    (real / &denom, -imaginary / &denom)
                } else {
                    (real, imaginary)
                };
                let (mut res_r, mut res_i) = (BigRational::one(), BigRational::zero());
                while count != 0 {
                    if count & 1 == 1 {
                        let next_r = &res_r * &base_r - &res_i * &base_i;
                        let next_i = &res_r * &base_i + &res_i * &base_r;
                        res_r = next_r;
                        res_i = next_i;
                    }
                    count >>= 1;
                    if count != 0 {
                        let next_r = &base_r * &base_r - &base_i * &base_i;
                        let next_i =
                            (&base_r * &base_i) * BigRational::from_integer(BigInt::from(2));
                        base_r = next_r;
                        base_i = next_i;
                    }
                }
                Ok(Num::DecimalComplex(res_r, res_i))
            }
            other => {
                let ((real, imaginary), _) = binary_pair(other, Num::Real(0.0));
                complex_power((real, imaginary), exponent)
            }
        }
    }

    fn branch_power(&self, base: Num, exponent: Num, branch: PowerBranch) -> Result<Num> {
        match (base, exponent) {
            (Num::Real(base), Num::Real(exponent))
                if !(branch == PowerBranch::Principal && base < 0.0) =>
            {
                branch.binary_real(base, exponent).map(Num::Real)
            }
            (Num::Decimal(base), Num::Decimal(exponent))
                if !(branch == PowerBranch::Principal && base.is_negative()) =>
            {
                let base = real_at(&base, self.precision)?;
                let exponent = real_at(&exponent, self.precision)?;
                Ok(Num::Decimal(
                    branch.precise_real(&base, &exponent)?.to_rational(),
                ))
            }
            (base, exponent) if self.decimal_digits.is_some() => {
                let to_complex = |value: Num| -> Result<_> {
                    let (r, i) = value.into_decimal_complex();
                    Ok(HighPrecisionComplex::new(
                        real_at(&r, self.precision)?,
                        real_at(&i, self.precision)?,
                    )?)
                };
                let value = power::precise_complex(
                    &to_complex(base)?,
                    &to_complex(exponent)?,
                    self.precision,
                )?;
                Ok(Num::DecimalComplex(
                    value.real().to_rational(),
                    value.imaginary().to_rational(),
                ))
            }
            (base, exponent) => {
                let ((br, bi), (er, ei)) = binary_pair(base, exponent);
                let value = power::binary_complex(Complex64::new(br, bi), Complex64::new(er, ei))?;
                Ok(Num::Complex(value.re, value.im))
            }
        }
    }

    fn apply_special(&self, function: Binary64Special, name: &str, argument: &Num) -> Result<Num> {
        if self
            .decimal_digits
            .is_some_and(|digits| digits > MAX_SPECIAL_DECIMAL_DIGITS)
        {
            return Err(NumericError::new(format!(
                "{name} uses binary64 and supports at most {MAX_SPECIAL_DECIMAL_DIGITS} decimal digits"
            )));
        }
        let x = argument
            .to_f64()
            .ok_or_else(|| NumericError::new(format!("{name} expects a real argument")))?;
        if matches!(function, Binary64Special::ExpIntegralE(_)) && x <= 0.0 {
            return Err(NumericError::new(format!(
                "{name}: {}",
                symrs::SpecialEvalError::Domain
            )));
        }
        let value = function
            .evaluate(x)
            .map_err(|error| NumericError::new(format!("{name}: {error}")))?;
        Ok(if self.decimal_digits.is_some() {
            // Preserve the full binary64 range instead of rounding to fixed-point precision.
            Num::decimal(
                BigRational::from_float(value).expect("successful kernel output is finite"),
            )
        } else {
            Num::real(value)
        })
    }

    fn apply_function(&self, function: Func, argument: Num) -> Result<Num> {
        match argument {
            Num::Real(value) => Ok(Num::Real(execute::apply(function, value)?)),
            Num::Complex(real, imaginary) => {
                let value = complex_apply(function, real, imaginary)?;
                Ok(Num::Complex(value.0, value.1))
            }
            Num::Decimal(value) => Ok(Num::Decimal(self.apply_decimal(function, &value)?)),
            Num::DecimalComplex(real, imaginary) => {
                let value = self.apply_decimal_complex(function, &real, &imaginary)?;
                Ok(Num::DecimalComplex(value.0, value.1))
            }
        }
    }

    fn apply_decimal(&self, function: Func, value: &BigRational) -> Result<BigRational> {
        let precision = self.precision;
        let real = real_at(value, precision)?;
        if function == Func::Sqrt {
            return decimal_sqrt(value, precision);
        }
        let result = match function {
            Func::Sqrt => unreachable!(),
            Func::Exp => real.exp()?,
            Func::Log => real.ln()?,
            Func::LogAbs => real.abs().ln()?,
            Func::Sin => real.sin()?,
            Func::Cos => real.cos()?,
            Func::Tan => {
                let sine = real.sin()?;
                let cosine = real.cos()?;
                sine.checked_div(&cosine)?
            }
            Func::Sinh => {
                let positive = real.exp()?;
                let negative = real.negated().exp()?;
                halve(&positive.checked_sub(&negative)?)?
            }
            Func::Cosh => {
                let positive = real.exp()?;
                let negative = real.negated().exp()?;
                halve(&positive.checked_add(&negative)?)?
            }
            Func::Tanh => {
                let positive = real.exp()?;
                let negative = real.negated().exp()?;
                let sine = halve(&positive.checked_sub(&negative)?)?;
                let cosine = halve(&positive.checked_add(&negative)?)?;
                sine.checked_div(&cosine)?
            }
            Func::ArcTan => arctan(&real, precision)?,
            Func::ArcSin | Func::ArcCos => {
                let one = HighPrecisionReal::one(precision);
                let squared = real.checked_mul(&real)?;
                let root = one.checked_sub(&squared)?.sqrt()?;
                let ratio = real.checked_div(&root)?;
                let angle = arctan(&ratio, precision)?;
                if function == Func::ArcSin {
                    angle
                } else {
                    halve(&decimal_pi(precision)?)?.checked_sub(&angle)?
                }
            }
            Func::Abs => real.abs(),
        };
        Ok(result.to_rational())
    }

    fn apply_decimal_complex(
        &self,
        function: Func,
        real: &BigRational,
        imaginary: &BigRational,
    ) -> Result<(BigRational, BigRational)> {
        let precision = self.precision;
        match function {
            Func::Sqrt => {
                let squared = real * real + imaginary * imaginary;
                let modulus = decimal_sqrt(&squared, precision)?;
                let real_part = decimal_sqrt(&halve_rational(&(&modulus + real)), precision)?;
                let imaginary_part = decimal_sqrt(&halve_rational(&(&modulus - real)), precision)?;
                if imaginary.is_negative() {
                    Ok((real_part, -imaginary_part))
                } else {
                    Ok((real_part, imaginary_part))
                }
            }
            Func::Exp => {
                let scale = decimal_exp(real, precision)?;
                Ok((
                    &scale * decimal_cos(imaginary, precision)?,
                    &scale * decimal_sin(imaginary, precision)?,
                ))
            }
            Func::Log => {
                let squared = real * real + imaginary * imaginary;
                let modulus = decimal_sqrt(&squared, precision)?;
                Ok((
                    decimal_ln(&modulus, precision)?,
                    arctan2(imaginary, real, precision)?,
                ))
            }
            Func::LogAbs => self.apply_decimal_complex(Func::Log, real, imaginary),
            Func::Sin => Ok((
                &decimal_sin(real, precision)? * decimal_cosh(imaginary, precision)?,
                &decimal_cos(real, precision)? * decimal_sinh(imaginary, precision)?,
            )),
            Func::Cos => Ok((
                &decimal_cos(real, precision)? * decimal_cosh(imaginary, precision)?,
                -(&decimal_sin(real, precision)? * decimal_sinh(imaginary, precision)?),
            )),
            Func::Tan => {
                let sine = self.apply_decimal_complex(Func::Sin, real, imaginary)?;
                let cosine = self.apply_decimal_complex(Func::Cos, real, imaginary)?;
                divide_complex(&sine, &cosine)
            }
            Func::Sinh | Func::Cosh | Func::Tanh => {
                let positive = self.apply_decimal_complex(Func::Exp, real, imaginary)?;
                let negative =
                    self.apply_decimal_complex(Func::Exp, &-real.clone(), &-imaginary.clone())?;
                let hyperbolic_sine = (
                    halve_rational(&(&positive.0 - &negative.0)),
                    halve_rational(&(&positive.1 - &negative.1)),
                );
                let hyperbolic_cosine = (
                    halve_rational(&(&positive.0 + &negative.0)),
                    halve_rational(&(&positive.1 + &negative.1)),
                );
                match function {
                    Func::Sinh => Ok(hyperbolic_sine),
                    Func::Cosh => Ok(hyperbolic_cosine),
                    _ => divide_complex(&hyperbolic_sine, &hyperbolic_cosine),
                }
            }
            Func::Abs => {
                let squared = real * real + imaginary * imaginary;
                Ok((decimal_sqrt(&squared, precision)?, BigRational::zero()))
            }
            Func::ArcTan | Func::ArcSin | Func::ArcCos => Err(NumericError::new(format!(
                "{} is not supported for complex high-precision evaluation",
                function.name()
            ))),
        }
    }
}

fn binary_pair(left: Num, right: Num) -> ((f64, f64), (f64, f64)) {
    (complex_pair(left), complex_pair(right))
}

fn complex_pair(value: Num) -> (f64, f64) {
    match value {
        Num::Real(value) => (value, 0.0),
        Num::Complex(real, imaginary) => (real, imaginary),
        other => {
            let (real, imaginary) = other.into_decimal_complex();
            (
                real.to_f64().unwrap_or(f64::NAN),
                imaginary.to_f64().unwrap_or(f64::NAN),
            )
        }
    }
}

fn complex_multiply(left: (f64, f64), right: (f64, f64)) -> (f64, f64) {
    (
        left.0 * right.0 - left.1 * right.1,
        left.0 * right.1 + left.1 * right.0,
    )
}

fn complex_power(base: (f64, f64), exponent: i32) -> Result<Num> {
    let mut result = (1.0, 0.0);
    let mut square = base;
    let mut remaining = exponent.unsigned_abs();
    while remaining > 0 {
        if remaining & 1 == 1 {
            result = complex_multiply(result, square);
        }
        remaining >>= 1;
        if remaining > 0 {
            square = complex_multiply(square, square);
        }
    }
    if exponent < 0 {
        result = complex_divide((1.0, 0.0), result)?;
    }
    Ok(Num::Complex(result.0, result.1))
}

fn complex_divide(left: (f64, f64), right: (f64, f64)) -> Result<(f64, f64)> {
    let denominator = right.0 * right.0 + right.1 * right.1;
    if denominator == 0.0 {
        return Err(NumericError::new("division by zero".to_owned()));
    }
    Ok((
        (left.0 * right.0 + left.1 * right.1) / denominator,
        (left.1 * right.0 - left.0 * right.1) / denominator,
    ))
}

fn divide_complex(
    left: &(BigRational, BigRational),
    right: &(BigRational, BigRational),
) -> Result<(BigRational, BigRational)> {
    let denominator = &right.0 * &right.0 + &right.1 * &right.1;
    if denominator.is_zero() {
        return Err(NumericError::new("division by zero".to_owned()));
    }
    Ok((
        (&left.0 * &right.0 + &left.1 * &right.1) / &denominator,
        (&left.1 * &right.0 - &left.0 * &right.1) / denominator,
    ))
}

fn complex_apply(function: Func, real: f64, imaginary: f64) -> Result<(f64, f64)> {
    let value = match function {
        Func::Exp => {
            let scale = real.exp();
            (scale * imaginary.cos(), scale * imaginary.sin())
        }
        Func::Log | Func::LogAbs => (real.hypot(imaginary).ln(), imaginary.atan2(real)),
        Func::Sin => (real.sin() * imaginary.cosh(), real.cos() * imaginary.sinh()),
        Func::Cos => (
            real.cos() * imaginary.cosh(),
            -real.sin() * imaginary.sinh(),
        ),
        Func::Tan => {
            let sine = complex_apply(Func::Sin, real, imaginary)?;
            let cosine = complex_apply(Func::Cos, real, imaginary)?;
            complex_divide(sine, cosine)?
        }
        Func::Sqrt => {
            let modulus = real.hypot(imaginary);
            let real_part = ((modulus + real) / 2.0).sqrt();
            let imaginary_part = ((modulus - real) / 2.0).sqrt();
            if imaginary < 0.0 {
                (real_part, -imaginary_part)
            } else {
                (real_part, imaginary_part)
            }
        }
        Func::Sinh | Func::Cosh | Func::Tanh => {
            let positive = complex_apply(Func::Exp, real, imaginary)?;
            let negative = complex_apply(Func::Exp, -real, -imaginary)?;
            let sine = (
                (positive.0 - negative.0) / 2.0,
                (positive.1 - negative.1) / 2.0,
            );
            let cosine = (
                (positive.0 + negative.0) / 2.0,
                (positive.1 + negative.1) / 2.0,
            );
            match function {
                Func::Sinh => sine,
                Func::Cosh => cosine,
                _ => complex_divide(sine, cosine)?,
            }
        }
        Func::Abs => (real.hypot(imaginary), 0.0),
        Func::ArcTan | Func::ArcSin | Func::ArcCos => {
            return Err(NumericError::new(format!(
                "{} is not supported for complex evaluation",
                function.name()
            )));
        }
    };
    Ok(value)
}
