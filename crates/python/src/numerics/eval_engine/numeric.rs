//! Arbitrary-precision real and complex evaluation of symbolic expressions.
//!
//! Basic arithmetic uses exact rationals. Elementary transcendental functions
//! use the fixed-point kernel at an adjustable working precision: `to_float`
//! increases it when addition cancels digits of an approximate operand. Explicit
//! precision evaluation and supported binary64 special functions do not adapt.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_complex::Complex64;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs::{
    BinaryPrecision, Expr, ExprView, HighPrecisionComplex, HighPrecisionReal,
    MAX_BINARY_PRECISION_BITS,
};

use super::execute;
use super::ir::Func;
use super::power::{self, PowerBranch};
use super::precision::{
    NumericError, arccosh, arccoth, arcsinh, arctan, arctan2, arctanh, decimal_cos, decimal_cosh,
    decimal_exp, decimal_ln, decimal_pi, decimal_sin, decimal_sinh, decimal_sqrt, halve,
    halve_rational, real_at, round_decimal,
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
    check_numeric_domain(expression, bindings)?;
    let mut evaluator = Evaluator {
        bindings,
        precision,
        decimal_digits,
        callbacks,
        audit: None,
    };
    evaluator.evaluate(expression, 0)
}

fn check_numeric_domain(expression: &Expr, bindings: &HashMap<Expr, Num>) -> Result<()> {
    if expression.domain_conditions().is_empty() {
        return Ok(());
    }
    let guard = Expr::integer(1).with_conditions(expression.domain_conditions().iter().cloned());
    let exact = bindings
        .iter()
        .filter(|(node, _)| guard.subexprs().any(|operand| operand == *node))
        .map(|(node, value)| {
            let exact = |value| {
                BigRational::from_float(value)
                    .ok_or_else(|| NumericError::new("domain bindings must be finite".to_owned()))
            };
            let (real, imaginary) = match value {
                Num::Real(value) => (exact(*value)?, BigRational::zero()),
                Num::Complex(real, imaginary) => (exact(*real)?, exact(*imaginary)?),
                Num::Decimal(value) => (value.clone(), BigRational::zero()),
                Num::DecimalComplex(real, imaginary) => (real.clone(), imaginary.clone()),
            };
            let real = Expr::from_normalized_rational(real);
            let value = if imaginary.is_zero() {
                real
            } else {
                Expr::add([
                    real,
                    Expr::mul([
                        Expr::from_normalized_rational(imaginary),
                        Expr::apply("I", []),
                    ]),
                ])
            };
            Ok((node.clone(), value))
        })
        .collect::<Result<_>>()?;
    let guarded =
        symrs::substitute(&guard, &exact).map_err(|error| NumericError::new(error.to_string()))?;
    symrs::math::numeric::eval::check_source_conditions(
        guarded.domain_conditions(),
        &Default::default(),
    )
    .map_err(|error| NumericError::new(error.to_string()))
}

/// Folds the constant part of an expression, or evaluates it completely.
pub(crate) fn to_float(
    expression: &Expr,
    precision: BinaryPrecision,
    digits: usize,
) -> Result<FloatOutcome> {
    if contains_only_constants(expression) {
        return evaluate_adaptive(expression, precision, digits, 0).map(FloatOutcome::Value);
    }
    fold_constants(expression, precision, digits, 0).map(FloatOutcome::Expression)
}

fn evaluate_adaptive(
    expression: &Expr,
    target: BinaryPrecision,
    digits: usize,
    depth: usize,
) -> Result<Num> {
    let bindings = HashMap::new();
    let mut working = target;
    loop {
        let mut audit = PrecisionAudit::default();
        let mut evaluator = Evaluator {
            bindings: &bindings,
            precision: working,
            decimal_digits: Some(digits),
            callbacks: &NoCallbacks,
            audit: Some(&mut audit),
        };
        let result = evaluator.evaluate(expression, depth);
        if !audit.unresolved && working.bits() >= target.bits() + audit.lost_bits {
            return result;
        }
        if working.bits() == MAX_BINARY_PRECISION_BITS {
            return result.and_then(|_| {
                Err(NumericError::new(format!(
                    "cannot resolve cancellation within {MAX_BINARY_PRECISION_BITS} working bits"
                )))
            });
        }
        working = BinaryPrecision::new((2 * working.bits()).min(MAX_BINARY_PRECISION_BITS))?;
    }
}

fn fold_constants(
    expression: &Expr,
    precision: BinaryPrecision,
    digits: usize,
    depth: usize,
) -> Result<Expr> {
    if depth > 512 {
        return Err(NumericError::new(
            "expression nesting exceeds the folding limit".to_owned(),
        ));
    }
    if contains_only_constants(expression) {
        let (real, imaginary) =
            evaluate_adaptive(expression, precision, digits, depth + 1)?.into_decimal_complex();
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
                    folded.push(fold_constants(term, precision, digits, depth + 1)?);
                }
                Ok(Expr::add(folded))
            }
            ExprView::Mul(factors) => {
                let mut folded = Vec::with_capacity(factors.len());
                for factor in factors {
                    folded.push(fold_constants(factor, precision, digits, depth + 1)?);
                }
                Ok(Expr::mul(folded))
            }
            ExprView::Pow { base, exponent } => {
                let base = fold_constants(base, precision, digits, depth + 1)?;
                Ok(Expr::pow(base, exponent.clone())?)
            }
            ExprView::RationalPow { base, exponent } => {
                let base = fold_constants(base, precision, digits, depth + 1)?;
                Ok(Expr::pow_rational(base, exponent.clone())?)
            }
            ExprView::Function { function, args } => {
                let mut folded = Vec::with_capacity(args.len());
                for argument in args {
                    folded.push(fold_constants(argument, precision, digits, depth + 1)?);
                }
                Ok(Expr::apply(function.name(), folded))
            }
            ExprView::Rational(_) | ExprView::Symbol(_) => Ok(expression.clone()),
        }
    }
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

/// Detects expressions that can be evaluated without variable bindings.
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

#[derive(Default)]
struct PrecisionAudit {
    rounded_operations: usize,
    lost_bits: u32,
    unresolved: bool,
}

impl PrecisionAudit {
    fn observe_sum(&mut self, scales: [Option<i128>; 2], total: &Num) {
        for (scale, residual) in scales.into_iter().zip(binary_orders(total)) {
            let Some(scale) = scale else { continue };
            let Some(residual) = residual else {
                // Rounded operands can appear to cancel exactly at several precisions.
                self.unresolved = true;
                continue;
            };
            // Numerator and denominator bit lengths estimate the order to within one bit.
            let loss = if scale > residual {
                (scale - residual + 1).min(i128::from(MAX_BINARY_PRECISION_BITS)) as u32
            } else {
                0
            };
            self.lost_bits = self.lost_bits.max(loss);
        }
    }
}

fn binary_orders(value: &Num) -> [Option<i128>; 2] {
    fn order(value: &BigRational) -> Option<i128> {
        (!value.is_zero())
            .then(|| i128::from(value.numer().bits()) - i128::from(value.denom().bits()))
    }

    match value {
        Num::Decimal(real) => [order(real), None],
        Num::DecimalComplex(real, imaginary) => [order(real), order(imaginary)],
        _ => unreachable!("adaptive evaluation only produces decimal values"),
    }
}

struct Evaluator<'a> {
    bindings: &'a HashMap<Expr, Num>,
    precision: BinaryPrecision,
    decimal_digits: Option<usize>,
    callbacks: &'a dyn CustomCallbacks,
    audit: Option<&'a mut PrecisionAudit>,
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
            ExprView::Add(terms) => self.sum(terms, depth),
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

    fn sum(&mut self, terms: &[Expr], depth: usize) -> Result<Num> {
        let mut total = self.zero();
        let mut scales = [None; 2];
        for term in terms {
            let before = self.audit.as_ref().map(|audit| audit.rounded_operations);
            let value = self.evaluate(term, depth + 1)?;
            if self.audit.as_ref().map(|audit| audit.rounded_operations) != before {
                for (scale, order) in scales.iter_mut().zip(binary_orders(&value)) {
                    *scale = (*scale).max(order);
                }
            }
            total = self.add(total, value);
        }
        if let Some(audit) = self.audit.as_deref_mut() {
            audit.observe_sum(scales, &total);
        }
        Ok(total)
    }

    fn record_rounding(&mut self) {
        if let Some(audit) = self.audit.as_deref_mut() {
            audit.rounded_operations += 1;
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

    fn pi(&mut self) -> Result<Num> {
        if self.decimal_digits.is_some() {
            self.record_rounding();
            Ok(Num::Decimal(decimal_pi(self.precision)?.to_rational()))
        } else {
            Ok(Num::real(std::f64::consts::PI))
        }
    }

    fn euler(&mut self) -> Result<Num> {
        if self.decimal_digits.is_some() {
            self.record_rounding();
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
            Num::Decimal(value) if exponent < 0 && value.is_zero() => Err(NumericError::new(
                "zero cannot be raised to a negative power".to_owned(),
            )),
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
            Num::Real(value) => Ok(Num::Real(
                symrs::math::numeric::eval::binary64_integer_power(value, exponent),
            )),
            Num::Complex(real, imaginary) => {
                use execute::EvaluationScalar;
                let value = Complex64::new(real, imaginary);
                if exponent < 0 && value.is_zero() {
                    return Err(NumericError::new("division by zero".to_owned()));
                }
                let result = value.integer_power(exponent);
                Ok(Num::Complex(result.re, result.im))
            }
        }
    }

    fn branch_power(&mut self, base: Num, exponent: Num, branch: PowerBranch) -> Result<Num> {
        self.record_rounding();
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

    fn apply_function(&mut self, function: Func, argument: Num) -> Result<Num> {
        match argument {
            Num::Real(value) => Ok(Num::Real(execute::apply(function, value)?)),
            Num::Complex(real, imaginary) => {
                let value = complex_apply(function, real, imaginary)?;
                Ok(Num::Complex(value.0, value.1))
            }
            Num::Decimal(value) => {
                let result = self.apply_decimal(function, &value)?;
                if self.audit.is_some()
                    && match function {
                        Func::Sqrt => &result * &result != value,
                        Func::Abs => result != value.abs(),
                        Func::Log => !value.is_one(),
                        Func::LogAbs => !value.abs().is_one(),
                        Func::ArcCos => true,
                        Func::ArcCosh => !value.is_one(),
                        Func::ArcCoth => true,
                        _ => !value.is_zero(),
                    }
                {
                    self.record_rounding();
                }
                Ok(Num::Decimal(result))
            }
            Num::DecimalComplex(real, imaginary) => {
                self.record_rounding();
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
            Func::ArcSinh => arcsinh(&real, precision)?,
            Func::ArcCosh => arccosh(&real, precision)?,
            Func::ArcTanh => arctanh(&real, precision)?,
            Func::ArcCoth => arccoth(&real, precision)?,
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
            Func::ArcSinh | Func::ArcCosh | Func::ArcTanh | Func::ArcCoth => {
                let value = HighPrecisionComplex::new(
                    real_at(real, precision)?,
                    real_at(imaginary, precision)?,
                )?;
                let result =
                    super::high_prec::inverse_hyperbolic_complex(function, &value, precision)?;
                Ok((
                    result.real().to_rational(),
                    result.imaginary().to_rational(),
                ))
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
        Func::ArcSinh | Func::ArcCosh | Func::ArcTanh | Func::ArcCoth => {
            use super::execute::EvaluationScalar;
            let z = Complex64::new(real, imaginary).elementary(function)?;
            (z.re, z.im)
        }
        Func::ArcTan | Func::ArcSin | Func::ArcCos => {
            return Err(NumericError::new(format!(
                "{} is not supported for complex evaluation",
                function.name()
            )));
        }
    };
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::float::{decimal_string, precision_for_digits};

    #[test]
    fn scalar_evaluation_rejects_the_cancelled_quotient_hole() {
        let x = Expr::symbol("x");
        let source = Expr::mul([x.clone(), Expr::pow(x.clone(), -1).unwrap()]);
        let precision = crate::core::float::precision_for_digits(32).unwrap();
        for point in [0.0, -0.0] {
            let inputs = HashMap::from([(x.clone(), Num::Real(point))]);
            let error = evaluate(&source, &inputs, precision, None, &NoCallbacks).unwrap_err();
            assert!(error.message().contains("source domain condition is false"));
        }
        let inputs = HashMap::from([(x, Num::Real(2.0))]);
        assert_eq!(
            evaluate(&source, &inputs, precision, None, &NoCallbacks)
                .unwrap()
                .to_f64(),
            Some(1.0)
        );
    }

    fn rescaled_difference(power: u32) -> Expr {
        let scale = BigInt::from(10).pow(power);
        let step = Expr::from_normalized_rational(BigRational::new(BigInt::one(), scale.clone()));
        let difference = Expr::add([
            Expr::apply("exp", vec![step]),
            Expr::from_normalized_rational(-BigRational::one()),
        ]);
        Expr::mul([
            Expr::from_normalized_rational(BigRational::from_integer(scale)),
            difference,
        ])
    }

    #[test]
    fn adaptive_precision_recovers_rescaled_exponential_difference() {
        let precision = precision_for_digits(40).unwrap();
        let FloatOutcome::Value(Num::Decimal(value)) =
            to_float(&rescaled_difference(60), precision, 40).unwrap()
        else {
            panic!("expected a decimal scalar");
        };
        assert_eq!(decimal_string(&value, 40), "1");
        let tolerance = BigRational::new(BigInt::one(), BigInt::from(10).pow(40));
        assert!((value - BigRational::one()).abs() < tolerance);
    }

    #[test]
    fn adaptive_precision_retries_two_false_zeros_even_in_a_nonzero_result() {
        let precision = precision_for_digits(40).unwrap();
        let expression = rescaled_difference(160);
        for bits in [precision.bits(), 2 * precision.bits()] {
            let fixed = evaluate(
                &expression,
                &HashMap::new(),
                BinaryPrecision::new(bits).unwrap(),
                Some(40),
                &NoCallbacks,
            )
            .unwrap();
            assert!(fixed.real_part().unwrap().is_zero());
        }
        let expression = Expr::add([
            Expr::from_normalized_rational(BigRational::one()),
            expression,
        ]);
        let FloatOutcome::Value(Num::Decimal(value)) =
            to_float(&expression, precision, 40).unwrap()
        else {
            panic!("expected a decimal scalar");
        };
        let tolerance = BigRational::new(BigInt::one(), BigInt::from(10).pow(40));
        assert!((value - BigRational::from_integer(BigInt::from(2))).abs() < tolerance);
    }

    #[test]
    fn adaptive_precision_does_not_accept_cancellation_at_the_working_limit() {
        let precision = precision_for_digits(40).unwrap();
        let Err(error) = to_float(&rescaled_difference(1500), precision, 40) else {
            panic!("expected unresolved cancellation to report a precision error");
        };
        assert!(error.message().contains("cannot resolve cancellation"));
    }

    #[test]
    fn adaptive_precision_folds_cancelled_constant_subexpressions() {
        let precision = precision_for_digits(40).unwrap();
        let x = Expr::symbol("x");
        let expression = Expr::add([x.clone(), rescaled_difference(60)]);
        let FloatOutcome::Expression(folded) = to_float(&expression, precision, 40).unwrap() else {
            panic!("expected a symbolic expression");
        };
        assert_eq!(
            folded,
            Expr::add([x, Expr::from_normalized_rational(BigRational::one())]),
        );
    }

    #[test]
    fn adaptive_precision_preserves_exact_elementary_zeros() {
        let precision = precision_for_digits(40).unwrap();
        for (function, argument, exact) in [("sqrt", 4, 2), ("exp", 0, 1)] {
            let integer =
                |n: i32| Expr::from_normalized_rational(BigRational::from_integer(n.into()));
            let expression =
                Expr::add([Expr::apply(function, [integer(argument)]), integer(-exact)]);
            let FloatOutcome::Value(Num::Decimal(value)) =
                to_float(&expression, precision, 40).unwrap()
            else {
                panic!("expected a decimal scalar");
            };
            assert!(value.is_zero());
        }
    }

    #[test]
    fn adaptive_precision_retries_a_rounded_zero_denominator() {
        let precision = precision_for_digits(40).unwrap();
        let expression = Expr::pow(rescaled_difference(60), BigInt::from(-1)).unwrap();
        let FloatOutcome::Value(Num::Decimal(value)) =
            to_float(&expression, precision, 40).unwrap()
        else {
            panic!("expected a decimal scalar");
        };
        let tolerance = BigRational::new(BigInt::one(), BigInt::from(10).pow(40));
        assert!((value - BigRational::one()).abs() < tolerance);
    }

    #[test]
    fn inverse_hyperbolic_to_float_and_high_precision() {
        let prec50 = precision_for_digits(50).unwrap();
        let tol50 = BigRational::new(BigInt::one(), BigInt::from(10).pow(48));
        let q = |n: i64, d: i64| Expr::rational(n, d).unwrap();

        let decimal = |expression| {
            let FloatOutcome::Value(Num::Decimal(value)) =
                to_float(&expression, prec50, 50).unwrap()
            else {
                panic!("expected decimal scalar");
            };
            value
        };
        for (aliases, argument, log_argument, sign) in [
            (["ArcTanh", "atanh"], q(4, 5), 3, 1),
            (["ArcSinh", "asinh"], q(3, 4), 2, 1),
            (["ArcSinh", "asinh"], q(-3, 4), 2, -1),
            (["ArcCosh", "acosh"], q(5, 4), 2, 1),
            (["ArcCoth", "acoth"], q(5, 4), 3, 1),
        ] {
            let expected =
                decimal(Expr::apply("log", [Expr::integer(log_argument)])) * BigInt::from(sign);
            for name in aliases {
                let value = decimal(Expr::apply(name, [argument.clone()]));
                assert!((value - &expected).abs() < tol50, "{name}");
            }
        }

        // Domain checks reject out-of-domain real inputs.
        assert!(to_float(&Expr::apply("ArcTanh", [Expr::integer(1)]), prec50, 50).is_err());
        assert!(to_float(&Expr::apply("ArcCosh", [q(1, 2)]), prec50, 50).is_err());
        assert!(to_float(&Expr::apply("ArcCoth", [q(1, 2)]), prec50, 50).is_err());
    }
}
