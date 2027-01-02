//! Arbitrary-precision real and complex evaluation of symbolic expressions.
//!
//! Basic arithmetic uses exact rationals. Elementary transcendental functions
//! use an adjustable fixed-point kernel. Special-function DAGs refine a
//! certified rectangle until both endpoints round to the same decimal value.

use std::collections::{BTreeMap, HashMap};
use symrs_algebra::ball::{self, BallEvalLimits, BallSpecial, ComplexBall, RealBall};

use crate::math::{BinaryPrecision, HighPrecisionComplex, MAX_BINARY_PRECISION_BITS};
use crate::{DomainCondition, Expr, ExprView};
use num_bigint::BigInt;
use num_complex::Complex64;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::execute;
use super::ir::Func;
use super::power::{self, PowerBranch};
use super::precision::{
    NumericError, arccoth, arctan2, decimal_cos, decimal_cosh, decimal_exp, decimal_ln, decimal_pi,
    decimal_sin, decimal_sinh, decimal_sqrt, halve, halve_rational, real_at, round_decimal,
    round_scaled,
};
use crate::math::numeric::eval::{
    NumericEvaluationError, SpecialKernel, certified, check_source_conditions,
};

const BINARY64_DECIMAL_DIGITS: usize = 16;

type Result<T> = std::result::Result<T, NumericError>;

/// Receiver for user-defined numeric callbacks.
pub trait CustomCallbacks {
    fn call(&self, name: &str, arguments: &[Num]) -> std::result::Result<Num, String>;
}

/// Rejects expressions that use user-defined numeric callbacks.
pub struct NoCallbacks;

impl CustomCallbacks for NoCallbacks {
    fn call(&self, name: &str, _arguments: &[Num]) -> std::result::Result<Num, String> {
        Err(format!("numeric callback {name} is not registered"))
    }
}

/// Outcome of to_float.
pub enum FloatOutcome {
    /// A fully numeric value.
    Value(Num),
    /// An expression whose constant subtrees were folded.
    Symbolic,
}

/// Evaluates an expression at the requested precision.
pub fn evaluate(
    expression: &Expr,
    bindings: &HashMap<Expr, Num>,
    precision: BinaryPrecision,
    decimal_digits: Option<usize>,
    callbacks: &dyn CustomCallbacks,
) -> Result<Num> {
    check_numeric_domain(expression, bindings)?;
    if let Some(digits) = decimal_digits
        && let Some(value) = certified_decimal(expression, bindings, precision, digits)?
    {
        return Ok(value);
    }
    let mut evaluator = Evaluator {
        bindings,
        precision,
        decimal_digits,
        callbacks,
        audit: None,
        memo: HashMap::new(),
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
            let (real, imaginary) = value.clone().into_decimal_complex()?;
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
        crate::substitute(&guard, &exact).map_err(|error| NumericError::new(error.to_string()))?;
    check_source_conditions(guarded.domain_conditions(), &Default::default())
        .map_err(|error| NumericError::new(error.to_string()))
}

/// Check closed restrictions even when other guards leave the result symbolic.
fn check_folding_domain(expression: &Expr, precision: BinaryPrecision) -> Result<bool> {
    let mut all_closed = true;
    for condition in expression.domain_conditions() {
        let closed = match condition {
            DomainCondition::NonZero(value) => closed_operand(value)?.map(DomainCondition::NonZero),
            DomainCondition::Predicate { name, args } => args
                .iter()
                .map(closed_operand)
                .collect::<Result<Option<Vec<_>>>>()?
                .map(|args| DomainCondition::Predicate {
                    name: name.clone(),
                    args: args.into_boxed_slice(),
                }),
        };
        let Some(condition) = closed else {
            all_closed = false;
            continue;
        };
        let result = check_source_conditions(std::slice::from_ref(&condition), &Default::default());
        if let Err(error) = result {
            // A fixed-width enclosure can straddle zero after severe cancellation.
            if matches!(
                error,
                NumericEvaluationError::UndeterminedDomainPredicate(_)
            ) && let DomainCondition::NonZero(value) = &condition
                && certify_nonzero(value, precision)?
            {
                continue;
            }
            return Err(NumericError::new(error.to_string()));
        }
    }
    Ok(all_closed)
}

fn closed_operand(operand: &Expr) -> Result<Option<Expr>> {
    // The canonical source set already includes nested restrictions separately.
    let value = operand.without_conditions();
    let mut constants = HashMap::new();
    for symbol in value.free_symbols_iter() {
        let Some(name) = constant_name(symbol.name()) else {
            return Ok(None);
        };
        constants.insert(Expr::symbol(symbol), Expr::apply(name, []));
    }
    Ok(Some(crate::substitute(&value, &constants)?))
}

fn certify_nonzero(value: &Expr, mut precision: BinaryPrecision) -> Result<bool> {
    loop {
        symrs_core::check_cancelled().map_err(|error| NumericError::new(error.to_string()))?;
        let ball = match ball::evaluate_complex_expr(value, precision) {
            Ok(value) => value,
            Err(ball::Error::Cancelled(error)) => return Err(NumericError::new(error.to_string())),
            Err(_) => return Ok(false),
        };
        if !ball.contains_zero() {
            return Ok(true);
        }
        if ball.is_zero() {
            return Ok(false);
        }
        let Some(next) = precision.next_adaptive() else {
            return Ok(false);
        };
        precision = next;
    }
}

fn constant_name(name: &str) -> Option<&'static str> {
    match name {
        "Pi" | "pi" => Some("Pi"),
        "E" | "e" => Some("E"),
        "I" => Some("I"),
        _ => None,
    }
}

/// Folds the constant part of an expression, or evaluates it completely.
pub fn to_float(
    expression: &Expr,
    precision: BinaryPrecision,
    digits: usize,
) -> Result<FloatOutcome> {
    let mut constants = HashMap::new();
    if check_folding_domain(expression, precision)?
        && contains_only_constants(expression, &mut constants, 0)?
    {
        return evaluate_adaptive(expression, precision, digits, 0).map(FloatOutcome::Value);
    }
    Ok(FloatOutcome::Symbolic)
}

pub fn fold_constants(
    expression: &Expr,
    precision: BinaryPrecision,
    digits: usize,
) -> Result<Expr> {
    check_folding_domain(expression, precision)?;
    let folded = ConstantFolder {
        precision,
        digits,
        constants: HashMap::new(),
        folded: HashMap::new(),
    }
    .fold(expression, 0)?;
    Ok(folded.with_conditions(expression.domain_conditions().iter().cloned()))
}

/// Round only after the *whole expression* fits in a single decimal rounding cell.
/// Mixed callback/unsupported DAGs use point kernels in the ordinary evaluator instead.
fn certified_decimal(
    expression: &Expr,
    bindings: &HashMap<Expr, Num>,
    precision: BinaryPrecision,
    digits: usize,
) -> Result<Option<Num>> {
    if digits <= BINARY64_DECIMAL_DIGITS {
        return Ok(None);
    }
    let mut has_special = false;
    for node in expression.subexprs() {
        symrs_core::check_cancelled().map_err(|e| NumericError::new(e.to_string()))?;
        if let ExprView::Function { function, args } = node.view() {
            if function.name() == "if" {
                return Ok(None);
            }
            has_special |= BallSpecial::resolve_expr(function.name(), args).is_some();
        }
    }
    if !has_special || bindings.keys().any(|key| key.as_symbol().is_none()) {
        return Ok(None);
    }
    let mut points = Vec::new();
    let mut constants = Vec::new();
    for symbol in expression.free_symbols_iter() {
        if let Some(value) = bindings.get(&Expr::symbol(symbol)) {
            points.push((symbol, value.clone().into_decimal_complex()?));
        } else if let Some(name) = constant_name(symbol.name()) {
            constants.push((symbol, Expr::apply(name, [])));
        }
    }
    let digits = u32::try_from(digits)
        .ok()
        .filter(|d| *d <= MAX_BINARY_PRECISION_BITS / 3)
        .ok_or_else(|| {
            NumericError::new("decimal precision exceeds the binary backend range".into())
        })?;
    let scale = BigInt::from(10).pow(digits);
    let round = |x: &RealBall| {
        let lower = round_scaled(&x.lower(), &scale);
        (lower == round_scaled(&x.upper(), &scale)).then_some(lower)
    };
    let value = certified::refine(
        precision,
        |p| {
            let mut symbols: BTreeMap<_, _> = points
                .iter()
                .map(|(symbol, (re, im))| {
                    ((*symbol).clone(), ComplexBall::from_rationals(re, im, p))
                })
                .collect();
            for (symbol, value) in &constants {
                symbols.insert((*symbol).clone(), ball::evaluate_complex_expr(value, p)?);
            }
            ball::evaluate_complex_expr_with_limits(
                expression,
                p,
                &symbols,
                BallEvalLimits::unbounded(),
            )
        },
        |z| {
            let real = round(z.real())?;
            Some(if z.is_real() {
                Num::Decimal(real)
            } else {
                Num::DecimalComplex(real, round(z.imaginary())?)
            })
        },
    );
    match value {
        Ok(value) => Ok(Some(value)),
        Err(ball::Error::UnsupportedExpression(_)) => Ok(None),
        Err(error) => Err(NumericError::new(error.to_string())),
    }
}

fn evaluate_adaptive(
    expression: &Expr,
    target: BinaryPrecision,
    digits: usize,
    depth: usize,
) -> Result<Num> {
    let bindings = HashMap::new();
    if let Some(value) = certified_decimal(expression, &bindings, target, digits)? {
        return Ok(value);
    }
    let mut working = target;
    loop {
        symrs_core::check_cancelled().map_err(|e| NumericError::new(e.to_string()))?;
        let mut audit = PrecisionAudit::default();
        let mut evaluator = Evaluator {
            bindings: &bindings,
            precision: working,
            decimal_digits: Some(digits),
            callbacks: &NoCallbacks,
            audit: Some(&mut audit),
            memo: HashMap::new(),
        };
        let result = evaluator.evaluate(expression, depth);
        if !audit.unresolved && working.bits() >= target.bits() + audit.lost_bits {
            return result;
        }
        let Some(next) = working.next_adaptive() else {
            return result.and_then(|_| {
                Err(NumericError::new(format!(
                    "cannot resolve cancellation within {} working bits",
                    working.bits()
                )))
            });
        };
        working = next;
    }
}

struct ConstantFolder {
    precision: BinaryPrecision,
    digits: usize,
    constants: HashMap<usize, bool>,
    folded: HashMap<usize, Expr>,
}

impl ConstantFolder {
    fn fold(&mut self, expression: &Expr, depth: usize) -> Result<Expr> {
        symrs_core::check_cancelled().map_err(|e| NumericError::new(e.to_string()))?;
        if depth > 512 {
            return Err(NumericError::new(
                "expression nesting exceeds the folding limit".to_owned(),
            ));
        }
        let id = expression.shared_node_id();
        if let Some(value) = id.and_then(|id| self.folded.get(&id)) {
            return Ok(value.clone());
        }
        let value = self.fold_node(expression, depth)?;
        if let Some(id) = id {
            self.folded.insert(id, value.clone());
        }
        Ok(value)
    }

    fn fold_node(&mut self, expression: &Expr, depth: usize) -> Result<Expr> {
        if contains_only_constants(expression, &mut self.constants, depth)? {
            let (real, imaginary) =
                evaluate_adaptive(expression, self.precision, self.digits, depth + 1)?
                    .into_decimal_complex()?;
            let real = round_decimal(&real, self.digits)?;
            if imaginary.is_zero() {
                return Ok(Expr::from_rational(real)?);
            }
            let imaginary = round_decimal(&imaginary, self.digits)?;
            return Ok(Expr::add([
                Expr::from_rational(real)?,
                Expr::mul([Expr::from_rational(imaginary)?, Expr::symbol("I")]),
            ]));
        }
        let mut children = expression
            .children()
            .iter()
            .map(|child| self.fold(child, depth + 1));
        match expression.view() {
            ExprView::Add(_) => Ok(Expr::add(children.collect::<Result<Vec<_>>>()?)),
            ExprView::Mul(_) => Ok(Expr::mul(children.collect::<Result<Vec<_>>>()?)),
            ExprView::Pow { exponent, .. } => Ok(Expr::pow(
                children.next().expect("power base")?,
                exponent.clone(),
            )?),
            ExprView::RationalPow { exponent, .. } => Ok(Expr::pow_rational(
                children.next().expect("power base")?,
                exponent.clone(),
            )?),
            ExprView::Function { function, .. } => Ok(Expr::apply(
                function.name(),
                children.collect::<Result<Vec<_>>>()?,
            )),
            ExprView::Rational(_) | ExprView::Symbol(_) => Ok(expression.clone()),
        }
    }
}

/// A numeric value produced by symbolic evaluation.
#[derive(Clone, Debug)]
pub enum Num {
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
    pub fn real(value: f64) -> Self {
        Self::Real(value)
    }

    pub fn decimal(value: BigRational) -> Self {
        Self::Decimal(value)
    }

    /// Converts to a binary64 real.
    pub fn to_f64(&self) -> Option<f64> {
        match self {
            Self::Real(value) => Some(*value),
            Self::Decimal(value) => value.to_f64(),
            Self::Complex(real, imaginary) if *imaginary == 0.0 => Some(*real),
            Self::DecimalComplex(real, imaginary) if imaginary.is_zero() => real.to_f64(),
            Self::Complex(..) | Self::DecimalComplex(..) => None,
        }
    }

    /// Real and imaginary binary64 parts.
    pub fn parts(&self) -> (f64, f64) {
        match self {
            Self::Real(value) => (*value, 0.0),
            Self::Complex(real, imaginary) => (*real, *imaginary),
            Self::Decimal(value) => (value.to_f64().unwrap_or(f64::NAN), 0.0),
            Self::DecimalComplex(real, imaginary) => (
                real.to_f64().unwrap_or(f64::NAN),
                imaginary.to_f64().unwrap_or(f64::NAN),
            ),
        }
    }

    pub fn real_part(&self) -> Option<BigRational> {
        match self {
            Self::Decimal(value) => Some(value.clone()),
            Self::DecimalComplex(real, _) => Some(real.clone()),
            _ => None,
        }
    }

    pub fn imaginary_part(&self) -> Option<BigRational> {
        match self {
            Self::DecimalComplex(_, imaginary) => Some(imaginary.clone()),
            Self::Decimal(_) => Some(BigRational::zero()),
            _ => None,
        }
    }

    /// Converts both components exactly, rejecting NaN and infinity.
    pub fn into_decimal_complex(self) -> Result<(BigRational, BigRational)> {
        let exact = |value: f64| {
            BigRational::from_float(value).ok_or(crate::math::HighPrecisionError::NonFiniteInput)
        };
        Ok(match self {
            Self::Real(value) => (exact(value)?, BigRational::zero()),
            Self::Complex(real, imaginary) => (exact(real)?, exact(imaginary)?),
            Self::Decimal(value) => (value, BigRational::zero()),
            Self::DecimalComplex(real, imaginary) => (real, imaginary),
        })
    }

    fn checked_input(self) -> Result<Self> {
        let finite = match self {
            Self::Real(value) => value.is_finite(),
            Self::Complex(real, imaginary) => real.is_finite() && imaginary.is_finite(),
            Self::Decimal(_) | Self::DecimalComplex(..) => true,
        };
        if !finite {
            return Err(crate::math::HighPrecisionError::NonFiniteInput.into());
        }
        Ok(self)
    }
}

/// Classify once per value node, including unshared ones revisited by the folding pass.
fn contains_only_constants(
    expression: &Expr,
    memo: &mut HashMap<usize, bool>,
    depth: usize,
) -> Result<bool> {
    symrs_core::check_cancelled().map_err(|e| NumericError::new(e.to_string()))?;
    if depth > 512 {
        return Err(NumericError::new(
            "expression nesting exceeds the folding limit".to_owned(),
        ));
    }
    let id = expression.value_node_id();
    if let Some(&known) = memo.get(&id) {
        return Ok(known);
    }
    let mut constant = match expression.view() {
        ExprView::Symbol(symbol) => constant_name(symbol.name()).is_some(),
        _ => true,
    };
    for child in expression.children() {
        if !contains_only_constants(child, memo, depth + 1)? {
            constant = false;
            break;
        }
    }
    memo.insert(id, constant);
    Ok(constant)
}

pub fn all_constant(arguments: &[Expr]) -> Result<bool> {
    let mut memo = HashMap::new();
    for argument in arguments {
        if !contains_only_constants(argument, &mut memo, 0)? {
            return Ok(false);
        }
    }
    Ok(true)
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
    // Reusing an approximate operand must still count toward cancellation in its parent sum.
    memo: HashMap<usize, (Num, bool)>,
}

impl Evaluator<'_> {
    fn evaluate(&mut self, expression: &Expr, depth: usize) -> Result<Num> {
        symrs_core::check_cancelled().map_err(|e| NumericError::new(e.to_string()))?;
        if depth > 512 {
            return Err(NumericError::new(
                "expression nesting exceeds the evaluation limit".to_owned(),
            ));
        }
        if let Some(value) = self.bindings.get(expression) {
            return value.clone().checked_input();
        }
        let Some(id) = expression.shared_node_id() else {
            return self.evaluate_node(expression, depth);
        };
        if let Some((value, rounded)) = self.memo.get(&id).cloned() {
            if rounded {
                self.record_rounding();
            }
            return Ok(value);
        }
        let before = self.audit.as_ref().map(|audit| audit.rounded_operations);
        let value = self.evaluate_node(expression, depth)?;
        let rounded = self.audit.as_ref().map(|audit| audit.rounded_operations) != before;
        self.memo.insert(id, (value.clone(), rounded));
        Ok(value)
    }

    fn evaluate_node(&mut self, expression: &Expr, depth: usize) -> Result<Num> {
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
                    product = self.multiply(product, value)?;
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
            total = self.add(total, value)?;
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
        let special = SpecialKernel::from_expression(name, args);
        if let Some(head) = BallSpecial::resolve(name, args.len()) {
            let mut values = Vec::with_capacity(args.len());
            for arg in args {
                values.push(self.evaluate(arg, depth + 1)?);
            }
            if self
                .decimal_digits
                .is_none_or(|digits| digits <= BINARY64_DECIMAL_DIGITS)
                && let Some(Ok((kernel, _))) = special
                && let Some(value) = values.last()
                && value
                    .to_f64()
                    .is_some_and(|x| head != BallSpecial::LogGamma || x > 0.0)
            {
                return self.apply_special(kernel, name, value);
            }
            let points = values
                .into_iter()
                .map(Num::into_decimal_complex)
                .collect::<Result<Vec<_>>>()?;
            let result = certified::special_point(name, head, &points, self.precision)
                .map_err(|error| NumericError::new(error.to_string()))?;
            self.record_rounding();
            if self.decimal_digits.is_some() {
                let re = result.real().to_rational();
                return Ok(if result.imaginary().is_zero() {
                    Num::Decimal(re)
                } else {
                    Num::DecimalComplex(re, result.imaginary().to_rational())
                });
            }
            let component = |value: &crate::math::HighPrecisionReal| {
                value
                    .to_f64()
                    .ok_or_else(|| NumericError::new(format!("{name} exceeds binary64 range")))
            };
            let re = component(result.real())?;
            return Ok(if result.imaginary().is_zero() {
                Num::Real(re)
            } else {
                Num::Complex(re, component(result.imaginary())?)
            });
        }
        if let Some(resolved) = special {
            let (function, argument) = resolved?;
            let argument = self.evaluate(argument, depth + 1)?;
            return self.apply_special(function, name, &argument);
        }
        let mut values = Vec::with_capacity(args.len());
        for argument in args {
            values.push(self.evaluate(argument, depth + 1)?);
        }
        self.callbacks.call(name, &values)?.checked_input()
    }

    fn add(&self, left: Num, right: Num) -> Result<Num> {
        Ok(match (left, right) {
            (Num::Real(left), Num::Real(right)) => Num::Real(left + right),
            (Num::Decimal(left), Num::Decimal(right)) => Num::Decimal(left + right),
            (Num::DecimalComplex(lr, li), other) | (other, Num::DecimalComplex(lr, li)) => {
                let (rr, ri) = other.into_decimal_complex()?;
                Num::DecimalComplex(lr + rr, li + ri)
            }
            (left, right) => {
                let (left, right) = (left.parts(), right.parts());
                Num::Complex(left.0 + right.0, left.1 + right.1)
            }
        })
    }

    fn multiply(&self, left: Num, right: Num) -> Result<Num> {
        Ok(match (left, right) {
            (Num::Real(left), Num::Real(right)) => Num::Real(left * right),
            (Num::Decimal(left), Num::Decimal(right)) => Num::Decimal(left * right),
            (Num::DecimalComplex(lr, li), other) | (other, Num::DecimalComplex(lr, li)) => {
                let (rr, ri) = other.into_decimal_complex()?;
                Num::DecimalComplex(&lr * &rr - &li * &ri, lr * ri + li * rr)
            }
            (left, right) => {
                let (left, right) = (left.parts(), right.parts());
                Num::Complex(
                    left.0 * right.0 - left.1 * right.1,
                    left.0 * right.1 + left.1 * right.0,
                )
            }
        })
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
                crate::math::numeric::eval::binary64_integer_power(value, exponent),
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
                    let (r, i) = value.into_decimal_complex()?;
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
                let ((br, bi), (er, ei)) = (base.parts(), exponent.parts());
                let value = power::binary_complex(Complex64::new(br, bi), Complex64::new(er, ei))?;
                Ok(Num::Complex(value.re, value.im))
            }
        }
    }

    fn apply_special(
        &mut self,
        function: SpecialKernel,
        name: &str,
        argument: &Num,
    ) -> Result<Num> {
        if self
            .decimal_digits
            .is_some_and(|digits| digits > BINARY64_DECIMAL_DIGITS)
        {
            let x = match argument {
                Num::Decimal(x) => x.clone(),
                Num::DecimalComplex(x, im) if im.is_zero() => x.clone(),
                _ => argument
                    .to_f64()
                    .and_then(BigRational::from_float)
                    .ok_or_else(|| NumericError::new(format!("{name} expects a real argument")))?,
            };
            let value = function.evaluate_precise(name, &x, self.precision).map_err(|error| {
                match error {
                    NumericEvaluationError::SpecialFunctionPrecision { .. } => NumericError::new(format!(
                        "{name} uses binary64 and supports at most {BINARY64_DECIMAL_DIGITS} decimal digits"
                    )),
                    other => NumericError::new(other.to_string()),
                }
            })?;
            self.record_rounding();
            return Ok(Num::decimal(value.to_rational()));
        }
        let x = argument
            .to_f64()
            .ok_or_else(|| NumericError::new(format!("{name} expects a real argument")))?;
        if matches!(function, SpecialKernel::ExpIntegralE(_)) && x <= 0.0 {
            return Err(NumericError::new(format!(
                "{name}: {}",
                crate::math::SpecialEvalError::Domain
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
                Ok(if function == Func::LogAbs {
                    Num::Real(value.0)
                } else {
                    Num::Complex(value.0, value.1)
                })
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
                Ok(if function == Func::LogAbs {
                    Num::Decimal(value.0)
                } else {
                    Num::DecimalComplex(value.0, value.1)
                })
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
            Func::ArcTan => real.atan()?,
            Func::ArcSin => real.asin()?,
            Func::ArcCos => real.acos()?,
            Func::ArcSinh => real.asinh()?,
            Func::ArcCosh => real.acosh()?,
            Func::ArcTanh => real.atanh()?,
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
            Func::Log | Func::LogAbs => {
                let squared = real * real + imaginary * imaginary;
                let modulus = decimal_sqrt(&squared, precision)?;
                let logarithm = decimal_ln(&modulus, precision)?;
                let phase = if function == Func::Log {
                    arctan2(imaginary, real, precision)?
                } else {
                    BigRational::zero()
                };
                Ok((logarithm, phase))
            }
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
        Func::Log => (real.hypot(imaginary).ln(), imaginary.atan2(real)),
        Func::LogAbs => (real.hypot(imaginary).ln(), 0.0),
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

    fn precision_for_digits(
        digits: u32,
    ) -> std::result::Result<BinaryPrecision, crate::math::HighPrecisionError> {
        BinaryPrecision::new((f64::from(digits) * std::f64::consts::LOG2_10).ceil() as u32 + 64)
    }

    #[test]
    fn unary_zeta_heads_use_binary64_and_precise_kernels() {
        let precision = precision_for_digits(16).unwrap();
        for name in ["Zeta", "zeta"] {
            let zeta = |n: i32| Expr::apply(name, [Expr::integer(n)]);
            let FloatOutcome::Value(value) = to_float(&zeta(3), precision, 16).unwrap() else {
                panic!("expected a closed zeta value");
            };
            assert!((value.to_f64().unwrap() - 1.202_056_903_159_594_2).abs() < 1e-14);
            assert!(to_float(&zeta(1), precision, 16).is_err());
            let FloatOutcome::Value(Num::Decimal(value)) =
                to_float(&zeta(3), precision_for_digits(40).unwrap(), 40).unwrap()
            else {
                panic!("expected a high precision zeta value")
            };
            let scale = BigInt::from(10).pow(40);
            assert_eq!(
                (value * scale).to_integer().to_string(),
                "12020569031595942853997381615114499907650"
            );
        }
        let hurwitz = [Expr::integer(2), Expr::integer(3)];
        assert!(SpecialKernel::from_expression("Zeta", &hurwitz).is_none());
    }

    #[test]
    fn product_log_uses_ball_precision_but_unavailable_kernels_still_fail() {
        let precision = precision_for_digits(40).unwrap();
        let product_log = Expr::apply("ProductLog", [Expr::integer(1)]);
        let FloatOutcome::Value(Num::Decimal(value)) =
            to_float(&product_log, precision, 40).unwrap()
        else {
            panic!("expected a high precision ProductLog value");
        };
        assert_eq!(
            (value * BigInt::from(10).pow(40)).to_integer().to_string(),
            "5671432904097838729999686622103555497538"
        );
        let integral = Expr::apply("ExpIntegralE", [Expr::integer(2), Expr::integer(1)]);
        let Err(error) = to_float(&integral, precision, 40) else {
            panic!("binary64-only kernel silently lost precision")
        };
        assert!(error.message().contains("binary64"));
    }

    #[test]
    fn scalar_evaluation_rejects_the_cancelled_quotient_hole() {
        let x = Expr::symbol("x");
        let source = Expr::mul([x.clone(), Expr::pow(x.clone(), -1).unwrap()]);
        let precision = precision_for_digits(32).unwrap();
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

    #[test]
    fn folding_checks_closed_guards_even_alongside_symbolic_guards() {
        let precision = precision_for_digits(32).unwrap();
        let x = Expr::symbol("x");
        let invalid = DomainCondition::NonZero(Expr::integer(0));
        for source in [
            Expr::integer(1).with_domain_condition(invalid.clone()),
            x.with_conditions([DomainCondition::NonZero(x.clone()), invalid]),
            Expr::integer(1).with_domain_condition(DomainCondition::NonZero(
                Expr::integer(0).with_domain_condition(DomainCondition::NonZero(x.clone())),
            )),
            Expr::integer(1).with_conditions(
                Expr::arctanh(Expr::integer(2))
                    .domain_conditions()
                    .iter()
                    .cloned(),
            ),
        ] {
            assert!(to_float(&source, precision, 32).is_err());
            assert!(fold_constants(&source, precision, 32).is_err());
        }
    }

    #[test]
    fn folding_preserves_the_cancelled_quotient_hole_and_exact_source_guards() {
        let precision = precision_for_digits(32).unwrap();
        let x = Expr::symbol("x");
        let quotient = Expr::mul([x.clone(), Expr::pow(x.clone(), -1).unwrap()]);
        assert!(matches!(
            to_float(&quotient, precision, 32).unwrap(),
            FloatOutcome::Symbolic
        ));
        let folded = fold_constants(&quotient, precision, 32).unwrap();
        assert_eq!(
            folded.domain_conditions(),
            &[DomainCondition::NonZero(x.clone())]
        );
        let inputs = HashMap::from([(x.clone(), Num::Real(0.0))]);
        assert!(evaluate(&folded, &inputs, precision, None, &NoCallbacks).is_err());

        let source = Expr::add([x.clone(), Expr::apply("sqrt", [Expr::integer(4)])])
            .with_conditions(quotient.domain_conditions().iter().cloned())
            .with_domain_condition(DomainCondition::NonZero(Expr::rational(1, 3).unwrap()));
        let folded = fold_constants(&source, precision, 32).unwrap();
        assert_eq!(folded.domain_conditions(), source.domain_conditions());
        assert_eq!(
            folded.without_conditions(),
            Expr::add([x, Expr::integer(2)])
        );
    }

    #[test]
    fn nonfinite_components_are_rejected_by_exact_conversion_and_callbacks() {
        struct Callback(Num);
        impl CustomCallbacks for Callback {
            fn call(&self, _: &str, _: &[Num]) -> std::result::Result<Num, String> {
                Ok(self.0.clone())
            }
        }
        let precision = precision_for_digits(32).unwrap();
        let call = Expr::apply("custom", [Expr::integer(1)]);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for value in [
                Num::Real(bad),
                Num::Complex(bad, 1.0),
                Num::Complex(1.0, bad),
            ] {
                assert!(value.clone().into_decimal_complex().is_err());
                let callback = Callback(value);
                for digits in [None, Some(32)] {
                    let error =
                        evaluate(&call, &HashMap::new(), precision, digits, &callback).unwrap_err();
                    assert!(error.message().contains("non-finite"));
                }
            }
        }
        assert_eq!(
            Num::Complex(0.5, -0.25).into_decimal_complex().unwrap(),
            (
                BigRational::new(1.into(), 2.into()),
                BigRational::new((-1).into(), 4.into())
            )
        );
    }

    #[test]
    fn log_abs_of_complex_inputs_has_no_phase_at_any_precision() {
        let z = Expr::symbol("z");
        let expression = Expr::log_abs(z.clone());
        for (re, im, modulus) in [(-2, 0, 2), (3, 4, 5)] {
            let inputs = HashMap::from([(z.clone(), Num::Complex(f64::from(re), f64::from(im)))]);
            let binary = evaluate(
                &expression,
                &inputs,
                precision_for_digits(16).unwrap(),
                None,
                &NoCallbacks,
            )
            .unwrap();
            assert!(matches!(binary, Num::Real(x) if (x - f64::from(modulus).ln()).abs() < 1e-15));
            let argument = Expr::add([
                Expr::integer(re),
                Expr::mul([Expr::integer(im), Expr::symbol("I")]),
            ]);
            let source = Expr::log_abs(argument);
            for digits in [16, 50] {
                let precision = precision_for_digits(digits).unwrap();
                let q = |x: i32| BigRational::from_integer(x.into());
                let expected = decimal_ln(&q(modulus), precision).unwrap();
                let inputs = HashMap::from([(z.clone(), Num::DecimalComplex(q(re), q(im)))]);
                let precise = evaluate(
                    &expression,
                    &inputs,
                    precision,
                    Some(digits as usize),
                    &NoCallbacks,
                )
                .unwrap();
                let FloatOutcome::Value(adaptive) =
                    to_float(&source, precision, digits as usize).unwrap()
                else {
                    panic!("expected a closed logarithm");
                };
                for value in [precise, adaptive] {
                    assert!(matches!(value, Num::Decimal(real) if real == expected));
                }
            }
        }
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
        assert_eq!(
            (&value * BigInt::from(10).pow(40)).to_integer(),
            BigInt::from(10).pow(40)
        );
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
        let folded = fold_constants(&expression, precision, 40).unwrap();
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
