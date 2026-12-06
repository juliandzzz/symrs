//! Binary64 DAG execution for sparse model values and their domain restrictions.

#![allow(clippy::mutable_key_type)] // Expr hashing and equality ignore its derived cache.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::f64::consts::{E, PI};

use num_traits::{Signed, ToPrimitive};
use symrs::math::{
    MAX_OPTIMIZED_EVALUATION_INSTRUCTIONS, OptFunction,
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_ARCCOSH_DOMAIN_PREDICATE,
    REAL_ARCSINH_DOMAIN_PREDICATE, REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE,
    REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_ERF_DOMAIN_PREDICATE,
    REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
};
use symrs_core::{DomainCondition, Expr, ExprView, Symbol};

use super::NlpError;

pub(super) fn validate_parameters(
    variables: &[Symbol],
    symbols: &BTreeSet<Symbol>,
    parameters: &BTreeMap<Symbol, f64>,
) -> Result<(), NlpError> {
    let variables: BTreeSet<_> = variables.iter().collect();
    for symbol in symbols {
        if !variables.contains(symbol) && !parameters.contains_key(symbol) {
            return Err(NlpError::MissingParameter(symbol.clone()));
        }
    }
    for (symbol, value) in parameters {
        if variables.contains(symbol) || !symbols.contains(symbol) {
            return Err(NlpError::UnexpectedParameter(symbol.clone()));
        }
        if !value.is_finite() {
            return Err(NlpError::NonfiniteParameter(symbol.clone()));
        }
    }
    Ok(())
}

pub(super) fn fresh_auxiliary_symbols(
    mut occupied: BTreeSet<Symbol>,
    primal: &[Symbol],
    count: usize,
) -> Vec<Symbol> {
    occupied.extend(primal.iter().cloned());
    (0..)
        .map(|i| Symbol::new(format!("__symrs_nlp_dual_{i}")))
        .filter(|name| !occupied.contains(name))
        .take(count)
        .collect()
}

pub(super) struct Program {
    code: Vec<Instruction>,
    outputs: Vec<usize>,
}

impl Program {
    pub(super) fn compile<'a>(
        expressions: impl IntoIterator<Item = &'a Expr>,
        variables: &[Symbol],
        parameters: &BTreeMap<Symbol, f64>,
    ) -> Result<Self, NlpError> {
        let mut compiler = Compiler {
            code: Vec::new(),
            registers: HashMap::new(),
            conditions: HashSet::new(),
            variables: variables.iter().enumerate().map(|(i, s)| (s, i)).collect(),
            parameters,
        };
        let outputs = expressions
            .into_iter()
            .map(|expr| compiler.lower(expr))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            code: compiler.code,
            outputs,
        })
    }

    pub(super) fn evaluate(&self, variables: &[f64]) -> Option<Vec<f64>> {
        let mut registers = Vec::<f64>::with_capacity(self.code.len());
        for instruction in &self.code {
            let value = match instruction {
                Instruction::Input(index) => variables[*index],
                Instruction::Constant(value) => *value,
                Instruction::Sum(ids) => ids.iter().map(|&i| registers[i]).sum(),
                Instruction::Product(ids) => ids.iter().map(|&i| registers[i]).product(),
                Instruction::IntegerPower(base, exponent) => registers[*base].powi(*exponent),
                Instruction::RationalPower(base, power) => power.evaluate(registers[*base])?,
                Instruction::Unary(f, input) => f(registers[*input]),
                Instruction::Atan2(y, x) => {
                    let (y, x) = (registers[*y], registers[*x]);
                    if x == 0.0 && y == 0.0 {
                        return None;
                    }
                    y.atan2(x)
                }
                Instruction::Check(check) => {
                    if !check.holds(&registers) {
                        return None;
                    }
                    0.0
                }
            };
            if !value.is_finite() {
                return None;
            }
            registers.push(value);
        }
        Some(self.outputs.iter().map(|&index| registers[index]).collect())
    }
}

enum Instruction {
    Input(usize),
    Constant(f64),
    Sum(Vec<usize>),
    Product(Vec<usize>),
    IntegerPower(usize, i32),
    RationalPower(usize, RationalPower),
    Unary(fn(f64) -> f64, usize),
    Atan2(usize, usize),
    Check(Check),
}

struct Compiler<'a> {
    code: Vec<Instruction>,
    registers: HashMap<Expr, usize>,
    conditions: HashSet<DomainCondition>,
    variables: BTreeMap<&'a Symbol, usize>,
    parameters: &'a BTreeMap<Symbol, f64>,
}

impl Compiler<'_> {
    fn lower(&mut self, expr: &Expr) -> Result<usize, NlpError> {
        if let Some(&id) = self.registers.get(expr) {
            return Ok(id);
        }
        for condition in expr.domain_conditions() {
            if self.conditions.insert(condition.clone()) {
                let check = self.condition(condition)?;
                self.push(Instruction::Check(check))?;
            }
        }
        let unsupported = || NlpError::UnsupportedExpression(expr.to_string());
        let instruction = match expr.view() {
            ExprView::Rational(r) => Instruction::Constant(
                r.to_f64()
                    .filter(|x| x.is_finite())
                    .ok_or_else(unsupported)?,
            ),
            ExprView::Symbol(symbol) => match self.variables.get(symbol) {
                Some(&i) => Instruction::Input(i),
                None => Instruction::Constant(
                    *self
                        .parameters
                        .get(symbol)
                        .ok_or_else(|| NlpError::MissingParameter(symbol.clone()))?,
                ),
            },
            ExprView::Add(terms) => Instruction::Sum(self.operands(terms)?),
            ExprView::Mul(factors) => Instruction::Product(self.operands(factors)?),
            ExprView::Pow { base, exponent } => Instruction::IntegerPower(
                self.lower(base)?,
                exponent.to_i32().ok_or_else(unsupported)?,
            ),
            ExprView::RationalPow { base, .. } => Instruction::RationalPower(
                self.lower(base)?,
                RationalPower::from_exponent(expr).ok_or_else(unsupported)?,
            ),
            ExprView::Function { function, args } => match (function.name(), args) {
                ("E", []) => Instruction::Constant(E),
                ("Pi", []) => Instruction::Constant(PI),
                ("Abs" | "abs", [argument]) => Instruction::Unary(f64::abs, self.lower(argument)?),
                (name, args) => {
                    let function = OptFunction::from_name(name)
                        .filter(|f| f.arity() == args.len())
                        .ok_or_else(unsupported)?;
                    match function {
                        OptFunction::Atan2 => {
                            Instruction::Atan2(self.lower(&args[0])?, self.lower(&args[1])?)
                        }
                        _ => Instruction::Unary(unary(function), self.lower(&args[0])?),
                    }
                }
            },
        };
        let id = self.push(instruction)?;
        self.registers.insert(expr.clone(), id);
        Ok(id)
    }

    fn condition(&mut self, condition: &DomainCondition) -> Result<Check, NlpError> {
        let (name, args) = match condition {
            DomainCondition::NonZero(expr) => {
                return Ok(Check::Unary(self.lower(expr)?, |x| x != 0.0));
            }
            DomainCondition::Predicate { name, args } => (name.as_ref(), args.as_ref()),
        };
        let unsupported = || NlpError::UnsupportedExpression(format!("domain predicate {name}"));
        let rule: fn(f64) -> bool = match (name, args) {
            (REAL_POSITIVE_DOMAIN_PREDICATE, [_]) => |x| x > 0.0,
            (RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [_]) => |x| x >= 0.0,
            (REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, [_]) => |x| x.abs() <= 1.0,
            (REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, [_]) => |x| x.abs() < 1.0,
            (REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, [_]) => |x| x.abs() > 1.0,
            (REAL_ARCSINH_DOMAIN_PREDICATE, [_]) => |_| true,
            (REAL_ERF_DOMAIN_PREDICATE, [_]) => |_| true,
            (REAL_ARCCOSH_DOMAIN_PREDICATE, [_]) => |x| x >= 1.0,
            (REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE, [y, x]) => {
                return Ok(Check::Atan2(self.lower(y)?, self.lower(x)?));
            }
            (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent])
                if exponent.as_rational().is_some() =>
            {
                return Ok(Check::RationalPower(
                    self.lower(base)?,
                    RationalPower::from_exponent(exponent).ok_or_else(unsupported)?,
                ));
            }
            _ => return Err(unsupported()),
        };
        Ok(Check::Unary(self.lower(&args[0])?, rule))
    }

    fn operands(&mut self, children: &[Expr]) -> Result<Vec<usize>, NlpError> {
        children.iter().map(|expr| self.lower(expr)).collect()
    }

    fn push(&mut self, instruction: Instruction) -> Result<usize, NlpError> {
        let index = self.code.len();
        if index == MAX_OPTIMIZED_EVALUATION_INSTRUCTIONS {
            return Err(NlpError::EvaluationLimit(
                MAX_OPTIMIZED_EVALUATION_INSTRUCTIONS,
            ));
        }
        self.code.push(instruction);
        Ok(index)
    }
}

enum Check {
    Unary(usize, fn(f64) -> bool),
    RationalPower(usize, RationalPower),
    Atan2(usize, usize),
}

impl Check {
    fn holds(&self, registers: &[f64]) -> bool {
        match self {
            Self::Unary(input, rule) => rule(registers[*input]),
            Self::RationalPower(base, power) => power.defined_at(registers[*base]),
            Self::Atan2(y, x) => registers[*x] > 0.0 || registers[*y] != 0.0,
        }
    }
}

struct RationalPower {
    exponent: f64,
    positive: bool,
    odd_denominator: bool,
    odd_numerator: bool,
}

impl RationalPower {
    fn from_exponent(expr: &Expr) -> Option<Self> {
        let exponent = match expr.view() {
            ExprView::Rational(exponent) | ExprView::RationalPow { exponent, .. } => exponent,
            _ => return None,
        };
        Some(Self {
            exponent: exponent.to_f64().filter(|x| x.is_finite())?,
            positive: exponent.is_positive(),
            odd_denominator: exponent.denom().bit(0),
            odd_numerator: exponent.numer().bit(0),
        })
    }

    fn defined_at(&self, base: f64) -> bool {
        base > 0.0 || (base < 0.0 && self.odd_denominator) || (base == 0.0 && self.positive)
    }

    fn evaluate(&self, base: f64) -> Option<f64> {
        self.defined_at(base).then(|| {
            let magnitude = base.abs().powf(self.exponent);
            if base < 0.0 && self.odd_numerator {
                -magnitude
            } else {
                magnitude
            }
        })
    }
}

fn unary(function: OptFunction) -> fn(f64) -> f64 {
    match function {
        OptFunction::Exp => f64::exp,
        OptFunction::Log => f64::ln,
        OptFunction::LogAbs => |x| x.abs().ln(),
        OptFunction::Sqrt => f64::sqrt,
        OptFunction::Sin => f64::sin,
        OptFunction::Cos => f64::cos,
        OptFunction::Tan => f64::tan,
        OptFunction::ArcSin => f64::asin,
        OptFunction::ArcCos => f64::acos,
        OptFunction::ArcTan => f64::atan,
        OptFunction::Sinh => f64::sinh,
        OptFunction::Cosh => f64::cosh,
        OptFunction::Tanh => f64::tanh,
        OptFunction::ArcSinh => f64::asinh,
        OptFunction::ArcCosh => f64::acosh,
        OptFunction::ArcTanh => f64::atanh,
        OptFunction::Atan2 => unreachable!("binary function"),
    }
}
