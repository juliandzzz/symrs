//! Binary64 DAG execution for sparse model values and their domain restrictions.

#![allow(clippy::mutable_key_type)] // Expr hashing and equality ignore its derived cache.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::f64::consts::{E, PI};

use num_traits::{Signed, ToPrimitive, Zero};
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
        self.evaluate_with(|i| variables[i])
    }

    pub(super) fn evaluate_with(&self, input: impl Fn(usize) -> f64) -> Option<Vec<f64>> {
        let mut outputs = Vec::with_capacity(self.outputs.len());
        self.evaluate_into(input, &mut self.registers(), &mut outputs)?;
        Some(outputs)
    }

    pub(super) fn registers(&self) -> Vec<f64> {
        Vec::with_capacity(self.code.len())
    }

    pub(super) fn evaluate_into(
        &self,
        input: impl Fn(usize) -> f64,
        registers: &mut Vec<f64>,
        outputs: &mut Vec<f64>,
    ) -> Option<()> {
        registers.clear();
        for instruction in &self.code {
            let value = match instruction {
                Instruction::Input(index) => input(*index),
                Instruction::Constant(value) => *value,
                Instruction::Sum(ids) => ids
                    .iter()
                    .try_fold(-0.0, |sum, &i| finite(sum + registers[i]))?,
                Instruction::Product(ids) => ids
                    .iter()
                    .try_fold(1.0, |acc, &i| checked_product(acc, registers[i]))?,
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
                    if !check.holds(registers) {
                        return None;
                    }
                    0.0
                }
            };
            registers.push(finite(value)?);
        }
        outputs.clear();
        outputs.extend(self.outputs.iter().map(|&index| registers[index]));
        Some(())
    }
}

fn finite(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

fn checked_product(lhs: f64, rhs: f64) -> Option<f64> {
    finite(lhs * rhs).filter(|&value| value != 0.0 || lhs == 0.0 || rhs == 0.0)
}

fn binary64(rational: &(impl ToPrimitive + Zero)) -> Option<f64> {
    finite(rational.to_f64()?).filter(|&value| value != 0.0 || rational.is_zero())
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
    registers: HashMap<usize, usize>,
    conditions: HashSet<&'a DomainCondition>,
    variables: BTreeMap<&'a Symbol, usize>,
    parameters: &'a BTreeMap<Symbol, f64>,
}

impl<'a> Compiler<'a> {
    fn lower(&mut self, root: &'a Expr) -> Result<usize, NlpError> {
        // All input graphs stay borrowed for the lifetime of the register map.
        let mut pending = vec![(root, false)];
        while let Some((expr, expanded)) = pending.pop() {
            let key = expr.value_node_id();
            if self.registers.contains_key(&key) {
                continue;
            }
            if !expanded {
                pending.push((expr, true));
                pending.extend(expr.children().iter().rev().map(|arg| (arg, false)));
                for condition in expr.domain_conditions().iter().rev() {
                    let args = match condition {
                        DomainCondition::NonZero(arg) => std::slice::from_ref(arg),
                        DomainCondition::Predicate { args, .. } => args.as_ref(),
                    };
                    pending.extend(args.iter().rev().map(|arg| (arg, false)));
                }
                continue;
            }
            for condition in expr.domain_conditions() {
                if self.conditions.insert(condition) {
                    let check = self.condition(condition)?;
                    self.push(Instruction::Check(check))?;
                }
            }
            let id = self.push(self.instruction(expr)?)?;
            self.registers.insert(key, id);
        }
        Ok(self.register(root))
    }

    fn register(&self, expr: &Expr) -> usize {
        self.registers[&expr.value_node_id()]
    }

    fn instruction(&self, expr: &Expr) -> Result<Instruction, NlpError> {
        let unsupported = || NlpError::UnsupportedExpression(expr.to_string());
        Ok(match expr.view() {
            ExprView::Rational(r) => Instruction::Constant(binary64(r).ok_or_else(unsupported)?),
            ExprView::Symbol(symbol) => match self.variables.get(symbol) {
                Some(&i) => Instruction::Input(i),
                None => Instruction::Constant(
                    *self
                        .parameters
                        .get(symbol)
                        .ok_or_else(|| NlpError::MissingParameter(symbol.clone()))?,
                ),
            },
            ExprView::Add(terms) => Instruction::Sum(self.operands(terms)),
            ExprView::Mul(factors) => Instruction::Product(self.operands(factors)),
            ExprView::Pow { base, exponent } => Instruction::IntegerPower(
                self.register(base),
                exponent.to_i32().ok_or_else(unsupported)?,
            ),
            ExprView::RationalPow { base, .. } => Instruction::RationalPower(
                self.register(base),
                RationalPower::from_exponent(expr).ok_or_else(unsupported)?,
            ),
            ExprView::Function { function, args } => match (function.name(), args) {
                ("E", []) => Instruction::Constant(E),
                ("Pi", []) => Instruction::Constant(PI),
                ("Abs" | "abs", [argument]) => {
                    Instruction::Unary(f64::abs, self.register(argument))
                }
                (name, args) => {
                    let function = OptFunction::from_name(name)
                        .filter(|f| f.arity() == args.len())
                        .ok_or_else(unsupported)?;
                    match function {
                        OptFunction::Atan2 => {
                            Instruction::Atan2(self.register(&args[0]), self.register(&args[1]))
                        }
                        _ => Instruction::Unary(unary(function), self.register(&args[0])),
                    }
                }
            },
        })
    }

    fn condition(&self, condition: &DomainCondition) -> Result<Check, NlpError> {
        let (name, args) = match condition {
            DomainCondition::NonZero(expr) => {
                return Ok(Check::Unary(self.register(expr), |x| x != 0.0));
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
            (REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE, [x, y]) => {
                return Ok(Check::Atan2Derivative {
                    x: self.register(x),
                    y: self.register(y),
                });
            }
            (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent])
                if exponent.as_rational().is_some() =>
            {
                return Ok(Check::RationalPower(
                    self.register(base),
                    RationalPower::from_exponent(exponent).ok_or_else(unsupported)?,
                ));
            }
            _ => return Err(unsupported()),
        };
        Ok(Check::Unary(self.register(&args[0]), rule))
    }

    fn operands(&self, children: &[Expr]) -> Vec<usize> {
        children.iter().map(|expr| self.register(expr)).collect()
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
    Atan2Derivative { x: usize, y: usize },
}

impl Check {
    fn holds(&self, registers: &[f64]) -> bool {
        match self {
            Self::Unary(input, rule) => rule(registers[*input]),
            Self::RationalPower(base, power) => power.defined_at(registers[*base]),
            Self::Atan2Derivative { x, y } => registers[*x] > 0.0 || registers[*y] != 0.0,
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
            exponent: binary64(exponent)?,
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use symrs_core::{Expr, Symbol};

    use super::{DomainCondition, Program, REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE};
    #[test]
    fn atan2_derivative_excludes_the_negative_real_axis_in_cartesian_order() {
        let [x, y] = ["x", "y"].map(Expr::symbol);
        let angle = Expr::apply("atan2", [y.clone(), x.clone()]);
        let guarded = angle.with_domain_condition(DomainCondition::predicate(
            REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE,
            [x, y],
        ));
        let variables = ["x", "y"].map(Symbol::new);
        let program = Program::compile([&guarded], &variables, &BTreeMap::new()).unwrap();
        for (x, y, valid) in [
            (1.0, 0.0, true),
            (0.0, 1.0, true),
            (0.0, -1.0, true),
            (-1.0, 0.0, false),
            (-1.0, 1.0, true),
            (0.0, 0.0, false),
        ] {
            assert_eq!(
                program.evaluate(&[x, y]),
                valid.then(|| vec![y.atan2(x)]),
                "({x}, {y})"
            );
        }
        let value = Program::compile([&angle], &variables, &BTreeMap::new()).unwrap();
        assert_eq!(
            value.evaluate(&[-1.0, 0.0]),
            Some(vec![std::f64::consts::PI])
        );
    }

    #[test]
    fn shared_dag_registers_scale_with_nodes_across_outputs() {
        for depth in [200, 400, 800] {
            let shared = (0..depth).fold(Expr::symbol("x"), |value, _| {
                Expr::apply("atan2", [value.clone(), value])
            });
            let program =
                Program::compile([&shared, &shared], &[Symbol::new("x")], &BTreeMap::new())
                    .unwrap();
            assert_eq!(program.code.len(), depth + 1);
            assert_eq!(
                program.evaluate(&[1.0]),
                Some(vec![std::f64::consts::FRAC_PI_4; 2])
            );
            assert!(program.evaluate(&[0.0]).is_none());
        }
    }

    #[test]
    fn rejects_underflow_before_later_factors_can_rescale_the_product() {
        let names = ["a", "b", "c", "d"];
        let product = Expr::mul(names.map(Expr::symbol));
        let program =
            Program::compile([&product], &names.map(Symbol::new), &BTreeMap::new()).unwrap();
        let tiny = f64::from_bits(1);
        let large = 2.0_f64.powi(600);
        // The exact product is 1, but the first pair rounds to zero.
        assert!(
            program
                .evaluate(&[tiny, 2.0_f64.powi(-126), large, large])
                .is_none()
        );
        assert_eq!(
            program.evaluate(&[tiny, 0.0, large, large]),
            Some(vec![0.0])
        );
        assert_eq!(program.evaluate(&[tiny, 1.0, 1.0, 1.0]), Some(vec![tiny]));
    }

    #[test]
    fn sum_preserves_negative_zero() {
        let names = ["x", "y"];
        let sum = Expr::add(names.map(Expr::symbol));
        let program = Program::compile([&sum], &names.map(Symbol::new), &BTreeMap::new()).unwrap();
        let value = program.evaluate(&[-0.0, -0.0]).unwrap()[0];
        assert_eq!(value.to_bits(), (-0.0_f64).to_bits());
    }
}
