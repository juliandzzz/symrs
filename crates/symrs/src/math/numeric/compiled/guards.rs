//! Binary64 checks for the real source domains of compiled expressions.

use std::collections::{HashMap, HashSet};

use super::CompiledError;
use crate::math::{
    self, NumericEvaluationError, OptimizationError, OptimizedMultiProgram, SymbolAssumptionKind,
};
use crate::{DomainCondition, Expr, ExprView, Symbol};
use num_traits::{Signed, ToPrimitive};

pub(super) struct Guards {
    checks: Vec<Guard>,
}

struct Guard {
    argument: usize,
    label: String,
    test: Test,
}

enum Test {
    Unary(fn(f64) -> bool),
    Assumption(SymbolAssumptionKind, bool),
    Binary(usize, fn(f64, f64) -> bool),
}

impl Guards {
    pub(super) fn compile(
        expression: &Expr,
        variables: &[Symbol],
    ) -> Result<Option<(OptimizedMultiProgram, Self)>, CompiledError> {
        let mut taps = Taps::default();
        let mut seen = HashSet::new();
        // subexprs includes condition operands as well as shared value children.
        for node in expression.subexprs() {
            symrs_core::check_cancelled()?;
            // The exact evaluator pops conditions from the end of the canonical list.
            for condition in node.domain_conditions().iter().rev() {
                if !seen.insert(condition) {
                    continue;
                }
                match condition {
                    DomainCondition::NonZero(argument) => {
                        taps.add(argument, "nonzero condition", Test::Unary(|x| x != 0.0));
                    }
                    DomainCondition::Predicate { name, args } => taps.predicate(name, args)?,
                }
            }
            taps.intrinsic(node)?;
        }
        if taps.checks.is_empty() {
            return Ok(None);
        }
        let mut outputs = Vec::with_capacity(taps.arguments.len() + 1);
        outputs.push(expression.without_conditions());
        outputs.extend(taps.arguments);
        let program = math::optimize_many_for_evaluation_with_variables(&outputs, variables)?;
        Ok(Some((
            program,
            Self {
                checks: taps.checks,
            },
        )))
    }

    pub(super) fn checked_value(
        &self,
        output: impl Fn(usize) -> f64,
    ) -> Result<f64, NumericEvaluationError> {
        for guard in &self.checks {
            let x = output(guard.argument);
            let valid = x.is_finite()
                && match guard.test {
                    Test::Unary(test) => test(x),
                    Test::Assumption(kind, truth) => assumption(kind, x) == truth,
                    Test::Binary(second, test) => {
                        let y = output(second);
                        y.is_finite() && test(x, y)
                    }
                };
            if !valid {
                return Err(NumericEvaluationError::DomainViolation(guard.label.clone()));
            }
        }
        Ok(output(0))
    }
}

#[derive(Default)]
struct Taps {
    indices: HashMap<Expr, usize>,
    arguments: Vec<Expr>,
    checks: Vec<Guard>,
}

impl Taps {
    fn index(&mut self, argument: &Expr) -> usize {
        // Output zero is always the primary value.
        let value = argument.without_conditions();
        *self.indices.entry(value).or_insert_with_key(|value| {
            self.arguments.push(value.clone());
            self.arguments.len()
        })
    }

    fn add(&mut self, argument: &Expr, label: &str, test: Test) {
        let argument = self.index(argument);
        self.checks.push(Guard {
            argument,
            label: label.to_owned(),
            test,
        });
    }

    /// Mirror intrinsic real domains even when the source has no attached predicates.
    fn intrinsic(&mut self, node: &Expr) -> Result<(), OptimizationError> {
        use Test::Unary;
        use math::OptFunction as Op;
        match node.view() {
            ExprView::Pow { base, exponent } if !exponent.is_positive() => {
                self.add(base, "nonzero condition", Unary(|x| x != 0.0));
            }
            ExprView::RationalPow { base, exponent } => {
                self.add(base, "rational power base", rational_power_test(exponent));
            }
            ExprView::Function { function, args } => {
                if function.name() == "Pi" && args.is_empty() {
                    return Ok(());
                }
                let op = Op::from_name(function.name())
                    .ok_or(OptimizationError::UnsupportedExpression)?;
                if op.arity() != args.len() {
                    return Err(OptimizationError::UnsupportedExpression);
                }
                let (label, test) = match op {
                    Op::ArcSin | Op::ArcCos => {
                        domain(math::REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE)?
                    }
                    Op::ArcCosh => domain(math::REAL_ARCCOSH_DOMAIN_PREDICATE)?,
                    Op::ArcTanh => domain(math::REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE)?,
                    Op::Sqrt => domain(math::RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE)?,
                    Op::Log => (
                        "real logarithm requires a positive argument",
                        Unary(|x| x > 0.0),
                    ),
                    Op::LogAbs => ("log_abs requires a nonzero argument", Unary(|x| x != 0.0)),
                    Op::Atan2 => (
                        "ArcTan(0, 0) is undefined",
                        Test::Binary(self.index(&args[1]), |x, y| x != 0.0 || y != 0.0),
                    ),
                    Op::Exp
                    | Op::Sin
                    | Op::Cos
                    | Op::Tan
                    | Op::ArcTan
                    | Op::Sinh
                    | Op::Cosh
                    | Op::Tanh
                    | Op::ArcSinh => return Ok(()),
                };
                self.add(&args[0], label, test);
            }
            _ => {}
        }
        Ok(())
    }

    fn predicate(&mut self, name: &str, args: &[Expr]) -> Result<(), OptimizationError> {
        use OptimizationError::UnsupportedExpression;
        use Test::Unary;
        match (name, args) {
            (math::REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                let exponent = exponent.as_rational().ok_or(UnsupportedExpression)?;
                self.add(base, name, rational_power_test(exponent));
            }
            (math::SYMBOL_ASSUMPTION_DOMAIN_PREDICATE, [target, code]) => {
                let (kind, truth) = code
                    .as_rational()
                    .filter(|v| v.is_integer())
                    .and_then(ToPrimitive::to_usize)
                    .and_then(math::decode_symbol_assumption_code)
                    .ok_or(UnsupportedExpression)?;
                self.add(target, name, Test::Assumption(kind, truth));
            }
            (math::REAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                self.add(base, name, Unary(|x| x > 0.0));
                self.add(exponent, name, Unary(f64::is_finite));
            }
            (math::REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE, [x, y]) => {
                let second = self.index(y);
                self.add(x, name, Test::Binary(second, |x, y| x > 0.0 || y != 0.0));
            }
            (math::REAL_POLYGAMMA_DOMAIN_PREDICATE, [order, x]) => {
                self.add(order, name, Unary(|x| x >= 0.0 && x.fract() == 0.0));
                self.add(x, name, Unary(|x| x > 0.0));
            }
            (math::HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE, params) => {
                for x in params {
                    self.add(x, name, Unary(gamma_regular));
                }
            }
            (math::ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE, [phi, k])
            | (math::ELLIPTIC_PI_REAL_DOMAIN_PREDICATE, [_, phi, k]) => {
                if let [n, _, _] = args {
                    self.add(n, name, Unary(|x| x < 1.0));
                }
                self.add(phi, name, Unary(f64::is_finite));
                self.add(k, name, Unary(|x| x.abs() < 1.0));
            }
            (_, [argument]) => self.add(argument, name, Unary(unary_predicate(name)?)),
            _ => return Err(UnsupportedExpression),
        }
        Ok(())
    }
}

fn domain(label: &str) -> Result<(&str, Test), OptimizationError> {
    Ok((label, Test::Unary(unary_predicate(label)?)))
}

fn rational_power_test(exponent: &num_rational::BigRational) -> Test {
    match (exponent.denom().bit(0), exponent.is_positive()) {
        (false, true) => Test::Unary(|x| x >= 0.0),
        (false, false) => Test::Unary(|x| x > 0.0),
        (true, true) => Test::Unary(f64::is_finite),
        (true, false) => Test::Unary(|x| x != 0.0),
    }
}

fn assumption(kind: SymbolAssumptionKind, x: f64) -> bool {
    match kind {
        SymbolAssumptionKind::Real => true,
        SymbolAssumptionKind::Positive => x > 0.0,
        SymbolAssumptionKind::Negative => x < 0.0,
        SymbolAssumptionKind::NonNegative => x >= 0.0,
        SymbolAssumptionKind::NonPositive => x <= 0.0,
        SymbolAssumptionKind::NonZero => x != 0.0,
        SymbolAssumptionKind::Integer => x.fract() == 0.0,
    }
}

fn gamma_regular(x: f64) -> bool {
    x > 0.0 || x.fract() != 0.0
}

fn unary_predicate(name: &str) -> Result<fn(f64) -> bool, OptimizationError> {
    Ok(match name {
        math::REAL_ERF_DOMAIN_PREDICATE
        | math::REAL_ARCSINH_DOMAIN_PREDICATE
        | math::primitives::domain_predicates::REAL_VALUE_PREDICATE => f64::is_finite,
        math::REAL_POSITIVE_DOMAIN_PREDICATE
        | math::INVERSE_HYPERBOLIC_REAL_POSITIVE_DOMAIN_PREDICATE
        | math::COMPLEX_LOG_BRANCH_PREDICATE
        | math::COMPLEX_SQRT_BRANCH_PREDICATE => |x| x > 0.0,
        math::REAL_NONNEGATIVE_DOMAIN_PREDICATE
        | math::RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE
        | math::LAPLACE_TIME_DOMAIN_PREDICATE => |x| x >= 0.0,
        "real.negative" => |x| x < 0.0,
        "real.nonpositive" => |x| x <= 0.0,
        "real.zero" => |x| x == 0.0,
        "real.nonzero" => |x| x != 0.0,
        math::REAL_GAMMA_DOMAIN_PREDICATE => gamma_regular,
        math::GAMMA_REFLECTION_DOMAIN_PREDICATE => |x| x.fract() != 0.0,
        math::GAMMA_DUPLICATION_DOMAIN_PREDICATE => |x| gamma_regular(2.0 * x),
        math::REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE
        | math::REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE => |x| x.abs() < 1.0,
        math::REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE => |x| x.abs() <= 1.0,
        math::REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE => |x| x.abs() > 1.0,
        math::REAL_ARCCOSH_DOMAIN_PREDICATE => |x| x >= 1.0,
        math::REAL_ARCSEC_DOMAIN_PREDICATE => |x| x.abs() >= 1.0,
        math::REAL_ARCSECH_DOMAIN_PREDICATE => |x| x > 0.0 && x <= 1.0,
        math::REAL_LOG_INTEGRAL_DOMAIN_PREDICATE => |x| x > 0.0 && x != 1.0,
        math::REAL_PRODUCT_LOG_DOMAIN_PREDICATE => |x| x >= -std::f64::consts::E.recip(),
        math::REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE => |x| x > -std::f64::consts::E.recip(),
        _ => return Err(OptimizationError::UnsupportedExpression),
    })
}
