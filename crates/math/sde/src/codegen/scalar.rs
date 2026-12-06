//! Domain-checked scalar evaluation shared by the runner and both source targets.

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;

use num_traits::{One, Signed};
use symrs::math::numeric::{
    OptimizedProgram, emit_optimized_c, emit_optimized_rust, optimize_for_evaluation,
};
use symrs::math::{
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
};
use symrs::{DomainCondition, Expr, ExprView, Symbol};

use crate::calculus::check_expression;

use super::{CodegenError, finite};

pub(super) struct Scalar {
    value: Program,
    guards: Vec<(Test, Program)>,
    operation: ScalarOp,
}

#[derive(Clone, Copy)]
pub(super) enum ScalarOp {
    Value,
    PositivePart,
    IndicatorPositive,
}

impl Scalar {
    pub(super) fn compile(
        expr: &Expr,
        bindings: &[Symbol],
        operation: ScalarOp,
    ) -> Result<Self, CodegenError> {
        check_expression(expr)?;
        #[allow(clippy::mutable_key_type)] // Expr’s mutable cache does not affect its value order.
        let mut guards = BTreeSet::new();
        expr.visit_unique(|node| {
            guards.extend(node.domain_conditions().iter().cloned());
            if let ExprView::Function {
                function,
                args: [argument],
            } = node.view()
            {
                let guard = match function.name() {
                    "sqrt" => Some(DomainCondition::predicate(
                        RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                        [argument.clone()],
                    )),
                    "log" => Some(DomainCondition::predicate(
                        REAL_POSITIVE_DOMAIN_PREDICATE,
                        [argument.clone()],
                    )),
                    "log_abs" => Some(DomainCondition::NonZero(argument.clone())),
                    _ => None,
                };
                guards.extend(guard);
            }
        });
        #[allow(clippy::mutable_key_type)] // Expr’s mutable cache does not affect its value order.
        let conditions = guards
            .iter()
            .map(test_for)
            .collect::<Result<BTreeSet<_>, _>>()?;
        Ok(Self {
            value: Program::compile(expr, bindings)?,
            guards: conditions
                .into_iter()
                .map(|(test, value)| Ok((test, Program::compile(value, bindings)?)))
                .collect::<Result<_, CodegenError>>()?,
            operation,
        })
    }

    pub(super) fn evaluate(
        &self,
        values: &[f64],
        scratch: &mut Vec<f64>,
    ) -> Result<f64, CodegenError> {
        for (test, guard) in &self.guards {
            let value = guard.evaluate(values, scratch)?;
            if !test.passes(value) {
                return Err(CodegenError::InvalidPath);
            }
        }
        let value = self.value.evaluate(values, scratch)?;
        Ok(match self.operation {
            ScalarOp::Value => value,
            ScalarOp::PositivePart => value.max(0.0),
            ScalarOp::IndicatorPositive => f64::from(value > 0.0),
        })
    }

    pub(super) fn emit(
        &self,
        rust: bool,
        name: &str,
        out: &mut String,
    ) -> Result<(), CodegenError> {
        let value = self.value.emit(rust, &format!("{name}_value"), out)?;
        let guards = self
            .guards
            .iter()
            .enumerate()
            .map(|(i, (_, guard))| guard.emit(rust, &format!("{name}_guard_{i}"), out))
            .collect::<Result<Vec<_>, _>>()?;
        let (header, let_binding, finite_test, nan) = if rust {
            (
                format!("fn {name}(_values: &[f64]) -> f64 {{"),
                "let",
                "v.is_finite()",
                "f64::NAN",
            )
        } else {
            (
                format!("static double {name}(const double *_values) {{\n    (void)_values;"),
                "double",
                "isfinite(v)",
                "NAN",
            )
        };
        writeln!(out, "{header}").expect("writing to String is infallible");
        let check = |condition: &str| {
            if rust {
                format!("if {condition} {{ return {nan}; }}")
            } else {
                format!("if ({condition}) {{ return {nan}; }}")
            }
        };
        for ((test, _), guard) in self.guards.iter().zip(guards) {
            let check = check(&format!("!{finite_test} || {}", test.failure_condition()));
            writeln!(
                out,
                "    {{\n        {let_binding} v = {guard};\n        {check}\n    }}"
            )
            .expect("writing to String is infallible");
        }
        writeln!(out, "    {let_binding} v = {value};").expect("writing to String is infallible");
        let value = match (self.operation, rust) {
            (ScalarOp::Value, _) => "v",
            (ScalarOp::PositivePart, true) => "v.max(0.0)",
            (ScalarOp::PositivePart, false) => "fmax(v, 0.0)",
            (ScalarOp::IndicatorPositive, true) => "f64::from(v > 0.0)",
            (ScalarOp::IndicatorPositive, false) => "v > 0.0 ? 1.0 : 0.0",
        };
        if !matches!(self.operation, ScalarOp::Value) {
            writeln!(out, "    {}", check(&format!("!{finite_test}")))
                .expect("writing to String is infallible");
        }
        writeln!(out, "    return {value};\n}}\n").expect("writing to String is infallible");
        Ok(())
    }
}

struct Program {
    program: OptimizedProgram,
    indices: Vec<usize>,
}

impl Program {
    fn compile(expr: &Expr, bindings: &[Symbol]) -> Result<Self, CodegenError> {
        // Attached restrictions were collected before compiling the value and are evaluated separately.
        let program = optimize_for_evaluation(&lower_half_integers(expr)?.without_conditions())?;
        let indices = program
            .variables()
            .iter()
            .map(|var| {
                bindings
                    .iter()
                    .position(|binding| binding == var)
                    .ok_or_else(|| {
                        CodegenError::Optimization(
                            symrs::math::numeric::OptimizationError::UndeclaredSymbol {
                                name: var.name().to_owned(),
                            },
                        )
                    })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { program, indices })
    }

    fn evaluate(&self, values: &[f64], scratch: &mut Vec<f64>) -> Result<f64, CodegenError> {
        scratch.clear();
        scratch.extend(self.indices.iter().map(|&i| values[i]));
        let value = self
            .program
            .eval_point_f64(scratch)
            .expect("binding arity matches its program");
        finite(value)
    }

    fn emit(&self, rust: bool, name: &str, out: &mut String) -> Result<String, CodegenError> {
        let source = if rust {
            emit_optimized_rust(&self.program, name)?
        } else {
            emit_optimized_c(&self.program, name)?
        };
        if rust {
            out.push_str("#[allow(unused_parens, reason = \"shared SSA emission groups reciprocal arithmetic\")]\n");
            out.push_str(
                source
                    .strip_prefix("pub ")
                    .expect("optimizer emits public Rust functions"),
            );
        } else {
            out.push_str("static ");
            out.push_str(
                source
                    .strip_prefix("#include <math.h>\n\n")
                    .expect("optimizer emits a C99 math include"),
            );
        }
        out.push('\n');
        let arguments = self
            .indices
            .iter()
            .map(|index| format!("_values[{index}]"))
            .collect::<Vec<_>>()
            .join(", ");
        Ok(format!("{name}({arguments})"))
    }
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum Test {
    NonZero,
    Positive,
    Nonnegative,
}

impl Test {
    fn passes(self, value: f64) -> bool {
        match self {
            Self::NonZero => value != 0.0,
            Self::Positive => value > 0.0,
            Self::Nonnegative => value >= 0.0,
        }
    }

    fn failure_condition(self) -> &'static str {
        match self {
            Self::NonZero => "v == 0.0",
            Self::Positive => "v <= 0.0",
            Self::Nonnegative => "v < 0.0",
        }
    }
}

fn test_for(condition: &DomainCondition) -> Result<(Test, &Expr), CodegenError> {
    match condition {
        DomainCondition::NonZero(argument) => Ok((Test::NonZero, argument)),
        DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
            (REAL_POSITIVE_DOMAIN_PREDICATE, [value]) => Ok((Test::Positive, value)),
            (RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [value]) => {
                Ok((Test::Nonnegative, value))
            }
            (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                let exponent = exponent
                    .as_rational()
                    .filter(|q| q.denom() == &2.into())
                    .ok_or_else(|| CodegenError::UnsupportedGuard(name.to_string()))?;
                Ok((
                    if exponent.is_positive() {
                        Test::Nonnegative
                    } else {
                        Test::Positive
                    },
                    base,
                ))
            }
            _ => Err(CodegenError::UnsupportedGuard(name.to_string())),
        },
    }
}

fn lower_half_integers(expr: &Expr) -> Result<Expr, CodegenError> {
    #[allow(clippy::mutable_key_type)] // Expr is immutable apart from its derived hash cache.
    fn lower(expr: &Expr, memo: &mut HashMap<Expr, Expr>) -> Result<Expr, CodegenError> {
        if let Some(value) = memo.get(expr) {
            return Ok(value.clone());
        }
        let value = match expr.view() {
            ExprView::Rational(_) | ExprView::Symbol(_) => expr.clone(),
            ExprView::Add(terms) => terms
                .iter()
                .map(|v| lower(v, memo))
                .sum::<Result<Expr, _>>()?,
            ExprView::Mul(factors) => factors
                .iter()
                .map(|v| lower(v, memo))
                .product::<Result<Expr, _>>()?,
            ExprView::Pow { base, exponent } => Expr::pow(lower(base, memo)?, exponent.clone())?,
            ExprView::RationalPow { base, exponent } if exponent.denom() == &2.into() => {
                let root = Expr::apply("sqrt", [lower(base, memo)?]);
                if exponent.numer().is_one() {
                    root
                } else {
                    Expr::pow(root, exponent.numer().clone())?
                }
            }
            ExprView::RationalPow { .. } => {
                return Err(CodegenError::Optimization(
                    symrs::math::numeric::OptimizationError::UnsupportedExpression,
                ));
            }
            ExprView::Function { function, args } => Expr::apply(
                function.name(),
                args.iter()
                    .map(|v| lower(v, memo))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        };
        memo.insert(expr.clone(), value.clone());
        Ok(value)
    }
    lower(expr, &mut HashMap::new())
}
