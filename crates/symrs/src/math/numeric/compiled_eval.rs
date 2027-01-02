//! Bounded CSE compilation for real-valued scalar expressions.

#![allow(clippy::mutable_key_type)] // Expr equality and hashing ignore its derived cache.

use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use thiserror::Error;

use crate::math::{
    BinaryPrecision, HighPrecisionError, HighPrecisionReal, MAX_NUMERIC_EVALUATION_DEPTH,
    MAX_NUMERIC_EVALUATION_NODES, MAX_NUMERIC_POWER_EXPONENT, MAX_NUMERIC_RATIONAL_BITS,
    NumericEvaluationError,
};
use crate::{Expr, ExprView, Symbol};

/// Maximum number of instructions in a compiled program.
pub const MAX_COMPILED_EVALUATION_INSTRUCTIONS: usize = MAX_NUMERIC_EVALUATION_NODES;
/// Maximum expression nesting depth accepted by the compiler.
pub const MAX_COMPILED_EVALUATION_DEPTH: usize = MAX_NUMERIC_EVALUATION_DEPTH;
/// Maximum expression occurrences visited while building one program.
pub const MAX_COMPILED_EVALUATION_VISITS: usize = 16_384;

/// A compilation resource limit for a CSE evaluator program.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum CompiledEvaluatorCompileError {
    /// The source exceeded a hard compiler bound.
    #[error("compiled evaluation {resource} exceeds limit {limit}")]
    ResourceLimit {
        /// Name of the exceeded resource.
        resource: &'static str,
        /// Maximum accepted amount.
        limit: usize,
    },
}

type Register = usize;

/// Opaque register reference borrowed by the internal code-generation view.
/// A handle is meaningful only with the program whose instruction exposed it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CompiledRegister(usize);

impl CompiledRegister {
    /// Returns the source register ordinal for checked code generation.
    pub(crate) fn index(self) -> usize {
        self.0
    }
}

/// Borrowed operand list that does not allocate when traversed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RegisterOperands<'a> {
    registers: &'a [Register],
}

impl RegisterOperands<'_> {
    /// Iterates opaque references to earlier registers in source order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = CompiledRegister> + '_ {
        self.registers.iter().copied().map(CompiledRegister)
    }
}

/// Read-only view of one direct compiled instruction.
#[derive(Clone, Copy, Debug)]
pub(crate) enum CompiledOp<'a> {
    Rational(&'a BigRational),
    Symbol(&'a Symbol),
    Add(RegisterOperands<'a>),
    Multiply(RegisterOperands<'a>),
    Power {
        base: CompiledRegister,
        exponent: &'a BigInt,
    },
    Function {
        name: &'static str,
        argument: CompiledRegister,
    },
}

/// Allocation-free iterator over a program's direct instructions.
pub(crate) struct CompiledOps<'a> {
    instructions: std::slice::Iter<'a, Instruction>,
}

impl<'a> Iterator for CompiledOps<'a> {
    type Item = CompiledOp<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        self.instructions
            .next()
            .map(|instruction| match instruction {
                Instruction::Rational(value) => CompiledOp::Rational(value),
                Instruction::Symbol(symbol) => CompiledOp::Symbol(symbol),
                Instruction::Add(operands) => CompiledOp::Add(RegisterOperands {
                    registers: operands,
                }),
                Instruction::Multiply(operands) => CompiledOp::Multiply(RegisterOperands {
                    registers: operands,
                }),
                Instruction::Power { base, exponent } => CompiledOp::Power {
                    base: CompiledRegister(*base),
                    exponent,
                },
                Instruction::Function {
                    function, argument, ..
                } => CompiledOp::Function {
                    name: unary_function_name(*function),
                    argument: CompiledRegister(*argument),
                },
                Instruction::Fallback(_) => {
                    unreachable!("fallback programs do not expose direct instructions")
                }
            })
    }
}

#[derive(Clone, Copy, Debug)]
enum UnaryFunction {
    Exp,
    Log,
    LogAbs,
    Sqrt,
    Sin,
    Cos,
}

#[derive(Clone, Debug)]
enum Instruction {
    Rational(BigRational),
    Symbol(Symbol),
    Add(Box<[Register]>),
    Multiply(Box<[Register]>),
    Power {
        base: Register,
        exponent: BigInt,
    },
    Function {
        function: UnaryFunction,
        argument: Register,
        argument_expression: Expr,
    },
    Fallback(Expr),
}

/// A real scalar expression compiled to bounded postorder instructions.
///
/// Structurally equal source nodes share one register. The direct subset is
/// exact rationals, real symbols, normalized addition and multiplication,
/// integer powers, and the real unary functions supported by the existing
/// evaluator. Expressions with explicit domain conditions, unknown function
/// heads, or unsupported function arities use one whole-expression fallback
/// instruction instead. New ExprView variants require a compiler update.
#[derive(Clone, Debug)]
#[must_use = "retain the compiled evaluator to evaluate the source expression"]
pub struct CompiledEvaluator {
    instructions: Box<[Instruction]>,
    output: Register,
    compiler_visits: usize,
    cse_reuses: usize,
    fallback_instruction_count: usize,
    tiny_literal_source: Option<Expr>,
}

impl CompiledEvaluator {
    /// Compiles an expression into a flat register program with structural CSE.
    ///
    /// Unsupported nodes and expressions with source domain conditions produce
    /// a one-instruction fallback program that delegates the original Expr to
    /// the existing numerical evaluator.
    ///
    /// # Errors
    /// Returns a resource-limit error if instruction, depth, or source-visit
    /// bounds are exceeded.
    pub fn compile(expression: &Expr) -> Result<Self, CompiledEvaluatorCompileError> {
        let mut builder = ProgramBuilder::default();
        let Some(output) = builder.compile_node(expression, 0)? else {
            return Ok(Self::fallback(expression.clone()));
        };
        // Optimized lowering rejects underflowed literals. The fixed-point fallback
        // must not erase the same coefficient before a large multiplier restores it.
        let tiny_literal_source = builder
            .instructions
            .iter()
            .any(|instruction| {
                matches!(instruction, Instruction::Rational(value) if super::eval::underflows_binary64(value))
            })
            .then(|| expression.clone());
        Ok(Self {
            instructions: builder.instructions.into_boxed_slice(),
            output,
            compiler_visits: builder.visits,
            cse_reuses: builder.cse_reuses,
            fallback_instruction_count: 0,
            tiny_literal_source,
        })
    }

    fn fallback(expression: Expr) -> Self {
        Self {
            instructions: vec![Instruction::Fallback(expression)].into_boxed_slice(),
            output: 0,
            compiler_visits: 1,
            cse_reuses: 0,
            tiny_literal_source: None,
            fallback_instruction_count: 1,
        }
    }

    /// Returns the number of instructions, also the number of values produced
    /// by a direct evaluation.
    pub fn instruction_count(&self) -> usize {
        self.instructions.len()
    }

    /// Returns how many repeated source-node visits were served by an existing
    /// register during compilation.
    pub fn cse_reuse_count(&self) -> usize {
        self.cse_reuses
    }

    /// Returns how many source-node visits the compiler made, including hits.
    pub fn compiler_visit_count(&self) -> usize {
        self.compiler_visits
    }

    /// Returns whether this program delegates the whole expression to the
    /// existing evaluator.
    pub fn uses_fallback(&self) -> bool {
        self.fallback_instruction_count != 0
    }

    /// Returns the number of fallback instructions (zero or one).
    pub fn fallback_instruction_count(&self) -> usize {
        self.fallback_instruction_count
    }

    /// Returns a read-only, allocation-free view of direct instructions.
    /// Fallback programs have no direct instruction view.
    pub(crate) fn ops(&self) -> Option<CompiledOps<'_>> {
        if self.uses_fallback() {
            return None;
        }
        Some(CompiledOps {
            instructions: self.instructions.iter(),
        })
    }

    /// Returns the output register as an opaque handle for this program.
    pub(crate) fn output_register(&self) -> CompiledRegister {
        CompiledRegister(self.output)
    }

    /// Evaluates this program for a finite binary64 consumer.
    pub fn evaluate_binary64(
        &self,
        bindings: &BTreeMap<Symbol, HighPrecisionReal>,
    ) -> Result<f64, NumericEvaluationError> {
        if let Instruction::Fallback(expression) = &self.instructions[self.output] {
            return super::eval::evaluate_real_binary64(expression, bindings);
        }
        let result = if let Some(source) = &self.tiny_literal_source {
            ExactRationalEvaluator::new(bindings)
                .evaluate(source)?
                .and_then(|value| value.to_f64())
        } else {
            self.evaluate_real(bindings, super::eval::binary64_work_precision())?
                .to_f64()
        };
        result
            .filter(|value| value.is_finite())
            .ok_or(NumericEvaluationError::Binary64Range)
    }

    /// Evaluates with real bindings at one common binary precision.
    ///
    /// Direct instructions use the same fixed-point operations and source
    /// ordering as the existing evaluator. Domain-sensitive unary functions
    /// check exact rationals reconstructed from the binary bindings. Fallback
    /// programs delegate the original expression unchanged.
    ///
    /// # Errors
    /// Returns the existing NumericEvaluationError variants for unsupported
    /// values, guards, missing symbols, precision mismatches, and arithmetic
    /// resource limits.
    pub fn evaluate_real(
        &self,
        bindings: &BTreeMap<Symbol, HighPrecisionReal>,
        precision: BinaryPrecision,
    ) -> Result<HighPrecisionReal, NumericEvaluationError> {
        for value in bindings.values() {
            if value.precision() != precision {
                return Err(HighPrecisionError::PrecisionMismatch {
                    left: precision.bits(),
                    right: value.precision().bits(),
                }
                .into());
            }
        }

        let mut exact_evaluator = ExactRationalEvaluator::new(bindings);
        let mut registers = Vec::with_capacity(self.instructions.len());
        for instruction in &self.instructions {
            let value = match instruction {
                Instruction::Rational(value) => HighPrecisionReal::from_rational(value, precision)?,
                Instruction::Symbol(symbol) => bindings.get(symbol).cloned().ok_or_else(|| {
                    NumericEvaluationError::UnboundSymbol(symbol.name().to_owned())
                })?,
                Instruction::Add(operands) => {
                    let mut sum = HighPrecisionReal::zero(precision);
                    for operand in operands.iter() {
                        sum = sum.checked_add(&registers[*operand])?;
                    }
                    sum
                }
                Instruction::Multiply(operands) => {
                    let mut product = HighPrecisionReal::one(precision);
                    for operand in operands.iter() {
                        product = product.checked_mul(&registers[*operand])?;
                    }
                    product
                }
                Instruction::Power { base, exponent } => registers[*base].checked_pow(exponent)?,
                Instruction::Function {
                    function,
                    argument,
                    argument_expression,
                } => evaluate_unary(
                    *function,
                    &registers[*argument],
                    argument_expression,
                    &mut exact_evaluator,
                )?,
                Instruction::Fallback(expression) => {
                    super::eval::evaluate_real(expression, bindings, precision)?
                }
            };
            registers.push(value);
        }
        Ok(registers[self.output].clone())
    }
}

fn unary_function_name(function: UnaryFunction) -> &'static str {
    match function {
        UnaryFunction::Exp => "exp",
        UnaryFunction::Log => "log",
        UnaryFunction::LogAbs => "log_abs",
        UnaryFunction::Sqrt => "sqrt",
        UnaryFunction::Sin => "sin",
        UnaryFunction::Cos => "cos",
    }
}

#[derive(Default)]
struct ProgramBuilder {
    instructions: Vec<Instruction>,
    registers: HashMap<Expr, Register>,
    visits: usize,
    cse_reuses: usize,
}

impl ProgramBuilder {
    fn compile_node(
        &mut self,
        expression: &Expr,
        depth: usize,
    ) -> Result<Option<Register>, CompiledEvaluatorCompileError> {
        self.visits = self.visits.saturating_add(1);
        if self.visits > MAX_COMPILED_EVALUATION_VISITS {
            return Err(CompiledEvaluatorCompileError::ResourceLimit {
                resource: "source visit count",
                limit: MAX_COMPILED_EVALUATION_VISITS,
            });
        }
        if depth > MAX_COMPILED_EVALUATION_DEPTH {
            return Err(CompiledEvaluatorCompileError::ResourceLimit {
                resource: "expression depth",
                limit: MAX_COMPILED_EVALUATION_DEPTH,
            });
        }
        if let Some(register) = self.registers.get(expression).copied() {
            self.cse_reuses = self.cse_reuses.saturating_add(1);
            return Ok(Some(register));
        }
        if !expression.domain_conditions().is_empty() {
            return Ok(None);
        }

        let instruction = match expression.view() {
            ExprView::Rational(value) => Instruction::Rational(value.clone()),
            ExprView::Symbol(symbol) => Instruction::Symbol(symbol.clone()),
            ExprView::Add(terms) => {
                let Some(operands) = self.compile_children(terms, depth + 1)? else {
                    return Ok(None);
                };
                Instruction::Add(operands)
            }
            ExprView::Mul(factors) => {
                let Some(operands) = self.compile_children(factors, depth + 1)? else {
                    return Ok(None);
                };
                Instruction::Multiply(operands)
            }
            ExprView::Pow { base, exponent } => {
                let Some(base_register) = self.compile_node(base, depth + 1)? else {
                    return Ok(None);
                };
                Instruction::Power {
                    base: base_register,
                    exponent: exponent.clone(),
                }
            }
            ExprView::RationalPow { .. } => return Ok(None),
            ExprView::Function { function, args } => {
                let Some(argument) = args.first() else {
                    return Ok(None);
                };
                if args.len() != 1 {
                    return Ok(None);
                }
                let Some(function) = unary_function(function.name()) else {
                    return Ok(None);
                };
                let Some(argument_register) = self.compile_node(argument, depth + 1)? else {
                    return Ok(None);
                };
                Instruction::Function {
                    function,
                    argument: argument_register,
                    argument_expression: argument.clone(),
                }
            }
        };

        if self.instructions.len() >= MAX_COMPILED_EVALUATION_INSTRUCTIONS {
            return Err(CompiledEvaluatorCompileError::ResourceLimit {
                resource: "instruction count",
                limit: MAX_COMPILED_EVALUATION_INSTRUCTIONS,
            });
        }
        let register = self.instructions.len();
        self.instructions.push(instruction);
        self.registers.insert(expression.clone(), register);
        Ok(Some(register))
    }

    fn compile_children(
        &mut self,
        expressions: &[Expr],
        depth: usize,
    ) -> Result<Option<Box<[Register]>>, CompiledEvaluatorCompileError> {
        let mut registers = Vec::with_capacity(expressions.len());
        for expression in expressions {
            let Some(register) = self.compile_node(expression, depth)? else {
                return Ok(None);
            };
            registers.push(register);
        }
        Ok(Some(registers.into_boxed_slice()))
    }
}

fn unary_function(name: &str) -> Option<UnaryFunction> {
    match name {
        "exp" => Some(UnaryFunction::Exp),
        "log" => Some(UnaryFunction::Log),
        "log_abs" => Some(UnaryFunction::LogAbs),
        "sqrt" => Some(UnaryFunction::Sqrt),
        "sin" => Some(UnaryFunction::Sin),
        "cos" => Some(UnaryFunction::Cos),
        _ => None,
    }
}

fn evaluate_unary(
    function: UnaryFunction,
    argument: &HighPrecisionReal,
    argument_expression: &Expr,
    exact_evaluator: &mut ExactRationalEvaluator<'_>,
) -> Result<HighPrecisionReal, NumericEvaluationError> {
    match function {
        UnaryFunction::Exp => argument.exp().map_err(Into::into),
        UnaryFunction::Sin => argument.sin().map_err(Into::into),
        UnaryFunction::Cos => argument.cos().map_err(Into::into),
        UnaryFunction::Log | UnaryFunction::LogAbs | UnaryFunction::Sqrt => {
            let name = match function {
                UnaryFunction::Log => "log",
                UnaryFunction::LogAbs => "log_abs",
                UnaryFunction::Sqrt => "sqrt",
                UnaryFunction::Exp | UnaryFunction::Sin | UnaryFunction::Cos => {
                    unreachable!("domain-sensitive functions matched above")
                }
            };
            let exact_argument =
                exact_evaluator
                    .evaluate(argument_expression)?
                    .ok_or_else(|| {
                        NumericEvaluationError::UndeterminedDomainPredicate(format!(
                            "domain of {name}"
                        ))
                    })?;
            match function {
                UnaryFunction::Log if !exact_argument.is_positive() => {
                    return Err(NumericEvaluationError::DomainViolation(
                        "real logarithm requires a positive argument".to_owned(),
                    ));
                }
                UnaryFunction::LogAbs if exact_argument.is_zero() => {
                    return Err(NumericEvaluationError::DomainViolation(
                        "log_abs requires a nonzero argument".to_owned(),
                    ));
                }
                UnaryFunction::Sqrt if exact_argument.is_negative() => {
                    return Err(HighPrecisionError::NegativeSquareRoot.into());
                }
                _ => {}
            }
            match function {
                UnaryFunction::Log => argument.ln().map_err(Into::into),
                UnaryFunction::LogAbs => argument.abs().ln().map_err(Into::into),
                UnaryFunction::Sqrt => argument.sqrt().map_err(Into::into),
                UnaryFunction::Exp | UnaryFunction::Sin | UnaryFunction::Cos => {
                    unreachable!("domain-sensitive functions matched above")
                }
            }
        }
    }
}

struct ExactRationalEvaluator<'a> {
    bindings: &'a BTreeMap<Symbol, HighPrecisionReal>,
    nodes: usize,
    memo: HashMap<Expr, Option<BigRational>>,
}

impl<'a> ExactRationalEvaluator<'a> {
    fn new(bindings: &'a BTreeMap<Symbol, HighPrecisionReal>) -> Self {
        Self {
            bindings,
            nodes: 0,
            memo: HashMap::new(),
        }
    }

    fn evaluate(
        &mut self,
        expression: &Expr,
    ) -> Result<Option<BigRational>, NumericEvaluationError> {
        self.evaluate_inner(expression, 0)
    }

    fn evaluate_inner(
        &mut self,
        expression: &Expr,
        depth: usize,
    ) -> Result<Option<BigRational>, NumericEvaluationError> {
        if depth > MAX_NUMERIC_EVALUATION_DEPTH {
            return Err(NumericEvaluationError::ResourceLimit {
                resource: "exact guard depth",
                limit: MAX_NUMERIC_EVALUATION_DEPTH,
            });
        }
        if let Some(value) = self.memo.get(expression) {
            return Ok(value.clone());
        }
        self.nodes += 1;
        if self.nodes > MAX_NUMERIC_EVALUATION_NODES {
            return Err(NumericEvaluationError::ResourceLimit {
                resource: "exact guard nodes",
                limit: MAX_NUMERIC_EVALUATION_NODES,
            });
        }

        let result = match expression.view() {
            ExprView::Rational(value) => Some(value.clone()),
            ExprView::Symbol(symbol) => Some(
                self.bindings
                    .get(symbol)
                    .ok_or_else(|| NumericEvaluationError::UnboundSymbol(symbol.name().to_owned()))?
                    .to_rational(),
            ),
            ExprView::Add(terms) => {
                let mut sum = BigRational::zero();
                for term in terms {
                    let Some(value) = self.evaluate_inner(term, depth + 1)? else {
                        self.memo.insert(expression.clone(), None);
                        return Ok(None);
                    };
                    sum += value;
                    check_exact_rational_size(&sum)?;
                }
                Some(sum)
            }
            ExprView::Mul(factors) => {
                let mut product = BigRational::one();
                for factor in factors {
                    let Some(value) = self.evaluate_inner(factor, depth + 1)? else {
                        self.memo.insert(expression.clone(), None);
                        return Ok(None);
                    };
                    product *= value;
                    check_exact_rational_size(&product)?;
                }
                Some(product)
            }
            ExprView::Pow { base, exponent } => {
                let Some(value) = self.evaluate_inner(base, depth + 1)? else {
                    self.memo.insert(expression.clone(), None);
                    return Ok(None);
                };
                Some(exact_rational_power(&value, exponent)?)
            }
            ExprView::RationalPow { .. } => None,
            ExprView::Function { .. } => None,
        };
        if let Some(value) = &result {
            check_exact_rational_size(value)?;
        }
        self.memo.insert(expression.clone(), result.clone());
        Ok(result)
    }
}

fn exact_rational_power(
    value: &BigRational,
    exponent: &BigInt,
) -> Result<BigRational, NumericEvaluationError> {
    if exponent.abs() > BigInt::from(MAX_NUMERIC_POWER_EXPONENT) {
        return Err(NumericEvaluationError::ResourceLimit {
            resource: "exact guard exponent",
            limit: MAX_NUMERIC_POWER_EXPONENT as usize,
        });
    }
    if exponent.is_zero() {
        return Ok(BigRational::one());
    }
    let mut count = exponent
        .abs()
        .to_u32()
        .ok_or(NumericEvaluationError::ResourceLimit {
            resource: "exact guard exponent",
            limit: MAX_NUMERIC_POWER_EXPONENT as usize,
        })?;
    let mut base = if exponent.is_negative() {
        if value.is_zero() {
            return Err(HighPrecisionError::DivisionByZero.into());
        }
        BigRational::one() / value
    } else {
        value.clone()
    };
    let mut result = BigRational::one();
    while count != 0 {
        if count & 1 == 1 {
            result *= &base;
            check_exact_rational_size(&result)?;
        }
        count >>= 1;
        if count != 0 {
            base = &base * &base;
            check_exact_rational_size(&base)?;
        }
    }
    Ok(result)
}

fn check_exact_rational_size(value: &BigRational) -> Result<(), NumericEvaluationError> {
    if value.numer().bits() > MAX_NUMERIC_RATIONAL_BITS
        || value.denom().bits() > MAX_NUMERIC_RATIONAL_BITS
    {
        return Err(HighPrecisionError::RationalTooLarge.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use num_bigint::BigInt;
    use num_rational::BigRational;

    use super::{
        CompiledEvaluator, CompiledEvaluatorCompileError, MAX_COMPILED_EVALUATION_DEPTH,
        MAX_COMPILED_EVALUATION_INSTRUCTIONS,
    };
    use crate::math::{BinaryPrecision, HighPrecisionReal, NumericEvaluationError, evaluate_real};
    use crate::{Expr, Symbol};

    fn precision() -> BinaryPrecision {
        BinaryPrecision::new(192).unwrap()
    }

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    fn real(numerator: i64, denominator: i64) -> HighPrecisionReal {
        HighPrecisionReal::from_rational(&rational(numerator, denominator), precision()).unwrap()
    }

    fn occurrences(expression: &Expr) -> usize {
        1 + expression
            .children()
            .iter()
            .map(occurrences)
            .fold(0_usize, usize::saturating_add)
    }

    #[test]
    fn binary64_rejects_nonfinite_conversions_and_recovers_scaled_tiny_coefficients() {
        let huge = Expr::integer(BigInt::from(1) << 2000_usize);
        let program = CompiledEvaluator::compile(&huge).unwrap();
        assert_eq!(
            program.evaluate_binary64(&BTreeMap::new()),
            Err(NumericEvaluationError::Binary64Range)
        );
        let coefficient = Expr::rational(1, BigInt::from(1) << 1200_usize).unwrap();
        let scaled = Expr::mul([coefficient, Expr::symbol("x")]);
        let program = CompiledEvaluator::compile(&scaled).unwrap();
        let precision = super::super::eval::binary64_work_precision();
        let x = HighPrecisionReal::from_f64(2.0_f64.powi(1000), precision).unwrap();
        let bindings = BTreeMap::from([(Symbol::new("x"), x)]);
        assert_eq!(
            program.evaluate_binary64(&bindings).unwrap(),
            2.0_f64.powi(-200)
        );
        let wrapped = CompiledEvaluator::compile(&Expr::apply("sin", [scaled])).unwrap();
        assert_eq!(
            wrapped.evaluate_binary64(&bindings),
            Err(NumericEvaluationError::Binary64Range)
        );
    }

    #[test]
    fn binary64_fallback_checks_tiny_literals_without_bypassing_guards() {
        let x = Expr::symbol("x");
        let coefficient = Expr::rational(1, BigInt::from(1) << 1200_usize).unwrap();
        let scaled = Expr::mul([coefficient, x.clone()]);
        let guard = crate::DomainCondition::NonZero(x);
        let guarded = Expr::apply("sin", [scaled.clone()]).with_domain_condition(guard.clone());
        let bindings = BTreeMap::from([(Symbol::new("x"), real(1, 1))]);
        for source in [guarded, Expr::apply("sinh", [scaled.clone()])] {
            let program = CompiledEvaluator::compile(&source).unwrap();
            assert!(program.uses_fallback());
            assert_eq!(
                program.evaluate_binary64(&bindings),
                Err(NumericEvaluationError::Binary64Range)
            );
        }
        let program = CompiledEvaluator::compile(&scaled.with_domain_condition(guard)).unwrap();
        let zero = BTreeMap::from([(Symbol::new("x"), real(0, 1))]);
        assert!(program.evaluate_binary64(&zero).is_err());
        let large = HighPrecisionReal::from_f64(2.0_f64.powi(1000), precision()).unwrap();
        let large = BTreeMap::from([(Symbol::new("x"), large)]);
        assert_eq!(
            program.evaluate_binary64(&large).unwrap(),
            2.0_f64.powi(-200)
        );
    }

    #[test]
    fn direct_program_matches_existing_numeric_evaluator() {
        let x = Expr::symbol("x");
        let expression = Expr::add([
            Expr::pow(Expr::add([x.clone(), Expr::rational(1, 3).unwrap()]), 4).unwrap(),
            Expr::apply("sin", [x.clone()]),
            Expr::apply("exp", [Expr::mul([x.clone(), Expr::integer(2)])]),
            Expr::apply("log", [Expr::add([x.clone(), Expr::integer(2)])]),
            Expr::apply("log_abs", [Expr::add([x.clone(), Expr::integer(-2)])]),
            Expr::apply("sqrt", [Expr::add([x.clone(), Expr::integer(3)])]),
            Expr::apply("cos", [x.clone()]),
        ]);
        let bindings = BTreeMap::from([(Symbol::new("x"), real(1, 2))]);
        let program = CompiledEvaluator::compile(&expression).unwrap();

        assert!(!program.uses_fallback());
        let compiled = program.evaluate_real(&bindings, precision()).unwrap();
        let existing = evaluate_real(&expression, &bindings, precision()).unwrap();
        assert_eq!(compiled, existing);
        let sympy_reference = 7.750_127_548_742_664;
        assert!((compiled.to_f64().unwrap() - sympy_reference).abs() < 2.0e-15);
    }

    #[test]
    fn cse_produces_one_postorder_instruction_per_unique_expression() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let shared = Expr::add([x.clone(), y.clone()]);
        let expression = Expr::add([
            Expr::apply("exp", [shared.clone()]),
            Expr::apply("sin", [shared.clone()]),
            Expr::apply("cos", [shared]),
        ]);
        let program = CompiledEvaluator::compile(&expression).unwrap();
        let unfolded_occurrences = occurrences(&expression);

        assert_eq!(unfolded_occurrences, 13);
        assert_eq!(program.instruction_count(), 7);
        assert_eq!(program.cse_reuse_count(), 2);
        assert!(program.instruction_count() < unfolded_occurrences);
        for (index, instruction) in program.instructions.iter().enumerate() {
            match instruction {
                super::Instruction::Add(operands) | super::Instruction::Multiply(operands) => {
                    assert!(operands.iter().all(|register| *register < index));
                }
                super::Instruction::Power { base, .. }
                | super::Instruction::Function { argument: base, .. } => assert!(*base < index),
                super::Instruction::Rational(_)
                | super::Instruction::Symbol(_)
                | super::Instruction::Fallback(_) => {}
            }
        }
    }

    #[test]
    fn unsupported_and_guarded_expressions_use_exact_fallback() {
        let x = Expr::symbol("x");
        let log = Expr::apply("log", [x.clone()]);
        let positive = BTreeMap::from([(Symbol::new("x"), real(2, 1))]);
        let log_program = CompiledEvaluator::compile(&log).unwrap();
        assert!(!log_program.uses_fallback());
        assert_eq!(
            log_program.evaluate_real(&positive, precision()),
            evaluate_real(&log, &positive, precision())
        );

        let negative = BTreeMap::from([(Symbol::new("x"), real(-1, 1))]);
        assert_eq!(
            log_program.evaluate_real(&negative, precision()),
            evaluate_real(&log, &negative, precision())
        );

        let zero = BTreeMap::from([(Symbol::new("x"), real(0, 1))]);
        let guarded_log_abs = Expr::log_abs(x.clone());
        let guarded_program = CompiledEvaluator::compile(&guarded_log_abs).unwrap();
        assert!(guarded_program.uses_fallback());
        assert_eq!(
            guarded_program.evaluate_real(&zero, precision()),
            evaluate_real(&guarded_log_abs, &zero, precision())
        );

        let reciprocal = Expr::pow(x.clone(), -1).unwrap();
        let reciprocal_program = CompiledEvaluator::compile(&reciprocal).unwrap();
        assert!(reciprocal_program.uses_fallback());
        assert_eq!(
            reciprocal_program.evaluate_real(&zero, precision()),
            evaluate_real(&reciprocal, &zero, precision())
        );

        let atan = Expr::arctan(x.clone());
        let atan_program = CompiledEvaluator::compile(&atan).unwrap();
        assert!(atan_program.uses_fallback());
        assert_eq!(
            atan_program.evaluate_real(&positive, precision()),
            evaluate_real(&atan, &positive, precision())
        );

        let unsupported = Expr::apply("unknown_head", [x]);
        let unsupported_program = CompiledEvaluator::compile(&unsupported).unwrap();
        assert_eq!(
            unsupported_program.evaluate_real(&positive, precision()),
            Err(NumericEvaluationError::UnsupportedFunction(
                "unknown_head".to_owned()
            ))
        );
    }

    #[test]
    fn compiler_limits_fail_with_typed_errors() {
        let deep = (0..=MAX_COMPILED_EVALUATION_DEPTH)
            .fold(Expr::symbol("x"), |inner, _| Expr::apply("exp", [inner]));
        assert!(matches!(
            CompiledEvaluator::compile(&deep),
            Err(CompiledEvaluatorCompileError::ResourceLimit {
                resource: "expression depth",
                ..
            })
        ));

        let wide = Expr::add(
            (0..MAX_COMPILED_EVALUATION_INSTRUCTIONS)
                .map(|index| Expr::symbol(format!("s{index}"))),
        );
        assert!(matches!(
            CompiledEvaluator::compile(&wide),
            Err(CompiledEvaluatorCompileError::ResourceLimit {
                resource: "instruction count",
                ..
            })
        ));
    }
}
