//! Deterministic Rust and C source generation for the bounded real evaluator.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use thiserror::Error;

use crate::math::compiled_eval::{CompiledOp, CompiledRegister};
use crate::math::{CompiledEvaluator, CompiledEvaluatorCompileError, MAX_NUMERIC_POWER_EXPONENT};
use crate::{Expr, Symbol};

use super::eval_optimize::{OptFunction, OptOp, OptimizedProgram};

/// A failure while lowering a symbolic expression to source code.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum CodegenError {
    /// The expression could not be compiled within the existing evaluator bounds.
    #[error(transparent)]
    Compile(#[from] CompiledEvaluatorCompileError),
    /// The expression uses the evaluator fallback or a non-direct instruction.
    #[error("expression is outside the direct code-generation subset")]
    UnsupportedExpression,
    /// A rational literal does not have a finite nonzero binary64 representation.
    #[error("rational {numerator}/{denominator} cannot be represented as a finite binary64 value")]
    UnrepresentableRational {
        /// Exact numerator of the rational literal.
        numerator: String,
        /// Exact denominator of the rational literal.
        denominator: String,
    },
    /// A requested generated function name is not a valid identifier.
    #[error("{name} is not a valid generated function name")]
    InvalidFunctionName {
        /// Rejected function name.
        name: String,
    },
    /// A target cannot emit an exact check for a dynamic compound guard.
    #[error("{backend} source cannot preserve the exact domain guard for {function}")]
    UnrepresentableExactGuard {
        /// Target backend that cannot encode the guard.
        backend: &'static str,
        /// Guarded unary function or power operation.
        function: &'static str,
    },
    /// An integer exponent exceeds the evaluator's runtime bound.
    #[error("integer exponent {exponent} exceeds the evaluator limit")]
    UnsupportedPowerExponent {
        /// The exact exponent from the source expression.
        exponent: String,
    },
}

/// Generates a deterministic Rust function for the expression's direct instructions.
///
/// The emitted function is named symrs_codegen_evaluate. Its f64 parameters are
/// ordered by the source symbols' lexical order and named x0, x1, and so on.
///
/// # Errors
/// Returns CodegenError for compiler fallbacks, resource-limit failures,
/// unsupported exponents, exact guards that cannot be expressed, or rational
/// constants outside binary64's finite range.
pub fn generate_rust_source(expression: &Expr) -> Result<String, CodegenError> {
    let program = CompiledEvaluator::compile(expression)?;
    emit_rust_source(&program)
}

/// Generates a deterministic C99 function for the expression's direct instructions.
///
/// The emitted function is named symrs_codegen_evaluate; it accepts binary64
/// parameters in lexical symbol order and writes its result through the final
/// pointer. Domain guards are emitted only when they can be checked exactly
/// from a direct symbol or a compile-time rational constant.
///
/// # Errors
/// Returns CodegenError for compiler fallbacks, unrepresentable constants,
/// unsupported exponents, or exact guards that C binary64 cannot preserve.
pub fn generate_c_source(expression: &Expr) -> Result<String, CodegenError> {
    let program = CompiledEvaluator::compile(expression)?;
    emit_c_source(&program)
}

/// Generates a deterministic Rust function from an optimized SSA program.
///
/// The emitted function accepts one `f64` parameter per positional program
/// variable, named `x0`, `x1`, and so on, and returns the result directly.
///
/// # Errors
/// Returns [`CodegenError::InvalidFunctionName`] when `function_name` is not a
/// valid Rust identifier.
pub fn emit_optimized_rust(
    program: &OptimizedProgram,
    function_name: &str,
) -> Result<String, CodegenError> {
    validate_function_name(function_name)?;
    let mut source = String::new();
    let parameters = program
        .variables()
        .iter()
        .enumerate()
        .map(|(index, _)| format!("x{index}: f64"))
        .collect::<Vec<_>>()
        .join(", ");
    writeln!(source, "pub fn {function_name}({parameters}) -> f64 {{")
        .expect("writing to String cannot fail");
    for (register, instruction) in program.instructions().iter().enumerate() {
        writeln!(
            source,
            "    let r{register}: f64 = {};",
            rust_expression(instruction)
        )
        .expect("writing to String cannot fail");
    }
    writeln!(source, "    r{}\n}}", program.output_register())
        .expect("writing to String cannot fail");
    Ok(source)
}

/// Generates a deterministic C99 function from an optimized SSA program.
///
/// The emitted function accepts one `double` parameter per positional program
/// variable, named `x0`, `x1`, and so on, and returns the result directly.
///
/// # Errors
/// Returns [`CodegenError::InvalidFunctionName`] when `function_name` is not a
/// valid C identifier.
pub fn emit_optimized_c(
    program: &OptimizedProgram,
    function_name: &str,
) -> Result<String, CodegenError> {
    validate_function_name(function_name)?;
    let parameters = if program.variables().is_empty() {
        "void".to_owned()
    } else {
        program
            .variables()
            .iter()
            .enumerate()
            .map(|(index, _)| format!("double x{index}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut source = String::from("#include <math.h>\n\n");
    writeln!(source, "double {function_name}({parameters}) {{")
        .expect("writing to String cannot fail");
    for (register, instruction) in program.instructions().iter().enumerate() {
        writeln!(
            source,
            "    double r{register} = {};",
            c_expression(instruction)
        )
        .expect("writing to String cannot fail");
    }
    writeln!(source, "    return r{};\n}}", program.output_register())
        .expect("writing to String cannot fail");
    Ok(source)
}

type ProgramView<'a> = (Vec<CompiledOp<'a>>, BTreeMap<Symbol, usize>, usize);

fn read_program<'a>(program: &'a CompiledEvaluator) -> Result<ProgramView<'a>, CodegenError> {
    let instructions = program
        .ops()
        .ok_or(CodegenError::UnsupportedExpression)?
        .collect::<Vec<_>>();
    if instructions.is_empty() {
        return Err(CodegenError::UnsupportedExpression);
    }

    let symbols = instructions
        .iter()
        .filter_map(|instruction| match instruction {
            CompiledOp::Symbol(symbol) => Some((*symbol).clone()),
            _ => None,
        })
        .collect::<BTreeSet<_>>();
    let symbol_indices = symbols
        .into_iter()
        .enumerate()
        .map(|(index, symbol)| (symbol, index))
        .collect::<BTreeMap<_, _>>();

    for (index, instruction) in instructions.iter().enumerate() {
        match instruction {
            CompiledOp::Add(operands) | CompiledOp::Multiply(operands) => {
                if operands.iter().any(|operand| operand.index() >= index) {
                    return Err(CodegenError::UnsupportedExpression);
                }
            }
            CompiledOp::Power { base, exponent } => {
                check_register(*base, index)?;
                check_exponent(exponent)?;
            }
            CompiledOp::Function { argument, .. } => check_register(*argument, index)?,
            CompiledOp::Rational(_) | CompiledOp::Symbol(_) => {}
        }
    }

    let output = program.output_register().index();
    if output >= instructions.len() {
        return Err(CodegenError::UnsupportedExpression);
    }
    Ok((instructions, symbol_indices, output))
}

fn check_register(register: CompiledRegister, current: usize) -> Result<(), CodegenError> {
    if register.index() >= current {
        return Err(CodegenError::UnsupportedExpression);
    }
    Ok(())
}

fn check_exponent(exponent: &BigInt) -> Result<i32, CodegenError> {
    if exponent.abs() > BigInt::from(MAX_NUMERIC_POWER_EXPONENT) {
        return Err(CodegenError::UnsupportedPowerExponent {
            exponent: exponent.to_string(),
        });
    }
    exponent
        .to_i32()
        .ok_or_else(|| CodegenError::UnsupportedPowerExponent {
            exponent: exponent.to_string(),
        })
}

fn float_literal(value: &BigRational) -> Result<String, CodegenError> {
    let converted = value.to_f64().filter(|number| number.is_finite());
    let Some(converted) = converted else {
        return Err(unrepresentable_rational(value));
    };
    if !value.is_zero() && converted == 0.0 {
        return Err(unrepresentable_rational(value));
    }
    let mut literal = converted.to_string();
    if !literal.contains('.') && !literal.contains('e') && !literal.contains('E') {
        literal.push_str(".0");
    }
    Ok(literal)
}

fn unrepresentable_rational(value: &BigRational) -> CodegenError {
    CodegenError::UnrepresentableRational {
        numerator: value.numer().to_string(),
        denominator: value.denom().to_string(),
    }
}

fn emit_rust_source(program: &CompiledEvaluator) -> Result<String, CodegenError> {
    let (instructions, symbol_indices, output) = read_program(program)?;
    validate_exact_guards(&instructions, "Rust")?;
    let mut source = String::from(
        "#[derive(Clone, Copy, Debug, Eq, PartialEq)]\n#[allow(dead_code)]\npub enum CodegenRuntimeError {\n    DomainViolation,\n    NonFiniteInput,\n    NonFiniteResult,\n}\n\n",
    );
    let parameters = symbol_indices
        .values()
        .map(|index| format!("x{index}: f64"))
        .collect::<Vec<_>>()
        .join(", ");
    writeln!(
        source,
        "pub fn symrs_codegen_evaluate({parameters}) -> Result<f64, CodegenRuntimeError> {{"
    )
    .expect("writing to String cannot fail");
    let inputs = symbol_indices
        .values()
        .map(|index| format!("x{index}"))
        .collect::<Vec<_>>()
        .join(", ");
    writeln!(
        source,
        "    let __inputs: [f64; {}] = [{inputs}];",
        symbol_indices.len()
    )
    .expect("writing to String cannot fail");
    source.push_str(
        "    if __inputs.iter().any(|value| !value.is_finite()) {\n        return Err(CodegenRuntimeError::NonFiniteInput);\n    }\n",
    );

    for (index, instruction) in instructions.iter().enumerate() {
        match instruction {
            CompiledOp::Rational(value) => {
                writeln!(source, "    let r{index}: f64 = {};", float_literal(value)?)
                    .expect("writing to String cannot fail");
            }
            CompiledOp::Symbol(symbol) => {
                let symbol_index = symbol_indices
                    .get(*symbol)
                    .copied()
                    .ok_or(CodegenError::UnsupportedExpression)?;
                writeln!(source, "    let r{index}: f64 = __inputs[{symbol_index}];")
                    .expect("writing to String cannot fail");
            }
            CompiledOp::Add(operands) => {
                let registers = operands
                    .iter()
                    .map(CompiledRegister::index)
                    .collect::<Vec<_>>();
                writeln!(
                    source,
                    "    let r{index}: f64 = {};",
                    fold_registers(&registers, "+", "0.0")
                )
                .expect("writing to String cannot fail");
            }
            CompiledOp::Multiply(operands) => {
                let registers = operands
                    .iter()
                    .map(CompiledRegister::index)
                    .collect::<Vec<_>>();
                writeln!(
                    source,
                    "    let r{index}: f64 = {};",
                    fold_registers(&registers, "*", "1.0")
                )
                .expect("writing to String cannot fail");
            }
            CompiledOp::Power { base, exponent } => {
                let exponent = check_exponent(exponent)?;
                let base = base.index();
                if exponent < 0 {
                    emit_rust_guard_check(&mut source, base, index, "power");
                }
                writeln!(
                    source,
                    "    let r{index}: f64 = {};",
                    rust_power(base, exponent)
                )
                .expect("writing to String cannot fail");
            }
            CompiledOp::Function { name, argument, .. } => {
                let argument = argument.index();
                if is_domain_sensitive(name) {
                    emit_rust_guard_check(&mut source, argument, index, name);
                }
                let operation = match *name {
                    "exp" => format!("r{argument}.exp()"),
                    "log" => format!("r{argument}.ln()"),
                    "log_abs" => format!("r{argument}.abs().ln()"),
                    "sqrt" => format!("r{argument}.sqrt()"),
                    "sin" => format!("r{argument}.sin()"),
                    "cos" => format!("r{argument}.cos()"),
                    _ => return Err(CodegenError::UnsupportedExpression),
                };
                writeln!(source, "    let r{index}: f64 = {operation};")
                    .expect("writing to String cannot fail");
            }
        }
    }
    writeln!(source, "    let __result = r{output};\n    if !__result.is_finite() {{\n        return Err(CodegenRuntimeError::NonFiniteResult);\n    }}\n    Ok(__result)\n}}")
        .expect("writing to String cannot fail");
    Ok(source)
}

fn validate_exact_guards(
    instructions: &[CompiledOp<'_>],
    backend: &'static str,
) -> Result<(), CodegenError> {
    for instruction in instructions {
        match instruction {
            CompiledOp::Power { base, exponent }
                if exponent.is_negative()
                    && !matches!(
                        instructions.get(base.index()),
                        Some(CompiledOp::Rational(_) | CompiledOp::Symbol(_))
                    ) =>
            {
                return Err(CodegenError::UnrepresentableExactGuard {
                    backend,
                    function: "negative integer power",
                });
            }
            CompiledOp::Function { name, argument, .. }
                if is_domain_sensitive(name)
                    && !matches!(
                        instructions.get(argument.index()),
                        Some(CompiledOp::Rational(_) | CompiledOp::Symbol(_))
                    ) =>
            {
                return Err(CodegenError::UnrepresentableExactGuard {
                    backend,
                    function: name,
                });
            }
            _ => {}
        }
    }
    Ok(())
}

fn emit_rust_guard_check(source: &mut String, register: usize, current: usize, function: &str) {
    let predicate = match function {
        "log" => format!("r{register} <= 0.0"),
        "log_abs" | "power" => format!("r{register} == 0.0"),
        "sqrt" => format!("r{register} < 0.0"),
        _ => return,
    };
    writeln!(
        source,
        "    if {predicate} {{\n        return Err(CodegenRuntimeError::DomainViolation);\n    }} // exact guard for register {current}"
    )
    .expect("writing to String cannot fail");
}

fn emit_c_source(program: &CompiledEvaluator) -> Result<String, CodegenError> {
    let (instructions, symbol_indices, output) = read_program(program)?;
    validate_exact_guards(&instructions, "C")?;
    let mut source = String::from(
        "#include <math.h>\n#include <stddef.h>\n\nenum symrs_codegen_status {\n    SYMRS_CODEGEN_OK = 0,\n    SYMRS_CODEGEN_DOMAIN_ERROR = 1,\n    SYMRS_CODEGEN_INVALID_INPUT = 2,\n    SYMRS_CODEGEN_NONFINITE_RESULT = 3,\n    SYMRS_CODEGEN_BAD_OUTPUT = 4\n};\n\n",
    );
    let parameters = symbol_indices
        .values()
        .map(|index| format!("double x{index}"))
        .chain(std::iter::once("double *out".to_owned()))
        .collect::<Vec<_>>()
        .join(", ");
    writeln!(source, "int symrs_codegen_evaluate({parameters}) {{")
        .expect("writing to String cannot fail");
    source.push_str("    if (out == NULL) {\n        return SYMRS_CODEGEN_BAD_OUTPUT;\n    }\n");
    for index in symbol_indices.values() {
        writeln!(
            source,
            "    if (!isfinite(x{index})) {{\n        return SYMRS_CODEGEN_INVALID_INPUT;\n    }}"
        )
        .expect("writing to String cannot fail");
    }

    for (index, instruction) in instructions.iter().enumerate() {
        match instruction {
            CompiledOp::Rational(value) => {
                writeln!(source, "    double r{index} = {};", float_literal(value)?)
                    .expect("writing to String cannot fail");
            }
            CompiledOp::Symbol(symbol) => {
                let symbol_index = symbol_indices
                    .get(*symbol)
                    .copied()
                    .ok_or(CodegenError::UnsupportedExpression)?;
                writeln!(source, "    double r{index} = x{symbol_index};")
                    .expect("writing to String cannot fail");
            }
            CompiledOp::Add(operands) => {
                let registers = operands
                    .iter()
                    .map(CompiledRegister::index)
                    .collect::<Vec<_>>();
                writeln!(
                    source,
                    "    double r{index} = {};",
                    fold_registers(&registers, "+", "0.0")
                )
                .expect("writing to String cannot fail");
            }
            CompiledOp::Multiply(operands) => {
                let registers = operands
                    .iter()
                    .map(CompiledRegister::index)
                    .collect::<Vec<_>>();
                writeln!(
                    source,
                    "    double r{index} = {};",
                    fold_registers(&registers, "*", "1.0")
                )
                .expect("writing to String cannot fail");
            }
            CompiledOp::Power { base, exponent } => {
                let exponent = check_exponent(exponent)?;
                let base = base.index();
                if exponent < 0 {
                    emit_c_guard_check(&mut source, base, index, "power");
                }
                writeln!(source, "    double r{index} = {};", c_power(base, exponent))
                    .expect("writing to String cannot fail");
            }
            CompiledOp::Function { name, argument, .. } => {
                let argument = argument.index();
                if is_domain_sensitive(name) {
                    emit_c_guard_check(&mut source, argument, index, name);
                }
                let operation = match *name {
                    "exp" => format!("exp(r{argument})"),
                    "log" => format!("log(r{argument})"),
                    "log_abs" => format!("log(fabs(r{argument}))"),
                    "sqrt" => format!("sqrt(r{argument})"),
                    "sin" => format!("sin(r{argument})"),
                    "cos" => format!("cos(r{argument})"),
                    _ => return Err(CodegenError::UnsupportedExpression),
                };
                writeln!(source, "    double r{index} = {operation};")
                    .expect("writing to String cannot fail");
            }
        }
    }
    writeln!(source, "    if (!isfinite(r{output})) {{\n        return SYMRS_CODEGEN_NONFINITE_RESULT;\n    }}\n    *out = r{output};\n    return SYMRS_CODEGEN_OK;\n}}")
        .expect("writing to String cannot fail");
    Ok(source)
}

fn emit_c_guard_check(source: &mut String, register: usize, current: usize, function: &str) {
    let predicate = match function {
        "log" => format!("r{register} <= 0.0"),
        "log_abs" | "power" => format!("r{register} == 0.0"),
        "sqrt" => format!("r{register} < 0.0"),
        _ => return,
    };
    writeln!(
        source,
        "    if ({predicate}) {{\n        return SYMRS_CODEGEN_DOMAIN_ERROR;\n    }} /* exact guard for register {current} */"
    )
    .expect("writing to String cannot fail");
}

fn is_domain_sensitive(function: &str) -> bool {
    matches!(function, "log" | "log_abs" | "sqrt")
}

fn fold_registers(registers: &[usize], operator: &str, identity: &str) -> String {
    let mut iter = registers.iter();
    let Some(first) = iter.next() else {
        return identity.to_owned();
    };
    iter.fold(format!("r{first}"), |expression, register| {
        format!("{expression} {operator} r{register}")
    })
}

fn validate_function_name(name: &str) -> Result<(), CodegenError> {
    let mut characters = name.chars();
    let starts_validly = characters
        .next()
        .is_some_and(|character| character == '_' || character.is_ascii_alphabetic());
    let rest_is_valid =
        characters.all(|character| character == '_' || character.is_ascii_alphanumeric());
    if starts_validly && rest_is_valid {
        Ok(())
    } else {
        Err(CodegenError::InvalidFunctionName {
            name: name.to_owned(),
        })
    }
}

fn finite_literal(value: f64) -> String {
    let text = format!("{value:?}");
    if text.contains('.') || text.contains('e') || text.contains('E') {
        text
    } else {
        format!("{text}.0")
    }
}

fn rust_literal(value: f64) -> String {
    if value.is_nan() {
        "f64::NAN".to_owned()
    } else if value.is_infinite() {
        if value.is_sign_positive() {
            "f64::INFINITY".to_owned()
        } else {
            "f64::NEG_INFINITY".to_owned()
        }
    } else {
        finite_literal(value)
    }
}

fn c_literal(value: f64) -> String {
    if value.is_nan() {
        "NAN".to_owned()
    } else if value.is_infinite() {
        if value.is_sign_positive() {
            "INFINITY".to_owned()
        } else {
            "-INFINITY".to_owned()
        }
    } else {
        finite_literal(value)
    }
}

fn rust_expression(instruction: &OptOp) -> String {
    match instruction {
        OptOp::Constant(value) => rust_literal(*value),
        OptOp::Variable(index) => format!("x{index}"),
        OptOp::Add(operands) => fold_registers(operands, "+", "0.0"),
        OptOp::Multiply(operands) => fold_registers(operands, "*", "1.0"),
        OptOp::Power { base, exponent } => rust_power(*base, *exponent),
        OptOp::Call {
            function,
            arguments,
        } => rust_call(*function, arguments),
    }
}

fn rust_call(function: OptFunction, arguments: &[usize]) -> String {
    let first = arguments[0];
    match function {
        OptFunction::Exp => format!("r{first}.exp()"),
        OptFunction::Log => format!("r{first}.ln()"),
        OptFunction::LogAbs => format!("r{first}.abs().ln()"),
        OptFunction::Sqrt => format!("r{first}.sqrt()"),
        OptFunction::Sin => format!("r{first}.sin()"),
        OptFunction::Cos => format!("r{first}.cos()"),
        OptFunction::Tan => format!("r{first}.tan()"),
        OptFunction::ArcSin => format!("r{first}.asin()"),
        OptFunction::ArcCos => format!("r{first}.acos()"),
        OptFunction::ArcTan => format!("r{first}.atan()"),
        OptFunction::Sinh => format!("r{first}.sinh()"),
        OptFunction::Cosh => format!("r{first}.cosh()"),
        OptFunction::Tanh => format!("r{first}.tanh()"),
        OptFunction::ArcSinh => format!("r{first}.asinh()"),
        OptFunction::ArcCosh => format!("r{first}.acosh()"),
        OptFunction::ArcTanh => format!("r{first}.atanh()"),
        OptFunction::Atan2 => {
            let second = arguments[1];
            format!("r{first}.atan2(r{second})")
        }
    }
}

fn c_expression(instruction: &OptOp) -> String {
    match instruction {
        OptOp::Constant(value) => c_literal(*value),
        OptOp::Variable(index) => format!("x{index}"),
        OptOp::Add(operands) => fold_registers(operands, "+", "0.0"),
        OptOp::Multiply(operands) => fold_registers(operands, "*", "1.0"),
        OptOp::Power { base, exponent } => c_power(*base, *exponent),
        OptOp::Call {
            function,
            arguments,
        } => c_call(*function, arguments),
    }
}

fn c_call(function: OptFunction, arguments: &[usize]) -> String {
    let first = arguments[0];
    match function {
        OptFunction::Exp => format!("exp(r{first})"),
        OptFunction::Log => format!("log(r{first})"),
        OptFunction::LogAbs => format!("log(fabs(r{first}))"),
        OptFunction::Sqrt => format!("sqrt(r{first})"),
        OptFunction::Sin => format!("sin(r{first})"),
        OptFunction::Cos => format!("cos(r{first})"),
        OptFunction::Tan => format!("tan(r{first})"),
        OptFunction::ArcSin => format!("asin(r{first})"),
        OptFunction::ArcCos => format!("acos(r{first})"),
        OptFunction::ArcTan => format!("atan(r{first})"),
        OptFunction::Sinh => format!("sinh(r{first})"),
        OptFunction::Cosh => format!("cosh(r{first})"),
        OptFunction::Tanh => format!("tanh(r{first})"),
        OptFunction::ArcSinh => format!("asinh(r{first})"),
        OptFunction::ArcCosh => format!("acosh(r{first})"),
        OptFunction::ArcTanh => format!("atanh(r{first})"),
        OptFunction::Atan2 => {
            let second = arguments[1];
            format!("atan2(r{first}, r{second})")
        }
    }
}

// Reciprocal-first lowering for negative integer powers prevents spurious
// positive-power overflow to ±inf (which would underflow to ±0 instead of an
// exact subnormal, e.g. (-2^348)^(-3) = -2^-1044).
fn rust_power(base: usize, exponent: i32) -> String {
    match exponent {
        0 => "1.0_f64".to_owned(),
        1 => format!("r{base}"),
        -1 => format!("(1.0_f64 / r{base})"),
        e if e > 1 => format!("r{base}.powi({e})"),
        i32::MIN => format!(
            "((1.0_f64 / r{base}).powi({}) * (1.0_f64 / r{base}))",
            i32::MAX
        ),
        e => format!("(1.0_f64 / r{base}).powi({})", e.unsigned_abs()),
    }
}

fn c_power(base: usize, exponent: i32) -> String {
    match exponent {
        0 => "1.0".to_owned(),
        1 => format!("r{base}"),
        2 => format!("(r{base} * r{base})"),
        3 => format!("(r{base} * r{base} * r{base})"),
        -1 => format!("(1.0 / r{base})"),
        -2 => format!("((1.0 / r{base}) * (1.0 / r{base}))"),
        -3 => format!("((1.0 / r{base}) * (1.0 / r{base}) * (1.0 / r{base}))"),
        e if e < 0 => format!("pow(1.0 / r{base}, {}.0)", e.unsigned_abs()),
        e => format!("pow(r{base}, {e}.0)"),
    }
}

#[cfg(test)]
#[path = "codegen_fixture.rs.txt"]
mod codegen_fixture;

#[cfg(test)]
#[path = "codegen_tests.rs"]
mod tests;
