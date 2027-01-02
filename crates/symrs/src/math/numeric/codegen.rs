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
        if index != output
            && !matches!(instruction, CompiledOp::Rational(_) | CompiledOp::Symbol(_))
        {
            writeln!(source, "    if !r{index}.is_finite() {{\n        return Err(CodegenRuntimeError::NonFiniteResult);\n    }}")
                .expect("writing to String cannot fail");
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
        if index != output
            && !matches!(instruction, CompiledOp::Rational(_) | CompiledOp::Symbol(_))
        {
            writeln!(source, "    if (!isfinite(r{index})) {{\n        return SYMRS_CODEGEN_NONFINITE_RESULT;\n    }}")
                .expect("writing to String cannot fail");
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
    let mut expression = format!("r{first}");
    for register in iter {
        write!(expression, " {operator} r{register}").expect("writing to String cannot fail");
    }
    expression
}

pub(super) fn valid_identifier(name: &str) -> bool {
    let mut characters = name.chars();
    let starts_validly = characters
        .next()
        .is_some_and(|character| character == '_' || character.is_ascii_alphabetic());
    let rest_is_valid =
        characters.all(|character| character == '_' || character.is_ascii_alphanumeric());
    starts_validly && rest_is_valid
}

pub(super) fn validate_function_name(name: &str) -> Result<(), CodegenError> {
    if valid_identifier(name) && !reserved_function_name(name) {
        Ok(())
    } else {
        Err(CodegenError::InvalidFunctionName {
            name: name.to_owned(),
        })
    }
}

// Accept one portable name for both targets. C99 <math.h> also declares
// float and long-double variants of the standard mathematical functions.
fn reserved_function_name(name: &str) -> bool {
    const KEYWORDS: &str = "as async await break const continue crate dyn else enum extern false fn
        for if impl in let loop match mod move mut pub ref return self Self static struct super trait
        true type unsafe use where while abstract become box do final gen macro override priv try
        typeof unsized virtual yield union auto case char default double float goto inline int long
        register restrict short signed sizeof switch typedef unsigned void volatile main";
    const MATH: &str = "acos asin atan atan2 cos sin tan acosh asinh atanh cosh sinh tanh exp exp2
        expm1 frexp ilogb ldexp log log10 log1p log2 logb modf scalbn scalbln cbrt fabs hypot pow
        sqrt erf erfc lgamma tgamma ceil floor nearbyint rint lrint llrint round lround llround trunc
        fmod remainder remquo copysign nan nextafter nexttoward fdim fmax fmin fma";
    const MACROS: &str = "HUGE_VAL HUGE_VALF HUGE_VALL INFINITY NAN FP_INFINITE FP_NAN FP_NORMAL
        FP_SUBNORMAL FP_ZERO FP_FAST_FMA FP_FAST_FMAF FP_FAST_FMAL FP_ILOGB0 FP_ILOGBNAN MATH_ERRNO
        MATH_ERREXCEPT math_errhandling fpclassify isfinite isinf isnan isnormal signbit isgreater
        isgreaterequal isless islessequal islessgreater isunordered float_t double_t";
    let stem = name.strip_suffix(['f', 'l']).unwrap_or(name);
    name.starts_with('_')
        || KEYWORDS.split_ascii_whitespace().any(|word| word == name)
        || MACROS.split_ascii_whitespace().any(|word| word == name)
        || MATH
            .split_ascii_whitespace()
            .any(|word| word == name || word == stem)
}

pub(super) fn finite_literal(value: f64) -> String {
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
mod codegen_fixture {
    include!("codegen_fixture.rs.txt");
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use num_bigint::BigInt;
    use num_rational::BigRational;

    use super::{
        CodegenError, CompiledEvaluator, emit_optimized_c, emit_optimized_rust, generate_c_source,
        generate_rust_source,
    };
    use crate::math::numeric::eval_optimize::optimize_for_evaluation;
    use crate::math::{BinaryPrecision, HighPrecisionReal};
    use crate::{DomainCondition, Expr, Symbol};

    fn fixture_expression() -> Expr {
        let x = Expr::symbol("x");
        Expr::add([
            Expr::apply("log", [x.clone()]),
            Expr::pow(x.clone(), 2).expect("small integer exponent"),
            Expr::rational(1, 2).expect("nonzero denominator"),
        ])
    }

    fn precision() -> BinaryPrecision {
        BinaryPrecision::new(192).expect("valid test precision")
    }

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    #[test]
    fn generated_fixture_is_exact_and_matches_compiled_evaluation() {
        let expression = fixture_expression();
        let source = generate_rust_source(&expression).expect("fixture is supported");
        assert_eq!(source, include_str!("codegen_fixture.rs.txt"));
        assert_eq!(
            source,
            generate_rust_source(&expression).expect("same source")
        );

        let value = super::codegen_fixture::symrs_codegen_evaluate(0.5)
            .expect("positive logarithm argument");
        let bindings = BTreeMap::from([(
            Symbol::new("x"),
            HighPrecisionReal::from_rational(&rational(1, 2), precision())
                .expect("finite rational binding"),
        )]);
        let expected = CompiledEvaluator::compile(&expression)
            .expect("compiles")
            .evaluate_real(&bindings, precision())
            .expect("valid domain")
            .to_f64()
            .expect("fits binary64");
        assert!((value - expected).abs() < 1.0e-14);
        assert_eq!(
            super::codegen_fixture::symrs_codegen_evaluate(-0.5),
            Err(super::codegen_fixture::CodegenRuntimeError::DomainViolation)
        );
    }

    #[test]
    fn constant_only_c_output_has_valid_prototypes() {
        let expression = Expr::integer(5);
        let checked = generate_c_source(&expression).expect("constant supported");
        assert!(
            checked
                .lines()
                .any(|line| line == "int symrs_codegen_evaluate(double *out) {")
        );

        let program = optimize_for_evaluation(&expression).expect("constant optimizes");
        let optimized = emit_optimized_c(&program, "constant").expect("valid function name");
        assert!(
            optimized
                .lines()
                .any(|line| line == "double constant(void) {")
        );
    }

    #[test]
    fn c_output_has_stable_parameter_order_and_simple_exact_guard() {
        let expression = Expr::add([Expr::apply("log", [Expr::symbol("z")]), Expr::symbol("a")]);
        let source = generate_c_source(&expression).expect("direct symbol guard is exact");
        let expected = r#"#include <math.h>
#include <stddef.h>

enum symrs_codegen_status {
    SYMRS_CODEGEN_OK = 0,
    SYMRS_CODEGEN_DOMAIN_ERROR = 1,
    SYMRS_CODEGEN_INVALID_INPUT = 2,
    SYMRS_CODEGEN_NONFINITE_RESULT = 3,
    SYMRS_CODEGEN_BAD_OUTPUT = 4
};

int symrs_codegen_evaluate(double x0, double x1, double *out) {
    if (out == NULL) {
        return SYMRS_CODEGEN_BAD_OUTPUT;
    }
    if (!isfinite(x0)) {
        return SYMRS_CODEGEN_INVALID_INPUT;
    }
    if (!isfinite(x1)) {
        return SYMRS_CODEGEN_INVALID_INPUT;
    }
    double r0 = x0;
    double r1 = x1;
    if (r1 <= 0.0) {
        return SYMRS_CODEGEN_DOMAIN_ERROR;
    } /* exact guard for register 2 */
    double r2 = log(r1);
    if (!isfinite(r2)) {
        return SYMRS_CODEGEN_NONFINITE_RESULT;
    }
    double r3 = r0 + r2;
    if (!isfinite(r3)) {
        return SYMRS_CODEGEN_NONFINITE_RESULT;
    }
    *out = r3;
    return SYMRS_CODEGEN_OK;
}
"#;
        assert_eq!(source, expected);
        assert!(source.contains("int symrs_codegen_evaluate(double x0, double x1, double *out)"));
        assert!(source.contains("if (r1 <= 0.0)"));
        assert_eq!(source, generate_c_source(&expression).expect("same source"));
    }

    #[test]
    fn rejects_unknown_function_heads() {
        let fallback = Expr::apply("unsupported_function", [Expr::symbol("x")]);
        assert_eq!(
            generate_rust_source(&fallback),
            Err(CodegenError::UnsupportedExpression)
        );
    }

    #[test]
    fn rejects_unsupported_function_arities() {
        let wrong_arity = Expr::apply("sin", [Expr::symbol("x"), Expr::symbol("y")]);
        assert_eq!(
            generate_rust_source(&wrong_arity),
            Err(CodegenError::UnsupportedExpression)
        );
    }

    #[test]
    fn rejects_explicitly_guarded_expressions() {
        let x = Expr::symbol("x");
        let guarded = x.with_domain_condition(DomainCondition::NonZero(Expr::symbol("y")));
        assert_eq!(
            generate_rust_source(&guarded),
            Err(CodegenError::UnsupportedExpression)
        );
    }

    #[test]
    fn rejects_negative_powers_which_compile_to_fallback() {
        let reciprocal = Expr::pow(Expr::symbol("x"), -1).expect("small exponent");
        assert_eq!(
            generate_rust_source(&reciprocal),
            Err(CodegenError::UnsupportedExpression)
        );
        assert_eq!(
            generate_c_source(&reciprocal),
            Err(CodegenError::UnsupportedExpression)
        );
    }

    #[test]
    fn rejects_unrepresentable_compound_guards() {
        let compound_guard = Expr::apply("log", [Expr::add([Expr::symbol("x"), Expr::integer(1)])]);
        let error = CodegenError::UnrepresentableExactGuard {
            backend: "Rust",
            function: "log",
        };
        assert_eq!(generate_rust_source(&compound_guard), Err(error.clone()));
        assert_eq!(
            generate_c_source(&compound_guard),
            Err(CodegenError::UnrepresentableExactGuard {
                backend: "C",
                function: "log",
            })
        );
    }

    #[test]
    fn rejects_rationals_outside_binary64_range() {
        let tiny = BigRational::new(BigInt::from(1), BigInt::from(1) << 2_000);
        let expression = Expr::from_rational(tiny).expect("valid exact rational");
        assert!(matches!(
            generate_rust_source(&expression),
            Err(CodegenError::UnrepresentableRational { .. })
        ));
    }

    #[test]
    fn source_order_does_not_depend_on_hash_iteration() {
        let expression = Expr::add([Expr::symbol("z"), Expr::symbol("a"), Expr::symbol("m")]);
        let first = generate_rust_source(&expression).expect("supported");
        let second = generate_rust_source(&expression).expect("supported");
        assert_eq!(first, second);
        let c = generate_c_source(&expression).expect("C output is supported");
        assert!(c.contains("double x0"));
        assert!(c.contains("double x1"));
        assert!(c.contains("double x2"));
    }

    fn expanded_quartic() -> Expr {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let z = Expr::symbol("z");
        let base = Expr::add([x, y, z, Expr::integer(1)]);
        let powered = Expr::pow(base, 4).expect("supported exponent");
        crate::math::Polynomial::from_expr(&powered)
            .expect("expanded polynomial")
            .to_expr()
    }

    #[test]
    fn optimized_codegen_reduces_multiplication_operators() {
        let expression = expanded_quartic();
        let program = optimize_for_evaluation(&expression).expect("optimizes");
        let rust = emit_optimized_rust(&program, "symrs_optimized_evaluate").expect("valid name");
        let c = emit_optimized_c(&program, "symrs_optimized_evaluate").expect("valid name");
        assert!(rust.contains("pub fn symrs_optimized_evaluate("));
        assert!(c.contains("double symrs_optimized_evaluate("));
        let naive = generate_rust_source(&expression).expect("naive codegen supports the sum");
        assert!(rust.matches('*').count() < naive.matches('*').count());
        assert!(c.matches('*').count() < naive.matches('*').count());
    }

    #[test]
    fn optimized_codegen_is_deterministic() {
        let expression = expanded_quartic();
        let program = optimize_for_evaluation(&expression).expect("optimizes");
        assert_eq!(
            emit_optimized_rust(&program, "evaluate").expect("valid name"),
            emit_optimized_rust(&program, "evaluate").expect("valid name")
        );
        assert_eq!(
            emit_optimized_c(&program, "evaluate").expect("valid name"),
            emit_optimized_c(&program, "evaluate").expect("valid name")
        );
    }

    #[test]
    fn optimized_codegen_rejects_invalid_function_names() {
        let program = optimize_for_evaluation(&Expr::symbol("x")).expect("optimizes");
        assert!(matches!(
            emit_optimized_rust(&program, "1bad"),
            Err(CodegenError::InvalidFunctionName { .. })
        ));
        assert!(matches!(
            emit_optimized_c(&program, "bad name"),
            Err(CodegenError::InvalidFunctionName { .. })
        ));
    }

    #[test]
    fn checked_sources_stop_before_exp_can_hide_an_overflow() {
        let square = Expr::pow(Expr::symbol("x"), 2).unwrap();
        let scale = Expr::rational(-1, BigInt::from(1) << 1024_usize).unwrap();
        let expression = Expr::apply("exp", [Expr::mul([scale, square])]);
        let rust = generate_rust_source(&expression).unwrap();
        let c = generate_c_source(&expression).unwrap();
        for (source, square, check, exp) in [
            (&rust, "r1.powi(2)", "if !r2.is_finite()", "r3.exp()"),
            (&c, "r1 * r1", "if (!isfinite(r2))", "exp(r3)"),
        ] {
            let guard = source.find(check).unwrap();
            assert!(source.find(square).unwrap() < guard && guard < source.find(exp).unwrap());
        }
        // The compiled fixture also checks the square before the logarithm.
        assert_eq!(
            super::codegen_fixture::symrs_codegen_evaluate(-f64::MAX),
            Err(super::codegen_fixture::CodegenRuntimeError::NonFiniteResult)
        );
    }

    #[test]
    fn optimized_names_do_not_collide_with_keywords_or_math_headers() {
        let program = optimize_for_evaluation(&Expr::symbol("return")).unwrap();
        for name in [
            "return", "fn", "if", "for", "double", "gen", "_", "__lib", "sin", "cos", "exp", "log",
            "logf", "sqrtl", "NAN", "isfinite",
        ] {
            assert!(matches!(
                emit_optimized_c(&program, name),
                Err(CodegenError::InvalidFunctionName { .. })
            ));
            assert!(matches!(
                emit_optimized_rust(&program, name),
                Err(CodegenError::InvalidFunctionName { .. })
            ));
        }
        assert!(
            emit_optimized_c(&program, "sin_value")
                .unwrap()
                .contains("double sin_value(double x0)")
        );
    }

    #[test]
    fn wide_fold_is_flat_and_keeps_operand_order() {
        let registers: Vec<_> = (0..50_000).collect();
        let source = super::fold_registers(&registers, "+", "0.0");
        assert!(source.starts_with("r0 + r1 + r2 + "));
        assert!(source.ends_with(" + r49999"));
        assert_eq!(source.matches(" + ").count(), registers.len() - 1);
    }

    #[test]
    fn negative_power_lowers_reciprocal_first_and_small_c_powers_avoid_pow() {
        assert_eq!(super::rust_power(0, -3), "(1.0_f64 / r0).powi(3)");
        assert_eq!(super::rust_power(0, -1), "(1.0_f64 / r0)");
        assert_eq!(super::rust_power(0, 2), "r0.powi(2)");
        assert_eq!(
            super::c_power(0, -3),
            "((1.0 / r0) * (1.0 / r0) * (1.0 / r0))"
        );
        assert_eq!(super::c_power(0, -4), "pow(1.0 / r0, 4.0)");
        assert_eq!(super::c_power(0, 2), "(r0 * r0)");

        // Verify (-2^348)^(-3) = -2^-1044 yields exact IEEE-754 subnormal bits.
        let x_val = -(2.0_f64.powi(348));
        let exact_bits: u64 = 0x8000_0000_4000_0000;
        let recip_first = (1.0_f64 / x_val).powi(3);
        assert_eq!(recip_first.to_bits(), exact_bits);
        let c_equiv = (1.0 / x_val) * (1.0 / x_val) * (1.0 / x_val);
        assert_eq!(c_equiv.to_bits(), exact_bits);

        let x = Expr::symbol("x");
        let sq = Expr::pow(x, 2).expect("supported exponent");
        let c_checked = generate_c_source(&sq).expect("checked c");
        let c_opt = emit_optimized_c(&optimize_for_evaluation(&sq).expect("opt"), "eval_sq")
            .expect("valid name");
        assert!(c_checked.contains("(r0 * r0)"), "c_checked={c_checked}");
        assert!(!c_checked.contains("pow("), "c_checked={c_checked}");
        assert!(c_opt.contains("r0 * r0"), "c_opt={c_opt}");
        assert!(!c_opt.contains("pow("), "c_opt={c_opt}");
    }
}
