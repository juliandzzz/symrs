//! Multi-output evaluation IR shared by interpretation, jets and C codegen.
//!
//! An evaluator lowers a batch of expressions into a flat SSA register program.
//! Registers `0..input_count` hold one point and every instruction afterwards
//! defines exactly one temporary in program order. All backends consume this one
//! representation, so their results agree by construction.

mod lower;

use num_rational::BigRational;
use symrs::{DomainCondition, HighPrecisionComplex, Symbol};

use super::power::PowerBranch;
pub(crate) use crate::core::expr::{FunctionDef, Inlining};
pub(crate) use lower::LoweringContext;

/// Hard bound on generated instructions; protects against pathological inputs.
pub(crate) const MAX_PROGRAM_INSTRUCTIONS: usize = 200_000;

/// Elementary unary functions understood by every backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Func {
    Sin,
    Cos,
    Tan,
    Exp,
    Log,
    Sqrt,
    Sinh,
    Cosh,
    Tanh,
    ArcTan,
    ArcSin,
    ArcCos,
    ArcSinh,
    ArcCosh,
    ArcTanh,
    ArcCoth,
    Abs,
    LogAbs,
}

impl Func {
    /// Recognizes a function head.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "sin" => Self::Sin,
            "cos" => Self::Cos,
            "tan" => Self::Tan,
            "exp" => Self::Exp,
            "log" => Self::Log,
            "ln" => Self::Log,
            "sqrt" => Self::Sqrt,
            "sinh" => Self::Sinh,
            "cosh" => Self::Cosh,
            "tanh" => Self::Tanh,
            "ArcTan" | "atan" => Self::ArcTan,
            "ArcSin" | "asin" => Self::ArcSin,
            "ArcCos" | "acos" => Self::ArcCos,
            "ArcSinh" | "asinh" | "arcsinh" => Self::ArcSinh,
            "ArcCosh" | "acosh" | "arccosh" => Self::ArcCosh,
            "ArcTanh" | "atanh" | "arctanh" => Self::ArcTanh,
            "ArcCoth" | "acoth" | "arccoth" => Self::ArcCoth,
            "Abs" | "abs" => Self::Abs,
            "log_abs" => Self::LogAbs,
            _ => return None,
        })
    }

    /// Canonical Python-facing name.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tan => "tan",
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Sqrt => "sqrt",
            Self::Sinh => "sinh",
            Self::Cosh => "cosh",
            Self::Tanh => "tanh",
            Self::ArcTan => "ArcTan",
            Self::ArcSin => "ArcSin",
            Self::ArcCos => "ArcCos",
            Self::ArcSinh => "ArcSinh",
            Self::ArcCosh => "ArcCosh",
            Self::ArcTanh => "ArcTanh",
            Self::ArcCoth => "ArcCoth",
            Self::Abs => "abs",
            Self::LogAbs => "log_abs",
        }
    }

    /// C99 math name for the real backend.
    pub(crate) fn c_name(self) -> &'static str {
        match self {
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tan => "tan",
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Sqrt => "sqrt",
            Self::Sinh => "sinh",
            Self::Cosh => "cosh",
            Self::Tanh => "tanh",
            Self::ArcTan => "atan",
            Self::ArcSin => "asin",
            Self::ArcCos => "acos",
            Self::ArcSinh => "asinh",
            Self::ArcCosh => "acosh",
            Self::ArcTanh => "atanh",
            Self::ArcCoth => "atanh",
            Self::Abs => "fabs",
            Self::LogAbs => "log",
        }
    }

    /// C99 math name for the complex backend.
    pub(crate) fn complex_c_name(self) -> &'static str {
        match self {
            Self::Sin => "csin",
            Self::Cos => "ccos",
            Self::Tan => "ctan",
            Self::Exp => "cexp",
            Self::Log => "clog",
            Self::Sqrt => "csqrt",
            Self::Sinh => "csinh",
            Self::Cosh => "ccosh",
            Self::Tanh => "ctanh",
            Self::ArcTan => "catan",
            Self::ArcSin => "casin",
            Self::ArcCos => "cacos",
            Self::ArcSinh => "casinh",
            Self::ArcCosh => "cacosh",
            Self::ArcTanh => "catanh",
            Self::ArcCoth => "catanh",
            Self::Abs => "cabs",
            Self::LogAbs => "clog",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RealFunction {
    BesselJ(i32),
    Heaviside,
}

impl RealFunction {
    pub(crate) fn evaluate(self, value: f64) -> Result<f64, String> {
        match self {
            Self::BesselJ(order) => {
                symrs::math::numeric::special_eval::eval_bessel_j_f64(order, value)
                    .map_err(|error| error.to_string())
            }
            Self::Heaviside if value < 0.0 => Ok(0.0),
            Self::Heaviside if value > 0.0 => Ok(1.0),
            Self::Heaviside if value == 0.0 => Ok(0.5),
            Self::Heaviside => Err("Heaviside requires an ordered real value".to_owned()),
        }
    }
}

/// One SSA instruction. Operands are register numbers.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Op {
    /// A literal from [`Program::constants`].
    Constant(u32),
    Add(u32, u32),
    Mul(u32, u32),
    /// Integer power, including negative exponents.
    Pow(u32, i32),
    /// Real power with the exponent taken from the constant pool.
    PowConst(u32, u32, PowerBranch),
    Power(u32, u32, PowerBranch),
    Func(Func, u32),
    RealFunc(RealFunction, u32),
    If(u32, u32, u32),
    /// Call into [`Program::sub_evaluators`] with argument registers.
    Call(u32, Vec<u32>),
    /// Invoke a registered Python numeric callback by index.
    Custom(u32, Vec<u32>),
    /// The imaginary unit; only meaningful for complex evaluation.
    ImaginaryUnit,
}

/// A single instruction node; the destination is implied by its position.
#[derive(Clone, Debug)]
pub(crate) struct Instr {
    pub(crate) op: Op,
}

/// A compiled sub-function body with its declaration metadata.
#[derive(Clone, Debug)]
pub(crate) struct SubEvaluator {
    pub(crate) function: String,
    pub(crate) tags: Vec<String>,
    pub(crate) parameters: Vec<Symbol>,
    pub(crate) program: Program,
}

/// Exact symbolic constant stored alongside its binary64 mirror.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ExactConstant {
    Rational(BigRational),
    Pi,
    E,
}

/// A complete evaluation program.
#[derive(Clone, Debug)]
pub(crate) struct Program {
    pub(crate) input_count: usize,
    pub(crate) variables: Vec<Symbol>,
    pub(crate) conditions: Vec<DomainCondition>,
    pub(crate) output_count: usize,
    pub(crate) constants: Vec<f64>,
    pub(crate) exact_constants: Vec<ExactConstant>,
    pub(crate) instructions: Vec<Instr>,
    pub(crate) outputs: Vec<u32>,
    pub(crate) sub_evaluators: Vec<SubEvaluator>,
}

impl Program {
    /// Total number of registers, inputs included.
    pub(crate) fn register_count(&self) -> usize {
        self.input_count + self.instructions.len()
    }

    /// Number of derived registers.
    pub(crate) fn temporary_count(&self) -> usize {
        self.instructions.len()
    }

    pub(crate) fn uses_python_callbacks(&self) -> bool {
        self.instructions
            .iter()
            .any(|instruction| matches!(instruction.op, Op::Custom(..)))
            || self
                .sub_evaluators
                .iter()
                .any(|sub| sub.program.uses_python_callbacks())
    }

    pub(crate) fn check_domain(
        &self,
        mut bind: impl FnMut(usize) -> Result<HighPrecisionComplex, String>,
    ) -> Result<(), String> {
        if self.conditions.is_empty() {
            return Ok(());
        }
        let bindings = self
            .variables
            .iter()
            .enumerate()
            .map(|(index, symbol)| bind(index).map(|value| (symbol.clone(), value)))
            .collect::<Result<_, _>>()?;
        symrs::math::numeric::eval::check_source_conditions(&self.conditions, &bindings)
            .map_err(|error| error.to_string())
    }

    /// Verifies every operand refers to an already defined register.
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.variables.len() != self.input_count {
            return Err("program input count does not match its variable list".to_owned());
        }
        if self.outputs.len() != self.output_count {
            return Err("program output count does not match its output list".to_owned());
        }
        for (index, output) in self.outputs.iter().enumerate() {
            if usize::try_from(*output).map_err(|_| "output register overflow")?
                >= self.register_count()
            {
                return Err(format!("output {index} refers past the register file"));
            }
        }
        for sub in &self.sub_evaluators {
            sub.program.validate()?;
        }
        for (offset, instruction) in self.instructions.iter().enumerate() {
            let defined = self.input_count + offset;
            for operand in instruction.op.operands() {
                if usize::try_from(operand).map_err(|_| "operand overflow")? >= defined {
                    return Err("instruction reads an undefined register".to_owned());
                }
            }
            match &instruction.op {
                Op::Constant(index) | Op::PowConst(_, index, _)
                    if *index as usize >= self.constants.len() =>
                {
                    return Err("instruction reads an undefined constant".to_owned());
                }
                Op::Call(index, arguments) => {
                    let sub = self
                        .sub_evaluators
                        .get(*index as usize)
                        .ok_or("call refers to an unknown sub-evaluator")?;
                    if arguments.len() != sub.program.input_count || sub.program.output_count != 1 {
                        return Err("call signature does not match its sub-evaluator".to_owned());
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}

impl Op {
    /// Registers read by this instruction.
    pub(crate) fn operands(&self) -> Vec<u32> {
        match self {
            Self::Constant(_) | Self::ImaginaryUnit => Vec::new(),
            Self::Add(left, right) | Self::Mul(left, right) | Self::Power(left, right, _) => {
                vec![*left, *right]
            }
            Self::Pow(value, _) | Self::Func(_, value) | Self::RealFunc(_, value) => {
                vec![*value]
            }
            Self::PowConst(value, _, _) => vec![*value],
            Self::If(condition, then_value, else_value) => {
                vec![*condition, *then_value, *else_value]
            }
            Self::Call(_, arguments) | Self::Custom(_, arguments) => arguments.clone(),
        }
    }
}
