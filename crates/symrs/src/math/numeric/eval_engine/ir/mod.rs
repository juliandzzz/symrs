//! Multi-output evaluation IR shared by interpretation, jets and C codegen.
//!
//! An evaluator lowers a batch of expressions into a flat SSA register program.
//! Registers `0..input_count` hold one point and every instruction afterwards
//! defines exactly one temporary in program order. All backends consume this one
//! representation, so their results agree by construction.

mod lower;

use crate::math::HighPrecisionComplex;
use crate::{DomainCondition, Expr, Symbol};
use num_rational::BigRational;

use super::power::PowerBranch;
pub use lower::LoweringContext;

/// How a sub-function definition is lowered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inlining {
    Auto,
    Always,
    Never,
}

impl Inlining {
    /// Parses the inlining policy.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "auto" => Ok(Self::Auto),
            "always" => Ok(Self::Always),
            "never" => Ok(Self::Never),
            other => Err(format!(
                "inlining must be 'auto', 'always' or 'never', got {other:?}"
            )),
        }
    }
}

/// A user-defined sub-function available during lowering.
#[derive(Clone, Debug)]
pub struct FunctionDef {
    pub name: String,
    pub params: Vec<Symbol>,
    pub body: Expr,
    pub inlining: Inlining,
    pub tags: Vec<String>,
}

impl PartialEq for FunctionDef {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.params == other.params && self.body == other.body
    }
}

/// Elementary unary functions understood by every backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Func {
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
    pub(super) fn from_name(name: &str) -> Option<Self> {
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
    pub fn name(self) -> &'static str {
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RealFunction {
    BesselJ(i32),
    Heaviside,
}

impl RealFunction {
    pub(super) fn evaluate(self, value: f64) -> Result<f64, String> {
        match self {
            Self::BesselJ(order) => {
                crate::math::numeric::special_eval::eval_bessel_j_f64(order, value)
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
pub enum Op {
    /// A literal from [`Program::constants`].
    Constant(u32),
    Add(u32, u32),
    Mul(u32, u32),
    /// Real comparisons propagate NaN in either operand; ties preserve the first input.
    Min(u32, u32),
    Max(u32, u32),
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
    /// Invoke a registered numeric callback by index.
    Custom(u32, Vec<u32>),
    /// The imaginary unit; only meaningful for complex evaluation.
    ImaginaryUnit,
}

/// Infallible operations after liveness analysis, indexed by recycled slots.
#[derive(Clone, Copy, Debug)]
pub(super) enum PackedStep {
    Constant(u32, f64),
    ImaginaryUnit(u32),
    Add(u32, u32, u32),
    Multiply(u32, u32, u32),
    Min(u32, u32, u32),
    Max(u32, u32, u32),
    Power(u32, u32, i32),
    Apply(u32, Func, u32),
}

/// A single instruction node; the destination is implied by its position.
#[derive(Clone, Debug)]
pub(super) struct Instr {
    pub(super) op: Op,
}

/// A compiled sub-function body with its declaration metadata.
#[derive(Clone, Debug)]
pub struct SubEvaluator {
    pub function: String,
    pub tags: Vec<String>,

    pub program: Program,
}

/// Exact symbolic constant stored alongside its binary64 mirror.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum ExactConstant {
    Rational(BigRational),
    Pi,
    E,
}

/// Ordered ABI inputs and the unique register assigned to each symbol.
#[derive(Clone, Debug)]
pub(super) struct InputSlots {
    symbols: Vec<Symbol>,
    indices: std::collections::HashMap<Symbol, u32>,
}

impl InputSlots {
    pub(super) fn new(symbols: &[Symbol], kind: &str) -> Result<Self, String> {
        let mut indices = std::collections::HashMap::with_capacity(symbols.len());
        for (index, symbol) in symbols.iter().enumerate() {
            let slot = u32::try_from(index).map_err(|_| "input register overflow")?;
            if indices.insert(symbol.clone(), slot).is_some() {
                return Err(format!("duplicate {kind} {}", symbol.name()));
            }
        }
        Ok(Self {
            symbols: symbols.to_vec(),
            indices,
        })
    }

    pub(super) fn get(&self, symbol: &Symbol) -> Option<u32> {
        self.indices.get(symbol).copied()
    }
}

/// A complete evaluation program.
#[derive(Clone, Debug)]
pub struct Program {
    pub(super) input_count: usize,
    pub(super) inputs: InputSlots,
    pub(super) conditions: Vec<DomainCondition>,
    pub(super) output_count: usize,
    pub(super) constants: Vec<f64>,
    pub(super) exact_constants: Vec<ExactConstant>,
    pub(super) instructions: Vec<Instr>,
    pub(super) outputs: Vec<u32>,
    pub(super) sub_evaluators: Vec<SubEvaluator>,
}

impl Program {
    /// Copies the program and its sub-functions without source-domain checks.
    /// The caller must guarantee that every input is in the original domain.
    #[must_use]
    pub fn without_conditions(&self) -> Self {
        let mut program = self.clone();
        program.clear_conditions();
        program
    }

    fn clear_conditions(&mut self) {
        self.conditions.clear();
        for sub in &mut self.sub_evaluators {
            sub.program.clear_conditions();
        }
    }

    pub fn variables(&self) -> &[Symbol] {
        &self.inputs.symbols
    }
    pub fn input_count(&self) -> usize {
        self.input_count
    }
    pub fn output_count(&self) -> usize {
        self.output_count
    }
    pub fn outputs(&self) -> &[u32] {
        &self.outputs
    }
    pub fn constants(&self) -> &[f64] {
        &self.constants
    }
    pub fn sub_evaluators(&self) -> &[SubEvaluator] {
        &self.sub_evaluators
    }

    /// SSA destinations and operations, in dependency order.
    pub fn instructions(&self) -> impl Iterator<Item = (u32, &Op)> {
        self.instructions
            .iter()
            .enumerate()
            .map(|(index, instruction)| ((self.input_count + index) as u32, &instruction.op))
    }

    /// Total number of registers, inputs included.
    pub(super) fn register_count(&self) -> usize {
        self.input_count + self.instructions.len()
    }

    /// Number of derived registers.
    pub fn temporary_count(&self) -> usize {
        self.instructions.len()
    }

    /// Map SSA registers to scratch slots. Inputs keep their indices and outputs
    /// stay live through the final stores, including repeated or aliased outputs.
    pub(super) fn allocate_slots(
        &self,
        schedule: impl Iterator<Item = usize> + Clone,
    ) -> (Vec<u32>, usize) {
        let mut last_use = vec![0; self.register_count()];
        for dst in schedule.clone() {
            for src in self.instructions[dst - self.input_count].op.operands() {
                last_use[src as usize] = dst;
            }
        }
        for &output in &self.outputs {
            last_use[output as usize] = usize::MAX;
        }

        let mut slots = vec![0; self.register_count()];
        for (index, slot) in slots[..self.input_count].iter_mut().enumerate() {
            *slot = index as u32;
        }
        let mut count = self.input_count;
        let mut free = Vec::new();
        for dst in schedule {
            // Both kernels read all operands before writing the destination.
            for src in self.instructions[dst - self.input_count].op.operands() {
                let src = src as usize;
                if src >= self.input_count && last_use[src] == dst {
                    free.push(slots[src]);
                    last_use[src] = 0; // Do not free twice for operations such as x*x.
                }
            }
            slots[dst] = free.pop().unwrap_or_else(|| {
                let slot = count as u32;
                count += 1;
                slot
            });
            if last_use[dst] == 0 {
                free.push(slots[dst]);
            }
        }
        (slots, count)
    }

    pub(super) fn uses_callbacks(&self) -> bool {
        self.instructions
            .iter()
            .any(|instruction| matches!(instruction.op, Op::Custom(..)))
            || self
                .sub_evaluators
                .iter()
                .any(|sub| sub.program.uses_callbacks())
    }

    pub(super) fn check_domain(
        &self,
        mut bind: impl FnMut(usize) -> Result<HighPrecisionComplex, String>,
    ) -> Result<(), String> {
        if self.conditions.is_empty() {
            return Ok(());
        }
        let bindings = self
            .inputs
            .indices
            .iter()
            .map(|(symbol, &slot)| bind(slot as usize).map(|value| (symbol.clone(), value)))
            .collect::<Result<_, _>>()?;
        crate::math::numeric::eval::check_source_conditions(&self.conditions, &bindings)
            .map_err(|error| error.to_string())
    }

    /// Verifies every operand refers to an already defined register.
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.inputs.symbols.len() != self.input_count {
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
    pub fn operands(&self) -> impl DoubleEndedIterator<Item = u32> + '_ {
        let (inline, len, arguments): (_, _, &[u32]) = match self {
            Self::Constant(_) | Self::ImaginaryUnit => ([0; 3], 0, &[]),
            Self::Add(a, b)
            | Self::Mul(a, b)
            | Self::Min(a, b)
            | Self::Max(a, b)
            | Self::Power(a, b, _) => ([*a, *b, 0], 2, &[]),
            Self::Pow(a, _) | Self::Func(_, a) | Self::RealFunc(_, a) | Self::PowConst(a, _, _) => {
                ([*a, 0, 0], 1, &[])
            }
            Self::If(c, a, b) => ([*c, *a, *b], 3, &[]),
            Self::Call(_, args) | Self::Custom(_, args) => ([0; 3], 0, args),
        };
        inline
            .into_iter()
            .take(len)
            .chain(arguments.iter().copied())
    }
}
