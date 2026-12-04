//! Multi-output evaluation IR shared by interpretation, jets and C codegen.
//!
//! An evaluator lowers a batch of expressions into a flat SSA register program.
//! Registers `0..input_count` hold one point and every instruction afterwards
//! defines exactly one temporary in program order. All backends consume this one
//! representation, so their results agree by construction.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::ToPrimitive;

use symrs::{Expr, ExprView, Symbol};

pub(crate) use crate::core::expr::{FunctionDef, Inlining};

/// Hard bound on generated instructions; protects against pathological inputs.
pub(crate) const MAX_PROGRAM_INSTRUCTIONS: usize = 200_000;
/// Hard bound on expression recursion during lowering.
const MAX_LOWERING_DEPTH: usize = 512;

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
            Self::Abs => "cabs",
            Self::LogAbs => "clog",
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
    Inv(u32),
    /// Integer power, including negative exponents.
    Pow(u32, i32),
    /// Real power with the exponent taken from the constant pool.
    PowConst(u32, u32),
    Func(Func, u32),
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

    /// Verifies every operand refers to an already defined register.
    pub(crate) fn validate(&self) -> Result<(), String> {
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
                Op::Constant(index) | Op::PowConst(_, index)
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
            Self::Add(left, right) | Self::Mul(left, right) => vec![*left, *right],
            Self::Inv(value) | Self::Pow(value, _) | Self::Func(_, value) => {
                vec![*value]
            }
            Self::PowConst(value, _) => vec![*value],
            Self::If(condition, then_value, else_value) => {
                vec![*condition, *then_value, *else_value]
            }
            Self::Call(_, arguments) | Self::Custom(_, arguments) => arguments.clone(),
        }
    }
}

/// Everything lowering needs that is not the expression itself.
pub(crate) struct LoweringContext<'a> {
    pub(crate) variables: &'a [Symbol],
    pub(crate) functions: &'a [FunctionDef],
    pub(crate) custom_names: &'a [String],
}

type Env = HashMap<Symbol, u32>;

impl LoweringContext<'_> {
    /// Lowers expressions into one program with shared CSE across outputs.
    pub(crate) fn lower(&self, expressions: &[Expr]) -> Result<Program, String> {
        let mut builder = Builder::new(self, self.variables);
        let mut outputs = Vec::with_capacity(expressions.len());
        for expression in expressions {
            outputs.push(builder.lower(expression, &Env::new(), 0)?);
        }
        Ok(Program {
            input_count: self.variables.len(),
            output_count: outputs.len(),
            constants: builder.constants,
            exact_constants: builder.exact_constants,
            instructions: builder.instructions,
            outputs,
            sub_evaluators: builder.sub_evaluators,
        })
    }
}

struct Builder<'a> {
    context: &'a LoweringContext<'a>,
    inputs: &'a [Symbol],
    active_functions: Vec<String>,
    constants: Vec<f64>,
    exact_constants: Vec<ExactConstant>,
    constant_keys: HashMap<ExactConstant, u32>,
    instructions: Vec<Instr>,
    interned: HashMap<Op, u32>,
    sub_evaluators: Vec<SubEvaluator>,
}

impl<'a> Builder<'a> {
    fn new(context: &'a LoweringContext<'a>, inputs: &'a [Symbol]) -> Self {
        Self {
            context,
            inputs,
            active_functions: Vec::new(),
            constants: Vec::new(),
            exact_constants: Vec::new(),
            constant_keys: HashMap::new(),
            instructions: Vec::new(),
            interned: HashMap::new(),
            sub_evaluators: Vec::new(),
        }
    }

    fn push(&mut self, op: Op) -> Result<u32, String> {
        if let Some(register) = self.interned.get(&op) {
            return Ok(*register);
        }
        if self.instructions.len() >= MAX_PROGRAM_INSTRUCTIONS {
            return Err("evaluation program exceeds the instruction limit".to_owned());
        }
        let register = u32::try_from(self.inputs.len() + self.instructions.len())
            .map_err(|_| "register file overflow")?;
        self.instructions.push(Instr { op: op.clone() });
        self.interned.insert(op, register);
        Ok(register)
    }

    fn constant(&mut self, exact: ExactConstant, value: f64) -> Result<u32, String> {
        let index = self.constant_index(exact, value)?;
        self.push(Op::Constant(index))
    }

    fn constant_index(&mut self, exact: ExactConstant, value: f64) -> Result<u32, String> {
        if !value.is_finite() {
            return Err("non-finite numeric constant in evaluated expression".to_owned());
        }
        if let Some(index) = self.constant_keys.get(&exact) {
            return Ok(*index);
        }
        let index = u32::try_from(self.constants.len()).map_err(|_| "constant pool overflow")?;
        self.constants.push(value);
        self.exact_constants.push(exact.clone());
        self.constant_keys.insert(exact, index);
        Ok(index)
    }

    fn variable_index(&self, symbol: &Symbol) -> Option<usize> {
        self.inputs.iter().position(|input| input == symbol)
    }

    fn lower(&mut self, expression: &Expr, env: &Env, depth: usize) -> Result<u32, String> {
        if depth > MAX_LOWERING_DEPTH {
            return Err("expression nesting exceeds the lowering limit".to_owned());
        }
        match expression.view() {
            ExprView::Rational(value) => {
                let approximate = value
                    .to_f64()
                    .ok_or_else(|| format!("rational {value} is outside the binary64 range"))?;
                self.constant(ExactConstant::Rational(value.clone()), approximate)
            }
            ExprView::Symbol(symbol) => {
                if let Some(register) = env.get(symbol) {
                    return Ok(*register);
                }
                if let Some(index) = self.variable_index(symbol) {
                    return u32::try_from(index).map_err(|_| "input overflow".to_owned());
                }
                match symbol.name() {
                    "Pi" | "pi" => self.constant(ExactConstant::Pi, std::f64::consts::PI),
                    "E" | "e" => self.constant(ExactConstant::E, std::f64::consts::E),
                    "I" => self.push(Op::ImaginaryUnit),
                    other => Err(format!("unbound symbol {other}")),
                }
            }
            ExprView::Add(terms) => {
                let mut registers = terms.iter();
                let first = registers.next().ok_or_else(|| "empty sum".to_owned())?;
                let mut accumulator = self.lower(first, env, depth + 1)?;
                for term in registers {
                    let value = self.lower(term, env, depth + 1)?;
                    accumulator = self.push(Op::Add(accumulator, value))?;
                }
                Ok(accumulator)
            }
            ExprView::Mul(factors) => {
                let mut registers = factors.iter();
                let first = registers.next().ok_or_else(|| "empty product".to_owned())?;
                let mut accumulator = self.lower(first, env, depth + 1)?;
                for factor in registers {
                    let value = self.lower(factor, env, depth + 1)?;
                    accumulator = self.push(Op::Mul(accumulator, value))?;
                }
                Ok(accumulator)
            }
            ExprView::Pow { base, exponent } => {
                let base = self.lower(base, env, depth + 1)?;
                let exponent = i32::try_from(exponent.clone())
                    .map_err(|_| "power exponent is outside the supported range".to_owned())?;
                self.push(Op::Pow(base, exponent))
            }
            ExprView::RationalPow { base, exponent } => {
                let base = self.lower(base, env, depth + 1)?;
                if exponent.is_integer() {
                    let integer = i32::try_from(exponent.numer().clone())
                        .map_err(|_| "power exponent is outside the supported range".to_owned())?;
                    return self.push(Op::Pow(base, integer));
                }
                let half = BigRational::new(BigInt::from(1), BigInt::from(2));
                if exponent == &half {
                    return self.push(Op::Func(Func::Sqrt, base));
                }
                if exponent == &(-half) {
                    let root = self.push(Op::Func(Func::Sqrt, base))?;
                    return self.push(Op::Inv(root));
                }
                let approximate = exponent
                    .to_f64()
                    .ok_or_else(|| "rational exponent is outside the binary64 range".to_owned())?;
                let index =
                    self.constant_index(ExactConstant::Rational(exponent.clone()), approximate)?;
                self.push(Op::PowConst(base, index))
            }
            ExprView::Function { function, args } => {
                self.lower_application(function.name(), args, env, depth)
            }
        }
    }

    fn lower_application(
        &mut self,
        name: &str,
        args: &[Expr],
        env: &Env,
        depth: usize,
    ) -> Result<u32, String> {
        if let Some(definition) = self
            .context
            .functions
            .iter()
            .find(|definition| definition.name == name)
        {
            if args.len() != definition.params.len() {
                return Err(format!(
                    "sub-function {name} expects {} arguments but received {}",
                    definition.params.len(),
                    args.len()
                ));
            }
            let mut arguments = Vec::with_capacity(args.len());
            for argument in args {
                arguments.push(self.lower(argument, env, depth + 1)?);
            }
            if self.active_functions.iter().any(|active| active == name) {
                return Err(format!("recursive sub-function {name} is not supported"));
            }
            self.active_functions.push(name.to_owned());
            let result = if definition.inlining == Inlining::Never {
                self.call_sub_evaluator(definition, arguments, depth)
            } else {
                let scope = definition.params.iter().cloned().zip(arguments).collect();
                self.lower(&definition.body, &scope, depth + 1)
            };
            self.active_functions.pop();
            return result;
        }
        if name == "if" {
            if args.len() != 3 {
                return Err("if requires exactly three arguments".to_owned());
            }
            let condition = self.lower(&args[0], env, depth + 1)?;
            let then_value = self.lower(&args[1], env, depth + 1)?;
            let else_value = self.lower(&args[2], env, depth + 1)?;
            return self.push(Op::If(condition, then_value, else_value));
        }
        if args.is_empty() {
            match name {
                "Pi" | "pi" => return self.constant(ExactConstant::Pi, std::f64::consts::PI),
                "E" | "e" => return self.constant(ExactConstant::E, std::f64::consts::E),
                "I" => return self.push(Op::ImaginaryUnit),
                _ => {}
            }
        }
        if let Some(index) = self
            .context
            .custom_names
            .iter()
            .position(|custom| custom == name)
        {
            let mut arguments = Vec::with_capacity(args.len());
            for argument in args {
                arguments.push(self.lower(argument, env, depth + 1)?);
            }
            return self.push(Op::Custom(
                u32::try_from(index).map_err(|_| "custom callback overflow")?,
                arguments,
            ));
        }
        let function = Func::from_name(name)
            .ok_or_else(|| format!("unsupported function or sub-function {name}"))?;
        if args.len() != 1 {
            return Err(format!("function {name} expects exactly one argument"));
        }
        let argument = self.lower(&args[0], env, depth + 1)?;
        self.push(Op::Func(function, argument))
    }

    fn call_sub_evaluator(
        &mut self,
        definition: &FunctionDef,
        arguments: Vec<u32>,
        depth: usize,
    ) -> Result<u32, String> {
        if let Some(index) = self
            .sub_evaluators
            .iter()
            .position(|sub| sub.function == definition.name)
        {
            return self.push(Op::Call(index as u32, arguments));
        }
        let mut body = Builder::new(self.context, &definition.params);
        body.active_functions.clone_from(&self.active_functions);
        let mut scope = Env::new();
        for (index, parameter) in definition.params.iter().enumerate() {
            scope.insert(
                parameter.clone(),
                u32::try_from(index).map_err(|_| "parameter overflow")?,
            );
        }
        let output = body.lower(&definition.body, &scope, depth + 1)?;
        let program = Program {
            input_count: definition.params.len(),
            output_count: 1,
            constants: body.constants,
            exact_constants: body.exact_constants,
            instructions: body.instructions,
            outputs: vec![output],
            sub_evaluators: body.sub_evaluators,
        };
        let index =
            u32::try_from(self.sub_evaluators.len()).map_err(|_| "sub-evaluator overflow")?;
        self.sub_evaluators.push(SubEvaluator {
            function: definition.name.clone(),
            tags: definition.tags.clone(),
            parameters: definition.params.clone(),
            program,
        });
        self.push(Op::Call(index, arguments))
    }
}
