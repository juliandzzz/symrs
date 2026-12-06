use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::ToPrimitive;
use symrs::{Expr, ExprView, Symbol};

use super::{
    ExactConstant, Func, FunctionDef, Inlining, Instr, MAX_PROGRAM_INSTRUCTIONS, Op, PowerBranch,
    Program, RealFunction, SubEvaluator,
};

/// Hard bound on expression recursion during lowering.
const MAX_LOWERING_DEPTH: usize = 512;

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
            variables: self.variables.to_vec(),
            conditions: expressions
                .iter()
                .flat_map(|expression| expression.domain_conditions())
                .cloned()
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect(),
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
                self.lower_constant_power(base, exponent, PowerBranch::for_rational(exponent))
            }
            ExprView::Function { function, args } => {
                self.lower_application(function.name(), args, env, depth)
            }
        }
    }

    fn lower_constant_power(
        &mut self,
        base: u32,
        exponent: &BigRational,
        branch: PowerBranch,
    ) -> Result<u32, String> {
        let approximate = exponent
            .to_f64()
            .ok_or_else(|| "rational exponent is outside the binary64 range".to_owned())?;
        let index = self.constant_index(ExactConstant::Rational(exponent.clone()), approximate)?;
        self.push(Op::PowConst(base, index, branch))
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
            let result = if definition.inlining == Inlining::Never
                || !definition.body.domain_conditions().is_empty()
            {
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
        if matches!(name, "Min" | "Max") {
            if args.is_empty() {
                return Err(format!("{name} requires at least one argument"));
            }
            let is_max = name == "Max";
            let half = self.constant(
                ExactConstant::Rational(BigRational::new(1.into(), 2.into())),
                0.5,
            )?;
            let neg_one = self.constant(
                ExactConstant::Rational(BigRational::from_integer((-1).into())),
                -1.0,
            )?;
            let mut acc = self.lower(&args[0], env, depth + 1)?;
            for arg in &args[1..] {
                let next = self.lower(arg, env, depth + 1)?;
                let sum = self.push(Op::Add(acc, next))?;
                let neg_next = self.push(Op::Mul(neg_one, next))?;
                let diff = self.push(Op::Add(acc, neg_next))?;
                let mag = self.push(Op::Func(Func::Abs, diff))?;
                let combined = if is_max {
                    self.push(Op::Add(sum, mag))?
                } else {
                    let neg_mag = self.push(Op::Mul(neg_one, mag))?;
                    self.push(Op::Add(sum, neg_mag))?
                };
                acc = self.push(Op::Mul(half, combined))?;
            }
            return Ok(acc);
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
        let exact = args.get(1).and_then(Expr::as_rational);
        if let Some(branch) = PowerBranch::for_head(name, exact) {
            let [base, exponent] = args else {
                return Err(format!("function {name} expects exactly two arguments"));
            };
            let base = self.lower(base, env, depth + 1)?;
            if let Some(exponent) = exact {
                return self.lower_constant_power(base, exponent, branch);
            }
            let exponent = self.lower(exponent, env, depth + 1)?;
            return self.push(Op::Power(base, exponent, branch));
        }
        if let "BesselJ" | "Heaviside" = name {
            let (function, argument) = match (name, args) {
                ("BesselJ", [order, argument]) => {
                    let order = order
                        .as_rational()
                        .filter(|order| order.is_integer())
                        .and_then(|order| order.numer().to_i32())
                        .ok_or("BesselJ requires an exact i32 order")?;
                    (RealFunction::BesselJ(order), argument)
                }
                ("Heaviside", [argument]) => (RealFunction::Heaviside, argument),
                _ => return Err(format!("invalid arguments to {name}")),
            };
            let register = self.lower(argument, env, depth + 1)?;
            return self.push(Op::RealFunc(function, register));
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
            variables: definition.params.clone(),
            conditions: definition.body.domain_conditions().to_vec(),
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
