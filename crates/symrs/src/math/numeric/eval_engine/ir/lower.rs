use std::collections::HashMap;

use crate::{Expr, ExprView, Symbol};
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};

use super::{
    ExactConstant, Func, FunctionDef, Inlining, InputSlots, Instr, Op, PowerBranch, Program,
    RealFunction, SubEvaluator,
};

/// Everything lowering needs that is not the expression itself.
pub struct LoweringContext<'a> {
    pub variables: &'a [Symbol],
    pub functions: &'a [FunctionDef],
    pub custom_names: &'a [String],
}

#[derive(Default)]
struct Env<'a> {
    parameters: Option<(&'a InputSlots, Vec<u32>)>,
    registers: HashMap<usize, u32>,
}

impl LoweringContext<'_> {
    /// Lowers expressions into one program with shared CSE across outputs.
    pub fn lower(&self, expressions: &[Expr]) -> Result<Program, String> {
        self.lower_program(expressions, None)
    }

    /// Reuse the call table and evaluate guard operands in the same order as
    /// inner expressions of the value program (without output-only Horner factoring).
    pub(in crate::math::numeric::eval_engine) fn lower_guards(
        program: &Program,
        operands: &[Expr],
    ) -> Result<Program, String> {
        LoweringContext {
            variables: program.variables(),
            functions: &[],
            custom_names: &[],
        }
        .lower_program(operands, Some(program))
    }

    fn lower_program(
        &self,
        expressions: &[Expr],
        guard_source: Option<&Program>,
    ) -> Result<Program, String> {
        let inputs = InputSlots::new(self.variables, "input variable")?;
        let functions = self
            .functions
            .iter()
            .map(|definition| {
                let params = InputSlots::new(&definition.params, "parameter")
                    .map_err(|error| format!("{error} in function {}", definition.name))?;
                Ok::<_, String>((definition, params))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let sub_evaluators = guard_source.map_or_else(Vec::new, |p| p.sub_evaluators.clone());
        let mut builder = Builder::new(inputs, &functions, self.custom_names, sub_evaluators);
        let mut outputs = Vec::with_capacity(expressions.len());
        let mut env = Env::default();
        for expression in expressions {
            outputs.push(builder.lower(expression, &mut env, guard_source.is_none())?);
        }
        let program = Program {
            input_count: self.variables.len(),
            inputs: builder.inputs,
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
        };
        program.validate()?;
        Ok(program)
    }
}

struct Builder<'a> {
    inputs: InputSlots,
    functions: &'a [(&'a FunctionDef, InputSlots)],
    custom_names: &'a [String],
    active_functions: Vec<String>,
    constants: Vec<f64>,
    exact_constants: Vec<ExactConstant>,
    constant_keys: HashMap<ExactConstant, u32>,
    instructions: Vec<Instr>,
    interned: HashMap<Op, u32>,
    sub_evaluators: Vec<SubEvaluator>,
}

impl<'a> Builder<'a> {
    fn new(
        inputs: InputSlots,
        functions: &'a [(&'a FunctionDef, InputSlots)],
        custom_names: &'a [String],
        sub_evaluators: Vec<SubEvaluator>,
    ) -> Self {
        Self {
            inputs,
            functions,
            custom_names,
            active_functions: Vec::new(),
            constants: Vec::new(),
            exact_constants: Vec::new(),
            constant_keys: HashMap::new(),
            instructions: Vec::new(),
            interned: HashMap::new(),
            sub_evaluators,
        }
    }

    fn push(&mut self, op: Op) -> Result<u32, String> {
        if let Some(register) = self.interned.get(&op) {
            return Ok(*register);
        }
        let register = u32::try_from(
            self.inputs
                .symbols
                .len()
                .checked_add(self.instructions.len())
                .ok_or("register file overflow")?,
        )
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
        if value == 0.0 && matches!(&exact, ExactConstant::Rational(r) if !r.is_zero()) {
            return Err("nonzero rational underflows the binary64 range".to_owned());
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

    /// Postorder traversal keeps expression depth off the call stack. Constants
    /// and symbols are read on demand (some function arguments are metadata).
    fn lower(&mut self, expression: &Expr, env: &mut Env, output: bool) -> Result<u32, String> {
        symrs_core::check_cancelled().map_err(|error| error.to_string())?;
        if output
            && expression.domain_conditions().is_empty()
            && let ExprView::Add(terms) = expression.view()
            && let Some(poly) = Polynomial::collect(terms, &self.inputs)
        {
            return self
                .horner(&poly.terms, &poly.variables, 0)
                .map(|value| value.expect("sum has multiple terms"));
        }
        let mut pending = vec![(expression, false)];
        while let Some((node, expanded)) = pending.pop() {
            symrs_core::check_cancelled().map_err(|error| error.to_string())?;
            let key = node.value_node_id();
            if env.registers.contains_key(&key) {
                continue;
            }
            if expanded || node.children().is_empty() {
                let value = self.lower_node(node, env)?;
                env.registers.insert(key, value);
            } else {
                pending.push((node, true));
                pending.extend(
                    node.children()
                        .iter()
                        .rev()
                        .filter(|arg| !arg.children().is_empty())
                        .map(|arg| (arg, false)),
                );
            }
        }
        Ok(env.registers[&expression.value_node_id()])
    }

    fn operand(&mut self, arg: &Expr, env: &Env) -> Result<u32, String> {
        if arg.children().is_empty() {
            self.lower_node(arg, env)
        } else {
            Ok(env.registers[&arg.value_node_id()])
        }
    }

    fn lower_node(&mut self, expression: &Expr, env: &Env) -> Result<u32, String> {
        match expression.view() {
            ExprView::Rational(value) => self.rational(value),
            ExprView::Symbol(symbol) => {
                if let Some((params, arguments)) = &env.parameters
                    && let Some(slot) = params.get(symbol)
                {
                    return Ok(arguments[slot as usize]);
                }
                if let Some(slot) = self.inputs.get(symbol) {
                    return Ok(slot);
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
                let mut accumulator = self.operand(first, env)?;
                for term in registers {
                    let value = self.operand(term, env)?;
                    accumulator = self.push(Op::Add(accumulator, value))?;
                }
                Ok(accumulator)
            }
            ExprView::Mul(factors) => {
                let mut registers = factors.iter();
                let first = registers.next().ok_or_else(|| "empty product".to_owned())?;
                let mut accumulator = self.operand(first, env)?;
                for factor in registers {
                    let value = self.operand(factor, env)?;
                    accumulator = self.push(Op::Mul(accumulator, value))?;
                }
                Ok(accumulator)
            }
            ExprView::Pow { base, exponent } => {
                let base = self.operand(base, env)?;
                let exponent = i32::try_from(exponent.clone())
                    .map_err(|_| "power exponent is outside the supported range".to_owned())?;
                self.push(Op::Pow(base, exponent))
            }
            ExprView::RationalPow { base, exponent } => {
                let base = self.operand(base, env)?;
                self.lower_constant_power(base, exponent, PowerBranch::for_rational(exponent))
            }
            ExprView::Function { function, args } => {
                self.lower_application(function.name(), args, env)
            }
        }
    }

    fn rational(&mut self, value: &BigRational) -> Result<u32, String> {
        let approximate = value
            .to_f64()
            .ok_or_else(|| format!("rational {value} is outside the binary64 range"))?;
        self.constant(ExactConstant::Rational(value.clone()), approximate)
    }

    /// Sparse Horner evaluation by exponent groups. None is the implicit unit
    /// coefficient; do not emit a multiply by one or round a symbolic literal.
    fn horner(
        &mut self,
        terms: &[Monomial<'_>],
        variables: &[u32],
        depth: usize,
    ) -> Result<Option<u32>, String> {
        let first = &terms[0];
        if terms.len() == 1 {
            let mut value = first.coefficient.map(|r| self.rational(r)).transpose()?;
            for &(rank, power) in &first.powers[depth..] {
                value = Some(self.scale(value, variables[rank as usize], power)?);
            }
            return Ok(value);
        }

        // Normalized sums have distinct monomials, sorted lexicographically
        // with absent variables (degree zero) after positive powers.
        let rank = first.powers[depth].0;
        let variable = variables[rank as usize];
        let degree = |term: &Monomial<'_>| match term.powers.get(depth) {
            Some(&(r, n)) if r == rank => n,
            _ => 0,
        };
        let mut groups = terms.chunk_by(|a, b| degree(a) == degree(b));
        let leading = groups.next().expect("nonempty polynomial");
        let mut power = degree(first);
        let mut value = self.horner(leading, variables, depth + 1)?;
        for group in groups {
            let next = degree(&group[0]);
            let shifted = self.scale(value, variable, power - next)?;
            let offset = depth + usize::from(next != 0);
            let coefficient = match self.horner(group, variables, offset)? {
                Some(register) => register,
                None => self.rational(&BigRational::from_integer(1.into()))?,
            };
            value = Some(self.push(Op::Add(shifted, coefficient))?);
            power = next;
        }
        if power != 0 {
            value = Some(self.scale(value, variable, power)?);
        }
        Ok(value)
    }

    fn scale(&mut self, value: Option<u32>, variable: u32, power: i32) -> Result<u32, String> {
        let factor = if power == 1 {
            variable
        } else {
            self.push(Op::Pow(variable, power))?
        };
        match value {
            Some(register) => self.push(Op::Mul(register, factor)),
            None => Ok(factor),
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

    fn lower_application(&mut self, name: &str, args: &[Expr], env: &Env) -> Result<u32, String> {
        if self.functions.is_empty()
            && let Some(index) = self
                .sub_evaluators
                .iter()
                .position(|sub| sub.function == name)
        {
            let arguments = args
                .iter()
                .map(|arg| self.operand(arg, env))
                .collect::<Result<_, _>>()?;
            return self.push(Op::Call(index as u32, arguments));
        }
        if let Some((definition, params)) = self
            .functions
            .iter()
            .find(|(definition, _)| definition.name == name)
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
                arguments.push(self.operand(argument, env)?);
            }
            if self.active_functions.iter().any(|active| active == name) {
                return Err(format!("recursive sub-function {name} is not supported"));
            }
            self.active_functions.push(name.to_owned());
            let result = if definition.inlining == Inlining::Never
                || !definition.body.domain_conditions().is_empty()
            {
                self.call_sub_evaluator(definition, params, arguments)
            } else {
                let mut scope = Env {
                    parameters: Some((params, arguments)),
                    ..Env::default()
                };
                self.lower(&definition.body, &mut scope, false)
            };
            self.active_functions.pop();
            return result;
        }
        if name == "if" {
            if args.len() != 3 {
                return Err("if requires exactly three arguments".to_owned());
            }
            let condition = self.operand(&args[0], env)?;
            let then_value = self.operand(&args[1], env)?;
            let else_value = self.operand(&args[2], env)?;
            return self.push(Op::If(condition, then_value, else_value));
        }
        if matches!(name, "Min" | "Max") {
            let Some((first, rest)) = args.split_first() else {
                return Err(format!("{name} requires at least one argument"));
            };
            let compare = if name == "Min" { Op::Min } else { Op::Max };
            let mut value = self.operand(first, env)?;
            if rest.is_empty() {
                // A singleton still has to reject a nonreal argument.
                return self.push(compare(value, value));
            }
            for arg in rest {
                let next = self.operand(arg, env)?;
                value = self.push(compare(value, next))?;
            }
            return Ok(value);
        }
        if args.is_empty() {
            match name {
                "Pi" | "pi" => return self.constant(ExactConstant::Pi, std::f64::consts::PI),
                "E" | "e" => return self.constant(ExactConstant::E, std::f64::consts::E),
                "I" => return self.push(Op::ImaginaryUnit),
                _ => {}
            }
        }
        if let Some(index) = self.custom_names.iter().position(|custom| custom == name) {
            let mut arguments = Vec::with_capacity(args.len());
            for argument in args {
                arguments.push(self.operand(argument, env)?);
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
            let base = self.operand(base, env)?;
            if let Some(exponent) = exact {
                return self.lower_constant_power(base, exponent, branch);
            }
            let exponent = self.operand(exponent, env)?;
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
            let register = self.operand(argument, env)?;
            return self.push(Op::RealFunc(function, register));
        }
        let function = Func::from_name(name)
            .ok_or_else(|| format!("unsupported function or sub-function {name}"))?;
        if args.len() != 1 {
            return Err(format!("function {name} expects exactly one argument"));
        }
        let argument = self.operand(&args[0], env)?;
        self.push(Op::Func(function, argument))
    }

    fn call_sub_evaluator(
        &mut self,
        definition: &FunctionDef,
        params: &InputSlots,
        arguments: Vec<u32>,
    ) -> Result<u32, String> {
        if let Some(index) = self
            .sub_evaluators
            .iter()
            .position(|sub| sub.function == definition.name)
        {
            return self.push(Op::Call(index as u32, arguments));
        }
        let mut body = Builder::new(
            params.clone(),
            self.functions,
            self.custom_names,
            Vec::new(),
        );
        body.active_functions.clone_from(&self.active_functions);
        let output = body.lower(&definition.body, &mut Env::default(), false)?;
        let program = Program {
            input_count: definition.params.len(),
            inputs: body.inputs,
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

            program,
        });
        self.push(Op::Call(index, arguments))
    }
}

/// Only direct polynomial outputs are reassociated. A sum inside a branch,
/// callback argument or non-polynomial expression keeps its original order.
struct Polynomial<'a> {
    variables: Vec<u32>,
    terms: Vec<Monomial<'a>>,
}

struct Monomial<'a> {
    coefficient: Option<&'a BigRational>,
    powers: Vec<(u32, i32)>,
}

impl<'a> Polynomial<'a> {
    fn collect(terms: &'a [Expr], inputs: &InputSlots) -> Option<Self> {
        // Each recursive call eliminates one variable. Wide, shallow sums can
        // still use ordinary lowering without paying a stack frame per input.
        if terms.len() < 4 || inputs.symbols.len() > 64 {
            return None;
        }
        let mut occurrences = vec![0; inputs.symbols.len()];
        let mut nonlinear = vec![false; inputs.symbols.len()];
        let mut monomials = Vec::with_capacity(terms.len());
        for term in terms {
            let factors = match term.view() {
                ExprView::Mul(factors) => factors,
                _ => std::slice::from_ref(term),
            };
            let mut coefficient = None;
            let mut powers = Vec::with_capacity(factors.len());
            for factor in factors {
                let (symbol, power) = match factor.view() {
                    ExprView::Rational(r) if coefficient.is_none() => {
                        coefficient = Some(r);
                        continue;
                    }
                    ExprView::Symbol(symbol) => (symbol, 1),
                    ExprView::Pow { base, exponent } => {
                        let ExprView::Symbol(symbol) = base.view() else {
                            return None;
                        };
                        (symbol, exponent.to_i32().filter(|&n| n > 0)?)
                    }
                    _ => return None,
                };
                let input = inputs.get(symbol)?;
                occurrences[input as usize] += 1;
                nonlinear[input as usize] |= power > 1;
                powers.push((input, power));
            }
            monomials.push(Monomial {
                coefficient,
                powers,
            });
        }
        if occurrences.iter().all(|&count| count < 2) {
            return None;
        }

        // Extract common and frequently occurring powered variables first.
        // Keep varying linear factors together as reusable inner coefficients.
        let mut variables: Vec<_> = (0..inputs.symbols.len() as u32).collect();
        let multilinear = !nonlinear.contains(&true);
        variables.sort_unstable_by_key(|&input| {
            let count = occurrences[input as usize];
            let outer = multilinear || nonlinear[input as usize] || count == terms.len();
            let priority = if outer { count } else { terms.len() - count };
            (count > 1, outer, priority, std::cmp::Reverse(input))
        });
        let mut ranks = vec![0; inputs.symbols.len()];
        for (rank, &input) in variables.iter().enumerate() {
            ranks[input as usize] = rank as u32;
        }
        for term in &mut monomials {
            for (variable, _) in &mut term.powers {
                *variable = ranks[*variable as usize];
            }
            term.powers.sort_unstable_by(|a, b| b.cmp(a));
        }
        monomials.sort_unstable_by(|a, b| b.powers.cmp(&a.powers));
        if monomials.windows(2).any(|w| w[0].powers == w[1].powers) {
            return None;
        }
        Some(Self {
            variables,
            terms: monomials,
        })
    }
}
