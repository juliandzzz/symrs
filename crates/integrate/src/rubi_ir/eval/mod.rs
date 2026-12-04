use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};

use num_rational::BigRational;
use num_traits::ToPrimitive;
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprView, MatchLimits, Symbol};

use self::expression::{Arithmetic, call, dist, power, subst, sum_bound};
use super::ir::{Bindings, ExprId, Op, PatId, PredId, ProgramOps, RubiHost, RubiRuleTable, SlotId};
use super::matcher::{MatchBudget, MatchContext, MatchStart};
use super::{MAX_SUBJECT_VISITS, RewriteError, visit_bounded};

mod expression;

const MAX_SUM_TERMS_PER_REWRITE: usize = 1024;
const FRESH_PREFIX: &str = "$Rubi$";

pub(super) struct EvalBudget {
    remaining_ops: Cell<usize>,
    remaining_sum_terms: Cell<usize>,
    max_depth: usize,
    exhaustion: Cell<Option<&'static str>>,
    matching: MatchBudget,
    input: Expr,
    next_fresh: Cell<usize>,
}

impl EvalBudget {
    pub(super) fn new(
        max_ops: usize,
        max_depth: usize,
        matching: MatchLimits,
        input: &Expr,
    ) -> Self {
        Self {
            remaining_ops: Cell::new(max_ops),
            remaining_sum_terms: Cell::new(MAX_SUM_TERMS_PER_REWRITE),
            max_depth,
            exhaustion: Cell::new(None),
            matching: MatchBudget::new(matching),
            input: input.clone(),
            next_fresh: Cell::new(0),
        }
    }

    pub(super) fn search<R>(
        &self,
        table: &RubiRuleTable,
        start: MatchStart,
        expression: &Expr,
        variable: &Symbol,
        bindings: Bindings,
        context: &mut impl MatchContext<R>,
    ) -> Result<Option<R>, RewriteError> {
        let result = self
            .matching
            .search(table, start, expression, variable, bindings, context);
        self.check()?;
        Ok(result?)
    }

    pub(super) fn check(&self) -> Result<(), RewriteError> {
        if let Some(resource) = self.exhaustion.get() {
            return Err(RewriteError::Evaluation(resource));
        }
        match self.matching.error() {
            Some(error) => Err(error.into()),
            None => Ok(()),
        }
    }

    fn validate_match_expr(&self, expr: &Expr, resource: &'static str) -> Option<()> {
        let mut visits = MAX_SUBJECT_VISITS;
        if visit_bounded(expr, &mut visits, &mut |_| {}) {
            Some(())
        } else {
            self.exhaust(resource)
        }
    }

    fn reserve_fresh_symbol<'a>(
        &'a self,
        variable: &Symbol,
        expressions: impl Iterator<Item = &'a Expr>,
    ) -> Option<Expr> {
        let mut occupied = BTreeSet::new();
        let mut record = |name: &str| {
            if name.starts_with(FRESH_PREFIX) {
                occupied.insert(name.to_owned());
            }
        };
        record(variable.name());
        let mut record_expr = |expr: &Expr| match expr.view() {
            ExprView::Symbol(symbol) => record(symbol.name()),
            ExprView::Function { function, .. } => record(function.name()),
            _ => {}
        };
        let mut visits = MAX_SUBJECT_VISITS;
        if !std::iter::once(&self.input)
            .chain(expressions)
            .all(|expr| visit_bounded(expr, &mut visits, &mut record_expr))
        {
            return self.exhaust("fresh symbol input complexity");
        }
        let mut next = self.next_fresh.get();
        loop {
            let name = format!("{FRESH_PREFIX}{next}");
            next = next.checked_add(1)?;
            if !occupied.contains(&name) {
                self.next_fresh.set(next);
                return Some(Expr::symbol(name));
            }
        }
    }

    fn exhaust<T>(&self, resource: &'static str) -> Option<T> {
        self.exhaustion.set(Some(resource));
        None
    }

    fn step(&self) -> Option<()> {
        match self.remaining_ops.get().checked_sub(1) {
            Some(remaining) => {
                self.remaining_ops.set(remaining);
                Some(())
            }
            None => self.exhaust("operations"),
        }
    }

    fn reserve_sum_terms(&self, lower: &BigRational, upper: &BigRational) -> Option<usize> {
        let count = (upper.numer() - lower.numer())
            .to_usize()
            .and_then(|width| width.checked_add(1));
        let Some((count, remaining)) = count
            .and_then(|count| Some((count, self.remaining_sum_terms.get().checked_sub(count)?)))
        else {
            return self.exhaust("finite sum terms");
        };
        self.remaining_sum_terms.set(remaining);
        Some(count)
    }

    fn enter(&self, current_depth: usize) -> Option<()> {
        self.check().ok()?;
        if current_depth >= self.max_depth {
            return self.exhaust("depth");
        }
        Some(())
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum RhsResult {
    Applied(Expr),
    Unintegrable,
}

pub(super) fn evaluate_rhs(
    table: &RubiRuleTable,
    program_id: ExprId,
    bindings: &Bindings,
    var: &Symbol,
    host: &mut (impl RubiHost + ?Sized),
    budget: &EvalBudget,
    search_depth: usize,
) -> Option<RhsResult> {
    match Vm::new(table, bindings, var, host, budget, 0, search_depth).run(program_id)? {
        Outcome::Value(value) => Some(RhsResult::Applied(value.expression()?)),
        Outcome::Unintegrable => Some(RhsResult::Unintegrable),
    }
}

pub(super) fn evaluate(
    table: &RubiRuleTable,
    program_id: ExprId,
    bindings: &Bindings,
    var: &Symbol,
    host: &mut (impl RubiHost + ?Sized),
    budget: &EvalBudget,
    search_depth: usize,
) -> Option<Expr> {
    Vm::new(table, bindings, var, host, budget, 0, search_depth)
        .run(program_id)?
        .value()?
        .expression()
}

pub(super) fn evaluate_guard(
    table: &RubiRuleTable,
    program_id: ExprId,
    bindings: &Bindings,
    var: &Symbol,
    host: &mut (impl RubiHost + ?Sized),
    budget: &EvalBudget,
    search_depth: usize,
) -> Option<bool> {
    Vm::new(table, bindings, var, host, budget, 0, search_depth)
        .run(program_id)?
        .value()?
        .boolean()
}

enum Outcome {
    Value(Value),
    Unintegrable,
}

impl Outcome {
    fn value(self) -> Option<Value> {
        match self {
            Self::Value(value) => Some(value),
            Self::Unintegrable => None,
        }
    }
}

enum Step {
    Continue,
    Terminal,
}

#[derive(Clone)]
enum Value {
    Expr(Expr),
    Bool(bool),
}

impl Value {
    fn expression(self) -> Option<Expr> {
        match self {
            Self::Expr(value) => Some(value),
            Self::Bool(_) => None,
        }
    }

    fn utility_argument(self) -> Option<Expr> {
        match self {
            Self::Expr(value) => Some(value),
            Self::Bool(value) => Some(Expr::symbol(if value { "True" } else { "False" })),
        }
    }

    fn boolean(self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(value),
            Self::Expr(value) => match value.as_symbol()?.name() {
                "True" => Some(true),
                "False" => Some(false),
                _ => None,
            },
        }
    }
}

struct Vm<'a, H: ?Sized> {
    table: &'a RubiRuleTable,
    bindings: &'a Bindings,
    var: &'a Symbol,
    host: &'a mut H,
    budget: &'a EvalBudget,
    stack: Vec<Value>,
    match_subjects: &'a [&'a Expr],
    depth: usize,
    search_depth: usize,
    frames: Vec<Frame>,
    locals: BTreeMap<SlotId, Value>,
    scopes: Vec<Vec<(SlotId, Option<Value>)>>,
}

struct Frame {
    remaining: ProgramOps,
    base: usize,
    end: FrameEnd,
}

enum FrameEnd {
    Root,
    Branch,
    Scope,
    ShortCircuit {
        decisive: bool,
        rhs: ExprId,
    },
    SumLower {
        var_slot: SlotId,
        upper: ExprId,
        body: ExprId,
    },
    SumUpper {
        var_slot: SlotId,
        lower: BigRational,
        conditions: Vec<DomainCondition>,
        body: ExprId,
    },
    SumTerm(FiniteSum),
    Boolean,
}

struct FiniteSum {
    var_slot: SlotId,
    body: ExprId,
    lower: BigRational,
    conditions: Vec<DomainCondition>,
    count: usize,
    terms: Vec<Expr>,
}

impl<'a, H: RubiHost + ?Sized> Vm<'a, H> {
    fn new(
        table: &'a RubiRuleTable,
        bindings: &'a Bindings,
        var: &'a Symbol,
        host: &'a mut H,
        budget: &'a EvalBudget,
        depth: usize,
        search_depth: usize,
    ) -> Self {
        Self {
            table,
            bindings,
            var,
            host,
            budget,
            stack: Vec::new(),
            match_subjects: &[],
            depth,
            search_depth,
            frames: Vec::new(),
            locals: BTreeMap::new(),
            scopes: vec![Vec::new()],
        }
    }

    fn run(&mut self, program: ExprId) -> Option<Outcome> {
        self.enter(program, FrameEnd::Root)?;
        while let Some(frame) = self.frames.last_mut() {
            if let Some(op) = frame.remaining.next() {
                let base = frame.base;
                self.budget.step()?;
                if let Step::Terminal = self.execute(op, base)? {
                    return Some(Outcome::Unintegrable);
                }
                continue;
            }

            let frame = self.frames.pop()?;
            if self.stack.len().checked_sub(frame.base) != Some(1) {
                return None;
            }
            let value = self.stack.pop()?;
            match frame.end {
                FrameEnd::Root => return Some(Outcome::Value(value)),
                FrameEnd::Branch => self.stack.push(value),
                FrameEnd::Scope => {
                    self.leave_scope();
                    self.stack.push(value);
                }
                FrameEnd::ShortCircuit { decisive, rhs } => {
                    if value.boolean()? == decisive {
                        self.stack.push(Value::Bool(decisive));
                    } else {
                        self.enter(rhs, FrameEnd::Boolean)?;
                    }
                }
                FrameEnd::SumLower {
                    var_slot,
                    upper,
                    body,
                } => {
                    let lower = value.expression()?;
                    let bound = sum_bound(&lower)?.clone();
                    let conditions = lower.domain_conditions().to_vec();
                    self.enter(
                        upper,
                        FrameEnd::SumUpper {
                            var_slot,
                            lower: bound,
                            conditions,
                            body,
                        },
                    )?;
                }
                FrameEnd::SumUpper {
                    var_slot,
                    lower,
                    mut conditions,
                    body,
                } => {
                    let upper = value.expression()?;
                    let bound = sum_bound(&upper)?;
                    conditions.extend_from_slice(upper.domain_conditions());
                    if bound < &lower {
                        self.stack
                            .push(Value::Expr(Expr::integer(0).with_conditions(conditions)));
                    } else {
                        let count = self.budget.reserve_sum_terms(&lower, bound)?;
                        self.enter_sum_term(FiniteSum {
                            var_slot,
                            body,
                            lower,
                            conditions,
                            count,
                            terms: Vec::with_capacity(count),
                        })?;
                    }
                }
                FrameEnd::SumTerm(mut sum) => {
                    self.leave_scope();
                    sum.terms.push(value.expression()?);
                    if sum.terms.len() == sum.count {
                        let result = Arithmetic::Sum
                            .combine(sum.terms)?
                            .with_conditions(sum.conditions);
                        self.stack.push(Value::Expr(result));
                    } else {
                        self.enter_sum_term(sum)?;
                    }
                }
                FrameEnd::Boolean => self.stack.push(Value::Bool(value.boolean()?)),
            }
        }
        None
    }

    fn enter(&mut self, program: ExprId, end: FrameEnd) -> Option<()> {
        self.budget.enter(self.depth + self.frames.len())?;
        if matches!(end, FrameEnd::Scope | FrameEnd::SumTerm(_)) {
            self.scopes.push(Vec::new());
        }
        self.frames.push(Frame {
            remaining: self.table.program(program),
            base: self.stack.len(),
            end,
        });
        Some(())
    }

    fn execute(&mut self, op: Op, base: usize) -> Option<Step> {
        let value = match op {
            Op::PushSlot(slot) => match self.locals.get(&slot) {
                Some(value) => value.clone(),
                None => Value::Expr(self.bindings.get(slot)?.clone()),
            },
            Op::PushVar => Value::Expr(Expr::symbol(self.var.name())),
            Op::PushInt(n) => Value::Expr(Expr::integer(n)),
            Op::PushRat(n, d) => Value::Expr(Expr::rational(n, d).ok()?),
            Op::PushSym("True") => Value::Bool(true),
            Op::PushSym("False") => Value::Bool(false),
            Op::PushSym(name) => Value::Expr(match ExactConstant::from_name(name) {
                Some(constant) => Expr::exact_constant(constant),
                None => Expr::symbol(name),
            }),
            Op::Add(n) => Value::Expr(Arithmetic::Sum.combine(self.arguments(
                base,
                n,
                Value::expression,
            )?)?),
            Op::Mul(n) => Value::Expr(Arithmetic::Product.combine(self.arguments(
                base,
                n,
                Value::expression,
            )?)?),
            Op::Pow => {
                let exponent = self.pop(base)?.expression()?;
                let value = self.pop(base)?.expression()?;
                Value::Expr(power(value, exponent)?)
            }
            Op::Call(name, n) => Value::Expr(call(
                name,
                self.arguments(base, n, Value::utility_argument)?,
            )?),
            Op::CallValue(n) => {
                let args = self.arguments(base, n, Value::utility_argument)?;
                let head = self.pop(base)?.expression()?;
                let value = call(head.as_symbol()?.name(), args)?;
                Value::Expr(value.with_conditions(head.domain_conditions().iter().cloned()))
            }
            Op::Builtin(id, n) => {
                let args = self.arguments(base, n, Value::utility_argument)?;
                let value = match (id.name(), args.as_slice()) {
                    ("IntHide", [integrand, variable]) => self
                        .host
                        .recurse_integrate_hidden(integrand, variable.as_symbol()?)?
                        .with_conditions(variable.domain_conditions().iter().cloned()),
                    ("IntHide", _) => return None,
                    ("IntSum", _) => self.host.integrate_sum(&args, self.var)?,
                    _ => self.host.eval_builtin(id, &args, self.var)?,
                };
                Value::Expr(value)
            }
            Op::Pred(id, n) => {
                let args = self.arguments(base, n, Value::utility_argument)?;
                Value::Bool(self.host.try_eval_pred(id, &args, self.var)?)
            }
            Op::And(lhs, rhs) | Op::Or(lhs, rhs) => {
                let decisive = matches!(op, Op::Or(..));
                self.enter(lhs, FrameEnd::ShortCircuit { decisive, rhs })?;
                return Some(Step::Continue);
            }
            Op::Not => Value::Bool(!self.pop(base)?.boolean()?),
            Op::IfElse(yes, no) => {
                let program = if self.pop(base)?.boolean()? { yes } else { no };
                self.enter(program, FrameEnd::Branch)?;
                return Some(Step::Continue);
            }
            Op::Eval(program) => {
                self.enter(program, FrameEnd::Scope)?;
                return Some(Step::Continue);
            }
            Op::BindLocal(slot) => {
                let value = self.pop(base)?;
                match self.locals.entry(slot) {
                    Entry::Occupied(mut entry) => {
                        entry.insert(value);
                    }
                    Entry::Vacant(entry) => {
                        entry.insert(value);
                        self.scopes.last_mut().expect("VM scope").push((slot, None));
                    }
                }
                return Some(Step::Continue);
            }
            Op::FreshSymbol(slot) => {
                let symbol = self.fresh_symbol()?;
                self.define_local(slot, Value::Expr(symbol));
                return Some(Step::Continue);
            }
            Op::MatchQ(pattern) => {
                let subject = self.pop(base)?.utility_argument()?;
                Value::Bool(self.match_q(pattern, &subject)?)
            }
            Op::FiniteSum {
                var_slot,
                lower,
                upper,
                body,
            } => {
                self.enter(
                    lower,
                    FrameEnd::SumLower {
                        var_slot,
                        upper,
                        body,
                    },
                )?;
                return Some(Step::Continue);
            }
            Op::Drop => {
                self.pop(base)?;
                return Some(Step::Continue);
            }
            Op::Dist(n) => {
                let args = self.arguments(base, n, Value::expression)?;
                Value::Expr(dist(&args, self.var)?)
            }
            Op::Subst => {
                let value = self.pop(base)?.expression()?;
                let variable = self.pop(base)?.expression()?;
                let primitive = self.pop(base)?.expression()?;
                Value::Expr(subst(primitive, &variable, value)?)
            }
            Op::RecurseInt => {
                let variable = self.pop(base)?.expression()?;
                let integrand = self.pop(base)?.expression()?;
                let result = self
                    .host
                    .recurse_integrate(&integrand, variable.as_symbol()?)?;
                Value::Expr(result.with_conditions(variable.domain_conditions().iter().cloned()))
            }
            Op::Unintegrable => return Some(Step::Terminal),
            Op::Reject => return None,
        };
        self.stack.push(value);
        Some(Step::Continue)
    }

    fn define_local(&mut self, slot: SlotId, value: Value) {
        let previous = self.locals.insert(slot, value);
        self.scopes
            .last_mut()
            .expect("VM scope")
            .push((slot, previous));
    }

    fn leave_scope(&mut self) {
        for (slot, previous) in self.scopes.pop().expect("VM scope").into_iter().rev() {
            if let Some(value) = previous {
                self.locals.insert(slot, value);
            } else {
                self.locals.remove(&slot);
            }
        }
    }

    fn enter_sum_term(&mut self, sum: FiniteSum) -> Option<()> {
        let index = Expr::integer(sum.lower.numer() + sum.terms.len());
        let slot = sum.var_slot;
        self.enter(sum.body, FrameEnd::SumTerm(sum))?;
        self.define_local(slot, Value::Expr(index));
        Some(())
    }

    fn match_q(&mut self, pattern: PatId, subject: &Expr) -> Option<bool> {
        self.budget
            .validate_match_expr(subject, "MatchQ subject complexity")?;
        let mut bindings = self.bindings.clone();
        for (&slot, value) in &self.locals {
            bindings.replace(slot, value.clone().utility_argument());
        }
        let mut subjects = self.match_subjects.to_vec();
        subjects.push(subject);
        let mut context = VmMatch {
            table: self.table,
            var: self.var,
            host: self.host,
            budget: self.budget,
            subjects: &subjects,
            depth: self.depth + self.frames.len(),
            unknown: false,
        };
        let matched = self
            .budget
            .search(
                self.table,
                MatchStart {
                    pattern,
                    depth: self.search_depth,
                },
                subject,
                self.var,
                bindings,
                &mut context,
            )
            .ok()?;
        if matched.is_some() {
            Some(true)
        } else if context.unknown {
            None
        } else {
            Some(false)
        }
    }

    fn fresh_symbol(&self) -> Option<Expr> {
        let exprs = self
            .bindings
            .values()
            .filter(|(slot, _)| !self.locals.contains_key(slot))
            .map(|(_, expr)| expr)
            .chain(
                self.locals
                    .values()
                    .chain(&self.stack)
                    .filter_map(|value| match value {
                        Value::Expr(expr) => Some(expr),
                        Value::Bool(_) => None,
                    }),
            );
        self.budget
            .reserve_fresh_symbol(self.var, self.match_subjects.iter().copied().chain(exprs))
    }

    fn pop(&mut self, base: usize) -> Option<Value> {
        if self.stack.len() > base {
            self.stack.pop()
        } else {
            None
        }
    }

    fn arguments(
        &mut self,
        base: usize,
        count: u8,
        convert: fn(Value) -> Option<Expr>,
    ) -> Option<Vec<Expr>> {
        let start = self.stack.len().checked_sub(usize::from(count))?;
        if start < base {
            return None;
        }
        self.stack.drain(start..).map(convert).collect()
    }
}

struct VmMatch<'a, H: ?Sized> {
    table: &'a RubiRuleTable,
    var: &'a Symbol,
    host: &'a mut H,
    budget: &'a EvalBudget,
    subjects: &'a [&'a Expr],
    depth: usize,
    unknown: bool,
}

impl<H: RubiHost + ?Sized> VmMatch<'_, H> {
    fn evaluate(&mut self, program: ExprId, bindings: &Bindings, depth: usize) -> Option<Value> {
        let mut vm = Vm::new(
            self.table,
            bindings,
            self.var,
            self.host,
            self.budget,
            self.depth,
            depth,
        );
        vm.match_subjects = self.subjects;
        vm.run(program)?.value()
    }
}

impl<H: RubiHost + ?Sized> MatchContext<()> for VmMatch<'_, H> {
    fn pattern_test(&mut self, pred: PredId, value: &Expr, _: &Bindings) -> bool {
        if self.budget.check().is_err() {
            return false;
        }
        let truth = self
            .host
            .try_eval_pred(pred, std::slice::from_ref(value), self.var);
        self.unknown |= truth.is_none();
        truth == Some(true)
    }

    fn condition(&mut self, guard: ExprId, bindings: &Bindings, depth: usize) -> bool {
        let truth = self
            .evaluate(guard, bindings, depth)
            .and_then(Value::boolean);
        self.unknown |= truth.is_none();
        truth == Some(true)
    }

    fn evaluate_expr(&mut self, id: ExprId, bindings: &Bindings, depth: usize) -> Option<Expr> {
        let expr = self
            .evaluate(id, bindings, depth)
            .and_then(Value::utility_argument);
        self.unknown |= expr.is_none();
        let expr = expr?;
        self.budget
            .validate_match_expr(&expr, "MatchQ pattern value complexity")?;
        Some(expr)
    }

    fn accept(&mut self, _: &Bindings, _: usize) -> Option<()> {
        Some(())
    }
}

#[cfg(test)]
mod tests;
