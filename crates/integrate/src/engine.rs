use rayon::prelude::*;

use symrs_core::{
    ExactConstant, Expr, ExprError, ExprView, RewriteRule, Symbol,
    pattern::{MatchError, MatchLimits},
    rewrite_bottom_up,
};
use thiserror::Error;

use crate::rubi_ir::dispatch::RubiDecisionTree;
use crate::rubi_ir::ir::{BuiltinId, PredId, RubiHost};
use crate::rubi_ir::{
    DECISION_TREE, Execution, RewriteError, RewriteLimits, RuleMatch, rewrite_with, rule_count,
};
use crate::rubi_runtime::{RuntimeHost, int_sum};
use crate::rule::{BoundRules, algebraic, prepare_integrand};
use crate::{
    IntegrationStep, IntegrationTrace, RuleSet, VerificationMode, VerificationReport, verify,
};

/// Shared work limits for one integral, including all recursive requests.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IntegrateLimits {
    depth: usize,
    nodes: usize,
    steps: usize,
    match_states: Option<usize>,
}

impl IntegrateLimits {
    /// Top-level depth is zero. Nodes count expression-tree visits, including
    /// separately processed inputs and outputs. A step is one accepted rule.
    /// The driver also caps recursion at 128 and expression depth at 256.
    pub const fn new(max_depth: usize, max_nodes: usize, max_steps: usize) -> Self {
        Self {
            depth: max_depth,
            nodes: max_nodes,
            steps: max_steps,
            match_states: None,
        }
    }

    /// Caps match states per core rule or per complete static-IR dispatch.
    #[must_use]
    pub const fn with_match_states(mut self, max_states: usize) -> Self {
        self.match_states = Some(max_states);
        self
    }
}

impl Default for IntegrateLimits {
    fn default() -> Self {
        Self::new(64, 65_536, 1_024)
    }
}

/// Controls integration budgets, optional evidence, and batch scheduling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IntegrateOptions {
    limits: IntegrateLimits,
    verification: VerificationMode,
    trace: bool,
    parallel_threshold: usize,
}

impl Default for IntegrateOptions {
    fn default() -> Self {
        Self {
            limits: IntegrateLimits::default(),
            verification: VerificationMode::Off,
            trace: false,
            parallel_threshold: 32,
        }
    }
}

impl IntegrateOptions {
    /// Replaces the work budgets for this integral.
    #[must_use]
    pub const fn with_limits(mut self, limits: IntegrateLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Selects post-hoc evidence; the mode never changes rule selection.
    #[must_use]
    pub const fn with_verification(mut self, verification: VerificationMode) -> Self {
        self.verification = verification;
        self
    }

    /// Records one [`IntegrationStep`] per accepted rule.
    #[must_use]
    pub const fn with_trace(mut self, trace: bool) -> Self {
        self.trace = trace;
        self
    }

    /// Use `usize::MAX` for serial batches or `1` to exercise Rayon for all
    /// nonempty batches. Both paths preserve position and results.
    #[must_use]
    pub const fn with_parallel_threshold(mut self, minimum_items: usize) -> Self {
        self.parallel_threshold = minimum_items;
        self
    }

    pub(crate) fn parallel_threshold(&self) -> usize {
        self.parallel_threshold
    }
}

/// Result of an unchecked integration attempt. A partial expression uses
/// `Integrate(integrand, variable)` for each unresolved subproblem.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum IntegrateOutcome {
    /// A primitive for the whole integrand.
    Solved(Expr),
    /// A primitive containing `Integrate` placeholders for unresolved parts.
    Partial(Expr),
    /// Nothing was rewritten: no rule applied.
    Unsolved,
}

/// Why the first unresolved integral could not be completed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IntegrateStop {
    /// No rule produced an accepted rewrite.
    NoRule,
    /// Recursion re-entered an integrand already being processed.
    Cycle,
    /// The recursion or bytecode evaluation depth budget was exhausted.
    DepthLimit,
    /// The expression-node budget was exhausted.
    NodeLimit,
    /// The rule-step or bytecode operation budget was exhausted.
    StepLimit,
    /// A conditional match exhausted its state budget.
    MatchLimit,
}

/// A primitive or fallback, with optional rule and verification evidence.
#[derive(Clone, Debug, PartialEq)]
pub struct IntegrateResult {
    outcome: IntegrateOutcome,
    stop: Option<IntegrateStop>,
    trace: Option<IntegrationTrace>,
    verification: Option<VerificationReport>,
}

impl IntegrateResult {
    /// The primitive, a partial expression, or `Unsolved`.
    pub fn outcome(&self) -> &IntegrateOutcome {
        &self.outcome
    }
    /// The reason the first subproblem stayed unresolved.
    pub fn stop(&self) -> Option<IntegrateStop> {
        self.stop
    }
    /// Steps recorded when [`IntegrateOptions::with_trace`] was enabled.
    pub fn trace(&self) -> Option<&IntegrationTrace> {
        self.trace.as_ref()
    }
    /// Evidence recorded for a solved result, when verification was requested.
    pub fn verification(&self) -> Option<&VerificationReport> {
        self.verification.as_ref()
    }
}

impl IntegrateResult {
    fn finish(
        expression: &Expr,
        variable: &Symbol,
        options: &IntegrateOptions,
        attempt: Attempt,
        stop: Option<IntegrateStop>,
        trace: Option<IntegrationTrace>,
    ) -> Self {
        let (outcome, verification) = match stop {
            None => {
                let primitive = normalize_exponential_constants(&attempt.expression);
                let verification = verify(expression, &primitive, variable, options.verification);
                (IntegrateOutcome::Solved(primitive), verification)
            }
            Some(_) if attempt.changed => (IntegrateOutcome::Partial(attempt.expression), None),
            Some(_) => (IntegrateOutcome::Unsolved, None),
        };
        Self {
            outcome,
            stop,
            trace,
            verification,
        }
    }
}

/// Bottom-up rewrite of the static-rule encodings `log(E)` and `real_power(E, u)`
/// to `1` and `exp(u)`; both are exact identities on the real Euler base.
struct NormalizeExponentialConstants;

impl RewriteRule for NormalizeExponentialConstants {
    fn apply(&self, expression: &Expr) -> Option<Expr> {
        let ExprView::Function { function, args } = expression.view() else {
            return None;
        };
        let euler = Expr::exact_constant(ExactConstant::EulerNumber);
        match (function.name(), args) {
            ("log" | "Log", [argument]) if argument.without_conditions() == euler => {
                Some(Expr::integer(1))
            }
            ("real_power", [base, exponent]) if base.without_conditions() == euler => {
                Some(Expr::apply("exp", [exponent.clone()]))
            }
            _ => None,
        }
    }
}

fn normalize_exponential_constants(expression: &Expr) -> Expr {
    rewrite_bottom_up(expression, &NormalizeExponentialConstants)
        .unwrap_or_else(|_| expression.clone())
}

/// Invalid expressions or rule definitions. Exhausting work is an outcome,
/// not an error.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum IntegrateError {
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Matcher(#[from] MatchError),
}

/// Evaluates a user-supplied compile-time rule table with the same integration
/// semantics as the built-in rules. Rule actions are trusted Rust callbacks.
pub fn integrate_with_rules<const N: usize>(
    expression: &Expr,
    variable: &Symbol,
    options: &IntegrateOptions,
    rules: &RuleSet<N>,
) -> Result<IntegrateResult, IntegrateError> {
    let bound = rules.bind(variable);
    integrate_bound(expression, variable, options, &bound)
}

pub(crate) fn integrate_bound(
    expression: &Expr,
    variable: &Symbol,
    options: &IntegrateOptions,
    rules: &BoundRules,
) -> Result<IntegrateResult, IntegrateError> {
    integrate_bound_with_budget(
        expression,
        variable,
        options,
        rules,
        &mut WorkBudget::new(options.limits),
    )
}

pub(crate) fn integrate_standard(
    expression: &Expr,
    variable: &Symbol,
    options: &IntegrateOptions,
    rules: &BoundRules,
) -> Result<IntegrateResult, IntegrateError> {
    let mut budget = WorkBudget::new(options.limits);
    let primary = integrate_bound_with_budget(expression, variable, options, rules, &mut budget)?;
    if !matches!(
        primary.stop,
        Some(IntegrateStop::NoRule | IntegrateStop::Cycle)
    ) {
        return Ok(primary);
    }
    let fallback = integrate_rubi_with_budget(expression, variable, options, &mut budget);
    match (&primary.outcome, &fallback.outcome) {
        (_, IntegrateOutcome::Solved(_))
        | (IntegrateOutcome::Unsolved, IntegrateOutcome::Partial(_)) => Ok(fallback),
        _ => Ok(primary),
    }
}

fn integrate_bound_with_budget(
    expression: &Expr,
    variable: &Symbol,
    options: &IntegrateOptions,
    rules: &BoundRules,
    budget: &mut WorkBudget,
) -> Result<IntegrateResult, IntegrateError> {
    let mut run = Run {
        variable,
        rules,
        budget,
        active: Vec::new(),
        trace: options.trace.then(IntegrationTrace::default),
        stop: None,
    };
    let result = run.solve(expression)?;
    Ok(IntegrateResult::finish(
        expression, variable, options, result, run.stop, run.trace,
    ))
}

struct Run<'a> {
    variable: &'a Symbol,
    rules: &'a BoundRules,
    budget: &'a mut WorkBudget,
    active: Vec<Expr>,
    trace: Option<IntegrationTrace>,
    stop: Option<IntegrateStop>,
}

struct Attempt {
    expression: Expr,
    changed: bool,
}

impl Attempt {
    fn rewritten(expression: Expr) -> Self {
        Self {
            expression,
            changed: true,
        }
    }
}

impl Run<'_> {
    fn unfinished(&mut self, expression: &Expr, reason: IntegrateStop) -> Attempt {
        self.stop.get_or_insert(reason);
        Attempt {
            expression: pending(expression, self.variable),
            changed: false,
        }
    }

    fn solve(&mut self, input: &Expr) -> Result<Attempt, IntegrateError> {
        if let Some(reason) = self.budget.enter(input, self.active.len()) {
            return Ok(self.unfinished(input, reason));
        }
        let expression = prepare_integrand(input)?;
        if self.active.contains(&expression) {
            return Ok(self.unfinished(&expression, IntegrateStop::Cycle));
        }
        self.active.push(expression.clone());
        let result = self.apply(&expression);
        self.active.pop();
        result
    }

    fn apply(&mut self, expression: &Expr) -> Result<Attempt, IntegrateError> {
        let limits = self.budget.match_limits(MatchLimits::default());
        for rule in self.rules.candidates(expression) {
            let (bindings, plan) = match rule.select(expression, self.variable, limits) {
                Ok(Some(matched)) => matched,
                Ok(None) => continue,
                Err(MatchError::ResourceLimit { .. }) => {
                    return Ok(self.unfinished(expression, IntegrateStop::MatchLimit));
                }
                Err(error) => return Err(error.into()),
            };
            let identity = rule.identity();
            let preview = plan.resolve(|input| pending(input, self.variable));
            if !self.budget.charge(&preview) {
                return Ok(self.unfinished(expression, IntegrateStop::NodeLimit));
            }
            assert!(
                self.budget.reserve_step(),
                "step budget checked before dispatch"
            );
            if let Some(trace) = &mut self.trace {
                trace.record(IntegrationStep::new(
                    identity,
                    self.active.len() - 1,
                    bindings,
                    expression.clone(),
                    algebraic(&preview)?,
                ));
            }
            if !plan.has_requests() {
                return Ok(Attempt::rewritten(algebraic(&preview)?));
            }
            let output = plan.try_resolve(|input| self.solve(input).map(|r| r.expression))?;
            if !self.budget.charge(&output) {
                return Ok(self.unfinished(expression, IntegrateStop::NodeLimit));
            }
            let output = algebraic(&output)?;
            let changed = self.stop.is_none() || output != pending(expression, self.variable);
            return Ok(Attempt {
                expression: output,
                changed,
            });
        }
        Ok(self.unfinished(expression, IntegrateStop::NoRule))
    }
}

struct WorkBudget {
    limits: IntegrateLimits,
    nodes: usize,
    steps: usize,
}

impl WorkBudget {
    const fn new(limits: IntegrateLimits) -> Self {
        Self {
            limits,
            nodes: limits.nodes,
            steps: limits.steps,
        }
    }

    fn enter(&mut self, input: &Expr, depth: usize) -> Option<IntegrateStop> {
        if depth > self.limits.depth.min(128) {
            Some(IntegrateStop::DepthLimit)
        } else if self.steps == 0 {
            Some(IntegrateStop::StepLimit)
        } else if !self.charge(input) {
            Some(IntegrateStop::NodeLimit)
        } else {
            None
        }
    }

    fn reserve_step(&mut self) -> bool {
        let Some(remaining) = self.steps.checked_sub(1) else {
            return false;
        };
        self.steps = remaining;
        true
    }

    fn release_step(&mut self) {
        self.steps += 1;
    }

    fn match_limits(&self, mut defaults: MatchLimits) -> MatchLimits {
        if let Some(max_states) = self.limits.match_states {
            defaults.max_states = max_states;
        }
        defaults
    }

    fn charge(&mut self, expression: &Expr) -> bool {
        if charge_nodes(expression, &mut self.nodes, 256) {
            true
        } else {
            self.nodes = 0;
            false
        }
    }
}

fn charge_nodes(expression: &Expr, remaining: &mut usize, depth: usize) -> bool {
    let Some(after_root) = remaining.checked_sub(1) else {
        return false;
    };
    let children = expression.children();
    if children.len() > after_root || (depth == 0 && !children.is_empty()) {
        return false;
    }
    *remaining = after_root;
    children.is_empty()
        || children
            .iter()
            .all(|child| charge_nodes(child, remaining, depth - 1))
}

fn pending(expression: &Expr, variable: &Symbol) -> Expr {
    Expr::apply(
        "Integrate",
        [expression.clone(), Expr::symbol(variable.name())],
    )
}

/// Integrates using only the offline-compiled MIT RUBI rules.
///
/// The optional verification modes and work limits are the same as for
/// [`crate::integrate`]. A rule with unsupported host operations cannot apply.
pub fn integrate_rubi_ir(
    integrand: &Expr,
    var: &Symbol,
    options: IntegrateOptions,
) -> IntegrateResult {
    integrate_rubi_with_budget(
        integrand,
        var,
        &options,
        &mut WorkBudget::new(options.limits),
    )
}

/// Integrates a batch using only static RUBI, preserving input order.
pub fn integrate_rubi_ir_batch(
    items: &[(&Expr, &Symbol)],
    options: &IntegrateOptions,
) -> Vec<IntegrateResult> {
    let evaluate =
        |&(input, variable): &(&Expr, &Symbol)| integrate_rubi_ir(input, variable, *options);
    if items.len() >= options.parallel_threshold() {
        items.par_iter().map(evaluate).collect()
    } else {
        items.iter().map(evaluate).collect()
    }
}

/// The number of active MIT RUBI rules represented in the compiled static table.
pub const fn rubi_ir_rule_count() -> usize {
    rule_count()
}

fn integrate_rubi_with_budget(
    expression: &Expr,
    variable: &Symbol,
    options: &IntegrateOptions,
    budget: &mut WorkBudget,
) -> IntegrateResult {
    let mut run = RubiRun {
        tree: &DECISION_TREE,
        budget,
        active: Vec::new(),
        trace: options.trace.then(IntegrationTrace::default),
    };
    let (result, stop) = run.solve(expression, variable);
    IntegrateResult::finish(expression, variable, options, result, stop, run.trace)
}

struct RubiRun<'a> {
    tree: &'static RubiDecisionTree,
    budget: &'a mut WorkBudget,
    active: Vec<ActiveIntegral>,
    trace: Option<IntegrationTrace>,
}

struct ActiveIntegral {
    expression: Expr,
    variable: Symbol,
    rhs: Option<Executing>,
    partial: Option<Partial>,
    stalled: Option<IntegrateStop>,
}

#[derive(Default)]
struct Executing {
    first_stop: Option<IntegrateStop>,
}

struct Partial {
    expression: Expr,
    stop: IntegrateStop,
    steps: Vec<IntegrationStep>,
}

impl RubiRun<'_> {
    fn solve(&mut self, input: &Expr, variable: &Symbol) -> (Attempt, Option<IntegrateStop>) {
        if let Some(reason) = self.budget.enter(input, self.active.len()) {
            return unfinished(input, variable, reason);
        }
        let expression = unchecked(input);
        if let Some((constant, dependent)) = split_constant_factors(&expression, variable) {
            let (attempt, stop) = self.solve(&dependent, variable);
            let scaled = unchecked(&Expr::mul([constant, attempt.expression]));
            return (
                Attempt {
                    expression: scaled,
                    changed: attempt.changed,
                },
                stop,
            );
        }
        if self
            .active
            .iter()
            .any(|frame| frame.variable == *variable && frame.expression == expression)
        {
            return unfinished(&expression, variable, IntegrateStop::Cycle);
        }
        self.active.push(ActiveIntegral {
            expression: expression.clone(),
            variable: variable.clone(),
            rhs: None,
            partial: None,
            stalled: None,
        });
        // The Rust matcher budgets each rule; static dispatch budgets the entire posting list.
        let defaults = symrs_core::MatchLimits {
            max_states: 100_000,
            ..Default::default()
        };
        let limits = RewriteLimits::new(self.budget.match_limits(defaults), 100_000, 128);
        let result = rewrite_with(self.tree, &expression, variable, self, limits);
        let frame = self.active.pop().expect("integral being dispatched");
        if let Ok(Some((_, value))) = result {
            return (Attempt::rewritten(value), None);
        }
        if let Some(partial) = frame.partial {
            if let Some(trace) = &mut self.trace {
                trace.append(partial.steps);
            }
            return (Attempt::rewritten(partial.expression), Some(partial.stop));
        }
        let stop = match result {
            Ok(_) => frame.stalled.unwrap_or(IntegrateStop::NoRule),
            Err(RewriteError::SubjectComplexity) => IntegrateStop::NodeLimit,
            Err(RewriteError::Evaluation("depth")) => IntegrateStop::DepthLimit,
            Err(RewriteError::Evaluation(_)) => IntegrateStop::StepLimit,
            Err(RewriteError::Match(MatchError::ResourceLimit { .. })) => IntegrateStop::MatchLimit,
            Err(RewriteError::Match(MatchError::UnsupportedPattern(_))) => {
                unreachable!("the typed RUBI matcher has no unsupported pattern nodes")
            }
        };
        unfinished(&expression, variable, stop)
    }

    fn recurse(&mut self, integrand: &Expr, variable: &Symbol, show: bool) -> Option<Expr> {
        let applying = self.frame().rhs.is_some();
        let show = applying && show;
        let hidden = if show { None } else { self.trace.take() };
        let (attempt, stop) = self.solve(integrand, variable);
        if !show {
            self.trace = hidden;
        }
        if let Some(stop) = stop {
            let rhs = self.frame().rhs.as_mut()?;
            rhs.first_stop.get_or_insert(stop);
        }
        Some(attempt.expression)
    }

    fn frame(&mut self) -> &mut ActiveIntegral {
        self.active.last_mut().expect("integral being dispatched")
    }
}

impl RubiHost for RubiRun<'_> {
    fn eval_builtin(&self, id: BuiltinId, args: &[Expr], var: &Symbol) -> Option<Expr> {
        RuntimeHost.eval_builtin(id, args, var)
    }

    fn eval_pred(&self, id: PredId, args: &[Expr], var: &Symbol) -> bool {
        RuntimeHost.eval_pred(id, args, var)
    }

    fn try_eval_pred(&self, id: PredId, args: &[Expr], var: &Symbol) -> Option<bool> {
        RuntimeHost.try_eval_pred(id, args, var)
    }

    fn recurse_integrate(&mut self, integrand: &Expr, var: &Symbol) -> Option<Expr> {
        self.recurse(integrand, var, true)
    }

    fn recurse_integrate_hidden(&mut self, integrand: &Expr, var: &Symbol) -> Option<Expr> {
        self.recurse(integrand, var, false)
    }

    fn integrate_sum(&mut self, args: &[Expr], _: &Symbol) -> Option<Expr> {
        int_sum(args, |input, variable| self.recurse(input, variable, true))
    }
}

impl Execution for RubiRun<'_> {
    fn execute_rhs(
        &mut self,
        matched: RuleMatch<'_>,
        evaluate: impl FnOnce(&mut Self) -> Option<Expr>,
    ) -> Option<Expr> {
        if !self.budget.reserve_step() {
            self.frame().stalled.get_or_insert(IntegrateStop::StepLimit);
            return None;
        }
        let mark = self.trace.as_ref().map_or(0, IntegrationTrace::len);
        self.frame().rhs = Some(Executing::default());
        let value = evaluate(self);
        let rhs = self.frame().rhs.take().expect("candidate being evaluated");
        let value = value.filter(|value| {
            if self.budget.charge(value) {
                true
            } else {
                self.frame().stalled.get_or_insert(IntegrateStop::NodeLimit);
                false
            }
        });
        let value = value.map(|value| unchecked(&value));
        if let Some(value) = &value {
            let depth = self.active.len() - 1;
            if let Some(trace) = &mut self.trace {
                trace.insert(
                    mark,
                    IntegrationStep::new(
                        (matched.rule.id, 0),
                        depth,
                        matched.trace_bindings(),
                        matched.input.clone(),
                        value.clone(),
                    ),
                );
            }
        }
        if rhs.first_stop.is_none() && value.is_some() {
            return value;
        }
        let steps = self
            .trace
            .as_mut()
            .map_or_else(Vec::new, |trace| trace.drain_from(mark));
        if let Some(stop) = rhs.first_stop {
            let frame = self.frame();
            frame.stalled.get_or_insert(stop);
            if frame.partial.is_none()
                && let Some(value) = value
                && value != pending(matched.input, matched.variable)
                && contains_integral(&value)
            {
                frame.partial = Some(Partial {
                    expression: value,
                    stop,
                    steps,
                });
                return None;
            }
        }
        self.budget.release_step();
        None
    }
}

fn unchecked(expression: &Expr) -> Expr {
    algebraic(expression).expect("zero-pass algebraic projection does not rebuild expressions")
}

fn unfinished(
    input: &Expr,
    variable: &Symbol,
    stop: IntegrateStop,
) -> (Attempt, Option<IntegrateStop>) {
    (
        Attempt {
            expression: pending(input, variable),
            changed: false,
        },
        Some(stop),
    )
}

fn contains_integral(expression: &Expr) -> bool {
    matches!(expression.view(), ExprView::Function { function, .. } if function.name() == "Integrate")
        || expression.children().iter().any(contains_integral)
}

fn split_constant_factors(expression: &Expr, variable: &Symbol) -> Option<(Expr, Expr)> {
    let symrs_core::ExprView::Mul(factors) = expression.view() else {
        return None;
    };
    let (constant, dependent): (Vec<_>, Vec<_>) = factors
        .iter()
        .cloned()
        .partition(|factor| !factor.contains_symbol(variable));
    if constant.is_empty() || dependent.is_empty() {
        return None;
    }
    let constant_expr = Expr::mul(constant);
    if constant_expr == Expr::integer(1) || constant_expr == Expr::integer(-1) {
        return None;
    }
    Some((constant_expr, Expr::mul(dependent)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rubi_ir::{
        dispatch::{HEAD_BUCKETS, SHAPE_COUNT},
        ir::{
            CompiledRubiRule, DispatchKey, ExponentClass, Op, PatNode, RubiRuleTable, Shape, Span,
        },
    };
    use crate::{IntegrateLimits, IntegrateOutcome};

    const fn rule(id: &'static str, root: u32, rhs: u32) -> CompiledRubiRule {
        CompiledRubiRule {
            id,
            chapter: 1,
            section: "test",
            order: rhs,
            key: DispatchKey::new(Shape::Call, ExponentClass::Any, 0),
            pat_root: root,
            guard: None,
            rhs,
        }
    }

    const ARG: Span = Span::new(0, 1);
    static TABLE: RubiRuleTable = RubiRuleTable::new(
        &[
            rule("parent", 1, 0),
            rule("child", 2, 1),
            rule("cycle", 3, 2),
            rule("hidden", 4, 3),
            rule("rollback", 5, 4),
            rule("accepted", 5, 5),
        ],
        &[
            PatNode::IntegrationVar,
            PatNode::Call("parent", ARG),
            PatNode::Call("child", ARG),
            PatNode::Call("cycle", ARG),
            PatNode::Call("hidden", ARG),
            PatNode::Call("rollback", ARG),
        ],
        &[0],
        &[
            Span::new(0, 6),
            Span::new(6, 1),
            Span::new(7, 4),
            Span::new(11, 4),
            Span::new(15, 5),
            Span::new(20, 1),
        ],
        &[
            Op::PushVar,
            Op::Call("child", 1),
            Op::PushVar,
            Op::RecurseInt,
            Op::PushInt(1),
            Op::Add(2),
            Op::PushVar,
            Op::PushVar,
            Op::Call("cycle", 1),
            Op::PushVar,
            Op::RecurseInt,
            Op::PushVar,
            Op::Call("child", 1),
            Op::PushVar,
            Op::Builtin(BuiltinId::new("IntHide"), 2),
            Op::PushVar,
            Op::Call("child", 1),
            Op::PushVar,
            Op::RecurseInt,
            Op::Builtin(BuiltinId::new("UnsupportedTestBuiltin"), 1),
            Op::PushInt(42),
        ],
    );

    static BUCKETS: [Span; SHAPE_COUNT * HEAD_BUCKETS] = {
        let mut spans = [Span::new(0, 0); SHAPE_COUNT * HEAD_BUCKETS];
        let mut row = 0;
        while row < SHAPE_COUNT {
            spans[row * HEAD_BUCKETS] = Span::new(0, 6);
            row += 1;
        }
        spans
    };

    static TREE: RubiDecisionTree =
        RubiDecisionTree::new(&TABLE, &[], &BUCKETS, &[0, 1, 2, 3, 4, 5]);
    fn integrate_fixture(head: &str, limits: IntegrateLimits) -> IntegrateResult {
        let input = Expr::apply(head, [Expr::symbol("x")]);
        let variable = Symbol::new("x");
        let options = IntegrateOptions::default()
            .with_limits(limits)
            .with_trace(true);
        let mut budget = WorkBudget::new(limits);
        let mut run = RubiRun {
            tree: &TREE,
            budget: &mut budget,
            active: Vec::new(),
            trace: Some(IntegrationTrace::default()),
        };
        let (result, stop) = run.solve(&input, &variable);
        IntegrateResult::finish(&input, &variable, &options, result, stop, run.trace)
    }

    fn trace_ids(result: &IntegrateResult) -> Vec<(&'static str, usize)> {
        result
            .trace()
            .unwrap()
            .steps()
            .map(|step| (step.rule_id(), step.depth()))
            .collect()
    }

    #[test]
    fn recursive_trace_records_parent_first_and_hides_int_hide_children() {
        let visible = integrate_fixture("parent", IntegrateLimits::default());
        assert_eq!(
            visible.outcome(),
            &IntegrateOutcome::Solved(Expr::add([Expr::symbol("x"), Expr::integer(1)])),
        );
        assert_eq!(trace_ids(&visible), [("parent", 0), ("child", 1)]);

        let hidden = integrate_fixture("hidden", IntegrateLimits::default());
        assert_eq!(
            hidden.outcome(),
            &IntegrateOutcome::Solved(Expr::symbol("x"))
        );
        assert_eq!(trace_ids(&hidden), [("hidden", 0)]);
    }

    #[test]
    fn rejected_candidates_discard_speculative_recursive_trace() {
        let result = integrate_fixture("rollback", IntegrateLimits::new(3, 200, 2));
        assert_eq!(
            result.outcome(),
            &IntegrateOutcome::Solved(Expr::integer(42))
        );
        assert_eq!(trace_ids(&result), [("accepted", 0)]);
        assert_eq!(result.stop(), None);
    }

    #[test]
    fn pending_subproblem_carries_the_first_stop_and_consumes_shared_limits() {
        for (limits, stop) in [
            (IntegrateLimits::new(0, 200, 10), IntegrateStop::DepthLimit),
            (IntegrateLimits::new(3, 200, 1), IntegrateStop::StepLimit),
        ] {
            let result = integrate_fixture("parent", limits);
            let x = Expr::symbol("x");
            let request = Expr::apply("Integrate", [Expr::apply("child", [x.clone()]), x]);
            assert_eq!(
                result.outcome(),
                &IntegrateOutcome::Partial(Expr::add([request, Expr::integer(1)])),
            );
            assert_eq!(result.stop(), Some(stop));
            assert_eq!(trace_ids(&result), [("parent", 0)]);
        }
    }

    #[test]
    fn recurrence_to_active_integrand_stops_without_a_noop_partial() {
        let result = integrate_fixture("cycle", IntegrateLimits::default());
        assert_eq!(result.outcome(), &IntegrateOutcome::Unsolved);
        assert_eq!(result.stop(), Some(IntegrateStop::Cycle));
        assert!(trace_ids(&result).is_empty());
    }

    #[test]
    fn default_integration_prefers_legacy_and_finishes_residual_with_static_rules() {
        use crate::{RuleSet, VerificationMode, integrate, integrate_batch, integrate_with_rules};
        use symrs::math::parse_mathematica;

        let x = Symbol::new("x");
        let options = IntegrateOptions::default()
            .with_verification(VerificationMode::Both)
            .with_trace(true);
        let integral = |source| parse_mathematica(source).unwrap();
        let plain = integral("x^2");
        let erfc = integral("Erfc[2 + 2*x]");
        let sum = integral("x^2 + Erfc[2 + 2*x]");
        let legacy =
            |input| integrate_with_rules(input, &x, &options, RuleSet::standard()).unwrap();
        assert!(matches!(
            legacy(&erfc).outcome(),
            IntegrateOutcome::Unsolved
        ));
        assert!(matches!(
            legacy(&sum).outcome(),
            IntegrateOutcome::Partial(_)
        ));
        let results = integrate_batch(&[(&plain, &x), (&erfc, &x), (&sum, &x)], &options);
        assert_eq!(results[0].as_ref().unwrap(), &legacy(&plain));
        for (input, result) in [(&erfc, &results[1]), (&sum, &results[2])] {
            let result = result.as_ref().unwrap();
            assert_eq!(&integrate(input, &x, &options).unwrap(), result);
            assert!(
                matches!(result.outcome(), IntegrateOutcome::Solved(_)),
                "{result:?}"
            );
            assert!(result.verification().unwrap().is_verified(), "{result:?}");
            assert!(
                result
                    .trace()
                    .unwrap()
                    .steps()
                    .any(|step| step.rule_id().starts_with("8 Special functions/"))
            );
        }
    }

    #[test]
    fn default_static_dispatch_can_reach_late_miscellaneous_rules() {
        let input = symrs::math::parse_mathematica("(Cos[x]+Sinh[x])/(4+Cosh[x]+Sin[x])").unwrap();
        let options = IntegrateOptions::default()
            .with_verification(crate::VerificationMode::Both)
            .with_trace(true);
        let result = integrate_rubi_ir(&input, &Symbol::new("x"), options);
        assert!(
            matches!(result.outcome(), IntegrateOutcome::Solved(_)),
            "{result:?}"
        );
        assert!(result.verification().unwrap().is_verified(), "{result:?}");
        assert!(result.trace().unwrap().steps().any(|step| {
            step.rule_id()
                .starts_with("9 Miscellaneous/9.3 Miscellaneous integration rules.m:")
        }));
    }

    #[test]
    fn polynomial_exponential_sine_primitive_verifies_after_expansion() {
        let variable = Symbol::new("x");
        let x = Expr::symbol("x");
        let integrand = Expr::mul([
            x.clone(),
            Expr::apply("exp", [x.clone()]),
            Expr::apply("sin", [x.clone()]),
        ]);
        let result = crate::integrate(
            &integrand,
            &variable,
            &IntegrateOptions::default().with_verification(crate::VerificationMode::Both),
        )
        .unwrap();
        assert!(result.verification().unwrap().is_verified(), "{result:?}");
        let IntegrateOutcome::Solved(primitive) = result.outcome() else {
            panic!("expected a primitive, got {result:?}");
        };
        assert_polynomial_residual_zero(primitive, &integrand, &variable);
    }

    #[test]
    fn factored_quartic_returns_parameter_form_elliptic_integral() {
        let variable = Symbol::new("x");
        let x = Expr::symbol("x");
        let first = Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), Expr::pow(x.clone(), 2).unwrap()]),
        ]);
        let second = Expr::add([
            Expr::integer(1),
            Expr::mul([
                Expr::rational(-1, 4).unwrap(),
                Expr::pow(x.clone(), 2).unwrap(),
            ]),
        ]);
        let integrand = Expr::pow_rational(
            Expr::mul([first, second]),
            num_rational::BigRational::new((-1).into(), 2.into()),
        )
        .unwrap();
        let result = crate::integrate(&integrand, &variable, &IntegrateOptions::default()).unwrap();
        let IntegrateOutcome::Solved(primitive) = result.outcome() else {
            panic!("expected an elliptic primitive, got {result:?}");
        };
        let expected = symrs::math::rubi_function(
            "EllipticF",
            vec![Expr::apply("ArcSin", [x]), Expr::rational(1, 4).unwrap()],
        )
        .unwrap();
        assert_eq!(
            primitive.without_conditions(),
            expected.without_conditions()
        );
    }

    #[test]
    fn reciprocal_cubic_binomial_uses_chebyshev_zero_order_substitution() {
        let variable = Symbol::new("x");
        let x = Expr::symbol("x");
        let binomial = Expr::add([Expr::integer(1), Expr::pow(x.clone(), 3).unwrap()]);
        let root = Expr::pow_rational(binomial, num_rational::BigRational::new(1.into(), 3.into()))
            .unwrap();
        let integrand = Expr::pow(Expr::mul([x, root]), -1).unwrap();
        let result = crate::integrate(
            &integrand,
            &variable,
            &IntegrateOptions::default()
                .with_verification(crate::VerificationMode::Both)
                .with_trace(true),
        )
        .unwrap();
        assert!(
            matches!(result.outcome(), IntegrateOutcome::Solved(_)),
            "{result:?}"
        );
        assert!(result.verification().unwrap().is_verified(), "{result:?}");
        assert!(
            result
                .trace()
                .unwrap()
                .steps()
                .any(|step| step.rule_id() == "binomial-chebyshev-zero-order"),
            "{result:?}"
        );
    }

    #[test]
    fn static_rubi_euler_exponential_trig_is_verified() {
        let variable = Symbol::new("x");
        let x = Expr::symbol("x");
        let integrand = Expr::mul([Expr::apply("exp", [x.clone()]), Expr::apply("sin", [x])]);
        let result = integrate_rubi_ir(
            &integrand,
            &variable,
            IntegrateOptions::default().with_verification(crate::VerificationMode::Both),
        );
        assert!(result.verification().unwrap().is_verified(), "{result:?}");
        let IntegrateOutcome::Solved(primitive) = result.outcome() else {
            panic!("expected a primitive, got {result:?}");
        };
        assert_polynomial_residual_zero(primitive, &integrand, &variable);
    }

    #[test]
    fn quadratic_exponential_derivative_collapses_to_elementary_primitive() {
        let variable = Symbol::new("x");
        let x = Expr::symbol("x");
        let exponential = Expr::apply("exp", [Expr::pow(x.clone(), 2).unwrap()]);
        let integrand = Expr::mul([
            Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(2), Expr::pow(x.clone(), 2).unwrap()]),
            ]),
            exponential.clone(),
        ]);
        let result = crate::integrate(&integrand, &variable, &IntegrateOptions::default()).unwrap();
        assert_eq!(
            result.outcome(),
            &IntegrateOutcome::Solved(Expr::mul([x, exponential]))
        );
    }

    fn assert_polynomial_residual_zero(primitive: &Expr, integrand: &Expr, variable: &Symbol) {
        use symrs::ExprExt;
        let derivative = symrs::math::differentiate(primitive, variable).unwrap();
        let residual = Expr::add([
            derivative.without_conditions(),
            Expr::mul([Expr::integer(-1), integrand.clone()]),
        ]);
        let expanded = residual.expand().unwrap_or(residual);
        assert!(
            symrs::math::simplify_full(&expanded, None).is_zero(),
            "residual {expanded}"
        );
    }
}
