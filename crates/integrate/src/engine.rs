use symrs_core::{
    Expr, ExprError, Symbol,
    pattern::{MatchError, MatchLimits},
};
use thiserror::Error;

use crate::rule::{BoundRules, algebraic};
use crate::{
    IntegrationStep, IntegrationTrace, RuleSet, VerificationMode, VerificationReport, verify,
};

#[path = "engine_rubi.rs"]
mod rubi;

pub use rubi::{integrate_rubi_ir, integrate_rubi_ir_batch, rubi_ir_rule_count};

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
                let verification = verify(
                    expression,
                    &attempt.expression,
                    variable,
                    options.verification,
                );
                (IntegrateOutcome::Solved(attempt.expression), verification)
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
    let fallback = rubi::integrate_with_budget(expression, variable, options, &mut budget);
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
        let expression = algebraic(input)?;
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
