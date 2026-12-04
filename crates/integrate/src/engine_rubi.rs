use rayon::prelude::*;
use symrs_core::{Expr, ExprView, Symbol, pattern::MatchError};

use super::{
    Attempt, IntegrateOptions, IntegrateResult, IntegrateStop, WorkBudget, algebraic, pending,
};
use crate::rubi_ir::dispatch::RubiDecisionTree;
use crate::rubi_ir::ir::{BuiltinId, PredId, RubiHost};
use crate::rubi_ir::{
    DECISION_TREE, Execution, RewriteError, RewriteLimits, RuleMatch, rewrite_with, rule_count,
};
use crate::rubi_runtime::{RuntimeHost, int_sum};
use crate::{IntegrationStep, IntegrationTrace};

/// Integrates using only the offline-compiled MIT RUBI rules.
///
/// The optional verification modes and work limits are the same as for
/// [`crate::integrate`]. A rule with unsupported host operations cannot apply.
pub fn integrate_rubi_ir(
    integrand: &Expr,
    var: &Symbol,
    options: IntegrateOptions,
) -> IntegrateResult {
    integrate_with_budget(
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

pub(super) fn integrate_with_budget(
    expression: &Expr,
    variable: &Symbol,
    options: &IntegrateOptions,
    budget: &mut WorkBudget,
) -> IntegrateResult {
    let mut run = Run {
        tree: &DECISION_TREE,
        budget,
        active: Vec::new(),
        trace: options.trace.then(IntegrationTrace::default),
    };
    let (result, stop) = run.solve(expression, variable);
    IntegrateResult::finish(expression, variable, options, result, stop, run.trace)
}

struct Run<'a> {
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

impl Run<'_> {
    fn solve(&mut self, input: &Expr, variable: &Symbol) -> (Attempt, Option<IntegrateStop>) {
        if let Some(reason) = self.budget.enter(input, self.active.len()) {
            return unfinished(input, variable, reason);
        }
        let expression = unchecked(input);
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

impl RubiHost for Run<'_> {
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

impl Execution for Run<'_> {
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
        let mut run = Run {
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
}
