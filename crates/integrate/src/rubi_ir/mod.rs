//! Offline-compiled RUBI rules. Nothing in this module parses Wolfram Language.

pub mod dispatch;
pub mod ir;

mod binary;
mod eval;
mod generated;
mod matcher;

use symrs_core::{DomainCondition, Expr, ExprView, MatchError, MatchLimits, Symbol};
use thiserror::Error;

use dispatch::RubiDecisionTree;
use eval::{EvalBudget, RhsResult, evaluate, evaluate_guard, evaluate_rhs};
use ir::{Bindings, CompiledRubiRule, ExprId, PredId, RubiHost, RubiRuleTable};

#[doc(hidden)]
pub use generated::DECISION_TREE as BENCHMARK_DECISION_TREE;
pub(crate) use generated::{DECISION_TREE, rule_count};
use matcher::{MatchContext, MatchStart};

const MAX_SUBJECT_VISITS: usize = 16_384;

/// Cumulative limits for one dispatch. Recursive integration uses the host’s limits.
#[derive(Clone, Copy, Debug)]
pub struct RewriteLimits {
    matching: MatchLimits,
    max_ops: usize,
    max_eval_depth: usize,
}

impl RewriteLimits {
    pub const fn new(matching: MatchLimits, max_ops: usize, max_eval_depth: usize) -> Self {
        Self {
            matching,
            max_ops,
            max_eval_depth,
        }
    }
}

impl Default for RewriteLimits {
    fn default() -> Self {
        Self::new(MatchLimits::default(), 100_000, 128)
    }
}

#[derive(Debug, Error)]
pub enum RewriteError {
    #[error(transparent)]
    Match(#[from] MatchError),
    #[error("RUBI evaluation exceeded the {0} limit")]
    Evaluation(&'static str),
    #[error("RUBI input exceeds the expression depth or tree-visit limit")]
    SubjectComplexity,
}

/// Runs the first executable rule and returns its descriptor and result.
/// Unsupported operations fail closed; exhausting a budget never changes
/// precedence by silently skipping the truncated candidate.
pub fn rewrite_first(
    tree: &RubiDecisionTree,
    integrand: &Expr,
    variable: &Symbol,
    host: &mut (impl RubiHost + ?Sized),
    limits: RewriteLimits,
) -> Result<Option<(&'static CompiledRubiRule, Expr)>, RewriteError> {
    rewrite_with(tree, integrand, variable, &mut PlainHost(host), limits)
}

pub(crate) struct RuleMatch<'a> {
    pub(crate) rule: &'static CompiledRubiRule,
    pub(crate) input: &'a Expr,
    pub(crate) variable: &'a Symbol,
    bindings: &'a Bindings,
}

impl RuleMatch<'_> {
    pub(crate) fn trace_bindings(&self) -> symrs_core::pattern::Bindings {
        self.bindings.trace_bindings()
    }
}

pub(crate) trait Execution: RubiHost {
    fn execute_rhs(
        &mut self,
        matched: RuleMatch<'_>,
        evaluate: impl FnOnce(&mut Self) -> Option<Expr>,
    ) -> Option<Expr>;
}

pub(crate) fn rewrite_with(
    tree: &RubiDecisionTree,
    integrand: &Expr,
    variable: &Symbol,
    host: &mut impl Execution,
    limits: RewriteLimits,
) -> Result<Option<(&'static CompiledRubiRule, Expr)>, RewriteError> {
    let mut subject_visits = MAX_SUBJECT_VISITS;
    if !visit_bounded(integrand, &mut subject_visits, &mut |_| {}) {
        return Err(RewriteError::SubjectComplexity);
    }
    let table = tree.table();
    let budget = EvalBudget::new(
        limits.max_ops,
        limits.max_eval_depth,
        limits.matching,
        integrand,
    );
    for rule in tree.candidates(integrand) {
        let mut context = Attempt {
            table,
            rule,
            variable,
            host,
            input: integrand,
            budget: &budget,
        };
        let result = budget.search(
            table,
            MatchStart {
                pattern: rule.pat_root,
                depth: 0,
            },
            integrand,
            variable,
            Bindings::default(),
            &mut context,
        )?;
        if let Some(result) = result {
            return Ok(match result {
                RhsResult::Applied(expression) => Some((rule, expression)),
                RhsResult::Unintegrable => None,
            });
        }
    }
    Ok(None)
}

fn visit_bounded(expr: &Expr, visits: &mut usize, visit: &mut impl FnMut(&Expr)) -> bool {
    fn search(
        expr: &Expr,
        depth: usize,
        visits: &mut usize,
        visit: &mut impl FnMut(&Expr),
    ) -> bool {
        if depth > 256 || *visits == 0 {
            return false;
        }
        *visits -= 1;
        visit(expr);
        let mut child_fits = |child| search(child, depth + 1, visits, visit);
        let children_fit = match expr.view() {
            ExprView::Rational(_) | ExprView::Symbol(_) => true,
            ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => child_fits(base),
            ExprView::Add(args) | ExprView::Mul(args) | ExprView::Function { args, .. } => {
                args.iter().all(&mut child_fits)
            }
        };
        children_fit
            && expr
                .domain_conditions()
                .iter()
                .all(|condition| match condition {
                    DomainCondition::NonZero(inner) => child_fits(inner),
                    DomainCondition::Predicate { args, .. } => args.iter().all(&mut child_fits),
                })
    }
    search(expr, 0, visits, visit)
}

struct PlainHost<'a, H: ?Sized>(&'a mut H);

impl<H: RubiHost + ?Sized> RubiHost for PlainHost<'_, H> {
    fn eval_builtin(&self, id: ir::BuiltinId, args: &[Expr], var: &Symbol) -> Option<Expr> {
        self.0.eval_builtin(id, args, var)
    }

    fn eval_pred(&self, id: PredId, args: &[Expr], var: &Symbol) -> bool {
        self.0.eval_pred(id, args, var)
    }

    fn try_eval_pred(&self, id: PredId, args: &[Expr], var: &Symbol) -> Option<bool> {
        self.0.try_eval_pred(id, args, var)
    }

    fn recurse_integrate(&mut self, integrand: &Expr, var: &Symbol) -> Option<Expr> {
        self.0.recurse_integrate(integrand, var)
    }

    fn recurse_integrate_hidden(&mut self, integrand: &Expr, var: &Symbol) -> Option<Expr> {
        self.0.recurse_integrate_hidden(integrand, var)
    }

    fn integrate_sum(&mut self, args: &[Expr], var: &Symbol) -> Option<Expr> {
        self.0.integrate_sum(args, var)
    }
}

impl<H: RubiHost + ?Sized> Execution for PlainHost<'_, H> {
    fn execute_rhs(
        &mut self,
        _: RuleMatch<'_>,
        evaluate: impl FnOnce(&mut Self) -> Option<Expr>,
    ) -> Option<Expr> {
        evaluate(self)
    }
}

struct Attempt<'a, H> {
    table: &'a RubiRuleTable,
    rule: &'static CompiledRubiRule,
    variable: &'a Symbol,
    input: &'a Expr,
    host: &'a mut H,
    budget: &'a EvalBudget,
}

impl<H: Execution> MatchContext<RhsResult> for Attempt<'_, H> {
    fn pattern_test(&mut self, pred: PredId, value: &Expr, _: &Bindings) -> bool {
        if self.budget.check().is_err() {
            return false;
        }
        self.host
            .try_eval_pred(pred, std::slice::from_ref(value), self.variable)
            == Some(true)
    }

    fn condition(&mut self, guard: ExprId, bindings: &Bindings, depth: usize) -> bool {
        evaluate_guard(
            self.table,
            guard,
            bindings,
            self.variable,
            self.host,
            self.budget,
            depth,
        ) == Some(true)
    }

    fn evaluate_expr(&mut self, id: ExprId, bindings: &Bindings, depth: usize) -> Option<Expr> {
        evaluate(
            self.table,
            id,
            bindings,
            self.variable,
            self.host,
            self.budget,
            depth,
        )
    }

    fn accept(&mut self, bindings: &Bindings, depth: usize) -> Option<RhsResult> {
        if let Some(guard) = self.rule.guard
            && !self.condition(guard, bindings, depth)
        {
            return None;
        }
        let matched = RuleMatch {
            rule: self.rule,
            input: self.input,
            variable: self.variable,
            bindings,
        };
        let mut terminal = false;
        let output = self.host.execute_rhs(matched, |host| {
            match evaluate_rhs(
                self.table,
                self.rule.rhs,
                bindings,
                self.variable,
                host,
                self.budget,
                depth,
            )? {
                RhsResult::Unintegrable => {
                    terminal = true;
                    None
                }
                RhsResult::Applied(expr) => Some(expr),
            }
        });
        if terminal {
            Some(RhsResult::Unintegrable)
        } else {
            output.map(RhsResult::Applied)
        }
    }
}
