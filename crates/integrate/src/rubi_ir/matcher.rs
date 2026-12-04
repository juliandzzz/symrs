use std::borrow::Cow;
use std::cell::Cell;

use num_traits::{One, ToPrimitive};
use symrs_core::{
    ExactConstant, Expr, ExprView, Symbol,
    pattern::{MatchError, MatchLimits},
};

use super::ir::{
    Bindings, BlankKind, DefaultOp, ExprId, PatId, PatNode, PredId, RubiRuleTable, SlotId, Span,
    canonical_head,
};

#[cfg(test)]
#[path = "matcher_tests.rs"]
mod tests;

pub(super) trait MatchContext<R> {
    fn pattern_test(&mut self, pred: PredId, value: &Expr, bindings: &Bindings) -> bool;
    fn condition(&mut self, guard: ExprId, bindings: &Bindings, depth: usize) -> bool;
    fn evaluate_expr(&mut self, id: ExprId, bindings: &Bindings, depth: usize) -> Option<Expr>;
    fn accept(&mut self, bindings: &Bindings, depth: usize) -> Option<R>;
}

const MAX_SEARCH_DEPTH: usize = 256;

pub(super) struct MatchStart {
    pub(super) pattern: PatId,
    pub(super) depth: usize,
}

pub(super) struct MatchBudget {
    limits: MatchLimits,
    used: Cell<usize>,
    exhausted: Cell<Option<(&'static str, usize)>>,
}

impl MatchBudget {
    pub(super) fn new(limits: MatchLimits) -> Self {
        Self {
            limits: MatchLimits {
                max_depth: limits.max_depth.min(MAX_SEARCH_DEPTH),
                ..limits
            },
            used: Cell::new(0),
            exhausted: Cell::new(None),
        }
    }

    pub(super) fn search<R>(
        &self,
        table: &RubiRuleTable,
        start: MatchStart,
        expression: &Expr,
        var: &Symbol,
        bindings: Bindings,
        context: &mut impl MatchContext<R>,
    ) -> Result<Option<R>, MatchError> {
        let mut search = Search {
            table,
            var,
            budget: self,
            bindings,
            conditions: Vec::new(),
            context,
        };
        let result = search.pattern(
            start.pattern,
            Some(expression),
            start.depth,
            &mut |search, _, depth| search.complete(depth),
        )?;
        if let Some(error) = self.error() {
            return Err(error);
        }
        Ok(result)
    }

    pub(super) fn error(&self) -> Option<MatchError> {
        let (resource, limit) = self.exhausted.get()?;
        Some(MatchError::ResourceLimit { resource, limit })
    }

    fn tick(&self, depth: usize) -> Result<(), MatchError> {
        if let Some(error) = self.error() {
            return Err(error);
        }
        let used = self.used.get();
        let exhausted = if depth > self.limits.max_depth {
            Some(("depth", self.limits.max_depth))
        } else if used == self.limits.max_states {
            Some(("states", self.limits.max_states))
        } else {
            None
        };
        if let Some((resource, limit)) = exhausted {
            self.exhausted.set(exhausted);
            return Err(MatchError::ResourceLimit { resource, limit });
        }
        self.used.set(used + 1);
        Ok(())
    }
}

struct Search<'a, R> {
    table: &'a RubiRuleTable,
    var: &'a Symbol,
    budget: &'a MatchBudget,
    bindings: Bindings,
    conditions: Vec<ExprId>,
    context: &'a mut dyn MatchContext<R>,
}

// A continuation includes every later slot and guard, so rejecting it returns to
// the current choice point without committing that branch’s captures.
type Step<R> = Result<Option<R>, MatchError>;
type OnValue<'a, 'k, R> = dyn FnMut(&mut Search<'a, R>, &Expr, usize) -> Step<R> + 'k;
type OnArgs<'a, 'k, R> = dyn FnMut(&mut Search<'a, R>, usize) -> Step<R> + 'k;

impl<'a, R> Search<'a, R> {
    fn pattern(
        &mut self,
        id: PatId,
        subject: Option<&Expr>,
        depth: usize,
        next: &mut OnValue<'a, '_, R>,
    ) -> Step<R> {
        self.budget.tick(depth)?;
        let depth = depth + 1;
        match self.table.pattern(id) {
            PatNode::Var(slot) => self.capture(subject, Some(slot), depth, next),
            PatNode::Blank(slot, kind) => {
                let value = subject.filter(|value| matches_kind(kind, value));
                self.capture(value, slot, depth, next)
            }
            PatNode::IntegrationVar => {
                let value = subject.filter(|value| value.as_symbol() == Some(self.var));
                self.capture(value, None, depth, next)
            }
            PatNode::OptVar { slot, default_op } => {
                let value = self.with_default(subject, default_op, depth);
                self.capture(value.as_deref(), Some(slot), depth, next)
            }
            PatNode::Optional(child, default_op) => {
                let value = self.with_default(subject, default_op, depth);
                if let Some(value) = value.as_deref() {
                    self.pattern(child, Some(value), depth, next)
                } else {
                    Ok(None)
                }
            }
            PatNode::Int(n) => {
                let value = subject.filter(|value| {
                    value
                        .as_rational()
                        .is_some_and(|q| q.is_integer() && q.numer().to_i64() == Some(n))
                });
                self.capture(value, None, depth, next)
            }
            PatNode::Rat(n, d) => {
                let value = subject.filter(|value| {
                    value
                        .as_rational()
                        .is_some_and(|q| d != 0 && q.numer() * d == q.denom() * n)
                });
                self.capture(value, None, depth, next)
            }
            PatNode::Sym(name) => {
                let value = subject.filter(|value| matches_symbol(name, value));
                self.capture(value, None, depth, next)
            }
            PatNode::Add(span) => self.ac(AcHead::Add, span, subject, depth, next),
            PatNode::Value(id) => {
                let value = subject.filter(|value| {
                    let expected = self.context.evaluate_expr(id, &self.bindings, depth);
                    expected.as_ref() == Some(*value)
                });
                self.capture(value, None, depth, next)
            }
            PatNode::Mul(span) => self.ac(AcHead::Mul, span, subject, depth, next),
            PatNode::Pow(base, exponent) => self.power([base, exponent], subject, depth, next),
            PatNode::Call(head, span) => self.call(head, span, subject, depth, next),
            PatNode::CallSlot(slot, span) => self.call_slot(slot, span, subject, depth, next),
            PatNode::Alternatives(choices) => {
                for &child in self.table.children(choices) {
                    if let Some(result) = self.pattern(child, subject, depth, next)? {
                        return Ok(Some(result));
                    }
                }
                Ok(None)
            }
            PatNode::PatternTest(child, pred) => {
                self.pattern(child, subject, depth, &mut |search, value, depth| {
                    search.budget.tick(depth)?;
                    if search.context.pattern_test(pred, value, &search.bindings) {
                        next(search, value, depth + 1)
                    } else {
                        Ok(None)
                    }
                })
            }
            PatNode::Condition(child, guard) => {
                self.pattern(child, subject, depth, &mut |search, value, depth| {
                    search.conditions.push(guard);
                    let result = next(search, value, depth);
                    search.conditions.pop();
                    result
                })
            }
            PatNode::Capture(slot, child) => {
                self.pattern(child, subject, depth, &mut |search, value, depth| {
                    search.capture(Some(value), Some(slot), depth, next)
                })
            }
        }
    }

    fn complete(&mut self, depth: usize) -> Step<R> {
        for index in 0..self.conditions.len() {
            self.budget.tick(depth)?;
            let valid = self
                .context
                .condition(self.conditions[index], &self.bindings, depth);
            if !valid {
                return Ok(None);
            }
        }
        self.budget.tick(depth)?;
        Ok(self.context.accept(&self.bindings, depth))
    }

    fn capture(
        &mut self,
        value: Option<&Expr>,
        slot: Option<SlotId>,
        depth: usize,
        next: &mut OnValue<'a, '_, R>,
    ) -> Step<R> {
        let Some(value) = value else { return Ok(None) };
        let Some(slot) = slot else {
            return next(self, value, depth);
        };
        if let Some(bound) = self.bindings.get(slot) {
            return if bound == value {
                next(self, value, depth)
            } else {
                Ok(None)
            };
        }
        self.bindings.replace(slot, Some(value.clone()));
        let result = next(self, value, depth);
        self.bindings.replace(slot, None);
        result
    }

    fn with_default<'v>(
        &mut self,
        value: Option<&'v Expr>,
        op: DefaultOp,
        depth: usize,
    ) -> Option<Cow<'v, Expr>> {
        if let Some(value) = value {
            return Some(Cow::Borrowed(value));
        }
        let value = match op {
            DefaultOp::Add => Expr::integer(0),
            DefaultOp::Mul | DefaultOp::Pow => Expr::integer(1),
            DefaultOp::Explicit(id) => self.context.evaluate_expr(id, &self.bindings, depth)?,
        };
        Some(Cow::Owned(value))
    }

    fn power(
        &mut self,
        patterns: [PatId; 2],
        subject: Option<&Expr>,
        depth: usize,
        next: &mut OnValue<'a, '_, R>,
    ) -> Step<R> {
        let Some(value) = subject else {
            return Ok(None);
        };
        let [base, exponent] = patterns;
        if let Some([actual_base, actual_exponent]) = power_parts(value)
            && let Some(result) =
                self.pattern(base, Some(&actual_base), depth, &mut |search, _, depth| {
                    search.pattern(
                        exponent,
                        Some(&actual_exponent),
                        depth,
                        &mut |search, _, depth| next(search, value, depth),
                    )
                })?
        {
            return Ok(Some(result));
        }
        if necessarily_present(self.table, exponent) {
            return Ok(None);
        }
        self.pattern(base, Some(value), depth, &mut |search, _, depth| {
            search.pattern(exponent, None, depth, &mut |search, default, depth| {
                if default.as_rational().is_some_and(One::is_one) {
                    next(search, value, depth)
                } else {
                    Ok(None)
                }
            })
        })
    }

    fn call(
        &mut self,
        head: &str,
        span: Span,
        subject: Option<&Expr>,
        depth: usize,
        next: &mut OnValue<'a, '_, R>,
    ) -> Step<R> {
        let Some(value) = subject else {
            return Ok(None);
        };
        let patterns = self.table.children(span);
        let head = canonical_head(head);
        match value.view() {
            ExprView::Function { function, args } if canonical_head(function.name()) == head => {
                self.ordered(patterns, args, depth, &mut |search, depth| {
                    next(search, value, depth)
                })
            }
            _ if head == canonical_head("exp") => {
                let Some(exponent) = exponential_argument(value) else {
                    return Ok(None);
                };
                self.ordered(
                    patterns,
                    std::slice::from_ref(exponent.as_ref()),
                    depth,
                    &mut |search, depth| next(search, value, depth),
                )
            }
            _ => Ok(None),
        }
    }

    fn call_slot(
        &mut self,
        slot: SlotId,
        span: Span,
        subject: Option<&Expr>,
        depth: usize,
        next: &mut OnValue<'a, '_, R>,
    ) -> Step<R> {
        let Some(value) = subject else {
            return Ok(None);
        };
        let ExprView::Function { function, args } = value.view() else {
            return Ok(None);
        };
        let head = Expr::symbol(canonical_head(function.name()));
        let patterns = self.table.children(span);
        self.capture(Some(&head), Some(slot), depth, &mut |search, _, depth| {
            search.ordered(patterns, args, depth, &mut |search, depth| {
                next(search, value, depth)
            })
        })
    }

    fn ordered(
        &mut self,
        patterns: &[PatId],
        subjects: &[Expr],
        depth: usize,
        next: &mut OnArgs<'a, '_, R>,
    ) -> Step<R> {
        self.budget.tick(depth)?;
        if subjects.len() > patterns.len() {
            return Ok(None);
        }
        let Some((&pattern, tail)) = patterns.split_first() else {
            return next(self, depth);
        };
        if let Some((head, rest)) = subjects.split_first()
            && let Some(result) =
                self.pattern(pattern, Some(head), depth + 1, &mut |search, _, depth| {
                    search.ordered(tail, rest, depth, next)
                })?
        {
            return Ok(Some(result));
        }
        if subjects.len() <= tail.len() {
            return self.pattern(pattern, None, depth + 1, &mut |search, _, depth| {
                search.ordered(tail, subjects, depth, next)
            });
        }
        Ok(None)
    }

    fn ac(
        &mut self,
        head: AcHead,
        span: Span,
        subject: Option<&Expr>,
        depth: usize,
        next: &mut OnValue<'a, '_, R>,
    ) -> Step<R> {
        let Some(value) = subject else {
            return Ok(None);
        };
        let args = AcArgs {
            head,
            patterns: self.table.children(span),
            subjects: match (head, value.view()) {
                (AcHead::Add, ExprView::Add(terms)) | (AcHead::Mul, ExprView::Mul(terms)) => terms,
                _ => std::slice::from_ref(value),
            },
        };
        self.ac_arguments(args, depth, &mut |search, depth| next(search, value, depth))
    }

    fn ac_arguments(
        &mut self,
        args: AcArgs<'_>,
        depth: usize,
        next: &mut OnArgs<'a, '_, R>,
    ) -> Step<R> {
        self.budget.tick(depth)?;
        let Some((&pattern, tail)) = args.patterns.split_first() else {
            return if args.subjects.is_empty() {
                next(self, depth)
            } else {
                Ok(None)
            };
        };
        let required = tail
            .iter()
            .filter(|&&id| necessarily_present(self.table, id))
            .count();
        let may_omit = !necessarily_present(self.table, pattern);
        let width = args.subjects.len();
        if width < required + usize::from(!may_omit) {
            return Ok(None);
        }
        let first = if tail.is_empty() { width.max(1) } else { 1 };
        let last = if accepts_subgroup(self.table, pattern, args.head) {
            width
        } else {
            1
        };
        for size in first..=last.min(width - required) {
            let mut selected: Vec<_> = (0..size).collect();
            loop {
                self.budget.tick(depth)?;
                if size != 1 || self.accepts_singleton(pattern, &args.subjects[selected[0]]) {
                    let value = if size == 1 {
                        Cow::Borrowed(&args.subjects[selected[0]])
                    } else {
                        Cow::Owned(
                            args.head
                                .combine(selected.iter().map(|&i| args.subjects[i].clone())),
                        )
                    };
                    let mut remaining = None;
                    let matched =
                        self.pattern(pattern, Some(&value), depth + 1, &mut |search, _, depth| {
                            let rest = remaining.get_or_insert_with(|| {
                                remaining_subjects(args.subjects, &selected)
                            });
                            search.ac_arguments(
                                AcArgs {
                                    patterns: tail,
                                    subjects: rest,
                                    ..args
                                },
                                depth,
                                next,
                            )
                        })?;
                    if matched.is_some() {
                        return Ok(matched);
                    }
                }
                if !advance_selection(&mut selected, width) {
                    break;
                }
            }
        }
        if (width == 0 || !tail.is_empty()) && may_omit {
            return self.pattern(pattern, None, depth + 1, &mut |search, _, depth| {
                search.ac_arguments(
                    AcArgs {
                        patterns: tail,
                        ..args
                    },
                    depth,
                    next,
                )
            });
        }
        Ok(None)
    }

    // A selected operand must reach a compatible structural head before any
    // captures, defaults, or guards can make this branch succeed.
    fn accepts_singleton(&self, mut id: PatId, mut value: &Expr) -> bool {
        loop {
            match self.table.pattern(id) {
                PatNode::IntegrationVar => return value.as_symbol() == Some(self.var),
                PatNode::Blank(_, kind) => return matches_kind(kind, value),
                PatNode::Int(_) | PatNode::Rat(..) => return value.as_rational().is_some(),
                PatNode::Sym(name) => return matches_symbol(name, value),
                PatNode::Call(head, _) => {
                    let head = canonical_head(head);
                    return head == "exp"
                        || matches!(value.view(), ExprView::Function { function, .. } if canonical_head(function.name()) == head);
                }
                PatNode::CallSlot(..) => return matches!(value.view(), ExprView::Function { .. }),
                PatNode::Pow(base, exponent) => {
                    let required = necessarily_present(self.table, exponent);
                    match value.view() {
                        ExprView::Pow { base: actual, .. }
                        | ExprView::RationalPow { base: actual, .. } => {
                            if !required {
                                return true;
                            }
                            value = actual;
                        }
                        ExprView::Function { function, args }
                            if (symbolic_power_head(function.name()) && args.len() == 2)
                                || (canonical_head(function.name()) == "exp"
                                    && args.len() == 1) =>
                        {
                            return true;
                        }
                        _ if required => return false,
                        _ => {}
                    }
                    id = base;
                }
                PatNode::Add(span) | PatNode::Mul(span) => {
                    if matches!(
                        (self.table.pattern(id), value.view()),
                        (PatNode::Add(_), ExprView::Add(_)) | (PatNode::Mul(_), ExprView::Mul(_))
                    ) {
                        return true;
                    }
                    let mut required = self
                        .table
                        .children(span)
                        .iter()
                        .copied()
                        .filter(|&child| necessarily_present(self.table, child));
                    let Some(child) = required.next() else {
                        return true;
                    };
                    if required.next().is_some() {
                        return false;
                    }
                    id = child;
                }
                PatNode::Optional(child, _)
                | PatNode::Capture(_, child)
                | PatNode::PatternTest(child, _)
                | PatNode::Condition(child, _) => id = child,
                PatNode::Var(_)
                | PatNode::OptVar { .. }
                | PatNode::Value(_)
                | PatNode::Alternatives(_) => return true,
            }
        }
    }
}

#[derive(Clone, Copy)]
struct AcArgs<'a> {
    head: AcHead,
    patterns: &'a [PatId],
    subjects: &'a [Expr],
}

#[derive(Clone, Copy)]
enum AcHead {
    Add,
    Mul,
}

impl AcHead {
    fn combine(self, parts: impl Iterator<Item = Expr>) -> Expr {
        match self {
            Self::Add => Expr::add(parts),
            Self::Mul => Expr::mul(parts),
        }
    }
}

fn matches_symbol(name: &str, value: &Expr) -> bool {
    match ExactConstant::from_name(name) {
        Some(constant) => matches!(
            value.view(),
            ExprView::Function { function, args: [] } if function.name() == constant.name()
        ),
        None => value
            .as_symbol()
            .is_some_and(|symbol| symbol.name() == name),
    }
}

fn matches_kind(kind: BlankKind, value: &Expr) -> bool {
    match kind {
        BlankKind::Any => true,
        BlankKind::Integer => value.as_rational().is_some_and(|q| q.is_integer()),
        BlankKind::Rational => value.as_rational().is_some_and(|q| !q.is_integer()),
        BlankKind::Real => false,
        BlankKind::Symbol => value.as_symbol().is_some(),
        BlankKind::Head(name) => {
            let head = canonical_head(name);
            match value.view() {
                ExprView::Add(_) => head == canonical_head("Plus"),
                ExprView::Mul(_) => head == canonical_head("Times"),
                ExprView::Pow { .. } | ExprView::RationalPow { .. } => {
                    head == canonical_head("Power")
                        || (head == canonical_head("exp") && exponential_argument(value).is_some())
                }
                ExprView::Function { function, args } => {
                    let actual = canonical_head(function.name());
                    actual == head
                        || (head == "Power" && symbolic_power_head(actual) && args.len() == 2)
                        || (head == canonical_head("Power")
                            && actual == canonical_head("exp")
                            && args.len() == 1)
                        || (head == canonical_head("exp") && exponential_argument(value).is_some())
                }
                ExprView::Rational(_) | ExprView::Symbol(_) => false,
            }
        }
    }
}

fn power_parts(value: &Expr) -> Option<[Cow<'_, Expr>; 2]> {
    use Cow::{Borrowed, Owned};
    match value.view() {
        ExprView::Pow { base, exponent } => {
            Some([Borrowed(base), Owned(Expr::integer(exponent.clone()))])
        }
        ExprView::RationalPow { base, exponent } => Some([
            Borrowed(base),
            Owned(Expr::from_normalized_rational(exponent.clone())),
        ]),
        ExprView::Function {
            function,
            args: [base, exponent],
        } if symbolic_power_head(function.name()) => Some([Borrowed(base), Borrowed(exponent)]),
        ExprView::Function {
            function,
            args: [argument],
        } if canonical_head(function.name()) == canonical_head("exp") => Some([
            Owned(Expr::exact_constant(ExactConstant::EulerNumber)),
            Borrowed(argument),
        ]),
        _ => None,
    }
}

fn symbolic_power_head(name: &str) -> bool {
    matches!(name, "Power" | "real_power")
}

fn exponential_argument(value: &Expr) -> Option<Cow<'_, Expr>> {
    let [base, exponent] = power_parts(value)?;
    matches_symbol(ExactConstant::EulerNumber.name(), &base).then_some(exponent)
}

fn necessarily_present(table: &RubiRuleTable, mut id: PatId) -> bool {
    loop {
        match table.pattern(id) {
            PatNode::OptVar { .. } | PatNode::Optional(..) | PatNode::Alternatives(_) => {
                return false;
            }
            PatNode::Capture(_, child)
            | PatNode::PatternTest(child, _)
            | PatNode::Condition(child, _) => id = child,
            _ => return true,
        }
    }
}

// A subgroup of two or more canonical AC operands still has the same AC head.
fn accepts_subgroup(table: &RubiRuleTable, mut id: PatId, head: AcHead) -> bool {
    loop {
        match table.pattern(id) {
            PatNode::Int(_)
            | PatNode::Rat(..)
            | PatNode::Sym(_)
            | PatNode::IntegrationVar
            | PatNode::Call(..)
            | PatNode::CallSlot(..) => return false,
            PatNode::Blank(_, kind) => {
                return match kind {
                    BlankKind::Any => true,
                    BlankKind::Head(name) => {
                        canonical_head(name)
                            == match head {
                                AcHead::Add => "Plus",
                                AcHead::Mul => "Times",
                            }
                    }
                    BlankKind::Integer
                    | BlankKind::Rational
                    | BlankKind::Real
                    | BlankKind::Symbol => false,
                };
            }
            PatNode::Pow(base, exponent) => {
                if necessarily_present(table, exponent) {
                    return false;
                }
                id = base;
            }
            PatNode::Optional(child, _)
            | PatNode::Capture(_, child)
            | PatNode::PatternTest(child, _)
            | PatNode::Condition(child, _) => id = child,
            _ => return true,
        }
    }
}

fn remaining_subjects(subjects: &[Expr], selected: &[usize]) -> Vec<Expr> {
    let mut rest = Vec::with_capacity(subjects.len() - selected.len());
    let mut start = 0;
    for &end in selected {
        rest.extend_from_slice(&subjects[start..end]);
        start = end + 1;
    }
    rest.extend_from_slice(&subjects[start..]);
    rest
}

fn advance_selection(selected: &mut [usize], width: usize) -> bool {
    let offset = width - selected.len();
    let Some(i) = selected
        .iter()
        .enumerate()
        .rposition(|(i, &position)| position < offset + i)
    else {
        return false;
    };
    let start = selected[i] + 1;
    for (delta, position) in selected[i..].iter_mut().enumerate() {
        *position = start + delta;
    }
    true
}
