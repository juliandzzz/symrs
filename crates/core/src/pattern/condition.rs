use std::{cmp::Ordering, collections::HashSet, sync::Arc};

use crate::attributes::{SymbolAttribute, SymbolRegistry};
use crate::{AtomKind, Expr, ExprView};

use super::Bindings;
use super::search::Captures;

/// An operand used by a pattern condition comparison.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ConditionValue {
    /// The subject expression of the current condition.
    Subject,
    /// The scalar capture with the given name.
    Binding(String),
    /// A literal expression.
    Literal(Expr),
}

/// Equality is structural; ordered comparisons require exact rational operands.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Comparison {
    /// Structural equality.
    Equal,
    /// Structural inequality.
    NotEqual,
    /// Strictly less than.
    Less,
    /// Less than or equal to.
    LessOrEqual,
    /// Strictly greater than.
    Greater,
    /// Greater than or equal to.
    GreaterOrEqual,
}

/// A thread-safe user-defined predicate over the named bindings of a match.
pub type BindingPredicate = Arc<dyn Fn(&Bindings) -> bool + Send + Sync>;

/// A condition evaluated on a complete structural match.
///
/// Value tests apply to the matched expression, or to a named capture selected
/// by [`Self::on`]. `Length` counts immediate children or sequence elements.
/// The other value tests require individual expressions, except that `Contains`
/// also searches the elements of a sequence.
#[derive(Clone)]
pub enum PatternCondition {
    /// All conditions must hold.
    And(Vec<Self>),
    /// At least one condition must hold.
    Or(Vec<Self>),
    /// The nested condition must not hold.
    Not(Box<Self>),
    /// Tests a condition on a named capture.
    On {
        /// The capture name.
        name: String,
        /// The condition to test on that capture.
        condition: Box<Self>,
    },
    /// Checks the number of children or sequence elements.
    Length {
        /// Inclusive lower bound.
        min: usize,
        /// Inclusive upper bound, or no upper bound.
        max: Option<usize>,
    },
    /// Checks the expression's structural kind.
    AtomKind(AtomKind),
    /// Searches for the given expression in the subject.
    Contains(Expr),
    /// Checks for a tag on the subject's registered name.
    HasTag(String),
    /// Checks for an attribute on the subject's registered name.
    HasAttribute(SymbolAttribute),
    /// Compares two resolved expressions.
    Compare {
        /// The left operand.
        left: ConditionValue,
        /// The comparison to evaluate.
        op: Comparison,
        /// The right operand.
        right: ConditionValue,
    },
    /// Tests the match bindings with a caller-provided predicate.
    Custom(BindingPredicate),
}

impl PatternCondition {
    /// Apply this condition to a named scalar or sequence capture.
    #[must_use]
    pub fn on(self, name: impl Into<String>) -> Self {
        Self::On {
            name: name.into(),
            condition: Box::new(self),
        }
    }

    pub(super) fn accepts(
        &self,
        expression: &Expr,
        captures: &Captures,
        registry: &SymbolRegistry,
    ) -> bool {
        self.test(Value::Expr(expression), captures, registry)
    }

    fn test(&self, subject: Value<'_>, captures: &Captures, registry: &SymbolRegistry) -> bool {
        match self {
            Self::And(terms) => terms
                .iter()
                .all(|cond| cond.test(subject, captures, registry)),
            Self::Or(terms) => terms
                .iter()
                .any(|cond| cond.test(subject, captures, registry)),
            Self::Not(cond) => !cond.test(subject, captures, registry),
            Self::On { name, condition } => Value::binding(captures, name)
                .is_some_and(|value| condition.test(value, captures, registry)),
            Self::Length { min, max } => {
                let len = subject.children().len();
                len >= *min && max.is_none_or(|max| len <= max)
            }
            Self::AtomKind(kind) => subject.expr().is_some_and(|expr| expr.atom_kind() == *kind),
            Self::Contains(needle) => subject
                .roots()
                .iter()
                .any(|expr| contains_value(expr, needle)),
            Self::HasTag(tag) => subject
                .name()
                .is_some_and(|name| registry.has_tag(name, tag)),
            Self::HasAttribute(attribute) => subject
                .name()
                .is_some_and(|name| registry.attributes(name).contains(*attribute)),
            Self::Compare { left, op, right } => left
                .resolve(subject, captures)
                .zip(right.resolve(subject, captures))
                .is_some_and(|(a, b)| op.test(a, b)),
            Self::Custom(predicate) => predicate(&captures.values()),
        }
    }
}

impl Comparison {
    fn test(self, left: &Expr, right: &Expr) -> bool {
        match self {
            Self::Equal => left == right,
            Self::NotEqual => left != right,
            relation => left
                .as_rational()
                .zip(right.as_rational())
                .is_some_and(|(a, b)| match relation {
                    Self::Less => a.cmp(b) == Ordering::Less,
                    Self::LessOrEqual => a <= b,
                    Self::Greater => a.cmp(b) == Ordering::Greater,
                    Self::GreaterOrEqual => a >= b,
                    Self::Equal | Self::NotEqual => unreachable!(),
                }),
        }
    }
}

pub(crate) fn contains_value(expr: &Expr, needle: &Expr) -> bool {
    let mut pending = vec![expr];
    let mut visited = HashSet::new();
    while let Some(expr) = pending.pop() {
        if !visited.insert(expr.value_node_id()) {
            continue;
        }
        if expr == needle {
            return true;
        }
        pending.extend(expr.children());
    }
    false
}

#[derive(Clone, Copy)]
enum Value<'a> {
    Expr(&'a Expr),
    Sequence(&'a [Expr]),
}

impl<'a> Value<'a> {
    fn binding(captures: &'a Captures, name: &str) -> Option<Self> {
        captures
            .scalar(name)
            .map(Self::Expr)
            .or_else(|| captures.sequence(name).map(Self::Sequence))
    }

    fn expr(self) -> Option<&'a Expr> {
        match self {
            Self::Expr(expr) => Some(expr),
            Self::Sequence(_) => None,
        }
    }

    fn roots(self) -> &'a [Expr] {
        match self {
            Self::Expr(expr) => std::slice::from_ref(expr),
            Self::Sequence(exprs) => exprs,
        }
    }

    fn children(self) -> &'a [Expr] {
        match self {
            Self::Expr(expr) => expr.children(),
            Self::Sequence(exprs) => exprs,
        }
    }

    fn name(self) -> Option<&'a str> {
        match self.expr()?.view() {
            ExprView::Symbol(symbol) => Some(symbol.name()),
            ExprView::Function { function, .. } => Some(function.name()),
            _ => None,
        }
    }
}

impl ConditionValue {
    fn resolve<'a>(&'a self, subject: Value<'a>, captures: &'a Captures) -> Option<&'a Expr> {
        match self {
            Self::Subject => subject.expr(),
            Self::Binding(name) => captures.scalar(name),
            Self::Literal(value) => Some(value),
        }
    }
}
