//! The typed vocabulary shared by assumption queries and ordered branches.

use std::cmp::Ordering;

use crate::Expr;

/// Exact properties, real comparisons, and branch conditions.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum Predicate {
    /// Tests equality of two expressions.
    Equal {
        left: Expr,
        right: Expr,
    },
    /// Tests inequality of two expressions.
    NotEqual {
        left: Expr,
        right: Expr,
    },
    /// Tests whether an expression is strictly positive.
    Positive(Expr),
    /// Tests whether an expression is nonnegative.
    NonNegative(Expr),
    /// Tests whether an expression is strictly negative.
    Negative(Expr),
    /// Tests whether an expression is nonpositive.
    NonPositive(Expr),
    Real(Expr),
    Integer(Expr),
    Even(Expr),
    Odd(Expr),
    PositiveInteger(Expr),
    Finite(Expr),
    Hermitian(Expr),
    Unitary(Expr),
    Less(Expr, Expr),
    LessOrEqual(Expr, Expr),
    Greater(Expr, Expr),
    GreaterOrEqual(Expr, Expr),
    /// Disjunction, including the empty (false) disjunction.
    Any(Vec<Predicate>),
    /// Complement of a property without a named opposite.
    Not(Box<Predicate>),
}

impl Predicate {
    pub(super) fn requires_real_operands(&self) -> bool {
        matches!(
            self,
            Self::Positive(_)
                | Self::NonNegative(_)
                | Self::Negative(_)
                | Self::NonPositive(_)
                | Self::Less(..)
                | Self::LessOrEqual(..)
                | Self::Greater(..)
                | Self::GreaterOrEqual(..)
        )
    }

    /// Constructs an equality predicate.
    #[must_use]
    pub fn equal(left: Expr, right: Expr) -> Self {
        Self::Equal { left, right }
    }

    /// Constructs an inequality predicate.
    #[must_use]
    pub fn not_equal(left: Expr, right: Expr) -> Self {
        Self::NotEqual { left, right }
    }

    /// Constructs a strict positivity predicate.
    #[must_use]
    pub fn positive(expression: Expr) -> Self {
        Self::Positive(expression)
    }

    /// Constructs a nonnegativity predicate.
    #[must_use]
    pub fn nonnegative(expression: Expr) -> Self {
        Self::NonNegative(expression)
    }

    /// Constructs a strict negativity predicate.
    #[must_use]
    pub fn negative(expression: Expr) -> Self {
        Self::Negative(expression)
    }

    /// Constructs a nonpositivity predicate.
    #[must_use]
    pub fn nonpositive(expression: Expr) -> Self {
        Self::NonPositive(expression)
    }

    /// Returns the logical complement within the supported predicate class.
    #[must_use]
    pub fn complement(&self) -> Self {
        match self {
            Self::Equal { left, right } => Self::not_equal(left.clone(), right.clone()),
            Self::NotEqual { left, right } => Self::equal(left.clone(), right.clone()),
            Self::Positive(expression) => Self::nonpositive(expression.clone()),
            Self::NonNegative(expression) => Self::negative(expression.clone()),
            Self::Negative(expression) => Self::nonnegative(expression.clone()),
            Self::NonPositive(expression) => Self::positive(expression.clone()),
            Self::Less(a, b) => Self::GreaterOrEqual(a.clone(), b.clone()),
            Self::LessOrEqual(a, b) => Self::Greater(a.clone(), b.clone()),
            Self::Greater(a, b) => Self::LessOrEqual(a.clone(), b.clone()),
            Self::GreaterOrEqual(a, b) => Self::Less(a.clone(), b.clone()),
            Self::Not(inner) => (**inner).clone(),
            _ => Self::Not(Box::new(self.clone())),
        }
    }

    pub(crate) fn operands(&self) -> Vec<&Expr> {
        match self {
            Self::Equal { left, right }
            | Self::NotEqual { left, right }
            | Self::Less(left, right)
            | Self::LessOrEqual(left, right)
            | Self::Greater(left, right)
            | Self::GreaterOrEqual(left, right) => vec![left, right],
            Self::Positive(expr)
            | Self::NonNegative(expr)
            | Self::Negative(expr)
            | Self::NonPositive(expr)
            | Self::Real(expr)
            | Self::Integer(expr)
            | Self::Even(expr)
            | Self::Odd(expr)
            | Self::PositiveInteger(expr)
            | Self::Finite(expr)
            | Self::Hermitian(expr)
            | Self::Unitary(expr) => vec![expr],
            Self::Any(terms) => terms.iter().flat_map(Self::operands).collect(),
            Self::Not(term) => term.operands(),
        }
    }

    pub(crate) fn try_map<E>(&self, f: &impl Fn(&Expr) -> Result<Expr, E>) -> Result<Self, E> {
        Ok(match self {
            Self::Equal { left, right } => Self::equal(f(left)?, f(right)?),
            Self::NotEqual { left, right } => Self::not_equal(f(left)?, f(right)?),
            Self::Positive(x) => Self::Positive(f(x)?),
            Self::NonNegative(x) => Self::NonNegative(f(x)?),
            Self::Negative(x) => Self::Negative(f(x)?),
            Self::NonPositive(x) => Self::NonPositive(f(x)?),
            Self::Real(x) => Self::Real(f(x)?),
            Self::Integer(x) => Self::Integer(f(x)?),
            Self::Even(x) => Self::Even(f(x)?),
            Self::Odd(x) => Self::Odd(f(x)?),
            Self::PositiveInteger(x) => Self::PositiveInteger(f(x)?),
            Self::Finite(x) => Self::Finite(f(x)?),
            Self::Hermitian(x) => Self::Hermitian(f(x)?),
            Self::Unitary(x) => Self::Unitary(f(x)?),
            Self::Less(a, b) => Self::Less(f(a)?, f(b)?),
            Self::LessOrEqual(a, b) => Self::LessOrEqual(f(a)?, f(b)?),
            Self::Greater(a, b) => Self::Greater(f(a)?, f(b)?),
            Self::GreaterOrEqual(a, b) => Self::GreaterOrEqual(f(a)?, f(b)?),
            Self::Any(terms) => Self::Any(
                terms
                    .iter()
                    .map(|p| p.try_map(f))
                    .collect::<Result<_, _>>()?,
            ),
            Self::Not(inner) => Self::Not(Box::new(inner.try_map(f)?)),
        })
    }

    /// Difference and accepted signs for real-line projections.
    pub(crate) fn comparison(&self) -> Option<(Expr, &'static [Ordering])> {
        use Ordering::{Equal, Greater, Less};
        Some(match self {
            Self::Equal { left, right } => (left - right, &[Equal]),
            Self::NotEqual { left, right } => (left - right, &[Less, Greater]),
            Self::Positive(x) => (x.clone(), &[Greater]),
            Self::NonNegative(x) => (x.clone(), &[Greater, Equal]),
            Self::Negative(x) => (x.clone(), &[Less]),
            Self::NonPositive(x) => (x.clone(), &[Less, Equal]),
            Self::Less(a, b) => (a - b, &[Less]),
            Self::LessOrEqual(a, b) => (a - b, &[Less, Equal]),
            Self::Greater(a, b) => (a - b, &[Greater]),
            Self::GreaterOrEqual(a, b) => (a - b, &[Greater, Equal]),
            _ => return None,
        })
    }
}
