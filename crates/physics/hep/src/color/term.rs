//! Color factors, terms, and rendering of symbolic factor expressions.

use symrs_algebra::RationalFunction;
use symrs_core::Expr;

use crate::index::{Index, IndexSpace};

use super::ColorError;

/// A typed tensor factor of a color expression.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ColorFactor {
    /// A fundamental generator with one adjoint index.
    Generator {
        adjoint: Index,
        row: Index,
        col: Index,
    },
    /// An antisymmetric structure constant with sorted adjoint indices.
    StructureConstant {
        indices: [Index; 3],
        /// The orientation sign relative to the stored index order (`+1` or `-1`).
        sign: i8,
    },
    /// A Kronecker delta in the common representation of the indices.
    Delta { left: Index, right: Index },
    /// A trace of generators in the given index order.
    Trace { adjoints: Vec<Index> },
    /// The invariant antisymmetric form of the symplectic fundamental representation.
    Omega { left: Index, right: Index },
}

impl ColorFactor {
    pub(super) fn substitute_leg(&mut self, from: &Index, to: &Index) -> bool {
        let replace = |index: &mut Index| {
            if index.space() == from.space() && index.label() == from.label() {
                *index = to.with_position(index.position());
            }
        };
        match self {
            Self::Generator { adjoint, row, col } => {
                replace(adjoint);
                replace(row);
                replace(col);
                true
            }
            Self::StructureConstant { indices, sign } => {
                for index in indices.iter_mut() {
                    replace(index);
                }
                let mut arranged = indices.clone();
                let parity = sort_parity(&mut arranged);
                if arranged.windows(2).any(|pair| pair[0].same_leg(&pair[1])) {
                    return false;
                }
                *sign *= parity;
                *indices = arranged;
                true
            }
            Self::Delta { left, right } => {
                replace(left);
                replace(right);
                if left > right {
                    std::mem::swap(left, right);
                }
                true
            }
            Self::Omega { left, right } => {
                replace(left);
                replace(right);
                !left.same_leg(right)
            }
            Self::Trace { adjoints } => {
                for index in adjoints.iter_mut() {
                    replace(index);
                }
                true
            }
        }
    }

    pub(super) fn contains_leg(&self, leg: &Index) -> bool {
        self.indices()
            .into_iter()
            .any(|index| index.space() == leg.space() && index.label() == leg.label())
    }

    pub(super) fn indices(&self) -> Vec<&Index> {
        match self {
            Self::Generator { adjoint, row, col } => vec![adjoint, row, col],
            Self::StructureConstant { indices, .. } => indices.iter().collect(),
            Self::Delta { left, right } | Self::Omega { left, right } => vec![left, right],
            Self::Trace { adjoints } => adjoints.iter().collect(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ColorTerm {
    pub(super) coefficient: Expr,
    pub(super) factors: Vec<ColorFactor>,
}

impl ColorTerm {
    pub(super) fn new(coefficient: Expr, factors: Vec<ColorFactor>) -> Self {
        Self {
            coefficient,
            factors,
        }
    }

    pub(super) fn scalar(coefficient: Expr) -> Self {
        Self::new(coefficient, Vec::new())
    }

    pub(super) fn trace(adjoints: Vec<Index>) -> Self {
        Self::new(Expr::integer(1), vec![ColorFactor::Trace { adjoints }])
    }

    pub(super) fn substitute_leg(&mut self, from: &Index, to: &Index) -> bool {
        for factor in &mut self.factors {
            if !factor.substitute_leg(from, to) {
                self.coefficient = Expr::integer(0);
                self.factors.clear();
                return false;
            }
        }
        true
    }

    pub(super) fn canonicalize_omegas(&mut self) {
        for factor in &mut self.factors {
            if let ColorFactor::Omega { left, right } = factor {
                if left.same_leg(right) {
                    self.coefficient = Expr::integer(0);
                    return;
                }
                if left > right {
                    std::mem::swap(left, right);
                    self.coefficient = Expr::mul([Expr::integer(-1), self.coefficient.clone()]);
                }
            }
        }
    }
}

pub(super) fn multiply_terms(left: &[ColorTerm], right: &[ColorTerm]) -> Vec<ColorTerm> {
    let mut product = Vec::with_capacity(left.len() * right.len());
    for first in left {
        for second in right {
            let mut factors = first.factors.clone();
            factors.extend(second.factors.clone());
            product.push(ColorTerm::new(
                Expr::mul([first.coefficient.clone(), second.coefficient.clone()]),
                factors,
            ));
        }
    }
    product
}

pub(super) fn scale_terms(terms: &[ColorTerm], coefficient: &Expr) -> Vec<ColorTerm> {
    terms
        .iter()
        .map(|term| {
            ColorTerm::new(
                Expr::mul([term.coefficient.clone(), coefficient.clone()]),
                term.factors.clone(),
            )
        })
        .collect()
}

pub(super) fn delta_factor(left: Index, right: Index) -> ColorFactor {
    if left <= right {
        ColorFactor::Delta { left, right }
    } else {
        ColorFactor::Delta {
            left: right,
            right: left,
        }
    }
}

pub(super) fn canonical_coefficient(coefficient: Expr) -> Expr {
    RationalFunction::from_expr_algebraic(&coefficient)
        .ok()
        .and_then(|function| function.to_expr().ok())
        .unwrap_or(coefficient)
}

pub(super) fn require_space(index: &Index, expected: IndexSpace) -> Result<(), ColorError> {
    if index.space() == expected {
        Ok(())
    } else {
        Err(ColorError::WrongSpace {
            expected,
            found: index.space(),
        })
    }
}

pub(super) fn sort_parity(indices: &mut [Index; 3]) -> i8 {
    let mut parity = 1;
    for left in 0..3 {
        for right in (left + 1)..3 {
            if indices[left] > indices[right] {
                indices.swap(left, right);
                parity = -parity;
            }
        }
    }
    parity
}

pub(super) fn factor_to_expr(factor: &ColorFactor) -> Expr {
    match factor {
        ColorFactor::Generator { adjoint, row, col } => Expr::apply(
            "T",
            [
                Expr::symbol(adjoint.label().name()),
                Expr::symbol(row.label().name()),
                Expr::symbol(col.label().name()),
            ],
        ),
        ColorFactor::StructureConstant { indices, sign } => {
            let expression = Expr::apply(
                "f",
                indices
                    .iter()
                    .map(|index| Expr::symbol(index.label().name()))
                    .collect::<Vec<_>>(),
            );
            if *sign < 0 {
                Expr::mul([Expr::integer(-1), expression])
            } else {
                expression
            }
        }
        ColorFactor::Delta { left, right } => Expr::apply(
            "delta",
            [
                Expr::symbol(left.label().name()),
                Expr::symbol(right.label().name()),
            ],
        ),
        ColorFactor::Omega { left, right } => Expr::apply(
            "Omega",
            [
                Expr::symbol(left.label().name()),
                Expr::symbol(right.label().name()),
            ],
        ),
        ColorFactor::Trace { adjoints } => Expr::apply(
            "Tr",
            adjoints
                .iter()
                .map(|index| Expr::symbol(index.label().name()))
                .collect::<Vec<_>>(),
        ),
    }
}
