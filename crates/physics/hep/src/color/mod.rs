//! Exact color algebra for SU(N), SO(N), and Sp(N).
//!
//! Color expressions carry typed fundamental and adjoint indices. Reduction uses
//! the generator completeness relation, trace identities, and structure constants
//! for the selected group. [`ColorExpr::contract`] retains the legacy SU(Nc)
//! convention; [`ColorExpr::contract_with_group`] uses an explicit [`GaugeGroup`].

use std::collections::BTreeMap;

use symrs_core::Expr;
use thiserror::Error;

use crate::index::{Dimensions, Index, IndexSpace};

mod group;
mod reduce;
mod term;

pub use self::group::{GaugeGroup, GaugeGroupError};
pub use self::term::ColorFactor;

use self::reduce::Reduction;
use self::term::{
    ColorTerm, canonical_coefficient, factor_to_expr, multiply_terms, require_space, scale_terms,
    sort_parity,
};

/// Returns the fundamental Dynkin index T_F = 1/2.
pub fn t_f() -> Expr {
    Expr::rational(1, 2).expect("one half is a valid rational")
}

/// Returns the fundamental Casimir C_F = (Nc^2 - 1) / (2 Nc).
pub fn c_f() -> Expr {
    let nc = Expr::symbol("Nc");
    let square = Expr::mul([nc.clone(), nc.clone()]);
    let numerator = Expr::add([square, Expr::integer(-1)]);
    let inverse = Expr::pow(nc, -1).expect("symbolic Nc is nonzero");
    Expr::mul([
        Expr::rational(1, 2).expect("one half is valid"),
        numerator,
        inverse,
    ])
}

/// Returns the adjoint Casimir C_A = Nc.
pub fn c_a() -> Expr {
    Expr::symbol("Nc")
}

/// Errors raised by color algebra.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ColorError {
    /// A generator was given an index from the wrong representation.
    #[error("expected an index in {expected}, found {found}")]
    WrongSpace {
        /// The expected space.
        expected: IndexSpace,
        /// The actual space.
        found: IndexSpace,
    },
    /// A delta was given indices from different spaces.
    #[error("delta indices must live in the same color space")]
    DeltaSpace,
}

/// A sum of group-independent color terms.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ColorExpr {
    terms: Vec<ColorTerm>,
}

impl ColorExpr {
    /// Creates the zero color expression.
    pub fn zero() -> Self {
        Self { terms: Vec::new() }
    }

    /// Creates a scalar color expression.
    pub fn scalar(coefficient: Expr) -> Self {
        Self {
            terms: vec![ColorTerm::scalar(coefficient)],
        }
    }

    /// Creates the fundamental generator T^a_{i}{}^{j}.
    pub fn generator(adjoint: Index, row: Index, col: Index) -> Result<Self, ColorError> {
        require_space(&adjoint, IndexSpace::ColorAdj)?;
        require_space(&row, IndexSpace::ColorFund)?;
        require_space(&col, IndexSpace::ColorFund)?;
        Ok(Self {
            terms: vec![ColorTerm::new(
                Expr::integer(1),
                vec![ColorFactor::Generator { adjoint, row, col }],
            )],
        })
    }

    /// Creates the totally antisymmetric structure constant f^{abc}.
    pub fn structure_constant(a: Index, b: Index, c: Index) -> Result<Self, ColorError> {
        for index in [&a, &b, &c] {
            require_space(index, IndexSpace::ColorAdj)?;
        }
        if a.same_leg(&b) || b.same_leg(&c) || a.same_leg(&c) {
            return Ok(Self::zero());
        }
        let mut indices = [a, b, c];
        let sign = sort_parity(&mut indices);
        Ok(Self {
            terms: vec![ColorTerm::new(
                Expr::integer(1),
                vec![ColorFactor::StructureConstant { indices, sign }],
            )],
        })
    }

    /// Creates a Kronecker delta in a color representation.
    pub fn delta(space: IndexSpace, left: Index, right: Index) -> Result<Self, ColorError> {
        if !space.is_color() {
            return Err(ColorError::WrongSpace {
                expected: IndexSpace::ColorFund,
                found: space,
            });
        }
        require_space(&left, space)?;
        require_space(&right, space)?;
        let (left, right) = if left <= right {
            (left, right)
        } else {
            (right, left)
        };
        Ok(Self {
            terms: vec![ColorTerm::new(
                Expr::integer(1),
                vec![ColorFactor::Delta { left, right }],
            )],
        })
    }

    /// Creates the trace Tr(T^{a1} ... T^{an}).
    pub fn trace(adjoints: Vec<Index>) -> Result<Self, ColorError> {
        for index in &adjoints {
            require_space(index, IndexSpace::ColorAdj)?;
        }
        Ok(Self {
            terms: vec![ColorTerm::trace(adjoints)],
        })
    }

    /// Returns whether this expression is structurally zero.
    pub fn is_zero(&self) -> bool {
        self.terms
            .iter()
            .all(|term| term.coefficient == Expr::integer(0))
    }

    /// Borrows each term’s scalar coefficient and ordered color factors.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&Expr, &[ColorFactor])> {
        self.terms
            .iter()
            .map(|term| (&term.coefficient, term.factors.as_slice()))
    }

    /// Adds two color expressions.
    pub fn add(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        terms.extend(other.terms.clone());
        Self { terms }
    }

    /// Multiplies two color expressions, distributing over sums.
    pub fn mul(&self, other: &Self) -> Self {
        Self {
            terms: multiply_terms(&self.terms, &other.terms),
        }
    }

    /// Multiplies every term by a scalar coefficient.
    pub fn scale(&self, coefficient: Expr) -> Self {
        Self {
            terms: scale_terms(&self.terms, &coefficient),
        }
    }

    /// Reduces color factors using the legacy SU(Nc) convention.
    pub fn contract(&self, dimensions: &Dimensions) -> Result<Self, ColorError> {
        let group = GaugeGroup::Su(Expr::symbol("Nc"));
        Ok(self.contract_using(Reduction::legacy(&group, dimensions)))
    }

    /// Reduces color factors in the selected group’s defining trace normalization.
    ///
    /// Open indices are left symbolic. Color contractions use matching index labels
    /// in the same representation, as in [`Self::contract`].
    ///
    /// # Errors
    ///
    /// Returns an error when the defining dimension is a known invalid number.
    pub fn contract_with_group(&self, group: &GaugeGroup) -> Result<Self, GaugeGroupError> {
        group.validate()?;
        Ok(self.contract_using(Reduction::with_group(group)))
    }

    fn contract_using(&self, reduction: Reduction<'_>) -> Self {
        let mut pending = self.terms.clone();
        let mut done = Vec::new();
        while let Some(term) = pending.pop() {
            match reduction.reduce_once(&term) {
                Some(replacements) => pending.extend(replacements),
                None => done.push(term),
            }
        }
        let mut combined: BTreeMap<Vec<ColorFactor>, Expr> = BTreeMap::new();
        for mut term in done {
            reduction.canonicalize_open(&mut term);
            if term.coefficient == Expr::integer(0) {
                continue;
            }
            term.factors.sort();
            combined
                .entry(term.factors)
                .and_modify(|coefficient| *coefficient += &term.coefficient)
                .or_insert(term.coefficient);
        }
        let terms = combined
            .into_iter()
            .filter_map(|(factors, coefficient)| {
                (coefficient != Expr::integer(0))
                    .then_some(ColorTerm::new(canonical_coefficient(coefficient), factors))
            })
            .collect();
        Self { terms }
    }

    /// Returns the scalar value when every term is contraction-free.
    pub fn scalar_value(&self) -> Option<Expr> {
        if self.terms.iter().any(|term| !term.factors.is_empty()) {
            return None;
        }
        if self.terms.is_empty() {
            return Some(Expr::integer(0));
        }
        Some(Expr::add(
            self.terms.iter().map(|term| term.coefficient.clone()),
        ))
    }

    /// Renders the color expression as a scalar expression with named factors.
    pub fn to_expr(&self) -> Expr {
        self.terms
            .iter()
            .map(|term| {
                std::iter::once(term.coefficient.clone())
                    .chain(term.factors.iter().map(factor_to_expr))
                    .product::<Expr>()
            })
            .sum()
    }
}

impl std::fmt::Display for ColorExpr {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}", self.to_expr())
    }
}

#[cfg(test)]
mod tests;
