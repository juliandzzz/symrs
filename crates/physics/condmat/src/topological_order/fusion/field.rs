//! Certified scalar operations shared by associator and tube elimination.

use std::cell::Cell;

use symrs_algebra::linear::FieldContext;
use symrs_algebra::linear::normal_forms::DenseMatrix;
use symrs_core::{DomainCondition, Expr};

use super::exact_expr::{expr_simplify, expr_zero_status};
use crate::topological_order::{Result, TopologicalOrderError};

pub(super) const MAX_RANK_WORK: usize = 65_536;
pub(super) const MAX_ENTRY_NODES: usize = 256;

#[derive(Default)]
pub(in crate::topological_order) struct ExprField {
    remaining: Option<Cell<usize>>,
}

impl ExprField {
    pub(in crate::topological_order) fn associator(
        rows: &[Vec<Expr>],
    ) -> Result<(Self, DenseMatrix<Expr>)> {
        symrs_core::check_cancelled()?;
        let field = Self {
            remaining: Some(Cell::new(MAX_RANK_WORK)),
        };
        for entry in rows.iter().flatten() {
            field.charge(entry)?;
        }
        let matrix = DenseMatrix::from_fn(rows.len(), rows.len(), |i, j| rows[i][j].clone())?;
        Ok((field, matrix))
    }

    fn charge(&self, value: &Expr) -> Result<()> {
        if let Some(remaining) = &self.remaining {
            let cost = entry_nodes(value)?;
            remaining.set(remaining.get().checked_sub(cost).ok_or(
                TopologicalOrderError::LimitExceeded {
                    resource: "associator elimination work",
                    limit: MAX_RANK_WORK,
                },
            )?);
        }
        Ok(())
    }

    fn reduce(&self, value: Expr) -> Result<Expr> {
        self.charge(&value)?;
        if value.as_rational().is_some() && value.domain_conditions().is_empty() {
            return Ok(value);
        }
        let reduced = expr_simplify(&value);
        self.charge(&reduced)?;
        Ok(reduced)
    }
}

impl FieldContext<Expr> for ExprField {
    type Error = TopologicalOrderError;

    fn zero(&self) -> Expr {
        Expr::integer(0)
    }

    fn one(&self) -> Expr {
        Expr::integer(1)
    }

    fn is_zero(&self, x: &Expr) -> bool {
        x.is_zero() && x.domain_conditions().is_empty()
    }

    fn try_is_zero(&self, x: &Expr) -> Result<bool> {
        expr_zero_status(x).ok_or(TopologicalOrderError::InconclusivePivot)
    }

    fn sub(&self, x: &Expr, y: &Expr) -> Result<Expr> {
        self.reduce(x - y)
    }

    fn mul(&self, x: &Expr, y: &Expr) -> Result<Expr> {
        self.reduce(x * y)
    }

    fn neg(&self, x: &Expr) -> Expr {
        -x
    }

    fn try_inv(&self, x: &Expr) -> Option<Expr> {
        self.try_inverse(x).ok()?
    }

    fn try_inverse(&self, x: &Expr) -> Result<Option<Expr>> {
        if self.try_is_zero(x)? {
            return Ok(None);
        }
        // The zero test certified both the scalar and its incoming domain conditions.
        let inverse = Expr::pow(x.clone(), -1)?;
        self.reduce(inverse.without_conditions()).map(Some)
    }
}

// Charge occurrences, not unique nodes: symbolic fallback may visit a shared child
// through every incoming edge. Stop before invoking it on an oversized entry.
pub(super) fn entry_nodes(entry: &Expr) -> Result<usize> {
    fn visit(expr: &Expr, left: &mut usize) -> Result<()> {
        *left = left
            .checked_sub(1)
            .ok_or(TopologicalOrderError::LimitExceeded {
                resource: "associator entry nodes",
                limit: MAX_ENTRY_NODES,
            })?;
        for child in expr.children() {
            visit(child, left)?;
        }
        for guard in expr.domain_conditions() {
            match guard {
                DomainCondition::NonZero(arg) => visit(arg, left)?,
                DomainCondition::Predicate { args, .. } => {
                    for arg in args {
                        visit(arg, left)?;
                    }
                }
            }
        }
        Ok(())
    }

    let mut left = MAX_ENTRY_NODES;
    visit(entry, &mut left)?;
    Ok(MAX_ENTRY_NODES - left)
}
