//! Eliminate all species confined to linear monomials in one rational RREF.

use std::collections::BTreeMap;

use symrs::{Expr, Polynomial, RationalFunction, SymbolicExprMatrix};
use symrs_core::check_cancelled;

use super::Elimination;
use crate::Result;

impl Elimination {
    pub(super) fn eliminate_linear_block(&mut self) -> Result<()> {
        let mut linear = self.remaining.clone();
        for equation in &self.equations {
            for (powers, _) in equation {
                check_cancelled()?;
                let mut support = powers.iter().filter(|&&power| power != 0);
                if support.next() == Some(&1) && support.next().is_none() {
                    continue;
                }
                for (symbol, &power) in equation.variables().iter().zip(powers) {
                    if power != 0 {
                        linear.remove(symbol);
                    }
                }
            }
        }
        if linear.is_empty() {
            return Ok(());
        }
        // All other monomials are independent columns during row operations,
        // not independent unknowns: the residual rows retain their products.
        let linear: Vec<_> = linear.into_iter().collect();
        let mut columns: BTreeMap<_, _> = linear
            .iter()
            .enumerate()
            .map(|(i, symbol)| (vec![(symbol, 1)], i))
            .collect();
        let mut entries = Vec::new();
        for (row, equation) in self.equations.iter().enumerate() {
            for (powers, coefficient) in equation {
                check_cancelled()?;
                let monomial = equation
                    .variables()
                    .iter()
                    .zip(powers.iter().copied())
                    .filter(|&(_, power)| power != 0)
                    .collect();
                let next = columns.len();
                let column = *columns.entry(monomial).or_insert(next);
                entries.push((
                    row,
                    column,
                    Expr::from_normalized_rational(coefficient.clone()),
                ));
            }
        }
        let reduced =
            SymbolicExprMatrix::from_triplets(self.equations.len(), columns.len(), entries)?
                .rref()?;
        let mut basis = vec![Expr::integer(1); columns.len()];
        for (monomial, column) in columns {
            let factors = monomial
                .into_iter()
                .map(|(variable, power)| Expr::pow(Expr::from(variable.clone()), power))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            basis[column] = Expr::mul(factors);
        }
        let mut rows = vec![Vec::new(); reduced.rank()];
        for (row, column, coefficient) in reduced.matrix().iter_stored() {
            if column != reduced.pivot_columns()[row] || column >= linear.len() {
                rows[row].push(Expr::mul([coefficient.clone(), basis[column].clone()]));
            }
        }
        self.equations.clear();
        for (&pivot, terms) in reduced.pivot_columns().iter().zip(rows) {
            check_cancelled()?;
            let polynomial = Polynomial::from_expr(&Expr::add(terms))?;
            if let Some(symbol) = linear.get(pivot) {
                self.remaining.remove(symbol);
                self.solved.push((
                    symbol.clone(),
                    RationalFunction::from_polynomial(-polynomial),
                ));
            } else {
                self.equations.push(polynomial);
            }
        }
        Ok(())
    }
}
