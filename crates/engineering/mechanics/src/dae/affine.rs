//! Guarded exact affine elimination over real scalar expressions.

#![allow(clippy::mutable_key_type)] // Expr equality and hashing ignore its derived caches.

use std::collections::{BTreeSet, HashMap};

use symrs::{
    DomainCondition, Expr, ExprError, ExprView, Symbol, SymbolicExprMatrix, SymbolicMatrixError,
    SymbolicMatrixLimits, free_symbols, is_zero_expression, substitute,
};

/// Embed opaque real function values in the rational-function field, then restore them,
/// including in the exact nonsingularity conditions. This proves a solution on its guard,
/// without asserting analytical independence between the restored function values.
pub(crate) fn solve_regular_affine<E>(
    matrix: Vec<Vec<Expr>>,
    rhs: Vec<Expr>,
    limits: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, E>
where
    E: From<ExprError> + From<SymbolicMatrixError>,
{
    let expressions = matrix.iter().flatten().chain(&rhs);
    let mut occupied: BTreeSet<_> = expressions.clone().flat_map(free_symbols).collect();
    let mut atomize = HashMap::new();
    let mut restore = HashMap::new();
    let mut counter = 0;
    for expr in expressions {
        expr.visit_unique(|node| {
            if matches!(
                node.view(),
                ExprView::Function { .. } | ExprView::RationalPow { .. }
            ) && !atomize.contains_key(node)
            {
                let name = loop {
                    let name = format!("symrs::mechanics::coefficient{counter}");
                    counter += 1;
                    if occupied.insert(Symbol::new(&name)) {
                        break name;
                    }
                };
                let symbol = Expr::symbol(name);
                atomize.insert(node.clone(), symbol.clone());
                restore.insert(symbol, node.clone());
            }
        });
    }
    let encode = |expr: &Expr| substitute(expr, &atomize);
    let rows = matrix
        .iter()
        .map(|row| row.iter().map(encode).collect::<Result<_, _>>())
        .collect::<Result<_, _>>()?;
    let rhs = rhs
        .iter()
        .map(|entry| encode(entry).map(|encoded| vec![encoded]))
        .collect::<Result<_, _>>()?;
    let mass = SymbolicExprMatrix::from_rows_with_limits(rows, limits)?;
    let rhs = SymbolicExprMatrix::from_rows_with_limits(rhs, limits)?;
    let solved = mass.solve_with_limits(&rhs, limits)?;
    let rows = (0..solved.rows()).map(|i| {
        let entry = substitute(&solved.entry(i, 0)?, &restore)?;
        if entry.domain_conditions().iter().any(|guard| matches!(guard, DomainCondition::NonZero(value) if is_zero_expression(value))) {
            return Err(SymbolicMatrixError::Underdetermined.into());
        }
        Ok(vec![entry])
    }).collect::<Result<_, E>>()?;
    Ok(SymbolicExprMatrix::from_rows_with_limits(rows, limits)?)
}
