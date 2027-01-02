//! Affine consequences of polynomial steady-state equations on the positive orthant.

use std::collections::{BTreeMap, BTreeSet};

use symrs::math::SymbolicMatrixLimits;
use symrs::{Expr, Polynomial, Symbol, SymbolicExprMatrix};
use symrs_algebra::CompactPoly;
use symrs_core::check_cancelled;

use crate::Result;

// Pivot nonlinear monomials first. Their cancellation exposes affine balance
// relations even when no individual ODE is linear. Parameters are never used
// as divisors: every matrix entry is rational.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Column {
    Nonlinear(Vec<(Symbol, u32)>),
    State(Symbol),
    Parameter(Symbol),
    Constant,
}

pub(super) fn reconstruction(
    equations: &[Polynomial],
    species: &[Symbol],
    limits: SymbolicMatrixLimits,
) -> Result<BTreeMap<Symbol, Polynomial>> {
    let mut rows = Vec::new();
    for equation in equations {
        check_cancelled()?;
        let integral = primitive(equation);
        let mut row = Vec::new();
        for (powers, coefficient) in integral.terms() {
            let factors: Vec<_> = integral
                .variables()
                .iter()
                .cloned()
                .zip(powers.iter().copied())
                .filter(|&(_, power)| power != 0)
                .collect();
            let column = match factors.as_slice() {
                [] => Column::Constant,
                [(x, 1)] if species.binary_search(x).is_ok() => Column::State(x.clone()),
                [(x, 1)] => Column::Parameter(x.clone()),
                _ => Column::Nonlinear(factors),
            };
            row.push((column, Expr::from_normalized_rational(coefficient.clone())));
        }
        if !row.is_empty() {
            rows.push(row);
        }
    }
    if rows.is_empty() {
        return Ok(BTreeMap::new());
    }
    let mut reduced = echelon(&rows, limits)?;
    let mut changed = false;
    for row in &mut reduced {
        if let [
            (Column::Nonlinear(left), _),
            (Column::Nonlinear(right), coefficient),
        ] = row.as_slice()
            && let ([(x, d)], [(y, e)]) = (left.as_slice(), right.as_slice())
            && d == e
            && coefficient == &Expr::integer(-1)
            && species.binary_search(x).is_ok()
            && species.binary_search(y).is_ok()
        {
            // Equal positive powers are equivalent to equal bases, not merely
            // implied by them. This removes the extraneous signed branches.
            *row = vec![
                (Column::State(x.clone()), Expr::integer(1)),
                (Column::State(y.clone()), Expr::integer(-1)),
            ];
            changed = true;
        }
    }
    if changed {
        reduced.retain(|row| matches!(row[0].0, Column::State(_)));
        reduced = echelon(&reduced, limits)?;
    }
    let mut dependent = BTreeMap::new();
    for row in reduced {
        check_cancelled()?;
        let (Column::State(pivot), _) = &row[0] else {
            continue;
        };
        let tail = Expr::add(row[1..].iter().map(|(column, weight)| match column {
            Column::State(x) | Column::Parameter(x) => weight * Expr::from(x),
            Column::Constant => weight.clone(),
            Column::Nonlinear(_) => unreachable!("nonlinear columns precede species"),
        }));
        dependent.insert(
            pivot.clone(),
            Polynomial::from_expr(&(Expr::integer(-1) * tail))?,
        );
    }
    Ok(dependent)
}

// Clear denominators by a positive LCM and remove positive content. This
// normalization also preserves oriented inequalities on reconstructed states.
pub(super) fn primitive(polynomial: &Polynomial) -> Polynomial {
    CompactPoly::from_polynomial(polynomial)
        .0
        .primitive_part()
        .to_polynomial()
}

type Row = Vec<(Column, Expr)>;

fn echelon(rows: &[Row], limits: SymbolicMatrixLimits) -> Result<Vec<Row>> {
    let columns: BTreeSet<_> = rows.iter().flatten().map(|(key, _)| key).collect();
    let ordered: Vec<_> = columns.into_iter().collect();
    let order = &ordered;
    let entries = rows.iter().enumerate().flat_map(|(i, row)| {
        row.iter().map(move |(key, weight)| {
            let j = order
                .binary_search(&key)
                .expect("matrix column collected from row");
            (i, j, weight.clone())
        })
    });
    let matrix =
        SymbolicExprMatrix::from_triplets_with_limits(rows.len(), ordered.len(), entries, limits)?;
    let result = matrix.rref_with_limits(limits)?;
    let mut reduced = vec![Row::new(); result.rank()];
    for (i, j, value) in result.matrix().iter_stored() {
        reduced[i].push((ordered[j].clone(), value.clone()));
    }
    Ok(reduced)
}
