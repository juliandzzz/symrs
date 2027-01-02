//! Symbolic matrix validation and normalized stationary equations.

use symrs::transform::{TransformError, TransformLimits, rational_cancellation_with_limits};
use symrs::{SymbolicExprMatrix, simplify_full};
use symrs_core::{DomainCondition, Expr};

use super::{error::MarkovError, topology::ChainStructure};
use crate::expressions::{add, is_zero, neg, nonnegative, one, positive, probability, sub, zero};

/// The first argument must equal the second on the parameter domain.
const ROW_SUM_PREDICATE: &str = "symrs::stats::markov::row_sum";

pub(super) fn validate(
    input: &SymbolicExprMatrix,
    continuous: bool,
    limits: TransformLimits,
) -> Result<(SymbolicExprMatrix, ChainStructure), MarkovError> {
    let (rows, columns) = input.shape();
    if rows == 0 || rows != columns {
        return Err(MarkovError::Shape { rows, columns });
    }
    let mut diagonal = vec![zero(); rows];
    let mut off_diagonal = vec![Vec::new(); rows];
    let mut edges = vec![Vec::new(); rows];
    let mut entries = Vec::with_capacity(input.stored_entries() + rows + 1);
    for (row, column, value) in input.iter_stored() {
        let value = normalize(value, limits)?;
        if column == row {
            diagonal[row] = value;
            continue;
        }
        let value = if !continuous && value.as_rational().is_some() {
            probability(value)
        } else if is_zero(&value) {
            Ok(value)
        } else {
            positive(value, "an off-diagonal edge must have positive weight")
        }
        .map_err(|source| MarkovError::Entry {
            row,
            column,
            source,
        })?;
        if !is_zero(&value) {
            edges[row].push(column);
        }
        off_diagonal[row].push(value.without_conditions());
        entries.push((row, column, value));
    }
    let expected = u8::from(!continuous);
    let required = Expr::integer(expected);
    for (row, (given, outgoing)) in diagonal.into_iter().zip(off_diagonal).enumerate() {
        let outgoing = normalize(&add(outgoing), limits)?;
        let implied = normalize(&sub(required.clone(), outgoing.clone()), limits)?;
        let hold = if given.as_rational().is_some() {
            given.clone()
        } else {
            implied.clone()
        };
        let hold = validate_diagonal(hold, continuous).map_err(|source| MarkovError::Entry {
            row,
            column: row,
            source,
        })?;
        let sum = normalize(&add([given.without_conditions(), outgoing]), limits)?;
        if (sum.as_rational().is_some() && sum.without_conditions() != required)
            || (continuous && is_zero(&given) && !edges[row].is_empty())
        {
            return Err(MarkovError::RowSum { row, expected });
        }
        if !continuous && !is_zero(&hold) {
            edges[row].push(row);
        }
        let canonical = implied.with_conditions(
            hold.domain_conditions()
                .iter()
                .chain(given.domain_conditions())
                .cloned(),
        );
        let canonical = if sum.as_rational().is_none() {
            canonical.with_domain_condition(DomainCondition::predicate(
                ROW_SUM_PREDICATE,
                [sum, required.clone()],
            ))
        } else {
            canonical
        };
        entries.push((row, row, canonical));
    }
    entries.push((
        0,
        0,
        zero().with_conditions(input.domain_conditions().iter().cloned()),
    ));
    let matrix = SymbolicExprMatrix::from_triplets(rows, rows, entries)?;
    Ok((matrix, ChainStructure::from_edges(edges)?))
}

fn validate_diagonal(value: Expr, continuous: bool) -> Result<Expr, crate::ProbabilityError> {
    if continuous {
        nonnegative(neg(value), "generator diagonal must be nonpositive").map(neg)
    } else if value.as_rational().is_some() {
        probability(value)
    } else {
        positive(value, "a discrete self-loop must have positive probability")
    }
}

pub(super) fn stationary(
    matrix: &SymbolicExprMatrix,
    continuous: bool,
    class: &[usize],
) -> Result<Vec<Expr>, MarkovError> {
    let n = class.len();
    let mut equations = (0..n)
        .map(|j| {
            class
                .iter()
                .map(|&i| operator_entry(matrix, continuous, i, class[j]))
                .collect()
        })
        .collect::<Vec<Vec<_>>>();
    equations[n - 1].fill(one());
    equations[0][0] = equations[0][0]
        .clone()
        .with_conditions(matrix.domain_conditions().iter().cloned());
    let rhs = SymbolicExprMatrix::from_triplets(n, 1, [(n - 1, 0, one())])?;
    let solution = SymbolicExprMatrix::from_rows(equations)?.solve(&rhs)?;
    let mut law =
        vec![zero().with_conditions(solution.domain_conditions().iter().cloned()); matrix.rows()];
    for (row, &state) in class.iter().enumerate() {
        law[state] = solution
            .entry(row, 0)?
            .with_conditions(solution.domain_conditions().iter().cloned());
    }
    Ok(law)
}

pub(super) fn operator_entry(
    matrix: &SymbolicExprMatrix,
    continuous: bool,
    i: usize,
    j: usize,
) -> Expr {
    let value = matrix.get(i, j).cloned().unwrap_or_else(zero);
    if !continuous && i == j {
        sub(one(), value)
    } else {
        neg(value)
    }
}

pub(super) fn normalize(expr: &Expr, limits: TransformLimits) -> Result<Expr, MarkovError> {
    let required = expr
        .domain_conditions()
        .iter()
        .filter_map(|condition| match condition {
            DomainCondition::NonZero(value) => {
                Some(DomainCondition::NonZero(value.without_conditions()))
            }
            DomainCondition::Predicate { .. } => None,
        });
    let value = expr.without_conditions().with_conditions(required);
    match rational_cancellation_with_limits(&value, limits) {
        Ok(checked) => Ok(checked
            .target()
            .clone()
            .with_conditions(expr.domain_conditions().iter().cloned())),
        Err(TransformError::Unsupported(_)) => Ok(simplify_full(expr, None)),
        Err(error) => Err(MarkovError::Normalization(Box::new(error))),
    }
}

pub(super) fn detail_residuals(
    matrix: &SymbolicExprMatrix,
    law: &[Expr],
) -> Result<Vec<(usize, usize, Expr)>, MarkovError> {
    let mut residuals = Vec::new();
    for (i, pi_i) in law.iter().enumerate() {
        symrs_core::check_cancelled()?;
        for (j, pi_j) in law.iter().enumerate().skip(i + 1) {
            if matrix.get(i, j).is_none() && matrix.get(j, i).is_none() {
                continue;
            }
            let difference = sub(pi_i * &matrix.entry(i, j)?, pi_j * &matrix.entry(j, i)?);
            let residual = if difference.as_rational().is_some() {
                difference
            } else {
                normalize(&difference, TransformLimits::unbounded())?
            };
            if !is_zero(&residual) {
                residuals.push((i, j, residual));
            }
        }
    }
    Ok(residuals)
}
