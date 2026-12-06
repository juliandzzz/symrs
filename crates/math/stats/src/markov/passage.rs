//! Occupation matrices, absorption, and finite or infinite passage times.

use symrs::SymbolicExprMatrix;
use symrs_core::Expr;

use super::{algebra::operator_entry, error::MarkovError, topology::ChainStructure};
use crate::expressions::{add, div, one, sub, zero};

/// The unconditional mean time to a target, which need not be hit almost surely.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MeanTime {
    Finite(Expr),
    Infinite,
}

/// Absorption probabilities with their source and target state order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Absorption {
    /// One row per transient state.
    pub transient_states: Vec<usize>,
    /// One column per absorbing state.
    pub absorbing_states: Vec<usize>,
    /// Probability matrix in the two accompanying orders.
    pub probabilities: SymbolicExprMatrix,
}

/// Probabilities of entering each closed communicating class.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClassAbsorption {
    /// Row labels, in ascending state order.
    pub transient_states: Vec<usize>,
    /// Column labels: full state lists ordered by the least state in each class.
    pub closed_classes: Vec<Vec<usize>>,
    /// Probability matrix in the two accompanying orders.
    pub probabilities: SymbolicExprMatrix,
}

pub(super) fn fundamental(
    matrix: &SymbolicExprMatrix,
    structure: &ChainStructure,
    continuous: bool,
) -> Result<SymbolicExprMatrix, MarkovError> {
    let transient: Vec<_> = structure.transient_states().collect();
    occupation_operator(matrix, continuous, &transient)?
        .inverse()
        .map_err(Into::into)
}

pub(super) fn absorption(
    matrix: &SymbolicExprMatrix,
    structure: &ChainStructure,
    continuous: bool,
) -> Result<Absorption, MarkovError> {
    if !structure.is_absorbing() {
        return Err(MarkovError::NotAbsorbing);
    }
    let result = class_absorption(matrix, structure, continuous)?;
    Ok(Absorption {
        transient_states: result.transient_states,
        absorbing_states: result
            .closed_classes
            .iter()
            .map(|states| states[0])
            .collect(),
        probabilities: result.probabilities,
    })
}

pub(super) fn class_absorption(
    matrix: &SymbolicExprMatrix,
    structure: &ChainStructure,
    continuous: bool,
) -> Result<ClassAbsorption, MarkovError> {
    let transient_states: Vec<_> = structure.transient_states().collect();
    let closed_classes: Vec<_> = structure.closed_states().map(<[usize]>::to_vec).collect();
    let exit_rates = transient_states.iter().enumerate().flat_map(|(i, &from)| {
        closed_classes.iter().enumerate().map(move |(j, members)| {
            let total = add(members
                .iter()
                .filter_map(|&to| matrix.get(from, to).cloned()));
            (i, j, total)
        })
    });
    let exits = SymbolicExprMatrix::from_triplets(
        transient_states.len(),
        closed_classes.len(),
        exit_rates,
    )?;
    let probabilities =
        occupation_operator(matrix, continuous, &transient_states)?.solve(&exits)?;
    Ok(ClassAbsorption {
        transient_states,
        closed_classes,
        probabilities,
    })
}

pub(super) fn hitting_times(
    matrix: &SymbolicExprMatrix,
    structure: &ChainStructure,
    continuous: bool,
    target: usize,
) -> Result<Vec<MeanTime>, MarkovError> {
    let certain = structure.almost_sure_hitting(target);
    let unknown: Vec<_> = certain
        .iter()
        .enumerate()
        .filter_map(|(i, &hits)| (hits && i != target).then_some(i))
        .collect();
    let mut times = vec![MeanTime::Infinite; matrix.rows()];
    times[target] =
        MeanTime::Finite(zero().with_conditions(matrix.domain_conditions().iter().cloned()));
    if !unknown.is_empty() {
        let rhs = SymbolicExprMatrix::from_triplets(
            unknown.len(),
            1,
            (0..unknown.len()).map(|i| (i, 0, one())),
        )?;
        let solution = occupation_operator(matrix, continuous, &unknown)?.solve(&rhs)?;
        for (row, &state) in unknown.iter().enumerate() {
            times[state] = MeanTime::Finite(
                solution
                    .entry(row, 0)?
                    .with_conditions(solution.domain_conditions().iter().cloned()),
            );
        }
    }
    Ok(times)
}

pub(super) fn first_passage(
    matrix: &SymbolicExprMatrix,
    structure: &ChainStructure,
    continuous: bool,
) -> Result<Vec<Vec<MeanTime>>, MarkovError> {
    let n = matrix.rows();
    let mut rows: Vec<_> = (0..n).map(|_| Vec::with_capacity(n)).collect();
    for target in 0..matrix.rows() {
        let mut column = hitting_times(matrix, structure, continuous, target)?;
        column[target] = first_return(matrix, continuous, target, &column);
        for (row, time) in rows.iter_mut().zip(column) {
            row.push(time);
        }
    }
    Ok(rows)
}

pub(super) fn kemeny(
    matrix: &SymbolicExprMatrix,
    continuous: bool,
    stationary: &[Expr],
) -> Result<Expr, MarkovError> {
    let states: Vec<_> = (0..matrix.rows()).collect();
    let stabilized = restrict(matrix, &states, &states, |i, j| {
        add([
            operator_entry(matrix, continuous, i, j),
            stationary[j].clone(),
        ])
    })?
    .inverse()?;
    let diagonal = states
        .into_iter()
        .map(|state| stabilized.entry(state, state))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(sub(add(diagonal), one()).with_conditions(stabilized.domain_conditions().iter().cloned()))
}

fn first_return(
    matrix: &SymbolicExprMatrix,
    continuous: bool,
    target: usize,
    times: &[MeanTime],
) -> MeanTime {
    let mut rate_sum = Vec::new();
    let mut terms = vec![one()];
    for (state, time) in times.iter().enumerate() {
        if state != target
            && let Some(rate) = matrix.get(target, state)
        {
            let MeanTime::Finite(time) = time else {
                return MeanTime::Infinite;
            };
            terms.push(rate * time);
            rate_sum.push(rate.clone());
        }
    }
    let value = if continuous {
        if rate_sum.is_empty() {
            return MeanTime::Infinite;
        }
        div(add(terms), add(rate_sum))
    } else {
        add(terms)
    };
    MeanTime::Finite(value.with_conditions(matrix.domain_conditions().iter().cloned()))
}

fn occupation_operator(
    matrix: &SymbolicExprMatrix,
    continuous: bool,
    states: &[usize],
) -> Result<SymbolicExprMatrix, MarkovError> {
    restrict(matrix, states, states, |i, j| {
        operator_entry(matrix, continuous, i, j)
    })
}

fn restrict(
    matrix: &SymbolicExprMatrix,
    rows: &[usize],
    columns: &[usize],
    entry: impl Fn(usize, usize) -> Expr,
) -> Result<SymbolicExprMatrix, MarkovError> {
    let entry = &entry;
    let values = rows.iter().enumerate().flat_map(|(i, &from)| {
        columns.iter().enumerate().map(move |(j, &to)| {
            let mut value = entry(from, to);
            if (i, j) == (0, 0) {
                value = value.with_conditions(matrix.domain_conditions().iter().cloned());
            }
            (i, j, value)
        })
    });
    Ok(SymbolicExprMatrix::from_triplets(
        rows.len(),
        columns.len(),
        values,
    )?)
}
