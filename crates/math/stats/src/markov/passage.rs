//! Occupation matrices, absorption, and finite or infinite passage times.

use symrs::SymbolicExprMatrix;
use symrs_core::Expr;

use super::{algebra::operator_entry, error::MarkovError, topology::ChainStructure};
use crate::expressions::{add, div, neg, one, sub, zero};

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
    let mut anchors = vec![None; n];
    for class in structure.closed_states() {
        for &state in class {
            anchors[state] = Some(class[0]);
        }
    }
    let green = anchored_inverse(matrix, continuous, &anchors)?;
    // The transient block is the fundamental matrix. Its row sums are the
    // expected times to enter a closed class (zero within those classes).
    let transient: Vec<_> = structure.transient_states().collect();
    let mut entry_times = Vec::with_capacity(n);
    for i in 0..n {
        symrs_core::check_cancelled()?;
        entry_times.push(add(transient
            .iter()
            .filter_map(|&j| green.get(i, j).cloned())));
    }
    let mut rows: Vec<_> = (0..n).map(|_| Vec::with_capacity(n)).collect();
    for (target, anchor) in anchors.into_iter().enumerate() {
        symrs_core::check_cancelled()?;
        let certain = (!structure.is_irreducible()).then(|| structure.almost_sure_hitting(target));
        let mass = anchor.map(|root| green.entry(root, target)).transpose()?;
        let diagonal = green.entry(target, target)?;
        for (i, row) in rows.iter_mut().enumerate() {
            let time = if i == target {
                first_return(matrix, continuous, target, mass.as_ref())
            } else if certain.as_ref().is_some_and(|hits| !hits[i]) {
                None
            } else if let Some(pi) = &mass {
                let difference = sub(diagonal.clone(), green.entry(i, target)?);
                Some(add([entry_times[i].clone(), div(difference, pi.clone())]))
            } else {
                // Almost-sure passage through a transient target splits the
                // expected time to enter a closed class by the strong Markov property.
                Some(sub(entry_times[i].clone(), entry_times[target].clone()))
            };
            row.push(time.map_or(MeanTime::Infinite, |value| {
                MeanTime::Finite(value.with_conditions(green.domain_conditions().iter().cloned()))
            }));
        }
    }
    Ok(rows)
}

pub(super) fn kemeny(matrix: &SymbolicExprMatrix, continuous: bool) -> Result<Expr, MarkovError> {
    let green = anchored_inverse(matrix, continuous, &vec![Some(0); matrix.rows()])?;
    let diagonal = (0..matrix.rows()).filter_map(|i| green.get(i, i).cloned());
    Ok(sub(add(diagonal), one()).with_conditions(green.domain_conditions().iter().cloned()))
}

// For L = I-P or -Q, invert L + Σ_C 1_C e_rᵀ with one anchor r per closed
// class C. Multiplying on the left by π_C shows that row r of G is π_C.
// Thus L G[:,j] = e_j - π_C[j] 1_C for j in C, including periodic classes.
fn anchored_inverse(
    matrix: &SymbolicExprMatrix,
    continuous: bool,
    anchors: &[Option<usize>],
) -> Result<SymbolicExprMatrix, MarkovError> {
    let states: Vec<_> = (0..matrix.rows()).collect();
    let operator = restrict(matrix, &states, &states, |i, j| {
        let entry = operator_entry(matrix, continuous, i, j);
        if anchors[i] == Some(j) {
            add([entry, one()])
        } else {
            entry
        }
    })?;
    Ok(operator.inverse()?)
}

fn first_return(
    matrix: &SymbolicExprMatrix,
    continuous: bool,
    target: usize,
    mass: Option<&Expr>,
) -> Option<Expr> {
    let pi = mass?;
    let frequency = if continuous {
        pi * &neg(matrix.get(target, target)?.clone())
    } else {
        pi.clone()
    };
    Some(div(one(), frequency))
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
