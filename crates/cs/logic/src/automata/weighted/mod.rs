//! Finite-dimensional rational representations of formal series over words.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::Zero;

use crate::{Budget, LogicError, LogicLimits};

mod equivalence;
mod minimize;
mod span;

/// An exact linear representation of a word series over the rationals.
///
/// In dimension `n`, the weight of `a₁⋯aₖ` is `initial · M[a₁] · … · M[aₖ] · final`,
/// where the empty product is the identity. Symbols with no matrix act as zero,
/// so automata with different alphabets can still be equivalent. Dimension zero
/// represents the zero series.
///
/// Limits bound structural sizes and rational arithmetic steps, not the bit
/// lengths of arbitrary-precision coefficients. Search depth counts the empty
/// word as depth one.
#[derive(Clone, Debug)]
pub struct WeightedAutomaton {
    initial: Vector,
    transitions: BTreeMap<char, Matrix>,
    final_weights: Vector,
}

impl WeightedAutomaton {
    /// Builds a representation from its initial row, symbol matrices (given by
    /// rows), and final column.
    ///
    /// # Errors
    ///
    /// Returns [`LogicError::InvalidInput`] for incompatible dimensions or
    /// zero denominators, and [`LogicError::LimitExceeded`] when validation
    /// exceeds the limits.
    pub fn new(
        mut initial: Vec<BigRational>,
        mut transitions: BTreeMap<char, Vec<Vec<BigRational>>>,
        mut final_weights: Vec<BigRational>,
        limits: &LogicLimits,
    ) -> Result<Self, LogicError> {
        let mut budget = Budget::new(limits);
        let n = initial.len();
        if final_weights.len() != n {
            return Err(LogicError::InvalidInput(format!(
                "weighted automaton has {n} initial weights and {} final weights",
                final_weights.len()
            )));
        }
        check_representation_size(n, transitions.len(), &budget)?;
        for (&symbol, matrix) in &transitions {
            budget.tick()?;
            if matrix.len() != n {
                return Err(LogicError::InvalidInput(format!(
                    "matrix for {symbol:?} has {} rows, expected {n}",
                    matrix.len()
                )));
            }
            for (i, row) in matrix.iter().enumerate() {
                budget.tick()?;
                if row.len() != n {
                    return Err(LogicError::InvalidInput(format!(
                        "row {i} of the matrix for {symbol:?} has {} entries, expected {n}",
                        row.len()
                    )));
                }
            }
        }
        for row in std::iter::once(&mut initial)
            .chain(std::iter::once(&mut final_weights))
            .chain(transitions.values_mut().flatten())
        {
            for weight in row {
                budget.tick()?;
                normalize_weight(weight)?;
            }
        }
        Ok(Self {
            initial,
            transitions,
            final_weights,
        })
    }

    /// The dimension of this representation (not necessarily minimal).
    pub fn dimension(&self) -> usize {
        self.initial.len()
    }

    /// The explicitly represented alphabet, in ascending symbol order.
    pub fn alphabet(&self) -> impl ExactSizeIterator<Item = char> + '_ {
        self.transitions.keys().copied()
    }

    /// The initial row vector.
    pub fn initial(&self) -> &[BigRational] {
        &self.initial
    }

    /// The final column vector.
    pub fn final_weights(&self) -> &[BigRational] {
        &self.final_weights
    }

    /// The matrix for a symbol, given by rows, or `None` for an absent symbol.
    pub fn transition(&self, symbol: char) -> Option<&[Vec<BigRational>]> {
        self.transitions.get(&symbol).map(Vec::as_slice)
    }

    /// Evaluates a word exactly, including the empty word.
    ///
    /// # Errors
    ///
    /// Returns [`LogicError::LimitExceeded`] if evaluation exceeds the limits.
    pub fn word_weight(
        &self,
        word: &[char],
        limits: &LogicLimits,
    ) -> Result<BigRational, LogicError> {
        let mut budget = Budget::new(limits);
        budget.layer(word.len().saturating_add(1))?;
        budget.charge(word.len())?;
        if word.is_empty() {
            return dot(&self.initial, &self.final_weights, &mut budget);
        }
        let mut row = copy_vector(&self.initial, &mut budget)?;
        let mut next = zero_vector(self.dimension(), &mut budget)?;
        for &symbol in word {
            let Some(matrix) = self.transition(symbol) else {
                return Ok(BigRational::zero());
            };
            apply_forward(&row, matrix, &mut next, &mut budget)?;
            std::mem::swap(&mut row, &mut next);
        }
        dot(&row, &self.final_weights, &mut budget)
    }
}

type Vector = Vec<BigRational>;
type Matrix = Vec<Vector>;

const SIZE_OVERFLOW: LogicError = LogicError::LimitExceeded("weighted automaton size");

fn check_representation_size(n: usize, symbols: usize, budget: &Budget) -> Result<(), LogicError> {
    let size = n
        .checked_add(1)
        .and_then(|width| n.checked_mul(width))
        .and_then(|matrix| matrix.checked_add(1))
        .and_then(|matrix| matrix.checked_mul(symbols))
        .and_then(|matrices| matrices.checked_add(n))
        .and_then(|size| size.checked_add(n))
        .ok_or(SIZE_OVERFLOW)?;
    budget.nodes(size)
}

fn normalize_weight(weight: &mut BigRational) -> Result<(), LogicError> {
    if weight.denom().is_zero() {
        return Err(LogicError::InvalidInput(
            "weighted automaton coefficient has zero denominator".into(),
        ));
    }
    let (numerator, denominator) = std::mem::take(weight).into_raw();
    *weight = BigRational::new(numerator, denominator);
    Ok(())
}

fn copy_vector(vector: &[BigRational], budget: &mut Budget) -> Result<Vector, LogicError> {
    budget.nodes(vector.len())?;
    budget.charge(vector.len())?;
    Ok(vector.to_vec())
}

fn zero_vector(len: usize, budget: &mut Budget) -> Result<Vector, LogicError> {
    budget.nodes(len)?;
    budget.charge(len)?;
    Ok(vec![BigRational::zero(); len])
}

fn apply_forward(
    vector: &[BigRational],
    matrix: &[Vector],
    result: &mut [BigRational],
    budget: &mut Budget,
) -> Result<(), LogicError> {
    budget.charge(vector.len())?;
    result.fill(BigRational::zero());
    for (coefficient, row) in vector.iter().zip(matrix) {
        if coefficient.is_zero() {
            continue;
        }
        budget.charge(row.len())?;
        for (sum, entry) in result.iter_mut().zip(row) {
            if !entry.is_zero() {
                *sum += coefficient * entry;
            }
        }
    }
    Ok(())
}

fn dot(
    left: &[BigRational],
    right: &[BigRational],
    budget: &mut Budget,
) -> Result<BigRational, LogicError> {
    budget.charge(left.len())?;
    let mut result = BigRational::zero();
    for (x, y) in left.iter().zip(right) {
        if !x.is_zero() && !y.is_zero() {
            result += x * y;
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests;
