//! Exact equivalence by breadth-first exploration of the difference representation.

use std::collections::BTreeSet;

use num_rational::BigRational;

use super::{
    SIZE_OVERFLOW, Vector, WeightedAutomaton, apply_forward, copy_vector, dot, span::Span,
    zero_vector,
};
use crate::{Budget, LogicError, LogicLimits};

impl WeightedAutomaton {
    /// Returns a shortest word of unequal weight, breaking ties by ascending
    /// symbol order, or `None` if the series agree on every word.
    ///
    /// # Errors
    ///
    /// Returns [`LogicError::LimitExceeded`] if the search exceeds the limits.
    pub fn distinguishing_word(
        &self,
        other: &Self,
        limits: &LogicLimits,
    ) -> Result<Option<Vec<char>>, LogicError> {
        let budget = &mut Budget::new(limits);
        budget.layer(1)?;
        let initial = self.difference_initial(other, budget)?;
        if self.difference_distinguishes(other, &initial, budget)? {
            return Ok(Some(Vec::new()));
        }
        let width = initial.len();
        let mut basis = Span::default();
        if !basis.insert(copy_vector(&initial, budget)?, budget)? || basis.len() == width {
            return Ok(None);
        }
        let alphabet = self.union_alphabet(other, budget)?;
        let mut reached = vec![Reached {
            row: initial,
            predecessor: None,
            depth: 1,
        }];
        let mut head = 0;
        while head < reached.len() {
            for &symbol in &alphabet {
                let depth = reached[head].depth + 1;
                budget.layer(depth)?;
                budget.tick()?;
                let row = self.difference_successor(other, &reached[head].row, symbol, budget)?;
                if self.difference_distinguishes(other, &row, budget)? {
                    return Ok(Some(witness(&reached, head, symbol, budget)?));
                }
                // If a row is dependent, a distinguishing suffix would distinguish
                // at least one of the earlier (shortlex) basis words with that suffix.
                if basis.insert(copy_vector(&row, budget)?, budget)? {
                    if basis.len() == width {
                        return Ok(None);
                    }
                    reached.push(Reached {
                        row,
                        predecessor: Some((head, symbol)),
                        depth,
                    });
                }
            }
            head += 1;
        }
        Ok(None)
    }

    /// Decides equality of the two rational word series.
    ///
    /// # Errors
    ///
    /// Returns [`LogicError::LimitExceeded`] rather than reporting equality
    /// if the decision exceeds the limits.
    pub fn equivalent(&self, other: &Self, limits: &LogicLimits) -> Result<bool, LogicError> {
        Ok(self.distinguishing_word(other, limits)?.is_none())
    }

    // The difference is block-diagonal; evaluating blocks separately avoids
    // allocating off-diagonal zero matrices or negating the final column.
    fn difference_initial(&self, other: &Self, budget: &mut Budget) -> Result<Vector, LogicError> {
        let width = self
            .dimension()
            .checked_add(other.dimension())
            .ok_or(SIZE_OVERFLOW)?;
        budget.nodes(width)?;
        budget.charge(width)?;
        Ok(self
            .initial()
            .iter()
            .chain(other.initial())
            .cloned()
            .collect())
    }

    fn difference_distinguishes(
        &self,
        other: &Self,
        row: &[BigRational],
        budget: &mut Budget,
    ) -> Result<bool, LogicError> {
        let (left, right) = row.split_at(self.dimension());
        Ok(dot(left, self.final_weights(), budget)? != dot(right, other.final_weights(), budget)?)
    }

    fn difference_successor(
        &self,
        other: &Self,
        row: &[BigRational],
        symbol: char,
        budget: &mut Budget,
    ) -> Result<Vector, LogicError> {
        let mut successor = zero_vector(row.len(), budget)?;
        let (left, right) = row.split_at(self.dimension());
        let (next_left, next_right) = successor.split_at_mut(self.dimension());
        if let Some(matrix) = self.transition(symbol) {
            apply_forward(left, matrix, next_left, budget)?;
        }
        if let Some(matrix) = other.transition(symbol) {
            apply_forward(right, matrix, next_right, budget)?;
        }
        Ok(successor)
    }

    fn union_alphabet(
        &self,
        other: &Self,
        budget: &mut Budget,
    ) -> Result<BTreeSet<char>, LogicError> {
        let mut alphabet = BTreeSet::new();
        for symbol in self.alphabet().chain(other.alphabet()) {
            budget.tick()?;
            if !alphabet.contains(&symbol) {
                budget.nodes(alphabet.len() + 1)?;
                alphabet.insert(symbol);
            }
        }
        Ok(alphabet)
    }
}

fn witness(
    reached: &[Reached],
    mut parent: usize,
    symbol: char,
    budget: &mut Budget,
) -> Result<Vec<char>, LogicError> {
    let length = reached[parent].depth;
    budget.nodes(length)?;
    budget.charge(length)?;
    let mut word = Vec::with_capacity(length);
    word.push(symbol);
    while let Some((previous, symbol)) = reached[parent].predecessor {
        word.push(symbol);
        parent = previous;
    }
    word.reverse();
    Ok(word)
}

struct Reached {
    row: Vector,
    predecessor: Option<(usize, char)>,
    depth: usize,
}
