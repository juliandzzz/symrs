//! Schützenberger–Fliess reduction over the rational field.

use std::collections::BTreeMap;

use num_rational::BigRational;

use super::{
    Matrix, Vector, WeightedAutomaton, apply_forward, check_representation_size, copy_vector, dot,
    span::Span, zero_vector,
};
use crate::{Budget, LogicError, LogicLimits};

impl WeightedAutomaton {
    /// Constructs an equivalent representation of dimension equal to the
    /// Hankel rank by exact forward and backward reduction.
    ///
    /// # Errors
    ///
    /// Returns [`LogicError::LimitExceeded`] if minimization exceeds the limits.
    pub fn minimize(&self, limits: &LogicLimits) -> Result<Self, LogicError> {
        let budget = &mut Budget::new(limits);
        let forward = self.reduce(Direction::Forward, budget)?;
        // After forward reduction, the reachable rows span the whole state space,
        // so the observable columns have dimension exactly the Hankel rank.
        forward.reduce(Direction::Backward, budget)
    }

    fn reduce(&self, direction: Direction, budget: &mut Budget) -> Result<Self, LogicError> {
        let (start, end) = match direction {
            Direction::Forward => (self.initial(), self.final_weights()),
            Direction::Backward => (self.final_weights(), self.initial()),
        };
        let basis = invariant_span(start, &self.transitions, direction, budget)?;
        check_representation_size(basis.len(), self.transitions.len(), budget)?;

        let reduced_start = basis.coordinates(copy_vector(start, budget)?, budget)?;
        let reduced_end = basis
            .vectors()
            .map(|vector| dot(vector, end, budget))
            .collect::<Result<Vector, _>>()?;
        let mut transitions = BTreeMap::new();
        for (&symbol, matrix) in &self.transitions {
            budget.tick()?;
            let mut reduced = basis
                .vectors()
                .map(|vector| basis.coordinates(direction.image(vector, matrix, budget)?, budget))
                .collect::<Result<Matrix, _>>()?;
            if let Direction::Backward = direction {
                transpose(&mut reduced, budget)?;
            }
            transitions.insert(symbol, reduced);
        }
        let (initial, final_weights) = match direction {
            Direction::Forward => (reduced_start, reduced_end),
            Direction::Backward => (reduced_end, reduced_start),
        };
        Ok(Self {
            initial,
            transitions,
            final_weights,
        })
    }
}

fn invariant_span(
    start: &[BigRational],
    transitions: &BTreeMap<char, Matrix>,
    direction: Direction,
    budget: &mut Budget,
) -> Result<Span, LogicError> {
    budget.layer(1)?;
    let mut basis = Span::default();
    basis.insert(copy_vector(start, budget)?, budget)?;
    let mut first = 0;
    let mut depth = 1;
    while first < basis.len() && basis.len() < start.len() && !transitions.is_empty() {
        depth += 1;
        budget.layer(depth)?;
        let end = basis.len();
        for i in first..end {
            for matrix in transitions.values() {
                budget.tick()?;
                let image = direction.image(basis.vector(i), matrix, budget)?;
                basis.insert(image, budget)?;
                if basis.len() == start.len() {
                    return Ok(basis);
                }
            }
        }
        first = end;
    }
    Ok(basis)
}

fn transpose(matrix: &mut [Vector], budget: &mut Budget) -> Result<(), LogicError> {
    for i in 1..matrix.len() {
        budget.charge(i)?;
        let (above, current) = matrix.split_at_mut(i);
        for (j, row) in above.iter_mut().enumerate() {
            std::mem::swap(&mut row[i], &mut current[0][j]);
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Direction {
    Forward,
    Backward,
}

impl Direction {
    fn image(
        self,
        vector: &[BigRational],
        matrix: &[Vector],
        budget: &mut Budget,
    ) -> Result<Vector, LogicError> {
        match self {
            Self::Forward => {
                let mut result = zero_vector(vector.len(), budget)?;
                apply_forward(vector, matrix, &mut result, budget)?;
                Ok(result)
            }
            Self::Backward => {
                budget.nodes(vector.len())?;
                matrix.iter().map(|row| dot(row, vector, budget)).collect()
            }
        }
    }
}
