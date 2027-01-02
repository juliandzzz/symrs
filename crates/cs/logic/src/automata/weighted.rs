//! Finite-dimensional rational representations of formal series over words.

use num_rational::BigRational;
use num_traits::Zero;
use std::collections::{BTreeMap, BTreeSet};
use symrs_algebra::RationalField;
use symrs_algebra::linear::exact_field::{FieldError, UncertifiedRational};
use symrs_algebra::linear::online_basis::{OnlineBasis, PivotDirection};
use symrs_core::Cancelled;

use crate::{Budget, LogicError, LogicLimits};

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

struct InvariantSpan {
    basis: OnlineBasis<BigRational, RationalField>,
    vectors: Matrix,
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
        budget.depth(word.len().saturating_add(1))?;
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
        budget.depth(1)?;
        let initial = self.difference_initial(other, budget)?;
        if self.difference_distinguishes(other, &initial, budget)? {
            return Ok(Some(Vec::new()));
        }
        let width = initial.len();
        let mut basis = OnlineBasis::rank_only(RationalField, PivotDirection::Ascending);
        if !insert(&mut basis, &initial, budget)? || basis.rank() == width {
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
                budget.depth(depth)?;
                budget.tick()?;
                let row = self.difference_successor(other, &reached[head].row, symbol, budget)?;
                if self.difference_distinguishes(other, &row, budget)? {
                    return Ok(Some(witness(&reached, head, symbol, budget)?));
                }
                // If a row is dependent, a distinguishing suffix would distinguish
                // at least one of the earlier (shortlex) basis words with that suffix.
                if insert(&mut basis, &row, budget)? {
                    if basis.rank() == width {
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
        let span = invariant_span(start, &self.transitions, direction, budget)?;
        check_representation_size(span.basis.rank(), self.transitions.len(), budget)?;

        let reduced_start = span.coordinates(start, budget)?;
        let reduced_end = span
            .vectors
            .iter()
            .map(|vector| dot(vector, end, budget))
            .collect::<Result<Vector, _>>()?;
        let mut transitions = BTreeMap::new();
        for (&symbol, matrix) in &self.transitions {
            budget.tick()?;
            let mut reduced = span
                .vectors
                .iter()
                .map(|vector| span.coordinates(&direction.image(vector, matrix, budget)?, budget))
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

fn invariant_span(
    start: &[BigRational],
    transitions: &BTreeMap<char, Matrix>,
    direction: Direction,
    budget: &mut Budget,
) -> Result<InvariantSpan, LogicError> {
    budget.depth(1)?;
    let mut basis = OnlineBasis::new(RationalField, PivotDirection::Ascending);
    let mut vectors = Vec::new();
    if insert(&mut basis, start, budget)? {
        vectors.push(copy_vector(start, budget)?);
    }
    let mut first = 0;
    let mut depth = 1;
    while first < vectors.len() && vectors.len() < start.len() && !transitions.is_empty() {
        depth += 1;
        budget.depth(depth)?;
        let end = vectors.len();
        for i in first..end {
            for matrix in transitions.values() {
                budget.tick()?;
                let image = direction.image(&vectors[i], matrix, budget)?;
                if insert(&mut basis, &image, budget)? {
                    vectors.push(image);
                    if vectors.len() == start.len() {
                        return Ok(InvariantSpan { basis, vectors });
                    }
                }
            }
        }
        first = end;
    }
    Ok(InvariantSpan { basis, vectors })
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

impl InvariantSpan {
    fn coordinates(
        &self,
        vector: &[BigRational],
        budget: &mut Budget,
    ) -> Result<Vector, LogicError> {
        let input = sparse(vector, budget)?;
        let coefficients = basis_work(budget, |mut meter| {
            self.basis.coordinates_metered(input, &mut meter)
        })?
        .ok_or(LogicError::CertificateFailure(
            "vector outside the closed span",
        ))?;
        let mut coordinates = zero_vector(self.basis.rank(), budget)?;
        for (index, value) in coefficients {
            coordinates[index] = value;
        }
        Ok(coordinates)
    }
}

fn insert<const TRACK: bool>(
    basis: &mut OnlineBasis<BigRational, RationalField, usize, TRACK>,
    vector: &[BigRational],
    budget: &mut Budget,
) -> Result<bool, LogicError> {
    let input = sparse(vector, budget)?;
    let pivot = basis_work(budget, |mut meter| basis.insert_metered(input, &mut meter))?;
    if pivot.is_none() {
        return Ok(false);
    }
    budget.nodes(
        basis
            .rank()
            .checked_mul(vector.len() + 1)
            .ok_or(SIZE_OVERFLOW)?,
    )?;
    Ok(true)
}

fn sparse(
    vector: &[BigRational],
    budget: &mut Budget,
) -> Result<BTreeMap<usize, BigRational>, LogicError> {
    budget.nodes(vector.len())?;
    budget.charge(vector.len())?;
    Ok(vector
        .iter()
        .enumerate()
        .filter(|(_, x)| !x.is_zero())
        .map(|(i, x)| (i, x.clone()))
        .collect())
}

fn basis_work<T>(
    budget: &mut Budget,
    run: impl FnOnce(
        &mut dyn FnMut(usize) -> Result<(), Cancelled>,
    ) -> Result<T, FieldError<UncertifiedRational>>,
) -> Result<T, LogicError> {
    let mut failure = None;
    let result = run(&mut |steps| {
        budget.charge(steps).map_err(|error| {
            failure = Some(error);
            Cancelled::requested()
        })
    });
    result.map_err(|error| match error {
        FieldError::Cancelled(e) => failure.unwrap_or_else(|| e.into()),
        _ => LogicError::CertificateFailure("invalid rational basis"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigInt;

    const LIMITS: LogicLimits = LogicLimits {
        max_steps: 20_000,
        max_nodes: 1_000,
        max_depth: 32,
    };

    #[test]
    fn evaluates_epsilon_and_ordered_products_exactly() {
        let automaton = WeightedAutomaton::new(
            vec![q(1, 2), z(0)],
            BTreeMap::from([
                ('a', vec![vec![z(0), q(2, 3)], vec![z(0), z(0)]]),
                ('b', vec![vec![z(0), z(0)], vec![q(-9, 5), z(0)]]),
            ]),
            vec![q(1, 3), z(0)],
            &LIMITS,
        )
        .unwrap();
        assert_eq!(automaton.word_weight(&[], &LIMITS).unwrap(), q(1, 6));
        assert_eq!(
            automaton.word_weight(&['a', 'b'], &LIMITS).unwrap(),
            q(-1, 5)
        );
        assert_eq!(automaton.word_weight(&['b', 'a'], &LIMITS).unwrap(), z(0));
        assert_eq!(
            automaton.word_weight(&['a', 'β', 'b'], &LIMITS).unwrap(),
            z(0)
        );
    }

    #[test]
    fn rejects_non_square_transitions_and_vector_mismatch() {
        for (transitions, final_weights) in [
            (BTreeMap::new(), vec![]),
            (BTreeMap::from([('a', vec![])]), vec![z(1)]),
            (BTreeMap::from([('a', vec![vec![]])]), vec![z(1)]),
        ] {
            assert!(matches!(
                WeightedAutomaton::new(vec![z(1)], transitions, final_weights, &LIMITS),
                Err(LogicError::InvalidInput(_)),
            ));
        }
    }

    #[test]
    fn rejects_zero_denominator_and_reduces_uncanonical_coefficients() {
        assert!(matches!(
            WeightedAutomaton::new(
                vec![z(1)],
                BTreeMap::from([('a', vec![vec![BigRational::new_raw(1.into(), 0.into())]])]),
                vec![z(1)],
                &LIMITS,
            ),
            Err(LogicError::InvalidInput(_)),
        ));
        let automaton = WeightedAutomaton::new(
            vec![BigRational::new_raw(6.into(), (-8).into())],
            BTreeMap::new(),
            vec![z(1)],
            &LIMITS,
        )
        .unwrap();
        assert_eq!(automaton.initial()[0].numer(), &BigInt::from(-3));
        assert_eq!(automaton.initial()[0].denom(), &BigInt::from(4));
        assert_eq!(automaton.word_weight(&[], &LIMITS).unwrap(), q(-3, 4));
    }

    #[test]
    fn minimization_discards_unreachable_and_unobservable_directions() {
        let automaton = WeightedAutomaton::new(
            vec![z(1), z(0), z(0), z(0)],
            BTreeMap::from([
                (
                    'a',
                    matrix([[0, 2, 1, 0], [3, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 2]]),
                ),
                (
                    'b',
                    matrix([[1, 0, 0, 0], [1, 1, 2, 0], [0, 0, 2, 0], [0, 0, 0, 3]]),
                ),
            ]),
            vec![z(1), z(0), z(0), z(1)],
            &LIMITS,
        )
        .unwrap();
        let minimal = automaton.minimize(&LIMITS).unwrap();
        let weight = |w: &[char]| automaton.word_weight(w, &LIMITS).unwrap();
        // The ε,a by ε,a Hankel minor certifies rank at least two.
        assert_eq!(
            weight(&[]) * weight(&['a', 'a']) - weight(&['a']).pow(2),
            z(6)
        );
        assert_eq!(minimal.dimension(), 2);
        assert!(automaton.equivalent(&minimal, &LIMITS).unwrap());
        assert_eq!(minimal.minimize(&LIMITS).unwrap().dimension(), 2);
        for word in words(&['a', 'b'], 5) {
            assert_eq!(
                minimal.word_weight(&word, &LIMITS).unwrap(),
                weight(&word),
                "{word:?}"
            );
        }
    }

    #[test]
    fn minimizes_the_zero_series_to_dimension_zero_and_keeps_alphabet() {
        let hidden = WeightedAutomaton::new(
            vec![z(1), z(0)],
            BTreeMap::from([('x', matrix([[2, 0], [0, 3]]))]),
            vec![z(0), z(1)],
            &LIMITS,
        )
        .unwrap();
        let minimal = hidden.minimize(&LIMITS).unwrap();
        assert_eq!(minimal.dimension(), 0);
        assert_eq!(minimal.alphabet().collect::<Vec<_>>(), vec!['x']);
        assert!(minimal.transition('x').unwrap().is_empty());
        assert!(hidden.equivalent(&zero(), &LIMITS).unwrap());
        assert!(minimal.equivalent(&zero(), &LIMITS).unwrap());
    }

    #[test]
    fn empty_alphabet_and_epsilon_witness_are_handled() {
        let weighted_epsilon = singleton(&[], q(-5, 17));
        assert_eq!(weighted_epsilon.minimize(&LIMITS).unwrap().dimension(), 1);
        assert_eq!(
            weighted_epsilon
                .distinguishing_word(&zero(), &LIMITS)
                .unwrap(),
            Some(vec![])
        );
        assert_eq!(weighted_epsilon.word_weight(&['x'], &LIMITS).unwrap(), z(0));
    }

    #[test]
    fn distinguishes_on_the_union_of_alphabets_in_shortlex_order() {
        let left = singleton(&['β', 'a'], q(2, 7));
        let right = singleton(&['a', 'β'], q(2, 7));
        assert_eq!(
            left.distinguishing_word(&right, &LIMITS).unwrap(),
            Some(vec!['a', 'β'])
        );
        let disjoint = singleton(&['c'], z(-1));
        assert_eq!(
            left.distinguishing_word(&disjoint, &LIMITS).unwrap(),
            Some(vec!['c'])
        );
        assert!(!left.equivalent(&right, &LIMITS).unwrap());
    }

    #[test]
    fn finds_a_late_witness_with_weight_below_binary64_range() {
        let word = ['z', 'a', 'z', 'b', 'a', 'b'];
        let tiny = BigRational::new(1.into(), BigInt::from(1) << 1100usize);
        let automaton = singleton(&word, tiny.clone());
        assert_eq!(automaton.word_weight(&word, &LIMITS).unwrap(), tiny);
        assert_eq!(
            automaton.distinguishing_word(&zero(), &LIMITS).unwrap(),
            Some(word.to_vec())
        );
        // Prefixes and complementary suffixes of the singleton exhibit a full-rank
        // diagonal Hankel submatrix of order word.len() + 1.
        assert_eq!(automaton.minimize(&LIMITS).unwrap().dimension(), 7);
    }

    #[test]
    fn limits_refuse_to_equate_or_minimize_an_unfinished_search() {
        let automaton = singleton(&['a', 'b', 'a'], z(1));
        let depth = LogicLimits {
            max_depth: 3,
            ..LIMITS
        };
        assert!(matches!(
            automaton.equivalent(&zero(), &depth),
            Err(LogicError::LimitExceeded(_))
        ));
        assert!(matches!(
            automaton.minimize(&depth),
            Err(LogicError::LimitExceeded(_))
        ));
        assert!(matches!(
            automaton.word_weight(&['a', 'b', 'a'], &depth),
            Err(LogicError::LimitExceeded(_))
        ));
        let steps = LogicLimits {
            max_steps: 0,
            ..LIMITS
        };
        assert!(matches!(
            automaton.distinguishing_word(&zero(), &steps),
            Err(LogicError::LimitExceeded(_))
        ));
        let nodes = LogicLimits {
            max_nodes: 5,
            ..LIMITS
        };
        assert!(matches!(
            automaton.equivalent(&zero(), &nodes),
            Err(LogicError::LimitExceeded(_))
        ));
        assert!(matches!(
            automaton.minimize(&nodes),
            Err(LogicError::LimitExceeded(_))
        ));
        assert!(matches!(
            WeightedAutomaton::new(
                vec![z(1)],
                BTreeMap::from([('a', matrix([[1]]))]),
                vec![z(1)],
                &LogicLimits {
                    max_nodes: 4,
                    ..LIMITS
                }
            ),
            Err(LogicError::LimitExceeded(_)),
        ));
    }

    #[test]
    fn iterative_word_evaluation_honors_a_depth_limit_above_128() {
        let automaton = WeightedAutomaton::new(
            vec![z(1)],
            BTreeMap::from([('a', matrix([[2]]))]),
            vec![z(1)],
            &LIMITS,
        )
        .unwrap();
        let word = ['a'; 130];
        let limits = LogicLimits {
            max_depth: word.len() + 1,
            ..LIMITS
        };
        assert_eq!(
            automaton.word_weight(&word, &limits).unwrap(),
            z(2).pow(130)
        );
        assert!(matches!(
            automaton.word_weight(&word, &LIMITS),
            Err(LogicError::LimitExceeded(_))
        ));
    }

    #[test]
    fn span_witness_agrees_with_exhaustive_shortlex_on_small_automata() {
        for seed in 0..24 {
            let left = generated(seed, 2 + seed as usize % 2);
            let right = generated(97 + seed, 2 + (seed as usize + 1) % 2);
            let bound = left.dimension() + right.dimension() - 1;
            let shortest = words(&['a', 'b'], bound).into_iter().find(|word| {
                left.word_weight(word, &LIMITS).unwrap()
                    != right.word_weight(word, &LIMITS).unwrap()
            });
            assert_eq!(
                left.distinguishing_word(&right, &LIMITS).unwrap(),
                shortest,
                "seed {seed}"
            );
            let min = left.minimize(&LIMITS).unwrap();
            assert!(left.equivalent(&min, &LIMITS).unwrap(), "seed {seed}");
            for word in words(&['a', 'b'], left.dimension() + min.dimension() - 1) {
                assert_eq!(
                    left.word_weight(&word, &LIMITS).unwrap(),
                    min.word_weight(&word, &LIMITS).unwrap(),
                    "seed {seed}, word {word:?}"
                );
            }
        }
    }

    fn singleton(word: &[char], weight: BigRational) -> WeightedAutomaton {
        let dim = word.len() + 1;
        let mut transitions = BTreeMap::new();
        for (i, &symbol) in word.iter().enumerate() {
            let matrix = transitions
                .entry(symbol)
                .or_insert_with(|| vec![vec![z(0); dim]; dim]);
            matrix[i][i + 1] = z(1);
        }
        let mut initial = vec![z(0); dim];
        initial[0] = z(1);
        let mut final_weights = vec![z(0); dim];
        final_weights[dim - 1] = weight;
        WeightedAutomaton::new(initial, transitions, final_weights, &LIMITS).unwrap()
    }

    fn zero() -> WeightedAutomaton {
        WeightedAutomaton::new(Vec::new(), BTreeMap::new(), Vec::new(), &LIMITS).unwrap()
    }

    fn matrix<const N: usize>(rows: [[i64; N]; N]) -> Matrix {
        rows.into_iter()
            .map(|row| row.into_iter().map(z).collect())
            .collect()
    }

    fn q(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    fn z(n: i64) -> BigRational {
        BigRational::from_integer(n.into())
    }

    fn words(alphabet: &[char], max_length: usize) -> Vec<Vec<char>> {
        let mut all = vec![vec![]];
        let mut first = 0;
        for _ in 0..max_length {
            let end = all.len();
            for i in first..end {
                for &symbol in alphabet {
                    let mut next = all[i].clone();
                    next.push(symbol);
                    all.push(next);
                }
            }
            first = end;
        }
        all
    }

    fn generated(mut state: u32, n: usize) -> WeightedAutomaton {
        let mut vector = || {
            (0..n)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    q(
                        i64::from((state >> 16) % 7) - 3,
                        i64::from((state >> 24) % 5) + 1,
                    )
                })
                .collect::<Vector>()
        };
        // Start and finish on different coordinates so every pair agrees on ε.
        let mut initial = vec![z(0); n];
        initial[n - 1] = z(1);
        let mut final_weights = vec![z(0); n];
        final_weights[0] = z(-1);
        let transitions = ['a', 'b']
            .into_iter()
            .map(|symbol| (symbol, (0..n).map(|_| vector()).collect()))
            .collect();
        WeightedAutomaton::new(initial, transitions, final_weights, &LIMITS).unwrap()
    }
}
