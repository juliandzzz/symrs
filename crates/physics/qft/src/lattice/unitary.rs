use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;

use super::combinatorics::{
    Characters, class_counts, cycle_type, factorial, partitions, permutations, standard_tableaux,
};
use super::rational_function::{evaluate_linear_fractions, sum_linear_fractions};
use super::{
    DimensionRational, LatticeError, MAX_REPEATED_ENTRY_ORDER, MatrixEntry, check_dimension,
    check_entries, check_order, checked_cycle_type,
};

/// A balanced product of entries and conjugated entries from one Haar-distributed link.
#[derive(Debug, Clone, Copy)]
pub struct BalancedLink<'a> {
    entries: &'a [MatrixEntry],
    conjugates: &'a [MatrixEntry],
}

/// The U(N) Weingarten function for a permutation given by its cycle lengths.
///
/// The order is their sum, with `[]` for the empty permutation.
///
/// # Errors
/// Rejects zero cycle lengths and orders above [`MAX_WEINGARTEN_ORDER`](super::MAX_WEINGARTEN_ORDER).
pub fn unitary_weingarten(cycle_lengths: &[usize]) -> Result<DimensionRational, LatticeError> {
    let cycles = checked_cycle_type(cycle_lengths)?;
    let order = cycles.iter().sum();
    Ok(sum_linear_fractions(spectrum(
        order,
        BTreeMap::from([(cycles, 1)]),
        order,
    )))
}

/// A numeric U(N) Weingarten value, using the Moore–Penrose inverse when the Gram matrix is singular.
///
/// # Errors
/// Rejects dimension zero, zero cycle lengths, or orders above [`MAX_WEINGARTEN_ORDER`](super::MAX_WEINGARTEN_ORDER).
pub fn unitary_weingarten_at(
    cycle_lengths: &[usize],
    dimension: usize,
) -> Result<BigRational, LatticeError> {
    check_dimension(dimension)?;
    let cycles = checked_cycle_type(cycle_lengths)?;
    let order = cycles.iter().sum();
    Ok(evaluate_linear_fractions(
        spectrum(order, BTreeMap::from([(cycles, 1)]), dimension),
        dimension,
    ))
}

impl<'a> BalancedLink<'a> {
    /// Forms a balanced link, subject to the generic order ceiling.
    ///
    /// Orders above [`MAX_WEINGARTEN_ORDER`](super::MAX_WEINGARTEN_ORDER)
    /// are accepted only when every entry and conjugate is the same matrix
    /// element; that moment is a beta integral and is evaluated directly up to
    /// [`MAX_REPEATED_ENTRY_ORDER`](super::MAX_REPEATED_ENTRY_ORDER).
    ///
    /// # Errors
    /// Rejects differing lengths or an order above the applicable ceiling.
    pub fn new(
        entries: &'a [MatrixEntry],
        conjugates: &'a [MatrixEntry],
    ) -> Result<Self, LatticeError> {
        if entries.len() != conjugates.len() {
            return Err(LatticeError::Unbalanced {
                entries: entries.len(),
                conjugates: conjugates.len(),
            });
        }
        let link = Self {
            entries,
            conjugates,
        };
        if let Some(order) = link.repeated_entry_order() {
            if order > MAX_REPEATED_ENTRY_ORDER {
                return Err(LatticeError::RepeatedEntryOrder);
            }
        } else {
            check_order(entries.len())?;
        }
        Ok(link)
    }

    /// The link order when every factor is one repeated matrix entry.
    fn repeated_entry_order(&self) -> Option<usize> {
        let &first = self.entries.first()?;
        (self.entries.iter().all(|&entry| entry == first)
            && self.conjugates.iter().all(|&entry| entry == first))
        .then_some(self.entries.len())
    }

    fn repeated_entry_terms(order: usize) -> Vec<(BigRational, Vec<i32>)> {
        // E|U_ab|^(2n) = n! / ∏_(j=0)^(n-1) (N + j) is the Beta(1, N−1) moment.
        let shifts = (0..order)
            .map(|shift| i32::try_from(shift).expect("balanced link order fits i32"))
            .collect();
        vec![(BigRational::from_integer(factorial(order)), shifts)]
    }

    /// Exact symbolic U(N) (equivalently, balanced SU(N)) moment in generic dimension.
    /// Entry indices are zero-based labels; all must exist in the chosen dimension.
    pub fn symbolic_moment(self) -> DimensionRational {
        if let Some(order) = self.repeated_entry_order() {
            return sum_linear_fractions(Self::repeated_entry_terms(order));
        }
        let order = self.entries.len();
        sum_linear_fractions(spectrum(order, self.class_counts(), order))
    }

    /// The exact U(N) or SU(N) integral with normalized Haar measure.
    /// A balanced monomial is invariant under the global U(1) phase, so the two groups agree.
    ///
    /// # Errors
    /// Rejects dimension zero and out-of-bounds indices.
    pub fn moment(self, dimension: usize) -> Result<BigRational, LatticeError> {
        check_dimension(dimension)?;
        self.moment_at_positive_dimension(dimension)
    }

    fn moment_at_positive_dimension(self, dimension: usize) -> Result<BigRational, LatticeError> {
        check_entries(dimension, self.entries.iter().chain(self.conjugates))?;
        if let Some(order) = self.repeated_entry_order() {
            return Ok(evaluate_linear_fractions(
                Self::repeated_entry_terms(order),
                dimension,
            ));
        }
        Ok(evaluate_linear_fractions(
            spectrum(self.entries.len(), self.class_counts(), dimension),
            dimension,
        ))
    }

    fn class_counts(self) -> BTreeMap<Vec<usize>, u64> {
        let order = self.entries.len();
        let perms = permutations(order);
        let matching_rows = perms
            .iter()
            .filter_map(|perm| {
                let mut inverse = vec![0; order];
                for (i, &j) in perm.iter().enumerate() {
                    if self.entries[i].0 != self.conjugates[j].0 {
                        return None;
                    }
                    inverse[j] = i;
                }
                Some(inverse)
            })
            .collect::<Vec<_>>();
        let matching_cols = perms
            .iter()
            .filter(|perm| {
                perm.iter()
                    .enumerate()
                    .all(|(i, &j)| self.entries[i].1 == self.conjugates[j].1)
            })
            .collect::<Vec<_>>();
        class_counts(&matching_rows, &matching_cols, |rows, cols| {
            cycle_type(order, |i| rows[cols[i]])
        })
    }
}

/// Integrates a product of balanced factors assigned to distinct independent Haar links.
/// Returns one for the empty product. All links have the same dimension.
///
/// # Errors
/// Rejects dimension zero or out-of-bounds indices on any link.
pub fn independent_link_moment(
    dimension: usize,
    links: &[BalancedLink<'_>],
) -> Result<BigRational, LatticeError> {
    check_dimension(dimension)?;
    links
        .iter()
        .map(|link| link.moment_at_positive_dimension(dimension))
        .product()
}

fn spectrum(
    order: usize,
    counts: BTreeMap<Vec<usize>, u64>,
    max_rows: usize,
) -> Vec<(BigRational, Vec<i32>)> {
    if counts.is_empty() {
        return Vec::new();
    }
    // The nonzero Gram eigenvalue on the λ isotypic component is the content product.
    let normalization = factorial(order);
    let mut characters = Characters::default();
    partitions(order)
        .iter()
        .filter(|shape| shape.len() <= max_rows)
        .map(|shape| {
            let character_sum = counts
                .iter()
                .map(|(cycles, &count)| BigInt::from(characters.value(shape, cycles)) * count)
                .sum::<BigInt>();
            let weight = BigRational::new(
                standard_tableaux(shape) * character_sum,
                normalization.clone(),
            );
            let shifts = (0_i32..)
                .zip(shape)
                .flat_map(|(row, &width)| (0_i32..).take(width).map(move |col| col - row))
                .collect();
            (weight, shifts)
        })
        .collect()
}
