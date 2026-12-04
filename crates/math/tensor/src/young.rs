//! Exact Young projectors and column Garnir relations on named free axes.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use symrs::math::Permutation;

use super::budget::{Budget, TensorError, TensorLimits};
use super::group::{next_permutation, next_subset};
use super::model::{Label, TensorSum, TensorTerms, add_term};

/// A standard Young tableau, with zero-based entries increasing in rows and columns.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct YoungTableau {
    rows: Vec<Vec<usize>>,
}

/// The primitive idempotent `b_T a_T / H_T` on an ordered list of named free axes.
///
/// `a_T` is the row symmetrizer, `b_T` the signed column antisymmetrizer and
/// `H_T` the product of hook lengths. The row action is applied first. This
/// selects a GL symmetry type; it does not impose metric trace-freeness.
#[derive(Clone, Debug)]
pub struct YoungProjector {
    tableau: YoungTableau,
    slots: Vec<String>,
    terms: GroupTerms,
    limits: TensorLimits,
}

impl YoungTableau {
    /// Validates a standard tableau given by its rows, top to bottom.
    /// The empty tableau is allowed.
    ///
    /// # Errors
    /// Returns an error for an invalid shape, a nonstandard ordering, or
    /// entries that are not a bijection onto `0..rank`.
    pub fn new(rows: Vec<Vec<usize>>) -> Result<Self, TensorError> {
        let shape: Vec<_> = rows.iter().map(Vec::len).collect();
        let rank = shape_rank(&shape)?;
        if rows.iter().any(|row| row.windows(2).any(|p| p[0] >= p[1]))
            || rows
                .windows(2)
                .any(|p| p[0].iter().zip(&p[1]).any(|(a, b)| a >= b))
        {
            return Err(TensorError::InvalidYoungTableau);
        }
        let mut seen = vec![false; rank];
        for &entry in rows.iter().flatten() {
            if entry >= rank || std::mem::replace(&mut seen[entry], true) {
                return Err(TensorError::InvalidYoungTableau);
            }
        }
        Ok(Self { rows })
    }

    /// Enumerates all standard tableaux of the partition with default limits.
    /// The empty partition has one tableau.
    ///
    /// # Errors
    /// Returns an error for an invalid partition or when the limits are exceeded.
    pub fn standard(shape: &[usize]) -> Result<Vec<Self>, TensorError> {
        Self::standard_with_limits(shape, TensorLimits::default())
    }

    /// Enumerates standard tableaux in lexicographic order of the row chosen
    /// for each consecutive entry. Bounds rank and enumeration by the monomial
    /// size and relation work limits, respectively.
    ///
    /// # Errors
    /// Returns an error for an invalid partition or when the limits are exceeded.
    pub fn standard_with_limits(
        shape: &[usize],
        limits: TensorLimits,
    ) -> Result<Vec<Self>, TensorError> {
        let rank = shape_rank(shape)?;
        let mut budget = Budget::new(limits);
        budget.check_size(0, rank)?;
        enumerate_tableaux(shape, rank, &mut budget)
    }

    /// The tableau rows in order.
    pub fn rows(&self) -> &[Vec<usize>] {
        &self.rows
    }

    /// The number of cells, equivalently the number of permuted axes.
    pub fn rank(&self) -> usize {
        self.rows.iter().map(Vec::len).sum()
    }

    fn columns(&self) -> Vec<Vec<usize>> {
        let mut columns = vec![Vec::new(); self.rows.first().map_or(0, Vec::len)];
        for row in &self.rows {
            for (&entry, column) in row.iter().zip(&mut columns) {
                column.push(entry);
            }
        }
        columns
    }
}

impl YoungProjector {
    /// Constructs the exact projector with default limits. Tableau entries
    /// address the names in `slots` by position.
    ///
    /// # Errors
    /// Returns an error for the wrong number of names, a repeated name, or
    /// limits exceeded during construction.
    pub fn new(tableau: YoungTableau, slots: Vec<String>) -> Result<Self, TensorError> {
        Self::with_limits(tableau, slots, TensorLimits::default())
    }

    /// Constructs the projector with explicit rank and relation work limits.
    /// Each operation on the projector uses a fresh budget with these limits.
    ///
    /// # Errors
    /// Returns an error for the wrong number of names, a repeated name, or
    /// limits exceeded during construction.
    pub fn with_limits(
        tableau: YoungTableau,
        slots: Vec<String>,
        limits: TensorLimits,
    ) -> Result<Self, TensorError> {
        let rank = tableau.rank();
        if slots.len() != rank {
            return Err(TensorError::YoungSlotCount {
                expected: rank,
                actual: slots.len(),
            });
        }
        let mut names = BTreeSet::new();
        for name in &slots {
            if !names.insert(name) {
                return Err(TensorError::YoungSlotTarget { name: name.clone() });
            }
        }
        let mut budget = Budget::new(limits);
        budget.check_size(0, rank)?;
        let terms = symmetrizer(&tableau, rank, &mut budget)?;
        Ok(Self {
            tableau,
            slots,
            terms,
            limits,
        })
    }

    /// The tableau defining the row and column actions.
    pub fn tableau(&self) -> &YoungTableau {
        &self.tableau
    }

    /// The selected free axes, addressed by the zero-based tableau entries.
    pub fn slots(&self) -> &[String] {
        &self.slots
    }

    /// Exact rational group-algebra terms. Each image vector maps source
    /// axis `i` to destination axis `images[i]`.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&BigRational, &[usize])> {
        self.terms
            .iter()
            .map(|(coefficient, permutation)| (coefficient, permutation.images()))
    }

    /// Applies this projector by simultaneously renaming the selected free
    /// indices in every summand, regardless of which factors contain them.
    /// Dummy indices, unselected axes, and factor declarations are unchanged.
    /// Use monoterm canonicalization to identify equivalent dummy names and
    /// signed slot representatives; no multi-term reduction is applied.
    ///
    /// # Errors
    /// Returns an error if any selected name is not free, if the selected
    /// axes do not all have the same variance, or if the expansion exceeds
    /// the work limits.
    pub fn project(&self, sum: &TensorSum) -> Result<TensorSum, TensorError> {
        let axes = FreeAxes::new(sum, &self.slots)?;
        axes.apply(sum, &self.terms, &mut Budget::new(self.limits))
    }

    /// Applies each signed column Garnir shuffle sum to `sum`. Residuals are
    /// ordered by the box at the upper end of the left belt segment, in
    /// row-major order. Each such box must have a box immediately to its right.
    /// The belt is the tail of the left column starting at that row and the
    /// prefix of the right column ending at that row.
    ///
    /// On column-antisymmetric input, vanishing of the residual is equivalent
    /// to vanishing of the full belt antisymmetrizer. In particular every
    /// residual of a projected sum vanishes after monoterm canonicalization.
    ///
    /// # Errors
    /// Returns an error for invalid free-axis targeting or when the combined
    /// work of constructing and applying the relations exceeds the limits.
    pub fn garnir_relations(&self, sum: &TensorSum) -> Result<Vec<TensorSum>, TensorError> {
        let axes = FreeAxes::new(sum, &self.slots)?;
        let mut budget = Budget::new(self.limits);
        let columns = self.tableau.columns();
        let mut residuals = Vec::new();
        for (row, entries) in self.tableau.rows.iter().enumerate() {
            for column in 1..entries.len() {
                let left = &columns[column - 1][row..];
                let right = &columns[column][..=row];
                let terms = belt_shuffles(left, right, self.tableau.rank(), &mut budget)?;
                residuals.push(axes.apply(sum, &terms, &mut budget)?);
            }
        }
        Ok(residuals)
    }
}

fn shape_rank(shape: &[usize]) -> Result<usize, TensorError> {
    if shape.contains(&0) || shape.windows(2).any(|p| p[0] < p[1]) {
        return Err(TensorError::InvalidYoungShape);
    }
    shape
        .iter()
        .try_fold(0usize, |rank, &n| rank.checked_add(n))
        .ok_or(TensorError::InvalidYoungShape)
}

fn enumerate_tableaux(
    shape: &[usize],
    rank: usize,
    budget: &mut Budget,
) -> Result<Vec<YoungTableau>, TensorError> {
    let mut rows: Vec<_> = shape.iter().map(|&size| Vec::with_capacity(size)).collect();
    let mut chosen_rows = Vec::new();
    let mut cursors = vec![0];
    let mut tableaux = Vec::new();
    while let Some(cursor) = cursors.last_mut() {
        let entry = chosen_rows.len();
        if entry == rank {
            budget.relation_steps(1)?;
            tableaux.push(YoungTableau { rows: rows.clone() });
        } else if let Some(row) = (*cursor..shape.len())
            .find(|&r| rows[r].len() < shape[r] && (r == 0 || rows[r].len() < rows[r - 1].len()))
        {
            budget.relation_steps(1)?;
            *cursor = row + 1;
            rows[row].push(entry);
            chosen_rows.push(row);
            cursors.push(0);
            continue;
        }
        cursors.pop();
        if let Some(row) = chosen_rows.pop() {
            rows[row].pop();
        }
    }
    Ok(tableaux)
}

fn symmetrizer(
    tableau: &YoungTableau,
    rank: usize,
    budget: &mut Budget,
) -> Result<GroupTerms, TensorError> {
    let columns = tableau.columns();
    let rows = &tableau.rows;
    // The row and column stabilizers intersect only at identity, so each
    // pair gives a different term. Charge setup first so an overflowing
    // term count (saturated to usize::MAX) cannot fit.
    budget.relation_steps(1)?;
    budget.relation_steps(stabilizer_order(rows).saturating_mul(stabilizer_order(&columns)))?;
    let hooks = rows
        .iter()
        .enumerate()
        .fold(BigInt::one(), |mut hooks, (r, row)| {
            for (c, column) in columns.iter().take(row.len()).enumerate() {
                hooks *= (row.len() - c) + (column.len() - r - 1);
            }
            hooks
        });
    let coefficient = BigRational::new(BigInt::one(), hooks);
    let column_actions: Vec<_> = stabilizer(columns, rank)
        .into_iter()
        .map(|p| {
            let weight = if p.is_even() {
                coefficient.clone()
            } else {
                -&coefficient
            };
            (weight, p)
        })
        .collect();
    let row_actions = stabilizer(rows.clone(), rank);
    let mut terms = Vec::new();
    for row in &row_actions {
        for (weight, column) in &column_actions {
            terms.push((
                weight.clone(),
                column.compose(row).expect("one common tableau rank"),
            ));
        }
    }
    Ok(terms)
}

fn stabilizer_order(blocks: &[Vec<usize>]) -> usize {
    blocks
        .iter()
        .flat_map(|block| 1..=block.len())
        .fold(1, usize::saturating_mul)
}

fn stabilizer(mut blocks: Vec<Vec<usize>>, rank: usize) -> Vec<Permutation> {
    let mut images: Vec<_> = (0..rank).collect();
    let mut elements = Vec::new();
    let sources = blocks.clone();
    loop {
        for (&source, &image) in sources.iter().flatten().zip(blocks.iter().flatten()) {
            images[source] = image;
        }
        elements.push(Permutation::new(images.clone()).expect("permutations of disjoint blocks"));
        if !blocks.iter_mut().rev().any(|block| {
            if next_permutation(block).is_some() {
                true
            } else {
                block.reverse();
                false
            }
        }) {
            return elements;
        }
    }
}

fn belt_shuffles(
    left: &[usize],
    right: &[usize],
    rank: usize,
    budget: &mut Budget,
) -> Result<GroupTerms, TensorError> {
    // One representative of each coset σ(S_left × S_right), whose internal
    // signs have already been imposed by b_T. After any column permutation
    // the belt still spans more cells than rows, so its full antisymmetrizer
    // kills the row-symmetric input by exchanging two cells in one row.
    let belt: Vec<_> = left.iter().chain(right).copied().collect();
    let mut chosen: Vec<_> = (0..left.len()).collect();
    let mut images: Vec<_> = (0..rank).collect();
    let mut terms = Vec::new();
    loop {
        budget.relation_steps(1)?;
        for (&from, &to) in left.iter().zip(chosen.iter().map(|&i| &belt[i])) {
            images[from] = to;
        }
        let complement = belt
            .iter()
            .enumerate()
            .filter_map(|(i, label)| chosen.binary_search(&i).is_err().then_some(label));
        for (&from, &to) in right.iter().zip(complement) {
            images[from] = to;
        }
        let permutation =
            Permutation::new(images.clone()).expect("an order-preserving belt shuffle");
        let coefficient = if permutation.is_even() {
            BigRational::one()
        } else {
            -BigRational::one()
        };
        terms.push((coefficient, permutation));
        if !next_subset(&mut chosen, belt.len()) {
            return Ok(terms);
        }
    }
}

struct FreeAxes<'a> {
    labels: Vec<&'a Label>,
    positions: BTreeMap<&'a Label, usize>,
}

impl<'a> FreeAxes<'a> {
    fn new(sum: &'a TensorSum, slots: &[String]) -> Result<Self, TensorError> {
        let selected = slots
            .iter()
            .map(|slot| {
                sum.named_free_index(slot)
                    .ok_or_else(|| TensorError::YoungSlotTarget { name: slot.clone() })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(first) = selected.first()
            && let Some(i) = selected
                .iter()
                .position(|index| index.variance() != first.variance())
        {
            return Err(TensorError::YoungSlotVariance {
                name: slots[i].clone(),
            });
        }
        let labels: Vec<_> = selected.into_iter().map(|index| index.label()).collect();
        let positions = labels
            .iter()
            .enumerate()
            .map(|(i, &label)| (label, i))
            .collect();
        Ok(Self { labels, positions })
    }

    fn apply(
        &self,
        sum: &TensorSum,
        terms: &GroupTerms,
        budget: &mut Budget,
    ) -> Result<TensorSum, TensorError> {
        let mut result = TensorTerms::new();
        for (coefficient, product) in sum.terms() {
            budget.check_size(product.factors().len(), product.indices().count())?;
            budget.relation_steps(terms.len())?;
            let slots: Vec<_> = product
                .indices()
                .map(|index| {
                    let label = index.label();
                    (label, self.positions.get(label).copied())
                })
                .collect();
            for (weight, permutation) in terms {
                let labels = slots.iter().map(|&(label, position)| match position {
                    Some(i) => self.labels[permutation.images()[i]].clone(),
                    None => label.clone(),
                });
                let mut factors = product.relabeled(labels).into_factors();
                factors.sort_unstable();
                let permuted = super::model::TensorProduct::from_valid_factors(factors);
                add_term(&mut result, permuted, coefficient * weight);
            }
        }
        Ok(sum.normal_form(result))
    }
}

type GroupTerms = Vec<(BigRational, Permutation)>;

#[cfg(test)]
mod tests;
