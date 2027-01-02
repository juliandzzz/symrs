//! Exact Young projectors and column Garnir relations on named free axes.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::One;
use symrs::math::Permutation;
use symrs::math::group_theory::YoungShape;

use super::budget::{Budget, TensorError, TensorLimits};
use super::coefficient::TensorCoefficient;
use super::group::{SignedPermutationGroup, next_subset};
use super::model::{
    Label, Sign, SignedPermutation, SlotIdentity, TensorHead, TensorProduct, TensorSum,
    TensorTerms, Variance, add_term,
};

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
        symrs::check_cancelled()?;
        let shape: Vec<_> = rows.iter().map(Vec::len).collect();
        let rank = YoungShape::new(&shape)
            .map_err(|_| TensorError::InvalidYoungShape)?
            .degree();
        if rows.iter().any(|row| row.windows(2).any(|p| p[0] >= p[1]))
            || rows
                .windows(2)
                .any(|p| p[0].iter().zip(&p[1]).any(|(a, b)| a >= b))
        {
            return Err(TensorError::InvalidYoungTableau);
        }
        let mut seen = vec![false; rank];
        for &entry in rows.iter().flatten() {
            symrs::check_cancelled()?;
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
        symrs::check_cancelled()?;
        let shape = YoungShape::new(shape).map_err(|_| TensorError::InvalidYoungShape)?;
        let mut budget = Budget::new(limits);
        budget.check_size(0, shape.degree())?;
        std::alloc::Layout::array::<usize>(shape.degree())
            .map_err(|_| TensorError::SizeOverflow)?;
        let mut tableaux = Vec::new();
        shape.visit_standard(
            || budget.relation_steps(1),
            |rows| {
                tableaux.push(Self {
                    rows: rows.to_vec(),
                })
            },
        )?;
        Ok(tableaux)
    }

    /// The tableau rows in order.
    pub fn rows(&self) -> &[Vec<usize>] {
        &self.rows
    }

    /// The number of cells, equivalently the number of permuted axes.
    pub fn rank(&self) -> usize {
        self.rows.iter().map(Vec::len).sum()
    }

    /// Declares a tensor in the image of the column-after-row Young projector.
    /// Column skew and exchange of equal-height columns are signed slot
    /// symmetries. The remaining relations move just one entry at a time;
    /// neither row factorials nor the expanded projector are constructed.
    pub fn tensor_head(
        &self,
        name: impl Into<Arc<str>>,
        variance: Variance,
    ) -> Result<TensorHead, TensorError> {
        symrs::check_cancelled()?;
        let rank = self.rank();
        let columns = self.columns();
        let mut generators = Vec::new();
        let mut relations = Vec::new();
        for (i, left) in columns.iter().enumerate() {
            symrs::check_cancelled()?;
            for pair in left.windows(2) {
                symrs::check_cancelled()?;
                let mut images: Vec<_> = (0..rank).collect();
                images.swap(pair[0], pair[1]);
                generators.push(SignedPermutation::from_valid_images(images, Sign::Negative));
            }
            if let Some(right) = columns.get(i + 1).filter(|right| right.len() == left.len()) {
                let mut images: Vec<_> = (0..rank).collect();
                for (&a, &b) in left.iter().zip(right) {
                    images.swap(a, b);
                }
                generators.push(SignedPermutation::from_valid_images(images, Sign::Positive));
            }
            // Alternating a full column and one entry of a later column
            // kills the row symmetrizer. Modulo column skew the only cosets
            // are identity and the transpositions with that entry.
            if left.len() > 1 {
                for &j in columns[i + 1..].iter().flatten() {
                    symrs::check_cancelled()?;
                    relations.push(SlotIdentity(
                        left.iter()
                            .map(|&a| (-BigRational::one(), vec![(a, j)]))
                            .collect(),
                    ));
                }
            }
        }
        Ok(TensorHead::new(name, vec![variance; rank], generators)?
            .with_young_relations(self.rows.len(), relations))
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
    /// Constructs the compact projector with default limits. Tableau entries
    /// address the names in `slots` by position.
    ///
    /// # Errors
    /// Returns an error for an invalid list of names or a rank over the limit.
    pub fn new(tableau: YoungTableau, slots: Vec<String>) -> Result<Self, TensorError> {
        Self::with_limits(tableau, slots, TensorLimits::default())
    }

    /// Constructs the compact projector with explicit rank and relation work limits.
    /// The potentially factorial expansion is charged only when requested.
    ///
    /// # Errors
    /// Returns an error for an invalid list of names or a rank over the limit.
    pub fn with_limits(
        tableau: YoungTableau,
        slots: Vec<String>,
        limits: TensorLimits,
    ) -> Result<Self, TensorError> {
        symrs::check_cancelled()?;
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
        Budget::new(limits).check_size(0, rank)?;
        Ok(Self {
            tableau,
            slots,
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

    /// Number of signed permutation terms without expanding the operator.
    pub fn term_count(&self) -> BigUint {
        block_order(&self.tableau.rows) * block_order(&self.tableau.columns())
    }

    /// The hook-product denominator of each term in the normalized operator.
    pub fn hook_product(&self) -> BigInt {
        let shape: Vec<_> = self.tableau.rows.iter().map(Vec::len).collect();
        YoungShape::new(&shape)
            .expect("validated tableau")
            .hook_product()
            .into()
    }

    /// Streams the bounded rational group-algebra terms. Each image vector
    /// maps source axis `i` to destination axis `images[i]`.
    ///
    /// # Errors
    /// Returns an error before enumeration if the work budget is insufficient.
    pub fn terms(
        &self,
    ) -> Result<impl ExactSizeIterator<Item = (BigRational, Vec<usize>)>, TensorError> {
        let mut budget = Budget::new(self.limits);
        budget.relation_steps(1)?;
        let count = budget.expansion_terms(self.term_count())?;
        let mut rows = BlockPermutations::new(&self.tableau.rows);
        let mut columns = BlockPermutations::new(&self.tableau.columns());
        let coefficient = BigRational::new(BigInt::one(), self.hook_product());
        Ok((0..count)
            .map(move |_| BlockPermutations::next_term(&mut rows, &mut columns, &coefficient)))
    }

    /// Applies this projector by simultaneously renaming the selected free
    /// indices in every summand, regardless of which factors contain them.
    /// Dummy indices, unselected axes, and factor declarations are unchanged.
    /// Declared symmetries preserving a row or column partition are combined
    /// before enumeration. Remaining equivalences may still need monoterm
    /// canonicalization; no multi-term reduction is applied.
    ///
    /// # Errors
    /// Returns an error if any selected name is not free, if the selected
    /// axes do not all have the same variance, or if the expansion exceeds
    /// the work limits.
    pub fn project<C: TensorCoefficient>(
        &self,
        sum: &TensorSum<C>,
    ) -> Result<TensorSum<C>, TensorError> {
        symrs::check_cancelled()?;
        let axes = FreeAxes::new(sum, &self.slots)?;
        if sum.is_zero() {
            return Ok(sum.clone());
        }
        let mut budget = Budget::new(self.limits);
        let hooks = self.hook_product();
        let rows = &self.tableau.rows;
        if rows.len() <= 1 {
            return axes.symmetrize(sum, rows, false, hooks, &mut budget);
        }
        let columns = self.tableau.columns();
        if columns.len() == 1 {
            return axes.symmetrize(sum, &columns, true, hooks, &mut budget);
        }
        let symmetric = axes.symmetrize(sum, rows, false, BigInt::one(), &mut budget)?;
        axes.symmetrize(&symmetric, &columns, true, hooks, &mut budget)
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
    pub fn garnir_relations<C: TensorCoefficient>(
        &self,
        sum: &TensorSum<C>,
    ) -> Result<Vec<TensorSum<C>>, TensorError> {
        symrs::check_cancelled()?;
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

/// Visit one permutation per signed coset of an alternating flat-slot action.
/// For a homogeneous relation the common nonzero multiplicity can be omitted.
pub(super) fn alternating_cosets(
    product: &TensorProduct,
    indices: &[usize],
    visit: impl FnMut(&[usize], Sign) -> Result<(), TensorError>,
) -> Result<(), TensorError> {
    let mut positions = vec![None; product.indices().count()];
    for (axis, &slot) in indices.iter().enumerate() {
        positions[slot] = Some(axis);
    }
    let mut permutations = BlockPermutations::new(&[(0..indices.len()).collect()]);
    if permutations
        .restrict(product, positions.into_iter(), true)?
        .is_none()
    {
        return Ok(());
    }
    permutations.for_each_coset(true, visit)
}

fn block_order(blocks: &[Vec<usize>]) -> BigUint {
    blocks
        .iter()
        .flat_map(|block| 1..=block.len())
        .fold(BigUint::one(), |order, size| order * size)
}

/// Enumerate cosets gH in the product of the block permutation groups.
/// H consists of signed symmetries known to act on the target monomial.
struct BlockPermutations {
    order: Vec<usize>,
    block: Vec<usize>,
    predecessors: Vec<Vec<usize>>,
    images: Vec<usize>,
    inverse: Vec<usize>,
}

impl BlockPermutations {
    fn new(blocks: &[Vec<usize>]) -> Self {
        let order: Vec<_> = blocks.iter().flatten().copied().collect();
        let rank = order.len();
        let mut block = vec![0; rank];
        for (i, cells) in blocks.iter().enumerate() {
            for &cell in cells {
                block[cell] = i;
            }
        }
        Self {
            order,
            block,
            predecessors: vec![Vec::new(); rank],
            images: (0..rank).collect(),
            inverse: (0..rank).collect(),
        }
    }

    /// Advance the Cartesian product of both stabilizers in tableau order.
    fn next_term(
        rows: &mut Self,
        columns: &mut Self,
        coefficient: &BigRational,
    ) -> (BigRational, Vec<usize>) {
        // The inverses enumerate each block in lexicographic image order.
        let images = rows.inverse.iter().map(|&i| columns.inverse[i]).collect();
        let weight = parity(&columns.images).apply(coefficient.clone());
        if !columns.advance() {
            rows.advance();
        }
        (weight, images)
    }

    fn for_each_coset(
        &mut self,
        alternating: bool,
        mut visit: impl FnMut(&[usize], Sign) -> Result<(), TensorError>,
    ) -> Result<(), TensorError> {
        loop {
            symrs::check_cancelled()?;
            let sign = if alternating {
                parity(&self.images)
            } else {
                Sign::Positive
            };
            visit(&self.images, sign)?;
            if !self.advance() {
                return Ok(());
            }
        }
    }

    /// Restrict to the lexicographically least g in each gH. For every i,
    /// g(i) is least on the orbit of i under the stabilizer of 0..i.
    /// A generator with the wrong character cancels the entire projection.
    fn restrict(
        &mut self,
        product: &TensorProduct,
        positions: impl Iterator<Item = Option<usize>>,
        alternating: bool,
    ) -> Result<Option<BigUint>, TensorError> {
        let generators = self.target_generators(product, positions)?;
        for generator in &generators {
            symrs::check_cancelled()?;
            let required = if alternating {
                parity(generator.images())
            } else {
                Sign::Positive
            };
            if generator.sign() != required {
                return Ok(None);
            }
        }
        self.predecessors.iter_mut().for_each(Vec::clear);
        if generators.is_empty() {
            return Ok(Some(BigUint::one()));
        }
        let group = SignedPermutationGroup::new(self.order.len(), &generators)?;
        for i in group.base() {
            symrs::check_cancelled()?;
            for representative in group.transversal(i).skip(1) {
                self.predecessors[representative.images()[i]].push(i);
            }
        }
        Ok(Some(group.order()))
    }

    fn target_generators(
        &self,
        product: &TensorProduct,
        mut positions: impl Iterator<Item = Option<usize>>,
    ) -> Result<Vec<SignedPermutation>, TensorError> {
        let mut peers = BTreeMap::new();
        let mut generators = Vec::new();
        for factor in product.factors() {
            symrs::check_cancelled()?;
            let slots: Vec<_> = positions.by_ref().take(factor.indices().len()).collect();
            generators.extend(factor.head().generators().iter().filter_map(|generator| {
                let mut images: Vec<_> = (0..self.order.len()).collect();
                for (i, &j) in generator.images().iter().enumerate() {
                    if i != j {
                        let (a, b) = (slots[i]?, slots[j]?);
                        if self.block[a] != self.block[b] {
                            return None;
                        }
                        images[a] = b;
                    }
                }
                Some(SignedPermutation::from_valid_images(
                    images,
                    generator.sign(),
                ))
            }));

            // An exchange of equal factors is a permutation of selected axes
            // only when all their slots are selected in matching blocks.
            let Some(selected) = slots.into_iter().collect::<Option<Vec<_>>>() else {
                continue;
            };
            let colors: Vec<_> = selected.iter().map(|&i| self.block[i]).collect();
            if let Some(previous) = peers.insert((factor.head(), colors), selected.clone()) {
                let mut images: Vec<_> = (0..self.order.len()).collect();
                for (a, b) in selected.into_iter().zip(previous) {
                    images.swap(a, b);
                }
                let grading = factor.head().grading();
                generators.push(SignedPermutation::from_valid_images(
                    images,
                    grading.exchange_sign(grading),
                ));
            }
        }
        Ok(generators)
    }

    /// Advance the inverse permutation as a linear extension of the orbit
    /// constraints. The smallest unused source always has all predecessors
    /// assigned, so every prefix admits a greedy completion, without dead ends.
    fn advance(&mut self) -> bool {
        let rank = self.order.len();
        let mut start = 0;
        for (depth, &dest) in self.order.iter().enumerate().rev() {
            let old = self.inverse[dest];
            self.images[old] = rank;
            if let Some(source) = (old + 1..rank).find(|&i| {
                self.block[i] == self.block[dest]
                    && self.images[i] == rank
                    && self.predecessors[i].iter().all(|&j| self.images[j] != rank)
            }) {
                self.inverse[dest] = source;
                self.images[source] = dest;
                start = depth + 1;
                break;
            }
        }
        for &dest in &self.order[start..] {
            let source = (0..rank)
                .find(|&i| self.block[i] == self.block[dest] && self.images[i] == rank)
                .expect("one unused source for each unfilled destination");
            self.inverse[dest] = source;
            self.images[source] = dest;
        }
        start != 0
    }
}

fn parity(images: &[usize]) -> Sign {
    if Permutation::new(images.to_vec())
        .expect("the slot action is bijective")
        .is_even()
    {
        Sign::Positive
    } else {
        Sign::Negative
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
    fn new<C: TensorCoefficient>(
        sum: &'a TensorSum<C>,
        slots: &[String],
    ) -> Result<Self, TensorError> {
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

    fn symmetrize<C: TensorCoefficient>(
        &self,
        sum: &TensorSum<C>,
        blocks: &[Vec<usize>],
        alternating: bool,
        denominator: BigInt,
        budget: &mut Budget,
    ) -> Result<TensorSum<C>, TensorError> {
        budget.relation_steps(1)?;
        let order = block_order(blocks);
        let mut permutations = BlockPermutations::new(blocks);
        let mut result = TensorTerms::new();
        for (coefficient, product) in sum.terms() {
            budget.check_size(product.factors().len(), product.indices().count())?;
            budget.relation_steps(1)?;
            let slots = self.product_slots(product);
            let positions = slots.iter().map(|&(_, position)| position);
            let Some(multiplicity) = permutations.restrict(product, positions, alternating)? else {
                continue;
            };
            budget.expansion_terms(&order / &multiplicity)?;
            let weight = BigRational::new(multiplicity.into(), denominator.clone());
            let positive = coefficient.scaled(&weight);
            let negative = coefficient.scaled(&-weight);
            permutations.for_each_coset(alternating, |images, sign| {
                let (permuted, exchange) = self.permute(product, &slots, images)?;
                let contribution = match sign.times(exchange) {
                    Sign::Positive => &positive,
                    Sign::Negative => &negative,
                };
                add_term(&mut result, permuted, contribution.clone());
                Ok(())
            })?;
        }
        Ok(sum.normal_form(result))
    }

    fn product_slots<'p>(&self, product: &'p TensorProduct) -> Vec<(&'p Label, Option<usize>)> {
        product
            .indices()
            .map(|index| {
                let label = index.label();
                (label, self.positions.get(label).copied())
            })
            .collect()
    }

    fn permute(
        &self,
        product: &TensorProduct,
        slots: &[(&Label, Option<usize>)],
        images: &[usize],
    ) -> Result<(TensorProduct, Sign), TensorError> {
        let labels = slots.iter().map(|&(label, position)| match position {
            Some(i) => self.labels[images[i]].clone(),
            None => label.clone(),
        });
        let mut permuted = product.relabeled(labels);
        let sign = permuted.sort_factors_by(Ord::cmp)?;
        Ok((permuted, sign))
    }

    fn apply<C: TensorCoefficient>(
        &self,
        sum: &TensorSum<C>,
        terms: &GroupTerms,
        budget: &mut Budget,
    ) -> Result<TensorSum<C>, TensorError> {
        let mut result = TensorTerms::new();
        for (coefficient, product) in sum.terms() {
            budget.check_size(product.factors().len(), product.indices().count())?;
            budget.relation_steps(terms.len())?;
            let slots = self.product_slots(product);
            for (weight, permutation) in terms {
                symrs::check_cancelled()?;
                let (permuted, sign) = self.permute(product, &slots, permutation.images())?;
                add_term(
                    &mut result,
                    permuted,
                    coefficient.scaled(&sign.apply(weight.clone())),
                );
            }
        }
        Ok(sum.normal_form(result))
    }
}

type GroupTerms = Vec<(BigRational, Permutation)>;

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::*;
    use crate::{
        Index, Sign, SignedPermutation, TensorCanonicalizer, TensorFactor, TensorHead, TensorLimit,
        TensorMetric, TensorProduct, Variance,
    };

    #[test]
    fn standard_tableaux_are_complete_unique_and_validated() {
        let tableaux = YoungTableau::standard(&[2, 2]).unwrap();
        assert_eq!(
            tableaux,
            [tableau(&[&[0, 1], &[2, 3]]), curvature_tableau()]
        );
        let tableaux = YoungTableau::standard(&[3, 2, 1]).unwrap();
        assert_eq!(tableaux.len(), 16); // 6! / (5·3·1·3·1·1)
        assert_eq!(
            tableaux
                .iter()
                .map(|t| t.rows())
                .collect::<BTreeSet<_>>()
                .len(),
            16
        );
        assert!(
            tableaux
                .iter()
                .all(|t| YoungTableau::new(t.rows().to_vec()).as_ref() == Ok(t))
        );
        assert_eq!(YoungTableau::standard(&[]).unwrap(), [tableau(&[])]);
        assert_eq!(
            YoungTableau::standard(&[1, 2]),
            Err(TensorError::InvalidYoungShape)
        );
        assert_eq!(
            YoungTableau::standard(&[2, 0]),
            Err(TensorError::InvalidYoungShape)
        );
        for rows in [
            vec![vec![0, 2]],
            vec![vec![0, 1], vec![1]],
            vec![vec![1, 2], vec![0]],
        ] {
            assert_eq!(
                YoungTableau::new(rows),
                Err(TensorError::InvalidYoungTableau)
            );
        }
    }

    #[test]
    fn enumeration_charges_each_placement_and_leaf() {
        // Five distinct prefixes and two complete tableaux for shape (2,1).
        let enumerate =
            |work| YoungTableau::standard_with_limits(&[2, 1], TensorLimits::new(3, 0, work));
        assert_eq!(
            enumerate(7).unwrap(),
            [tableau(&[&[0, 1], &[2]]), tableau(&[&[0, 2], &[1]])]
        );
        assert_eq!(
            enumerate(6),
            Err(TensorError::LimitExceeded {
                resource: TensorLimit::RelationSteps,
                limit: 6
            })
        );
    }

    #[test]
    fn exact_group_algebra_has_the_column_after_row_idempotent() {
        let projector = young(curvature_tableau(), &["a", "b", "c", "d"]);
        let terms = operator_terms(&projector);
        assert_eq!(terms.len(), 16);
        assert_eq!(terms[&vec![0, 1, 2, 3]], rational(1, 12));
        // The column transposition (0 1) follows the row transposition (0 2).
        assert_eq!(terms[&vec![2, 0, 1, 3]], rational(-1, 12));
        assert!(!terms.contains_key(&vec![1, 2, 0, 3]));
        for (shape, names) in [
            (&[3, 2][..], &["a", "b", "c", "d", "e"][..]),
            (&[2, 2][..], &["a", "b", "c", "d"][..]),
            (&[2, 1][..], &["a", "b", "c"][..]),
        ] {
            for tableau in YoungTableau::standard(shape).unwrap() {
                let terms = operator_terms(&young(tableau, names));
                let mut squared = BTreeMap::new();
                for (p, x) in &terms {
                    for (q, y) in &terms {
                        let composition: Vec<_> = q.iter().map(|&j| p[j]).collect();
                        *squared.entry(composition).or_default() += x * y;
                    }
                }
                squared.retain(|_, coefficient: &mut BigRational| *coefficient != rational(0, 1));
                assert_eq!(squared, terms);
            }
        }
    }

    #[test]
    fn curvature_projection_imposes_bianchi_without_multiterm_reduction() {
        let names = ["a", "b", "c", "d"];
        let projector = young(curvature_tableau(), &names);
        let head = TensorHead::unsymmetric("T", vec![Variance::Covariant; 4]);
        let input = singleton(vec![lowered(&head, &names)]);
        let output = projector.project(&input).unwrap();
        assert_eq!(output.terms().len(), 16);
        let canon = TensorCanonicalizer::default();
        let normal = canon.canonicalize(&output).unwrap();
        assert_eq!(
            canon
                .canonicalize(&projector.project(&normal).unwrap())
                .unwrap(),
            normal
        );

        let residuals = projector.garnir_relations(&output).unwrap();
        assert_eq!(residuals.len(), 2);
        assert!(
            residuals
                .iter()
                .all(|r| canon.canonicalize(r).unwrap().is_zero())
        );
        assert!(
            projector
                .garnir_relations(&input)
                .unwrap()
                .iter()
                .all(|r| { r.terms().len() == 3 && !canon.canonicalize(r).unwrap().is_zero() })
        );

        let cab = relabel(&output, &[("b", "c"), ("c", "d"), ("d", "b")]);
        let cba = relabel(&output, &[("b", "d"), ("c", "b"), ("d", "c")]);
        let bianchi = combination([
            (rational(1, 1), &output),
            (rational(1, 1), &cab),
            (rational(1, 1), &cba),
        ]);
        assert!(canon.canonicalize(&bianchi).unwrap().is_zero());
    }

    #[test]
    fn nonrectangular_column_belts_also_annihilate_the_image() {
        let names = ["a", "b", "c", "d", "e", "f"];
        let head = TensorHead::unsymmetric("T", vec![Variance::Covariant; 6]);
        let input = singleton(vec![lowered(&head, &names)]);
        let tableau = tableau(&[&[0, 1, 2], &[3, 4], &[5]]);
        let projector = young(tableau, &names);
        let output = projector.project(&input).unwrap();
        let residuals = projector.garnir_relations(&output).unwrap();
        assert_eq!(residuals.len(), 3);
        assert!(residuals.iter().all(TensorSum::is_zero));
    }

    #[test]
    fn gl_curvature_projection_and_metric_weyl_trace_removal_are_distinct() {
        let names = ["a", "b", "c", "d"];
        let projector = young(curvature_tableau(), &names);
        let head = TensorHead::unsymmetric("T", vec![Variance::Covariant; 4]);
        let curvature = projector
            .project(&singleton(vec![lowered(&head, &names)]))
            .unwrap();
        let g = TensorMetric::new("g");
        let dimension = 5;
        let canon = TensorCanonicalizer::new(NonZeroUsize::new(dimension), TensorLimits::default());
        let d = i64::try_from(dimension).unwrap();
        let ricci = attach(&curvature, vec![g.contravariant("a", "c")]);
        let scalar = attach(&ricci, vec![g.contravariant("b", "d")]);
        assert!(!canon.canonicalize(&ricci).unwrap().is_zero());
        assert!(!canon.canonicalize(&scalar).unwrap().is_zero());

        // P(g_ac Ric_bd) = (g ⊙ Ric)/3 and P(g_ac g_bd) = 2(g_ac g_bd − g_ad g_bc)/3.
        let ricci_metric = projector
            .project(&attach(&ricci, vec![g.covariant("a", "c")]))
            .unwrap();
        let scalar_metric = projector
            .project(&attach(
                &scalar,
                vec![g.covariant("a", "c"), g.covariant("b", "d")],
            ))
            .unwrap();
        let weyl = combination([
            (rational(1, 1), &curvature),
            (rational(-3, d - 2), &ricci_metric),
            (rational(3, 2 * (d - 1) * (d - 2)), &scalar_metric),
        ]);
        assert!(!canon.canonicalize(&weyl).unwrap().is_zero());
        for (first, second) in [("a", "c"), ("a", "d"), ("b", "c"), ("b", "d")] {
            let trace = attach(&weyl, vec![g.contravariant(first, second)]);
            assert!(canon.canonicalize(&trace).unwrap().is_zero());
        }
    }

    #[test]
    fn lovelock_alternation_spans_commuting_curvature_factors() {
        // Quadratic Lovelock building block: R_[ab|ef| R_cd]gh.
        let names = ["a", "b", "c", "d"];
        let alternating = young(tableau(&[&[0], &[1], &[2], &[3]]), &names);
        let riemann = TensorHead::riemann("R");
        let r = lowered(&riemann, &["a", "b", "e", "f"]);
        let s = lowered(&riemann, &["c", "d", "g", "h"]);
        let output = alternating
            .project(&singleton(vec![r.clone(), s.clone()]))
            .unwrap();
        assert_eq!(output, alternating.project(&singleton(vec![s, r])).unwrap());
        assert_eq!(output.free_indices().len(), 8);
        let component: BigRational = output
            .terms()
            .map(|(coefficient, product)| {
                let factor_value: i64 = product
                    .factors()
                    .iter()
                    .map(|factor| {
                        let mut i = factor
                            .indices()
                            .iter()
                            .map(|index| "abcdefgh".find(index.name().unwrap()).unwrap() % 4);
                        let (a, b, c, d) = (
                            i.next().unwrap(),
                            i.next().unwrap(),
                            i.next().unwrap(),
                            i.next().unwrap(),
                        );
                        i64::from(a == c && b == d) - i64::from(a == d && b == c)
                    })
                    .product();
                coefficient * BigInt::from(factor_value)
            })
            .sum();
        assert_eq!(component, rational(1, 6));
    }

    #[test]
    fn axis_targeting_rejects_bad_names_and_variance_and_keeps_dummy_pairs() {
        let t = tableau(&[&[0, 1]]);
        assert!(matches!(
            YoungProjector::new(t.clone(), names(&["a"])),
            Err(TensorError::YoungSlotCount {
                expected: 2,
                actual: 1
            })
        ));
        assert!(
            matches!(YoungProjector::new(t.clone(), names(&["a", "a"])), Err(TensorError::YoungSlotTarget { name }) if name == "a")
        );
        let projector = young(t.clone(), &["a", "b"]);
        let delta = TensorMetric::identity("a", "b");
        assert_eq!(
            projector.project(&singleton(vec![delta])),
            Err(TensorError::YoungSlotVariance { name: "b".into() })
        );
        let covariant = Variance::Covariant;
        let f = TensorHead::unsymmetric("F", vec![covariant; 2]);
        let v = TensorHead::unsymmetric("V", vec![Variance::Contravariant, covariant]);
        let product = singleton(vec![
            lowered(&f, &["a", "j"]),
            TensorFactor::new(v, vec![Index::contravariant("j"), Index::covariant("b")]).unwrap(),
        ]);
        let output = projector.project(&product).unwrap();
        assert_eq!(output.free_indices(), product.free_indices());
        assert_eq!(output.terms().len(), 2);
        for (_, term) in output.terms() {
            assert_eq!(term.indices().filter(|i| i.name() == Some("j")).count(), 2);
        }
        assert_eq!(
            young(t, &["a", "j"]).project(&product),
            Err(TensorError::YoungSlotTarget { name: "j".into() })
        );
        let zero =
            TensorSum::new([(rational(0, 1), product.terms().next().unwrap().1.clone())]).unwrap();
        assert_eq!(projector.project(&zero).unwrap(), zero);
        let scalar = singleton(Vec::new());
        assert_eq!(young(tableau(&[]), &[]).project(&scalar).unwrap(), scalar);
    }

    #[test]
    fn rank_and_expansion_limits_fail_instead_of_truncating() {
        let small_rank = TensorLimits::new(1, 0, 100);
        let small_work = TensorLimits::new(10, 0, 1);
        let limits = |resource, limit| TensorError::LimitExceeded { resource, limit };
        assert_eq!(
            YoungTableau::standard_with_limits(&[2], small_rank),
            Err(limits(TensorLimit::MonomialSize, 1))
        );
        assert_eq!(
            YoungTableau::standard_with_limits(&[2], small_work),
            Err(limits(TensorLimit::RelationSteps, 1))
        );
        let t = tableau(&[&[0, 1]]);
        let short = YoungProjector::with_limits(t.clone(), names(&["a", "b"]), small_work).unwrap();
        assert_eq!(
            short.terms().err(),
            Some(limits(TensorLimit::RelationSteps, 1))
        );
        let tight = YoungProjector::with_limits(t, names(&["a", "b"]), TensorLimits::new(10, 0, 5))
            .unwrap();
        let head = TensorHead::new(
            "A",
            vec![Variance::Covariant; 2],
            vec![SignedPermutation::new([1, 0], Sign::Negative).unwrap()],
        )
        .unwrap();
        let a = singleton(vec![lowered(&head, &["a", "b"])]);
        let plain = TensorHead::unsymmetric("T", vec![Variance::Covariant; 2]);
        let source = singleton(vec![lowered(&plain, &["a", "b"])]);
        let double = combination([(rational(1, 1), &source), (rational(1, 1), &source)]);
        assert_eq!(
            tight.project(&double),
            Err(limits(TensorLimit::RelationSteps, 5))
        );
        assert!(
            TensorCanonicalizer::default()
                .canonicalize(&tight.project(&a).unwrap())
                .unwrap()
                .is_zero()
        );
    }

    #[test]
    fn rank_nine_exterior_operator_is_compact_with_bounded_expansion() {
        let tableau = YoungTableau::new((0..9).map(|i| vec![i]).collect()).unwrap();
        let slots = names(&["a", "b", "c", "d", "e", "f", "g", "h", "i"]);
        let compact = YoungProjector::new(tableau.clone(), slots.clone()).unwrap();
        assert_eq!(compact.term_count(), 362_880u32.into());
        assert_eq!(compact.hook_product(), 362_880u32.into());
        let tight = YoungProjector::with_limits(
            tableau,
            slots,
            TensorLimits::default().with_relation_steps(362_880),
        )
        .unwrap();
        assert_eq!(
            tight.terms().err(),
            Some(TensorError::LimitExceeded {
                resource: TensorLimit::RelationSteps,
                limit: 362_880
            })
        );
        let mut terms = compact.terms().unwrap();
        assert_eq!(terms.len(), 362_880);
        assert_eq!(
            terms.next().unwrap(),
            (rational(1, 362_880), (0..9).collect())
        );
        assert_eq!(
            terms.next().unwrap(),
            (rational(-1, 362_880), vec![0, 1, 2, 3, 4, 5, 6, 8, 7])
        );
        let positive = rational(1, 362_880);
        let mut previous = vec![0, 1, 2, 3, 4, 5, 6, 8, 7];
        let mut even = 1;
        for (weight, images) in terms {
            assert!(images > previous);
            previous = images;
            even += usize::from(weight == positive);
        }
        assert_eq!(even, 181_440);
        assert_eq!(previous, (0..9).rev().collect::<Vec<_>>());
    }

    #[test]
    fn exterior_projection_quotients_repeated_skew_pairs_before_expansion() {
        let skew = TensorHead::new(
            "F",
            vec![Variance::Covariant; 2],
            vec![SignedPermutation::new([1, 0], Sign::Negative).unwrap()],
        )
        .unwrap();
        for (pairs, expected) in [(3, 15), (4, 105), (5, 945), (6, 10_395)] {
            let rank = 2 * pairs;
            let names: Vec<_> = (0..rank).map(|i| format!("a{i}")).collect();
            let factors = names
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| lowered(&skew, &[&p[0], &p[1]]))
                .collect();
            let input = singleton(factors);
            let tableau = YoungTableau::new((0..rank).map(|i| vec![i]).collect()).unwrap();
            // (2n)! / (2^n n!) cosets of the signed wreath product.
            let projector = YoungProjector::with_limits(
                tableau,
                names,
                TensorLimits::default().with_relation_steps(expected + 2),
            )
            .unwrap();
            assert!(projector.terms().is_err());
            let projection = projector.project(&input).unwrap();
            assert_eq!(projection.terms().len(), expected);
            for (coefficient, product) in projection.terms() {
                let permutation: Vec<_> = product
                    .indices()
                    .map(|index| index.name().unwrap()[1..].parse().unwrap())
                    .collect();
                let sign = parity(&permutation);
                assert_eq!(
                    *coefficient,
                    sign.apply(BigRational::new(1.into(), expected.into()))
                );
            }
        }
    }

    #[test]
    fn exterior_projection_uses_declared_symmetries_and_retains_free_zeros() {
        for rank in [9, 10, 12] {
            let slots: Vec<_> = (0..rank).map(|i| format!("a{i}")).collect();
            let labels: Vec<_> = slots.iter().map(String::as_str).collect();
            let tableau = YoungTableau::new((0..rank).map(|i| vec![i]).collect()).unwrap();
            let projector = YoungProjector::with_limits(
                tableau,
                slots.clone(),
                TensorLimits::default().with_relation_steps(3),
            )
            .unwrap();
            for sign in [Sign::Positive, Sign::Negative] {
                let generators = (1..rank)
                    .map(|i| {
                        let mut images: Vec<_> = (0..rank).collect();
                        images.swap(i - 1, i);
                        SignedPermutation::new(images, sign).unwrap()
                    })
                    .collect();
                let head =
                    TensorHead::new("T", vec![Variance::Covariant; rank], generators).unwrap();
                let input = singleton(vec![lowered(&head, &labels)]);
                let projection = projector.project(&input).unwrap();
                if sign == Sign::Negative {
                    assert_eq!(projection, input);
                } else {
                    assert!(projection.is_zero());
                    assert_eq!(projection.free_indices(), input.free_indices());
                }
            }
        }
    }

    #[test]
    fn alternating_relations_select_flat_dummy_ends_and_stop_on_error() {
        let curvature = lowered(&TensorHead::riemann("R"), &["a", "b", "c", "d"]);
        let metric = TensorMetric::new("g");
        let product = TensorProduct::new(vec![curvature, metric.contravariant("a", "c")]).unwrap();
        let mut representatives = BTreeSet::new();
        alternating_cosets(&product, &[1, 2, 0], |images, sign| {
            assert!(images[0] < images[2]);
            assert_eq!(sign, parity(images));
            assert!(representatives.insert(images.to_vec()));
            Ok(())
        })
        .unwrap();
        assert_eq!(representatives.len(), 3);
        alternating_cosets(&product, &[4, 5], |_, _| {
            panic!("a symmetric pair annihilates the row")
        })
        .unwrap();
        let mut budget = Budget::new(TensorLimits::default().with_relation_steps(1));
        let mut visits = 0;
        let result = alternating_cosets(&product, &[1, 2, 0], |_, _| {
            visits += 1;
            budget.relation_steps(1)
        });
        assert_eq!(visits, 2);
        assert_eq!(
            result,
            Err(TensorError::LimitExceeded {
                resource: TensorLimit::RelationSteps,
                limit: 1
            })
        );
    }

    #[test]
    fn signed_cosets_match_the_explicit_operator_on_mixed_shapes() {
        let names = ["a", "b", "c", "d", "e"];
        let curvature = lowered(&TensorHead::riemann("R"), &["b", "e", "a", "c"]);
        let vector = lowered(
            &TensorHead::unsymmetric("u", vec![Variance::Covariant]),
            &["d"],
        );
        let sum = singleton(vec![curvature, vector]);
        let canonicalizer = TensorCanonicalizer::default();
        for shape in [&[3, 2][..], &[2, 2, 1], &[1, 1, 1, 1, 1]] {
            for tableau in YoungTableau::standard(shape).unwrap() {
                let projector = young(tableau, &names);
                let axes = FreeAxes::new(&sum, projector.slots()).unwrap();
                let terms = projector
                    .terms()
                    .unwrap()
                    .map(|(weight, images)| (weight, Permutation::new(images).unwrap()))
                    .collect();
                let explicit = axes
                    .apply(&sum, &terms, &mut Budget::new(TensorLimits::default()))
                    .unwrap();
                let compact = projector.project(&sum).unwrap();
                assert_eq!(
                    canonicalizer.canonicalize(&compact).unwrap(),
                    canonicalizer.canonicalize(&explicit).unwrap()
                );
            }
        }
    }

    #[test]
    fn projection_keeps_the_sign_from_reordering_odd_factors() {
        let psi = TensorHead::unsymmetric("psi", vec![Variance::Covariant])
            .with_grading(crate::Grading::Fermionic);
        let source = singleton(vec![lowered(&psi, &["a"]), lowered(&psi, &["b"])]);
        let symmetric = young(tableau(&[&[0, 1]]), &["a", "b"]);
        let alternating = young(tableau(&[&[0], &[1]]), &["a", "b"]);
        assert!(symmetric.project(&source).unwrap().is_zero());
        assert_eq!(alternating.project(&source).unwrap(), source);
    }

    #[test]
    fn projector_stream_respects_large_custom_limits_and_rejects_order_overflow() {
        let projector = |rank, limits| {
            let tableau = YoungTableau::new(vec![(0..rank).collect()]).unwrap();
            let slots = (0..rank).map(|i| format!("a{i}")).collect();
            YoungProjector::with_limits(tableau, slots, limits).unwrap()
        };
        let count = 3_628_800; // 10!
        for limits in [
            TensorLimits::default().with_relation_steps(count + 1),
            TensorLimits::unbounded(),
        ] {
            assert_eq!(projector(10, limits).terms().unwrap().len(), count);
        }
        let overflow = projector(21, TensorLimits::unbounded());
        assert_eq!(
            overflow.terms().err(),
            Some(TensorError::LimitExceeded {
                resource: TensorLimit::RelationSteps,
                limit: usize::MAX,
            })
        );
    }

    #[test]
    fn schouten_coset_enumeration_stops_after_cancellation_during_a_visit() {
        let head = TensorHead::unsymmetric("A", vec![Variance::Covariant; 3]);
        let product = TensorProduct::new(vec![lowered(&head, &["a", "b", "c"])]).unwrap();
        let token = symrs::CancellationToken::new();
        let mut visits = 0;
        let result = symrs::with_cancellation(&token, || {
            alternating_cosets(&product, &[0, 1, 2], |_, _| {
                visits += 1;
                token.cancel();
                Ok(())
            })
        });
        assert_eq!(
            result,
            Err(TensorError::Cancelled(symrs::Cancelled::requested()))
        );
        assert_eq!(visits, 1);
    }

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    fn tableau(rows: &[&[usize]]) -> YoungTableau {
        YoungTableau::new(rows.iter().map(|row| row.to_vec()).collect()).unwrap()
    }

    fn curvature_tableau() -> YoungTableau {
        tableau(&[&[0, 2], &[1, 3]])
    }

    fn names(slots: &[&str]) -> Vec<String> {
        slots.iter().map(|slot| (*slot).to_owned()).collect()
    }

    fn young(tableau: YoungTableau, slots: &[&str]) -> YoungProjector {
        YoungProjector::new(tableau, names(slots)).unwrap()
    }

    fn operator_terms(projector: &YoungProjector) -> BTreeMap<Vec<usize>, BigRational> {
        projector.terms().unwrap().map(|(c, p)| (p, c)).collect()
    }

    fn lowered(head: &TensorHead, names: &[&str]) -> TensorFactor {
        TensorFactor::new(
            head.clone(),
            names.iter().copied().map(Index::covariant).collect(),
        )
        .unwrap()
    }

    fn singleton(factors: Vec<TensorFactor>) -> TensorSum {
        TensorSum::new([(rational(1, 1), TensorProduct::new(factors).unwrap())]).unwrap()
    }

    fn relabel(sum: &TensorSum, mapping: &[(&str, &str)]) -> TensorSum {
        TensorSum::new(sum.terms().map(|(coefficient, product)| {
            let labels = product.indices().map(|index| {
                mapping
                    .iter()
                    .find(|&&(from, _)| Some(from) == index.name())
                    .map_or_else(
                        || index.label().clone(),
                        |&(_, to)| Index::covariant(to).label().clone(),
                    )
            });
            (coefficient.clone(), product.relabeled(labels))
        }))
        .unwrap()
    }

    fn combination<'a>(
        summands: impl IntoIterator<Item = (BigRational, &'a TensorSum)>,
    ) -> TensorSum {
        TensorSum::new(summands.into_iter().flat_map(|(weight, sum)| {
            sum.terms()
                .map(move |(coefficient, product)| (&weight * coefficient, product.clone()))
        }))
        .unwrap()
    }

    fn attach(sum: &TensorSum, factors: Vec<TensorFactor>) -> TensorSum {
        let metrics = TensorProduct::new(factors).unwrap();
        TensorSum::new(sum.terms().map(|(coefficient, product)| {
            (coefficient.clone(), product.multiply(&metrics).unwrap())
        }))
        .unwrap()
    }
}
