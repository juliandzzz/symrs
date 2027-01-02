//! Macaulay support closure and Faugère–Lachartre block elimination.

use std::collections::{HashMap, hash_map::Entry};

use rayon::prelude::*;

use super::sampling::{Sampler, SpanCheck};
use super::{Budget, Error, Field, Recipe, Row, SparseRow, Terms};
use crate::groebner::MonomialOrder;
use crate::{PackedMonomial, Zp64, sparse_zp64::BlockPlan};

// Small sparse matrices are cheaper to reduce on the calling thread.
const PARALLEL_ROW_WORK: usize = 32_768;
const MIN_PARALLEL_ROWS: usize = 16;

pub(super) struct SymbolicPreprocessing {
    blocks: BlockPlan,
    columns: Vec<PackedMonomial>,
    reducers: Vec<Reducer>,
    target_columns: Vec<Vec<usize>>,
    matrix_terms: usize,
    sugar: u64,
}

struct Reducer {
    index: usize,
    shift: PackedMonomial,
    columns: Vec<usize>,
}

// Target row and its ordered nonzero columns (the first one is its pivot).
pub(super) type Pivot = (usize, Vec<usize>);

pub(super) struct Echelon<C> {
    pub(super) rows: Vec<Row<C>>,
    pub(super) pivots: Vec<Pivot>,
}

impl SymbolicPreprocessing {
    pub(super) fn learn<C>(
        order: MonomialOrder,
        targets: &[Terms<C>],
        basis: &[Row<C>],
        exclude: Option<usize>,
        sugar: u64,
        budget: &mut Budget,
    ) -> Result<Self, Error> {
        let mut sugar = sugar;
        let targets_len = targets
            .iter()
            .fold(0usize, |n, row| n.saturating_add(row.len()));
        budget.matrix(targets_len)?;
        let mut reducers_len = 0usize;
        let mut seen = HashMap::<PackedMonomial, usize>::new();
        let mut pending = Vec::new();
        let mut discover = |monomial, pending: &mut Vec<Reducer>| -> Result<usize, Error> {
            let count = seen.len();
            let entry = match seen.entry(monomial) {
                Entry::Occupied(entry) => return Ok(*entry.get()),
                Entry::Vacant(entry) => entry,
            };
            budget.matrix(count + 1)?;
            budget.steps(1)?;
            let reducer = basis
                .iter()
                .enumerate()
                .filter(|(index, _)| Some(*index) != exclude)
                .filter_map(|(index, row)| {
                    let shift = entry.key().div_exact(row.leading())?;
                    Some((row.sugar.saturating_add(shift.total_degree()), index, shift))
                })
                .min_by_key(|&(sugar, index, _)| (sugar, index));
            entry.insert(count);
            if let Some((degree, index, shift)) = reducer {
                sugar = sugar.max(degree);
                reducers_len = reducers_len.saturating_add(basis[index].terms.len());
                budget.matrix(reducers_len)?;
                pending.push(Reducer {
                    index,
                    shift,
                    columns: vec![count],
                });
            }
            Ok(count)
        };
        let mut target_columns = Vec::with_capacity(targets.len());
        for row in targets {
            let mut indices = Vec::with_capacity(row.len());
            for (monomial, _) in row {
                indices.push(discover(monomial.clone(), &mut pending)?);
            }
            target_columns.push(indices);
        }
        let mut reducers = Vec::new();
        while let Some(mut reducer) = pending.pop() {
            symrs_core::check_cancelled()?;
            for shifted in basis[reducer.index].shifted_support(&reducer.shift).skip(1) {
                reducer.columns.push(discover(shifted?, &mut pending)?);
            }
            reducers.push(reducer);
        }
        // Discovery is depth-first; apply the column permutation once, not per replay.
        let mut entries: Vec<_> = seen.into_iter().collect();
        entries.sort_unstable_by(|a, b| order.compare(&b.0, &a.0));
        let mut permutation = vec![0; entries.len()];
        let columns: Vec<_> = entries
            .into_iter()
            .enumerate()
            .map(|(i, (m, id))| {
                permutation[id] = i;
                m
            })
            .collect();
        for id in target_columns
            .iter_mut()
            .flatten()
            .chain(reducers.iter_mut().flat_map(|r| &mut r.columns))
        {
            *id = permutation[*id];
        }
        let matrix_terms = targets_len.saturating_add(reducers_len);
        Ok(Self {
            blocks: BlockPlan::new(columns.len(), reducers.iter().map(|r| r.columns[0]))
                .expect("one reducer per leading monomial"),
            columns,
            reducers,
            target_columns,
            matrix_terms,
            sugar,
        })
    }

    /// Project a single target without the subsequent monic row normalization.
    pub(super) fn normal_form<F: Field>(
        field: F,
        order: MonomialOrder,
        basis: &[Row<F::Coefficient>],
        terms: Terms<F::Coefficient>,
        budget: &mut Budget,
    ) -> Result<Terms<F::Coefficient>, Error> {
        let plan = Self::learn(order, std::slice::from_ref(&terms), basis, None, 0, budget)?;
        budget.matrix(plan.matrix_terms)?;
        let row: SparseRow<_> = plan.target_columns[0]
            .iter()
            .copied()
            .zip(terms.into_iter().map(|(_, c)| c))
            .collect();
        let mut rows = [row];
        let right = Workspace::new(field, plan.columns.len()).project(
            &plan.reducers,
            basis,
            &mut rows,
            plan.matrix_terms,
            budget,
        )?;
        let [remainder] = rows;
        Ok(remainder
            .into_iter()
            .map(|(i, c)| (plan.columns[right[i]].clone(), c))
            .collect())
    }

    fn top(&self, basis: &[Row<u64>]) -> Vec<SparseRow<u64>> {
        self.reducers
            .iter()
            .map(|r| {
                r.columns
                    .iter()
                    .copied()
                    .zip(basis[r.index].terms.iter().map(|t| t.1))
                    .collect()
            })
            .collect()
    }

    // The input and every preceding pivot support have already been checked.
    // As in Groebner.jl (arXiv:2304.06935), only independent targets enter
    // the replay matrix. Test skipped rows against its exact right kernel.
    pub(super) fn apply(
        &self,
        field: Zp64,
        basis: &[Row<u64>],
        recipes: &[Recipe],
        pivots: &[Pivot],
        budget: &mut Budget,
    ) -> Result<Vec<Row<u64>>, Error> {
        budget.matrix(self.matrix_terms)?;
        let width = self.columns.len();
        if budget.terms(width).is_err() {
            // Relearn with intermediate support checks after each substitution.
            return Err(Error::TraceMismatch);
        }
        let mut live = Vec::with_capacity(pivots.len());
        let mut retained = vec![false; recipes.len()];
        for &(i, _) in pivots {
            symrs_core::check_cancelled()?;
            retained[i] = true;
            let columns = &self.target_columns[i];
            let mut row = Vec::with_capacity(columns.len());
            recipes[i].stream(field, basis, columns, |j, c| {
                row.push((j, c));
                Ok(())
            })?;
            live.push(row);
        }
        let mut solved = self
            .blocks
            .project(field, self.top(basis), &mut live, |n| budget.steps(n))?;
        if !live.is_empty() {
            let free = BlockPlan::new(width, std::iter::empty()).expect("no fixed columns");
            free.reduce(field, Vec::new(), &mut live, |n| budget.steps(n))?;
            for (row, (_, support)) in live.iter().zip(pivots) {
                if !row.iter().map(|t| &t.0).eq(support) {
                    return Err(Error::TraceMismatch);
                }
            }
        }
        if recipes.len() != live.len() {
            // Solve the upper block against the new pivots once. The result
            // is the tail of each monic reducer in the combined RREF.
            if !live.is_empty() && !solved.is_empty() {
                // Only heads actually read by the omitted targets need a tail.
                let mut needed = vec![false; width];
                for (i, columns) in self.target_columns.iter().enumerate() {
                    if !retained[i] {
                        for &j in columns {
                            needed[j] = true;
                        }
                    }
                }
                for (row, reducer) in solved.iter_mut().zip(&self.reducers) {
                    if !needed[reducer.columns[0]] {
                        row.clear();
                    }
                }
                let lower = BlockPlan::new(width, live.iter().map(|row| row[0].0))
                    .expect("distinct pivots");
                lower.project(field, live.clone(), &mut solved, |n| budget.steps(n))?;
            }
            let fixed = self.reducers.iter().map(|r| r.columns[0]).zip(&solved);
            let mut check = SpanCheck::with_reducers(field, width, &live, fixed);
            for (i, recipe) in recipes.iter().enumerate() {
                if retained[i] {
                    continue;
                }
                recipe.stream(field, basis, &self.target_columns[i], |j, c| {
                    check.term(j, c).map(|_| ())
                })?;
                if !check.vanishes(budget)? {
                    return Err(Error::TraceMismatch);
                }
            }
        }
        Ok(live.into_iter().map(|row| self.decode(row)).collect())
    }

    pub(super) fn echelon<F: Field>(
        &self,
        field: F,
        basis: &[Row<F::Coefficient>],
        targets: Vec<Terms<F::Coefficient>>,
        budget: &mut Budget,
    ) -> Result<Echelon<F::Coefficient>, Error>
    where
        Self: Elimination<F>,
    {
        self.echelon_using(field, basis, targets, budget, None)
    }

    pub(super) fn echelon_using<F: Field>(
        &self,
        field: F,
        basis: &[Row<F::Coefficient>],
        targets: Vec<Terms<F::Coefficient>>,
        budget: &mut Budget,
        sampler: Option<&mut Sampler>,
    ) -> Result<Echelon<F::Coefficient>, Error>
    where
        Self: Elimination<F>,
    {
        budget.matrix(self.matrix_terms)?;
        // Never apply positional indices blindly: supports may change at an
        // unlucky prime, even without changing the leading monomial or length.
        for reducer in &self.reducers {
            symrs_core::check_cancelled()?;
            let source = &basis[reducer.index];
            let mut matches = source.terms.len() == reducer.columns.len();
            for (i, shifted) in source.shifted_support(&reducer.shift).enumerate() {
                let m = shifted?;
                matches &= reducer
                    .columns
                    .get(i)
                    .is_some_and(|&j| self.columns[j] == m);
            }
            if !matches {
                return Err(Error::TraceMismatch);
            }
        }
        if self.target_columns.len() != targets.len() {
            return Err(Error::TraceMismatch);
        }
        let mut rows = Vec::with_capacity(targets.len());
        for (terms, indices) in targets.into_iter().zip(&self.target_columns) {
            symrs_core::check_cancelled()?;
            if terms.len() != indices.len() {
                return Err(Error::TraceMismatch);
            }
            let mut row = Vec::with_capacity(terms.len());
            for ((monomial, value), &column) in terms.into_iter().zip(indices) {
                if self.columns[column] != monomial {
                    return Err(Error::TraceMismatch);
                }
                row.push((column, value));
            }
            rows.push(row);
        }
        self.eliminate(field, basis, &mut rows, budget, sampler)?;
        let pivots = rows
            .iter()
            .enumerate()
            .filter(|(_, row)| !row.is_empty())
            .map(|(i, row)| (i, row.iter().map(|t| t.0).collect()))
            .collect();
        let rows = rows
            .into_iter()
            .filter(|row| !row.is_empty())
            .map(|r| self.decode(r))
            .collect();
        Ok(Echelon { rows, pivots })
    }

    fn decode<C>(&self, row: SparseRow<C>) -> Row<C> {
        let terms = row
            .into_iter()
            .map(|(i, c)| (self.columns[i].clone(), c))
            .collect();
        Row::new(terms, self.sugar)
    }

    fn checked_elimination<F: Field>(
        &self,
        field: F,
        basis: &[Row<F::Coefficient>],
        rows: &mut [SparseRow<F::Coefficient>],
        budget: &mut Budget,
    ) -> Result<(), Error> {
        let mut scratch = Workspace::new(field, self.columns.len());
        let right = scratch.project(&self.reducers, basis, rows, self.matrix_terms, budget)?;
        scratch.echelon(rows, &right, budget)?;
        for i in (0..rows.len()).rev() {
            let (prefix, suffix) = rows.split_at_mut(i + 1);
            budget.steps(scratch.clear(&mut prefix[i], suffix, budget)?)?;
        }
        for (index, _) in rows.iter_mut().flatten() {
            *index = right[*index];
        }
        Ok(())
    }

    #[cfg(test)]
    fn column_index(&self) -> HashMap<&PackedMonomial, usize> {
        self.columns
            .iter()
            .enumerate()
            .map(|(i, m)| (m, i))
            .collect()
    }
}

pub(super) trait Elimination<F: Field> {
    fn eliminate(
        &self,
        field: F,
        basis: &[Row<F::Coefficient>],
        rows: &mut [SparseRow<F::Coefficient>],
        budget: &mut Budget,
        sampler: Option<&mut Sampler>,
    ) -> Result<(), Error>;
}

impl Elimination<Zp64> for SymbolicPreprocessing {
    fn eliminate(
        &self,
        field: Zp64,
        basis: &[Row<u64>],
        rows: &mut [SparseRow<u64>],
        budget: &mut Budget,
        sampler: Option<&mut Sampler>,
    ) -> Result<(), Error> {
        // A tight support limit requires checking the intermediate polynomial
        // after *each* substitution, even if those terms later cancel.
        if budget.terms(self.columns.len()).is_err() {
            return self.checked_elimination(field, basis, rows, budget);
        }
        let top = self.top(basis);
        if let Some(sampler) = sampler {
            self.blocks.project(field, top, rows, |n| budget.steps(n))?;
            sampler.reduce(field, self.columns.len(), rows, budget)
        } else {
            self.blocks.reduce(field, top, rows, |n| budget.steps(n))
        }
    }
}

impl<F: super::ExactField> Elimination<F> for SymbolicPreprocessing {
    fn eliminate(
        &self,
        field: F,
        basis: &[Row<F::Coefficient>],
        rows: &mut [SparseRow<F::Coefficient>],
        budget: &mut Budget,
        _: Option<&mut Sampler>,
    ) -> Result<(), Error> {
        self.checked_elimination(field, basis, rows, budget)
    }
}

#[derive(Clone)]
enum Column<'a, C> {
    Left(&'a [usize], &'a [(PackedMonomial, C)]),
    Right(usize),
}

// Touched columns form a bit set: finding the next head skips 64 empty
// positions at once, and each gather clears its own marks for the next row.
struct Workspace<F: Field> {
    field: F,
    values: Vec<Option<F::Coefficient>>,
    touched: Vec<u64>,
    terms: usize,
}

impl<F: Field> Workspace<F> {
    fn new(field: F, width: usize) -> Self {
        Self {
            field,
            values: vec![None; width],
            touched: vec![0; width.div_ceil(64)],
            terms: 0,
        }
    }

    // Project C|D onto D − C A⁻¹ B. Keep columns in monomial order until
    // the gather: forming A⁻¹ B first changes intermediate resource checks.
    fn project(
        &mut self,
        fixed: &[Reducer],
        basis: &[Row<F::Coefficient>],
        rows: &mut [SparseRow<F::Coefficient>],
        matrix_terms: usize,
        budget: &mut Budget,
    ) -> Result<Vec<usize>, Error> {
        let width = self.values.len();
        if fixed.is_empty() {
            for row in rows {
                row.sort_unstable_by_key(|term| term.0);
                budget.steps(row.len())?;
            }
            return Ok((0..width).collect());
        }
        // Reducer discovery uses a stack. Placing tails at their actual heads
        // gives upper triangular A regardless of discovery order.
        let mut columns = vec![Column::Right(0); width];
        for reducer in fixed {
            let column = &mut columns[reducer.columns[0]];
            assert!(matches!(column, Column::Right(_)), "duplicate fixed pivot");
            *column = Column::Left(&reducer.columns[1..], &basis[reducer.index].terms[1..]);
        }
        let mut right = Vec::with_capacity(width - fixed.len());
        for (i, column) in columns.iter_mut().enumerate() {
            if let Column::Right(j) = column {
                *j = right.len();
                right.push(i);
            }
        }
        self.apply(rows, matrix_terms, budget, |work, row, mut limits| {
            if row.is_empty() {
                return Ok(0);
            }
            let previous = limits.step_count();
            work.scatter(row);
            let mut word = 0;
            while let Some((column, value)) = work.pop(&mut word) {
                limits.steps(1)?;
                match columns[column] {
                    Column::Left(indices, terms) => work.subtract(
                        indices
                            .iter()
                            .zip(terms)
                            .map(|(column, (_, c))| (column, c)),
                        &value,
                        &limits,
                    )?,
                    Column::Right(j) => row.push((j, value)),
                }
            }
            Ok(limits.step_count() - previous)
        })?;
        Ok(right)
    }

    fn apply(
        &mut self,
        rows: &mut [SparseRow<F::Coefficient>],
        work: usize,
        budget: &mut Budget,
        reduce: impl Fn(&mut Self, &mut SparseRow<F::Coefficient>, Budget) -> Result<usize, Error>
        + Sync,
    ) -> Result<(), Error> {
        let limits = *budget;
        if !parallel_rows(rows.len(), work) {
            for row in rows {
                budget.steps(reduce(self, row, limits)?)?;
            }
            return Ok(());
        }
        // One dense buffer per chunk, and no reuse of a partially reduced row
        // after an error. Commit charges in input order, not completion order.
        let width = self.values.len();
        let field = self.field;
        let chunk = rows.len().div_ceil(rayon::current_num_threads());
        let active = symrs_core::ActiveCancellation::snapshot();
        rows.par_chunks_mut(chunk)
            .map(|part| {
                active.enter(|| {
                    let mut local = Self::new(field, width);
                    let mut charges = Vec::with_capacity(part.len());
                    for row in part {
                        let result = reduce(&mut local, row, limits);
                        let failed = result.is_err();
                        charges.push(result);
                        if failed {
                            break;
                        }
                    }
                    charges
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .flatten()
            .try_for_each(|work| budget.steps(work?))
    }

    fn echelon(
        &mut self,
        mut rows: &mut [SparseRow<F::Coefficient>],
        right: &[usize],
        budget: &mut Budget,
    ) -> Result<(), Error> {
        self.values.truncate(right.len());
        self.touched.truncate(right.len().div_ceil(64));
        let panel_size = self.panel_size(rows, budget);
        while !rows.is_empty() {
            symrs_core::check_cancelled()?;
            let (panel, rest) = rows.split_at_mut(rows.len().min(panel_size));
            for i in 0..panel.len() {
                let (prefix, tail) = panel.split_at_mut(i);
                let pivot = &mut tail[0];
                budget.steps(self.clear(pivot, prefix, budget)?)?;
                if pivot.is_empty() {
                    continue;
                }
                self.field.normalize(pivot, budget)?;
            }
            if !rest.is_empty() {
                let work = rest.len().saturating_mul(panel.iter().map(Vec::len).sum());
                self.apply(rest, work, budget, |scratch, row, limits| {
                    scratch.clear(row, panel, &limits)
                })?;
            }
            rows = rest;
        }
        Ok(())
    }

    fn panel_size(&self, rows: &[SparseRow<F::Coefficient>], budget: &Budget) -> usize {
        let n = rows.len();
        let mut bound = *budget;
        let clears = n.saturating_mul(n.saturating_sub(1).div_ceil(2));
        // If term or step exhaustion can compete with a coefficient error,
        // retain pivot-major error precedence by committing one pivot at a time.
        if budget.terms(self.values.len()).is_err() || bound.steps(clears).is_err() {
            1
        } else if parallel_rows(n, rows.iter().map(Vec::len).sum()) {
            MIN_PARALLEL_ROWS
        } else {
            n
        }
    }

    fn clear(
        &mut self,
        row: &mut SparseRow<F::Coefficient>,
        pivots: &[SparseRow<F::Coefficient>],
        budget: &Budget,
    ) -> Result<usize, Error> {
        symrs_core::check_cancelled()?;
        if row.is_empty() || pivots.is_empty() {
            return Ok(0);
        }
        if let [pivot] = pivots
            && pivot.first().is_none_or(|(leading, _)| {
                row.binary_search_by_key(leading, |term| term.0).is_err()
            })
        {
            return Ok(0);
        }
        let mut word = row[0].0 / 64;
        self.scatter(row);
        let mut steps = 0;
        // A later pivot can lead to the left of an earlier one. Eliminate
        // in row order; a pivot tail contains no previous pivot columns.
        for pivot in pivots {
            if let Some((leading, _)) = pivot.first()
                && let Some(factor) = self.take(*leading)
            {
                self.subtract(pivot[1..].iter().map(|(i, c)| (i, c)), &factor, budget)?;
                steps += 1;
            }
        }
        while let Some(term) = self.pop(&mut word) {
            row.push(term);
        }
        Ok(steps)
    }

    fn scatter(&mut self, row: &mut SparseRow<F::Coefficient>) {
        self.terms = row.len();
        for (column, value) in row.drain(..) {
            self.mark(column);
            self.values[column] = value.into();
        }
    }

    fn subtract<'a>(
        &mut self,
        tail: impl Iterator<Item = (&'a usize, &'a F::Coefficient)>,
        factor: &F::Coefficient,
        budget: &Budget,
    ) -> Result<(), Error>
    where
        F::Coefficient: 'a,
    {
        symrs_core::check_cancelled()?;
        // For a tight term limit, resolve cancellations after every pivot,
        // including terms that will disappear before the final gather.
        self.terms -= 1;
        for (column, value) in tail {
            let previous = self.take(*column);
            self.terms -= usize::from(previous.is_some());
            if let Some(next) = self
                .field
                .checked_difference(previous, factor, value, budget)?
            {
                self.mark(*column);
                self.values[*column] = next.into();
                self.terms += 1;
            }
        }
        budget.terms(self.terms)
    }

    fn mark(&mut self, column: usize) {
        self.touched[column / 64] |= 1 << (column % 64);
    }

    fn take(&mut self, column: usize) -> Option<F::Coefficient> {
        self.values[column].take()
    }

    fn pop(&mut self, word: &mut usize) -> Option<(usize, F::Coefficient)> {
        loop {
            let bits = self.touched.get_mut(*word)?;
            if *bits == 0 {
                *word += 1;
                continue;
            }
            let column = *word * 64 + bits.trailing_zeros() as usize;
            *bits &= *bits - 1;
            if let Some(value) = self.take(column) {
                return Some((column, value));
            }
        }
    }
}

fn parallel_rows(rows: usize, work: usize) -> bool {
    rows >= MIN_PARALLEL_ROWS && work >= PARALLEL_ROW_WORK && rayon::current_num_threads() > 1
}

#[cfg(test)]
mod tests {
    use super::super::RationalField;
    use super::*;
    use crate::{Zp64, groebner::GroebnerLimits};
    use num_rational::BigRational;
    use rayon::ThreadPoolBuilder;

    #[test]
    fn sampled_rank_profiles_match_deterministic_rref_over_machine_primes() {
        use crate::modular::ff_kernel::splitmix64;
        for p in [2, 3, 101, 2_147_483_647, 18_446_744_073_709_551_557] {
            let field = Zp64::new(p).unwrap();
            let width = 193;
            let plan = BlockPlan::new(width, std::iter::empty()).unwrap();
            let mut seed = 41;
            let generators: Vec<SparseRow<u64>> = (0..37)
                .map(|_| {
                    (0..width)
                        .filter_map(|j| {
                            let c = splitmix64(&mut seed) % p;
                            (c != 0 && splitmix64(&mut seed).is_multiple_of(9)).then_some((j, c))
                        })
                        .collect()
                })
                .collect();
            // Nonempty repeated targets, empty rows and a short final block.
            let rows: Vec<_> = (0..137)
                .map(|i| {
                    if i % 7 == 0 {
                        Vec::new()
                    } else {
                        generators[(19 * i) % 37].clone()
                    }
                })
                .collect();
            let mut expected = rows.clone();
            plan.reduce(field, Vec::new(), &mut expected, |_| Ok::<_, Error>(()))
                .unwrap();
            for s in [1, 3] {
                let mut actual = rows.clone();
                let mut budget = Budget::new(GroebnerLimits::default());
                let mut sampler = Sampler::new(seed, std::num::NonZeroU32::new(s).unwrap());
                sampler
                    .reduce(field, width, &mut actual, &mut budget)
                    .unwrap();
                assert_eq!(actual, expected, "p={p}, s={s}");
            }
        }
    }

    #[test]
    fn block_elimination_matches_sparse_reference_in_both_fields() {
        for seed in 0..12 {
            let width = 8 + (seed % 7) as u32;
            check_matrix(Zp64::new(101).unwrap(), width, seed);
            check_matrix(RationalField, width, seed);
        }
        for width in [63, 64, 65, 131] {
            check_matrix(Zp64::new(18_446_744_073_709_551_557).unwrap(), width, 7);
        }
    }

    fn check_matrix<F: Field>(field: F, width: u32, mut seed: u64)
    where
        F::Coefficient: PartialEq,
        SymbolicPreprocessing: Elimination<F>,
    {
        // Equal-degree monomials form an antichain, so every third column
        // is independently selectable as a reducer. The others interleave.
        let entry = |column, n: i32| {
            let m = PackedMonomial::new(&[width - column, column]);
            let c = BigRational::from_integer(n.into());
            (m, field.image(&c).unwrap())
        };
        let density = 1 + seed % 4;
        let mut tail = |start| {
            (start..width)
                .filter_map(|column| {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let value = ((seed >> 32) % 13) as i32 - 6;
                    (value != 0 && seed % 5 < density).then(|| entry(column, value))
                })
                .collect::<Vec<_>>()
        };
        let mut basis = Vec::new();
        for head in (0..width).step_by(3) {
            let mut terms = vec![entry(head, 1)];
            terms.extend(tail(head + 1));
            basis.push(Row::new(terms, width.into()));
        }
        // Force a dependent row, an empty row, and decreasing pivot indices.
        let first = vec![entry(5, 1), entry(7, -2)];
        let mut targets = vec![first.clone(), vec![], first, vec![entry(1, 3)]];
        targets.extend((0..10).map(|_| tail(0)));
        let mut budget = Budget::new(GroebnerLimits::default());
        let plan = SymbolicPreprocessing::learn(
            MonomialOrder::Lex,
            &targets,
            &basis,
            None,
            width.into(),
            &mut budget,
        )
        .unwrap_or_else(|_| panic!("bounded symbolic closure"));
        let (expected, steps) = reference(field, &plan, &basis, targets.clone());
        let before = budget.step_count();
        let mut direct = budget;
        let mut indexed: Vec<_> = plan
            .target_columns
            .iter()
            .zip(&targets)
            .map(|(cols, terms)| {
                cols.iter()
                    .copied()
                    .zip(terms.iter().map(|t| t.1.clone()))
                    .collect()
            })
            .collect();
        plan.checked_elimination(field, &basis, &mut indexed, &mut direct)
            .unwrap();
        assert_eq!(direct.step_count() - before, steps);
        let actual = plan
            .echelon(field, &basis, targets, &mut budget)
            .unwrap_or_else(|_| panic!("bounded numeric reduction"));
        assert!(budget.step_count() > before);
        assert_eq!(actual.pivots, expected.pivots);
        assert!(actual.rows == expected.rows);
    }

    // Independent sparse Gaussian elimination: fixed pivots in column order,
    // then target pivots in input order with immediate field arithmetic.
    fn reference<F: Field>(
        field: F,
        plan: &SymbolicPreprocessing,
        basis: &[Row<F::Coefficient>],
        targets: Vec<Terms<F::Coefficient>>,
    ) -> (Echelon<F::Coefficient>, usize) {
        use std::collections::BTreeMap;

        let columns = plan.column_index();
        let indexed = |row: Terms<F::Coefficient>| {
            row.into_iter()
                .map(|(m, c)| (columns[&m], c))
                .collect::<BTreeMap<_, _>>()
        };
        let mut fixed = BTreeMap::new();
        for reducer in &plan.reducers {
            let row = indexed(basis[reducer.index].shifted(&reducer.shift).unwrap());
            fixed.insert(*row.first_key_value().unwrap().0, row);
        }
        let mut rows: Vec<_> = targets.into_iter().map(indexed).collect();
        let mut steps = 0_usize;
        let clear = |row: &mut BTreeMap<usize, F::Coefficient>,
                     pivot: &BTreeMap<usize, F::Coefficient>| {
            let Some(factor) = row.remove(pivot.first_key_value().unwrap().0) else {
                return 0_usize;
            };
            for (&column, value) in pivot.iter().skip(1) {
                let next = field
                    .subtract_product(row.remove(&column), &factor, value)
                    .unwrap();
                if !field.is_zero(&next) {
                    row.insert(column, next);
                }
            }
            1
        };
        for row in &mut rows {
            for pivot in fixed.values() {
                steps += clear(row, pivot);
            }
            steps += row.len();
        }
        for i in 0..rows.len() {
            let (prefix, rest) = rows.split_at_mut(i + 1);
            let pivot = &mut prefix[i];
            if let Some((_, value)) = pivot.first_key_value() {
                let inverse = field.inverse(value).unwrap();
                for c in pivot.values_mut() {
                    *c = field.multiply(c, &inverse).unwrap();
                }
                for row in rest {
                    steps += clear(row, pivot);
                }
            }
        }
        for i in (0..rows.len()).rev() {
            let (prefix, rest) = rows.split_at_mut(i + 1);
            for pivot in rest.iter().filter(|row| !row.is_empty()) {
                steps += clear(&mut prefix[i], pivot);
            }
        }
        let pivots = rows
            .iter()
            .enumerate()
            .filter(|(_, row)| !row.is_empty())
            .map(|(i, row)| (i, row.keys().copied().collect()))
            .collect();
        let rows = rows
            .into_iter()
            .filter(|row| !row.is_empty())
            .map(|row| {
                let terms = row
                    .into_iter()
                    .map(|(i, c)| (plan.columns[i].clone(), c))
                    .collect();
                Row::new(terms, plan.sugar)
            })
            .collect();
        (Echelon { rows, pivots }, steps)
    }

    #[test]
    fn intermediate_limits_apply_before_cancellation_in_both_blocks() {
        use crate::groebner::{GroebnerBasisError, GroebnerResource};

        let terms = |entries: &[(u32, i32)]| {
            entries
                .iter()
                .map(|&(i, n)| {
                    (
                        PackedMonomial::new(&[4 - i, i]),
                        BigRational::from_integer(n.into()),
                    )
                })
                .collect::<Vec<_>>()
        };
        // The intermediate row after pivot 0 has four terms and coefficients
        // ±9. Pivot 1 then leaves just the final unit coefficient.
        let first = terms(&[(0, 1), (2, 3), (3, 3)]);
        let second = terms(&[(1, 1), (2, -3), (3, -3)]);
        let target = terms(&[(0, 3), (1, 3), (4, 1)]);
        for fixed in [true, false] {
            let (basis, targets) = if fixed {
                (
                    vec![Row::new(first.clone(), 4), Row::new(second.clone(), 4)],
                    vec![target.clone()],
                )
            } else {
                (vec![], vec![first.clone(), second.clone(), target.clone()])
            };
            let run = |limits| {
                let mut budget = Budget::new(limits);
                let plan = SymbolicPreprocessing::learn(
                    MonomialOrder::Lex,
                    &targets,
                    &basis,
                    None,
                    4,
                    &mut budget,
                )?;
                plan.echelon(RationalField, &basis, targets.clone(), &mut budget)
            };
            let limits = GroebnerLimits {
                max_matrix_terms: 9,
                max_terms_per_polynomial: 4,
                max_coefficient_bits: 4,
                max_reduction_steps: if fixed { 8 } else { 16 },
                ..GroebnerLimits::default()
            };
            let result = run(limits).unwrap_or_else(|_| panic!("exact budget fits"));
            assert_eq!(result.rows.last().unwrap().terms, terms(&[(4, 1)]));
            for (tight, expected) in [
                (
                    GroebnerLimits {
                        max_matrix_terms: 8,
                        ..limits
                    },
                    GroebnerResource::MatrixTerms,
                ),
                (
                    GroebnerLimits {
                        max_terms_per_polynomial: 3,
                        ..limits
                    },
                    GroebnerResource::PolynomialTerms,
                ),
                (
                    GroebnerLimits {
                        max_coefficient_bits: 3,
                        ..limits
                    },
                    GroebnerResource::CoefficientBits,
                ),
                (
                    GroebnerLimits {
                        max_reduction_steps: limits.max_reduction_steps - 1,
                        ..limits
                    },
                    GroebnerResource::ReductionSteps,
                ),
            ] {
                assert!(matches!(
                    run(tight),
                    Err(Error::Algebra(GroebnerBasisError::ResourceLimit { resource, .. }))
                        if resource == expected
                ));
            }
        }
    }

    #[test]
    fn symbolic_budget_counts_distinct_target_and_reducer_columns_on_discovery() {
        use crate::groebner::{GroebnerBasisError, GroebnerResource};

        let row = |powers: &[u32]| -> Terms<u64> {
            powers
                .iter()
                .map(|&e| (PackedMonomial::new(&[e]), 1))
                .collect()
        };
        let basis = [Row::new(row(&[3, 2, 1, 0]), 3)];
        let learn = |targets: &[Terms<u64>], max_matrix_terms, max_reduction_steps| {
            let mut budget = Budget::new(GroebnerLimits {
                max_matrix_terms,
                max_reduction_steps,
                ..GroebnerLimits::default()
            });
            SymbolicPreprocessing::learn(MonomialOrder::Lex, targets, &basis, None, 3, &mut budget)
        };
        for targets in [vec![row(&[3])], vec![row(&[2, 1]), row(&[1, 0])]] {
            assert!(matches!(
                learn(&targets, 2, 4),
                Err(Error::Algebra(GroebnerBasisError::ResourceLimit {
                    resource: GroebnerResource::MatrixTerms,
                    limit: 2,
                }))
            ));
        }
        let repeated = [row(&[3]), row(&[3, 1])];
        assert!(learn(&repeated, 4, 4).is_ok());
        assert!(matches!(
            learn(&repeated, 4, 3),
            Err(Error::Algebra(GroebnerBasisError::ResourceLimit {
                resource: GroebnerResource::ReductionSteps,
                limit: 3,
            }))
        ));
    }

    #[test]
    fn parallel_elimination_preserves_serial_rows_and_trace() {
        let field = Zp64::new(101).unwrap();
        let targets: Vec<_> = (0..32_u32)
            .map(|row| {
                (0..1_200_u32)
                    .map(|e| {
                        (
                            PackedMonomial::new(&[e + row]),
                            u64::from((e + row * 2) % 100 + 1),
                        )
                    })
                    .collect()
            })
            .collect();
        let order = MonomialOrder::Lex;
        let limits = GroebnerLimits::default();
        let basis = [Row::new(
            vec![
                (PackedMonomial::new(&[1_216]), 1),
                (PackedMonomial::new(&[1_215]), 2),
                (PackedMonomial::new(&[1_214]), 3),
            ],
            1_216,
        )];
        let compute = |threads| {
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let mut budget = Budget::new(limits);
                    assert_eq!(
                        parallel_rows(targets.len(), targets.iter().map(Vec::len).sum()),
                        threads > 1
                    );
                    let plan = SymbolicPreprocessing::learn(
                        order,
                        &targets,
                        &basis,
                        None,
                        1_231,
                        &mut budget,
                    )
                    .unwrap_or_else(|_| panic!("symbolic preprocessing failed"));
                    let result = plan
                        .echelon(field, &basis, targets.clone(), &mut budget)
                        .unwrap_or_else(|_| panic!("exact field elimination failed"));
                    (result, budget.step_count())
                })
        };
        let (serial, serial_steps) = compute(1);
        let (parallel, parallel_steps) = compute(4);
        assert_eq!(serial_steps, parallel_steps);
        assert_eq!(serial.pivots, parallel.pivots);
        assert!(serial.rows == parallel.rows);
    }

    #[test]
    fn cached_columns_reject_equal_length_support_changes() {
        let field = Zp64::new(101).unwrap();
        let terms = |tail| {
            vec![
                (PackedMonomial::new(&[2]), 1_u64),
                (PackedMonomial::new(&[tail]), 2),
            ]
        };
        let basis = [Row::new(terms(1), 2)];
        let targets = vec![terms(0)];
        let mut budget = Budget::new(GroebnerLimits::default());
        let symbolic = SymbolicPreprocessing::learn(
            MonomialOrder::Lex,
            &targets,
            &basis,
            None,
            2,
            &mut budget,
        )
        .unwrap_or_else(|_| panic!("bounded matrix"));
        let other = [Row::new(terms(0), 2)];
        assert!(matches!(
            symbolic.echelon(field, &other, targets, &mut budget),
            Err(Error::TraceMismatch)
        ));
        assert!(matches!(
            symbolic.echelon(field, &basis, vec![terms(1)], &mut budget),
            Err(Error::TraceMismatch)
        ));
    }
}
