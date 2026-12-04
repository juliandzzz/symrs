//! Macaulay support closure and sparse row echelon reduction.

use std::collections::{BTreeMap, HashMap, HashSet};

use rayon::prelude::*;

use super::field::Field;
use super::{Budget, Error, Row, Terms};
use crate::PackedMonomial;
use crate::groebner::MonomialOrder;

// Small sparse matrices are cheaper to reduce on the calling thread.
const PARALLEL_ROW_WORK: usize = 32_768;
const MIN_PARALLEL_ROWS: usize = 16;

type SparseRow<C> = BTreeMap<usize, C>;

pub(super) struct SymbolicPreprocessing {
    columns: Vec<PackedMonomial>,
    reducers: Vec<Reducer>,
    sugar: u64,
}

struct Reducer {
    index: usize,
    shift: PackedMonomial,
}

pub(super) struct Echelon<C> {
    pub(super) rows: Vec<Row<C>>,
    pub(super) pivots: Vec<(usize, usize)>,
}

impl SymbolicPreprocessing {
    pub(super) fn learn<C: Clone>(
        order: MonomialOrder,
        targets: &[Terms<C>],
        basis: &[Row<C>],
        exclude: Option<usize>,
        sugar: u64,
        budget: &mut Budget,
    ) -> Result<Self, Error> {
        let mut sugar = sugar;
        let mut seen = HashSet::new();
        let mut pending = Vec::new();
        for (monomial, _) in targets.iter().flatten() {
            if seen.insert(monomial.clone()) {
                pending.push(monomial.clone());
            }
        }
        let mut reducers = Vec::new();
        while let Some(monomial) = pending.pop() {
            budget.steps(1)?;
            let reducer = basis
                .iter()
                .enumerate()
                .filter(|(index, _)| Some(*index) != exclude)
                .filter_map(|(index, row)| {
                    let shift = monomial.div_exact(row.leading())?;
                    Some((row.shifted_sugar(&monomial), index, shift))
                })
                .min_by_key(|&(sugar, index, _)| (sugar, index));
            if let Some((degree, index, shift)) = reducer {
                sugar = sugar.max(degree);
                for shifted in basis[index].shifted_support(&shift) {
                    let shifted = shifted?;
                    if seen.insert(shifted.clone()) {
                        pending.push(shifted);
                    }
                }
                reducers.push(Reducer { index, shift });
            }
        }
        let mut columns: Vec<_> = seen.into_iter().collect();
        columns.sort_unstable_by(|a, b| order.compare(b, a));
        Ok(Self {
            columns,
            reducers,
            sugar,
        })
    }

    pub(super) fn echelon<F: Field>(
        &self,
        field: F,
        basis: &[Row<F::Coefficient>],
        targets: Vec<Terms<F::Coefficient>>,
        budget: &mut Budget,
    ) -> Result<Echelon<F::Coefficient>, Error> {
        let columns = self.column_index();
        let mut fixed = HashMap::new();
        let mut matrix_terms = 0_usize;
        for reducer in &self.reducers {
            let shifted = basis[reducer.index].shifted(&reducer.shift)?;
            let row = index_row(shifted, &columns)?;
            matrix_terms = matrix_terms.saturating_add(row.len());
            budget.matrix(matrix_terms)?;
            let leading = *row.first_key_value().expect("nonzero shifted reducer").0;
            assert!(
                fixed.insert(leading, row).is_none(),
                "one reducer per leading column"
            );
        }
        let mut rows = targets
            .into_iter()
            .map(|terms| {
                let row = index_row(terms, &columns)?;
                matrix_terms = matrix_terms.saturating_add(row.len());
                budget.matrix(matrix_terms)?;
                Ok(row)
            })
            .collect::<Result<Vec<_>, Error>>()?;

        let parallel = parallel_rows(rows.len(), matrix_terms);
        let limits = *budget;
        let reduced = |row| reduce_fixed(field, row, &fixed, limits);
        if parallel {
            rows.par_iter_mut()
                .map(reduced)
                .collect::<Vec<_>>()
                .into_iter()
                .try_for_each(|work| budget.steps(work?))?;
        } else {
            for row in &mut rows {
                budget.steps(reduced(row)?)?;
            }
        }
        let pivots = eliminate_targets(field, &mut rows, budget)?;
        let rows = rows
            .into_iter()
            .filter(|row| !row.is_empty())
            .map(|row| {
                Row::new(
                    row.into_iter()
                        .map(|(i, c)| (self.columns[i].clone(), c))
                        .collect(),
                    self.sugar,
                )
            })
            .collect();
        Ok(Echelon { rows, pivots })
    }

    fn column_index(&self) -> HashMap<&PackedMonomial, usize> {
        self.columns
            .iter()
            .enumerate()
            .map(|(i, m)| (m, i))
            .collect()
    }
}

fn reduce_fixed<F: Field>(
    field: F,
    row: &mut SparseRow<F::Coefficient>,
    fixed: &HashMap<usize, SparseRow<F::Coefficient>>,
    mut budget: Budget,
) -> Result<usize, Error> {
    let previous = budget.step_count();
    let mut pending = std::mem::take(row);
    while let Some((column, coefficient)) = pending.pop_first() {
        budget.steps(1)?;
        if let Some(pivot) = fixed.get(&column) {
            subtract_tail(field, &mut pending, pivot, &coefficient, &budget)?;
            budget.terms(row.len().saturating_add(pending.len()))?;
        } else {
            row.insert(column, coefficient);
        }
    }
    Ok(budget.step_count() - previous)
}

fn eliminate_targets<F: Field>(
    field: F,
    rows: &mut [SparseRow<F::Coefficient>],
    budget: &mut Budget,
) -> Result<Vec<(usize, usize)>, Error> {
    let mut pivots = Vec::new();
    for index in 0..rows.len() {
        let (prefix, rest) = rows.split_at_mut(index + 1);
        let pivot = &mut prefix[index];
        let Some((&leading, value)) = pivot.first_key_value() else {
            continue;
        };
        let inverse = field.inverse(value);
        for value in pivot.values_mut() {
            *value = field.multiply(value, &inverse);
            budget.bits(field.bits(value))?;
        }
        pivots.push((index, leading));
        let limits = *budget;
        let clear = |row: &mut SparseRow<F::Coefficient>| -> Result<usize, Error> {
            let Some(factor) = row.remove(&leading) else {
                return Ok(0);
            };
            subtract_tail(field, row, pivot, &factor, &limits)?;
            limits.terms(row.len())?;
            Ok(1)
        };
        if parallel_rows(rest.len(), rest.len().saturating_mul(pivot.len())) {
            rest.par_iter_mut()
                .map(clear)
                .collect::<Vec<_>>()
                .into_iter()
                .try_for_each(|work| budget.steps(work?))?;
        } else {
            for row in rest {
                budget.steps(clear(row)?)?;
            }
        }
    }
    // Each pivot is cleared from all later rows. Pivots need not be selected
    // in column order: row priority makes the trace deterministic.
    Ok(pivots)
}

fn subtract_tail<F: Field>(
    field: F,
    row: &mut SparseRow<F::Coefficient>,
    pivot: &SparseRow<F::Coefficient>,
    factor: &F::Coefficient,
    budget: &Budget,
) -> Result<(), Error> {
    for (&column, value) in pivot.iter().skip(1) {
        let value = field.subtract_product(row.remove(&column), factor, value);
        if !field.is_zero(&value) {
            budget.bits(field.bits(&value))?;
            row.insert(column, value);
        }
    }
    Ok(())
}

fn index_row<C>(
    terms: Terms<C>,
    columns: &HashMap<&PackedMonomial, usize>,
) -> Result<SparseRow<C>, Error> {
    terms
        .into_iter()
        .map(|(m, c)| Ok((*columns.get(&m).ok_or(Error::TraceMismatch)?, c)))
        .collect()
}

fn parallel_rows(rows: usize, work: usize) -> bool {
    rows >= MIN_PARALLEL_ROWS && work >= PARALLEL_ROW_WORK && rayon::current_num_threads() > 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Zp64, groebner::GroebnerLimits};
    use rayon::ThreadPoolBuilder;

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
                        &[],
                        None,
                        1_231,
                        &mut budget,
                    )
                    .unwrap_or_else(|_| panic!("symbolic preprocessing failed"));
                    plan.echelon(field, &[], targets.clone(), &mut budget)
                        .unwrap_or_else(|_| panic!("exact field elimination failed"))
                })
        };
        let serial = compute(1);
        let parallel = compute(4);
        assert_eq!(serial.pivots, parallel.pivots);
        assert!(serial.rows == parallel.rows);
    }
}
