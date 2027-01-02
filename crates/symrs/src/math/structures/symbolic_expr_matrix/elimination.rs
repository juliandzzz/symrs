use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;
use symrs_algebra::{SparseMatrixLimits, SparseRationalFunctionMatrix};

use super::field::{FieldRow, FieldWork, PolynomialShears};
use super::{
    SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource,
    extend_conditions, resource_limit,
};
use crate::math::primitives::domain_predicates::MATRIX_NONSINGULAR_DOMAIN_PREDICATE;
use crate::{DomainCondition, Expr, RationalFunction};

impl SymbolicExprMatrix {
    /// Returns the generic rank over the exact rational-function field.
    pub fn rank(&self) -> Result<usize, SymbolicMatrixError> {
        self.rank_with_limits(SymbolicMatrixLimits::default())
    }

    /// Computes the generic rank under caller-selected elimination limits.
    pub fn rank_with_limits(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<usize, SymbolicMatrixError> {
        if let Some(reduced) = self.dense_rref(None, limits)? {
            return Ok(reduced.pivots.len());
        }
        let (mut reduction, mut work) = self.read_system(None, limits)?;
        let full = self.rows.min(self.columns);
        if full >= 3
            && work.remaining() >= self.stored_entries
            && let Some(matrix) = reduction.sparse_block(&work, 0, self.columns)
            && matrix.has_full_rank_modular()
        {
            crate::check_cancelled()?;
            return Ok(full);
        }
        reduction.eliminate(self.columns, PivotDomain::Ignore, &mut work, limits)?;
        Ok(reduction.pivots.len())
    }

    /// Returns a basis of the generic nullspace as column matrices.
    pub fn nullspace(&self) -> Result<Vec<Self>, SymbolicMatrixError> {
        self.nullspace_with_limits(SymbolicMatrixLimits::default())
    }

    /// Computes the nullspace in increasing free-column order, preferring constant pivots
    /// to avoid removable specialization restrictions.
    pub fn nullspace_with_limits(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<Vec<Self>, SymbolicMatrixError> {
        if let Some(input) = self.dense_reduction_input(self.columns, limits)?
            && let Some(basis) = symrs_algebra::linear::dense_modular::nullspace_rational(&input)?
        {
            super::check_storage::<BTreeMap<usize, Expr>>(self.columns, basis.len())?;
            return basis
                .into_iter()
                .map(|vector| {
                    Self::from_rationals(
                        self.columns,
                        1,
                        vector
                            .into_iter()
                            .enumerate()
                            .map(|(i, value)| (i, 0, value)),
                        self.domain_conditions.clone(),
                        limits,
                    )
                })
                .collect();
        }
        let (mut reduced, mut work) = self.read_system(None, limits)?;
        let try_modular = self.rows.min(self.columns) >= 8
            && self.stored_entries >= self.rows.max(self.columns).saturating_mul(2)
            && self.stored_entries <= work.remaining()
            && self.rows.saturating_mul(self.columns) <= limits.max_nonzero_entries;
        if !try_modular
            || !reduced.modular_kernel(self.columns, &self.entries, &mut work, limits)?
        {
            reduced.eliminate(self.columns, PivotDomain::Nullspace, &mut work, limits)?;
        }
        let pivot_columns: BTreeSet<_> = reduced.pivots.iter().copied().collect();
        let nullity = self.columns - pivot_columns.len();
        if nullity == 0 {
            return Ok(Vec::new());
        }
        super::validate_shape(self.columns, 1, limits)?;
        super::check_storage::<std::collections::BTreeMap<usize, crate::Expr>>(
            self.columns,
            nullity,
        )?;
        let mut free = Vec::new();
        free.try_reserve_exact(nullity)
            .map_err(|_| SymbolicMatrixError::DimensionOverflow {
                rows: self.columns,
                columns: nullity,
            })?;
        for column in 0..self.columns {
            crate::check_cancelled()?;
            if !pivot_columns.contains(&column) {
                free.push(column);
            }
        }
        let vector = |&column: &usize| {
            let entries = reduced
                .pivots
                .iter()
                .enumerate()
                .filter_map(|(row, &pivot)| {
                    Some((pivot, 0, reduced.rows[row].get(&column)?.neg()))
                });
            Self::from_field_entries(
                self.columns,
                1,
                std::iter::once((column, 0, RationalFunction::one())).chain(entries),
                &reduced.conditions,
                work.expressions(),
                limits,
            )
        };
        if free.len() >= 2 && free.len().saturating_mul(reduced.pivots.len()) >= 4_096 {
            let active = crate::ActiveCancellation::snapshot();
            free.par_iter()
                .map(|column| active.enter(|| vector(column)))
                .collect()
        } else {
            free.iter().map(vector).collect()
        }
    }

    /// Solves A X = B for a unique exact solution over the rational-function field.
    pub fn solve(&self, rhs: &Self) -> Result<Self, SymbolicMatrixError> {
        self.solve_with_limits(rhs, SymbolicMatrixLimits::default())
    }

    /// Solves for all RHS columns together, under caller-selected elimination limits.
    pub fn solve_with_limits(
        &self,
        rhs: &Self,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        if self.rows != self.columns
            && rhs.rows == self.rows
            && let Some(reduced) = self.dense_rref(Some(rhs), limits)?
        {
            // A pivot in B certifies inconsistency before checking uniqueness.
            if reduced.pivots.last().is_some_and(|&j| j >= self.columns) {
                return Err(SymbolicMatrixError::Inconsistent);
            }
            if reduced.pivots.len() < self.columns {
                return Err(SymbolicMatrixError::Underdetermined);
            }
            let entries = reduced
                .entries
                .into_iter()
                .filter_map(|(i, j, x)| j.checked_sub(self.columns).map(|column| (i, column, x)));
            let conditions =
                super::union_conditions(&self.domain_conditions, &rhs.domain_conditions, limits)?;
            return Self::from_rationals(self.columns, rhs.columns, entries, conditions, limits);
        }
        if self.rows == self.columns
            && rhs.rows == self.rows
            && let Some(matrix) = self.dense_reduction_input(rhs.columns, limits)?
            && let Some(right) = rhs.rational_matrix(None, limits)?
        {
            rhs.ensure_limits(limits)?;
            let conditions =
                super::union_conditions(&self.domain_conditions, &rhs.domain_conditions, limits)?;
            if let Some(solution) =
                symrs_algebra::linear::dense_modular::solve_rational(&matrix, &right)?
            {
                return Self::from_dense_solution(&solution, conditions, limits);
            }
            // An uncertified or singular solve still needs the consistency check below.
        }
        let (mut reduced, mut work) = self.read_system(Some(rhs), limits)?;
        if self.rows == self.columns
            && self.rows >= 4
            && let Some(solution) = reduced.modular_solution(rhs.columns, &mut work, limits)?
        {
            return Self::from_field_entries(
                self.columns,
                rhs.columns,
                solution
                    .iter_nonzero()
                    .map(|(i, j, value)| (i, j, value.clone())),
                &reduced.conditions,
                work.expressions(),
                limits,
            );
        }
        let domain = if self.rows == self.columns {
            PivotDomain::DeterminantGuard
        } else {
            PivotDomain::Generic
        };
        reduced.eliminate(self.columns, domain, &mut work, limits)?;
        let rank = reduced.pivots.len();
        if reduced.rows[rank..]
            .iter()
            .any(|row| row.range(self.columns..).next().is_some())
        {
            return Err(SymbolicMatrixError::Inconsistent);
        }
        if rank != self.columns {
            return Err(SymbolicMatrixError::Underdetermined);
        }
        Self::from_field_entries(
            self.columns,
            rhs.columns,
            reduced
                .rows
                .into_iter()
                .take(rank)
                .enumerate()
                .flat_map(|(row, mut entries)| {
                    entries
                        .split_off(&self.columns)
                        .into_iter()
                        .map(move |(column, value)| (row, column - self.columns, value))
                }),
            &reduced.conditions,
            work.expressions(),
            limits,
        )
    }

    pub(super) fn reduce(
        &self,
        domain: PivotDomain,
        limits: SymbolicMatrixLimits,
    ) -> Result<(Reduction, FieldWork), SymbolicMatrixError> {
        let (mut reduction, mut work) = self.read_system(None, limits)?;
        reduction.eliminate(self.columns, domain, &mut work, limits)?;
        Ok((reduction, work))
    }

    fn read_system(
        &self,
        rhs: Option<&Self>,
        limits: SymbolicMatrixLimits,
    ) -> Result<(Reduction, FieldWork), SymbolicMatrixError> {
        self.ensure_limits(limits)?;
        if let Some(rhs) = rhs {
            if rhs.rows != self.rows {
                return Err(SymbolicMatrixError::RightHandSideRowMismatch {
                    expected: self.rows,
                    actual: rhs.rows,
                });
            }
            rhs.ensure_limits(limits)?;
            self.columns.checked_add(rhs.columns).ok_or(
                SymbolicMatrixError::DimensionOverflow {
                    rows: self.rows,
                    columns: self.columns,
                },
            )?;
        }
        let mut work = self.field_work(rhs, None, limits)?;
        let mut conditions = self.domain_conditions.iter().cloned().collect();
        if let Some(rhs) = rhs {
            extend_conditions(&mut conditions, &rhs.domain_conditions, limits)?;
        }
        let mut rows = Vec::with_capacity(self.rows);
        let mut entry_count = [0; 2];
        for (index, entries) in self.entries.iter().enumerate() {
            crate::check_cancelled()?;
            let mut row = work.read_row(entries, 0)?;
            entry_count[0] += row.len();
            if let Some(rhs) = rhs {
                let augmented = work.read_row(&rhs.entries[index], self.columns)?;
                entry_count[1] += augmented.len();
                row.extend(augmented);
            }
            rows.push(row);
        }
        Ok((
            Reduction {
                rows,
                pivots: Vec::new(),
                conditions,
                entry_count,
            },
            work,
        ))
    }
}

#[derive(Clone, Copy)]
pub(super) enum PivotDomain {
    Ignore,
    Generic,
    Nullspace,
    DeterminantGuard,
    Determinant,
}

pub(super) struct Reduction {
    pub(super) rows: Vec<FieldRow>,
    pub(super) pivots: Vec<usize>,
    pub(super) conditions: BTreeSet<DomainCondition>,
    entry_count: [usize; 2],
}

impl Reduction {
    fn sparse_block(
        &self,
        work: &FieldWork,
        start: usize,
        columns: usize,
    ) -> Option<SparseRationalFunctionMatrix> {
        // A specialization treating an algebraic generator as a free parameter is not a rank witness.
        if work.has_extension() {
            return None;
        }
        let entries = self.rows.iter().enumerate().flat_map(|(row, entries)| {
            entries
                .range(start..start + columns)
                .map(move |(&column, value)| (row, column - start, value.clone()))
        });
        // The block is a projection of already checked, duplicate-free rows.
        let count = self.entry_count[usize::from(start != 0)];
        let limits = SparseMatrixLimits {
            max_rows: self.rows.len(),
            max_columns: columns,
            max_nonzeros: count,
            max_input_entries: count,
            ..SparseMatrixLimits::default()
        };
        SparseRationalFunctionMatrix::from_triplets_with_limits(
            self.rows.len(),
            columns,
            entries,
            limits,
        )
        .ok()
    }

    // The projected minor proves rank >= r. Solving once per free column
    // with an exact residual in every source row proves rank <= r; the
    // identity in the free coordinates then proves independence as well.
    fn modular_kernel(
        &mut self,
        columns: usize,
        source: &[BTreeMap<usize, Expr>],
        work: &mut FieldWork,
        limits: SymbolicMatrixLimits,
    ) -> Result<bool, SymbolicMatrixError> {
        let Some(matrix) = self.sparse_block(work, 0, columns) else {
            return Ok(false);
        };
        let Some((rows, mut pivots)) = matrix.try_modular_pivot_minor() else {
            crate::check_cancelled()?;
            return Ok(false);
        };
        let rank = pivots.len();
        let nullity = columns - rank;
        if nullity == 0 {
            work.charge(matrix.nonzeros())?;
            self.pivots = pivots;
            return Ok(true);
        }
        let cost = matrix.modular_verification_cost(nullity);
        // Each free column requires an independent solve. For high nullity
        // a single elimination shared across all outputs costs less.
        if nullity.saturating_mul(7) >= rank || cost > work.remaining() {
            return Ok(false);
        }
        let mut positions = vec![None; columns];
        for (index, &column) in pivots.iter().enumerate() {
            positions[column] = Some(index);
        }
        let coefficients = matrix
            .iter_nonzero()
            .filter_map(|(i, j, v)| Some((i, positions[j]?, v.clone())));
        let Ok(block) = SparseRationalFunctionMatrix::from_triplets_with_limits(
            self.rows.len(),
            rank,
            coefficients,
            SparseMatrixLimits::unbounded(),
        ) else {
            crate::check_cancelled()?;
            return Ok(false);
        };
        let mut relations = vec![FieldRow::new(); rank];
        let mut entries = rank;
        for (mut column, pos) in positions.iter().enumerate() {
            crate::check_cancelled()?;
            if pos.is_some() {
                continue;
            }
            let rhs = self
                .rows
                .iter()
                .map(|row| {
                    row.get(&column)
                        .cloned()
                        .unwrap_or_else(RationalFunction::zero)
                })
                .collect::<Vec<_>>();
            let Some(mut solution) = symrs_algebra::solve_sparse_rational_modular(&block, &rhs)
            else {
                crate::check_cancelled()?;
                return Ok(false);
            };
            if nullity == 1
                && work.remaining() - cost >= rank
                && matrix
                    .iter_nonzero()
                    .all(|(_, _, v)| super::field::is_constant(v.denominator()))
                && let Some((index, polynomial)) = polynomial_pivot_exchange(&solution, work)?
            {
                // Keep `positions` for the original, certified witness minor.
                std::mem::swap(&mut pivots[index], &mut column);
                solution = polynomial;
            }
            for (row, value) in relations.iter_mut().zip(solution) {
                if !value.is_zero() {
                    work.check_terms(&value)?;
                    entries += 1;
                    if entries > limits.max_nonzero_entries {
                        return Err(resource_limit(
                            SymbolicMatrixResource::MatrixEntries,
                            limits.max_nonzero_entries,
                        ));
                    }
                    row.insert(column, value);
                }
            }
        }
        work.charge(cost)?;
        // A modular witness alone says nothing about parameter values where
        // rank drops. Retain the selected minor there, even when all solution
        // denominators have cancelled. Constant minors need no such guard.
        if block.iter_nonzero().any(|(_, _, v)| !work.is_constant(v)) {
            self.guard_minor(source, &rows, &positions, cost, work, limits)?;
        }
        self.pivots = pivots;
        self.rows = relations;
        Ok(true)
    }

    fn guard_minor(
        &mut self,
        source: &[BTreeMap<usize, Expr>],
        rows: &[usize],
        positions: &[Option<usize>],
        verification_cost: usize,
        work: &mut FieldWork,
        limits: SymbolicMatrixLimits,
    ) -> Result<(), SymbolicMatrixError> {
        if let Some(scales) = self.minor_row_scales(rows, positions, work)? {
            for scale in scales {
                self.record_nonzero(&scale, work, limits)?;
            }
            return Ok(());
        }

        // Keep a scalar guard if eliminating the minor is cheap compared
        // with verifying the kernel. Otherwise even a constant-degree basis
        // can force a determinant of degree equal to the sum of row degrees.
        let mut weight = 0usize;
        for &i in rows {
            crate::check_cancelled()?;
            for (&j, v) in &self.rows[i] {
                if positions[j].is_some() {
                    weight = weight.saturating_add(1);
                    if !work.is_constant(v) {
                        weight = weight
                            .saturating_add(v.numerator().term_count())
                            .saturating_add(v.denominator().term_count());
                    }
                }
            }
        }
        if weight.saturating_mul(rows.len()) <= verification_cost.min(work.remaining()) {
            let minor = rows
                .iter()
                .map(|&i| {
                    self.rows[i]
                        .iter()
                        .filter_map(|(&j, v)| Some((positions[j]?, v.clone())))
                        .collect()
                })
                .collect();
            let determinant = Self::determinant(minor, work, limits)?;
            return self.record_nonzero(&determinant, work, limits);
        }

        // The predicate keeps the exact selected entries, not residues at a
        // probe. Use the original expression DAG and preserve sparse storage.
        let mut args = vec![Expr::integer(rows.len())];
        for (i, &row) in rows.iter().enumerate() {
            crate::check_cancelled()?;
            let mut entries = self.rows[row]
                .keys()
                .filter_map(|&col| Some((positions[col]?, col)))
                .collect::<Vec<_>>();
            entries.sort_unstable();
            for (j, col) in entries {
                args.extend([
                    Expr::integer(i),
                    Expr::integer(j),
                    source[row][&col].clone(),
                ]);
            }
        }
        let guard = DomainCondition::predicate(MATRIX_NONSINGULAR_DOMAIN_PREDICATE, args);
        extend_conditions(&mut self.conditions, &[guard], limits)
    }

    // Strip common row scales only if the resulting minor is constant.
    fn minor_row_scales(
        &self,
        rows: &[usize],
        positions: &[Option<usize>],
        work: &mut FieldWork,
    ) -> Result<Option<Vec<RationalFunction>>, SymbolicMatrixError> {
        let mut scales = Vec::new();
        for &i in rows {
            crate::check_cancelled()?;
            let mut row = self.rows[i]
                .iter()
                .filter_map(|(&j, v)| positions[j].map(|_| v));
            let scale = row.next().expect("witness rows are nonempty");
            if work.is_constant(scale) {
                if row.all(|v| work.is_constant(v)) {
                    continue;
                }
                return Ok(None);
            }
            let inverse = scale.reciprocal()?;
            for value in row {
                if value.denominator() != scale.denominator()
                    || value.numerator().term_count() != scale.numerator().term_count()
                {
                    return Ok(None);
                }
                let ratio = work.mul(value, &inverse)?;
                if !work.is_constant(&ratio) {
                    return Ok(None);
                }
            }
            scales.push(scale.clone());
        }
        Ok(Some(scales))
    }

    fn modular_solution(
        &mut self,
        columns: usize,
        work: &mut FieldWork,
        limits: SymbolicMatrixLimits,
    ) -> Result<Option<SparseRationalFunctionMatrix>, SymbolicMatrixError> {
        let order = self.rows.len();
        if columns == 0 {
            return Ok(None);
        }
        let Some(matrix) = self.sparse_block(work, 0, order) else {
            return Ok(None);
        };
        let cost = matrix.modular_verification_cost(columns);
        if cost
            .checked_add(order)
            .is_none_or(|total| total > work.remaining())
        {
            return Ok(None);
        }
        // The modular solve needs at least two variables. Do not spend a
        // determinant budget on the univariate elimination path.
        let mut variables = matrix.iter_nonzero().flat_map(|(_, _, v)| {
            v.numerator()
                .variables()
                .iter()
                .chain(v.denominator().variables())
        });
        if !variables
            .next()
            .is_some_and(|first| variables.any(|s| s != first))
        {
            return Ok(None);
        }
        let coefficients: Vec<FieldRow> = self
            .rows
            .iter()
            .map(|row| row.range(..order).map(|(&j, v)| (j, v.clone())).collect())
            .collect();
        let Some(det) = super::modular_determinant::determinant(&coefficients, work, limits)?
        else {
            return Ok(None);
        };
        if det.is_zero() || cost > work.remaining() {
            return Ok(None);
        }
        let Some(solution) = self
            .sparse_block(work, order, columns)
            .and_then(|b| matrix.try_modular_solve(&b))
        else {
            return Ok(None);
        };
        work.charge(cost)?;
        work.check_terms(&det)?;
        self.record_nonzero(&det, work, limits)?;
        for (_, _, value) in solution.iter_nonzero() {
            crate::check_cancelled()?;
            work.check_terms(value)?;
        }
        Ok(Some(solution))
    }

    pub(super) fn determinant(
        rows: Vec<FieldRow>,
        work: &mut FieldWork,
        limits: SymbolicMatrixLimits,
    ) -> Result<RationalFunction, SymbolicMatrixError> {
        let order = rows.len();
        let entry_count = [rows.iter().map(FieldRow::len).sum(), 0];
        if entry_count[0] > limits.max_nonzero_entries {
            return Err(resource_limit(
                SymbolicMatrixResource::MatrixEntries,
                limits.max_nonzero_entries,
            ));
        }
        if let Some(value) = super::modular_determinant::determinant(&rows, work, limits)? {
            return Ok(value);
        }
        let mut reduction = Self {
            rows,
            pivots: Vec::new(),
            conditions: BTreeSet::new(),
            entry_count,
        };
        let determinant = reduction.eliminate(order, PivotDomain::Determinant, work, limits)?;
        if reduction.pivots.len() == order {
            Ok(determinant)
        } else {
            Ok(RationalFunction::zero())
        }
    }

    fn eliminate(
        &mut self,
        columns: usize,
        domain: PivotDomain,
        work: &mut FieldWork,
        limits: SymbolicMatrixLimits,
    ) -> Result<RationalFunction, SymbolicMatrixError> {
        if self.entry_count[1] != 0 || matches!(domain, PivotDomain::DeterminantGuard) {
            return self.pivot(columns, domain, work, limits);
        }
        let shears = PolynomialShears::plan(&self.rows, work)?;
        shears.apply(&mut self.rows, &mut self.entry_count[0], work)?;
        let determinant = self.pivot(columns, domain, work, limits)?;
        // Full column rank gives [I; 0] in either basis. Otherwise restore
        // the original coordinates and canonicalize the remaining relations.
        if matches!(domain, PivotDomain::Generic | PivotDomain::Nullspace)
            && self.pivots.len() < columns
            && shears.restore_columns(&mut self.rows, &mut self.entry_count[0], work)?
        {
            self.pivots.clear();
            return self.pivot(columns, domain, work, limits);
        }
        Ok(determinant)
    }

    fn pivot(
        &mut self,
        columns: usize,
        domain: PivotDomain,
        work: &mut FieldWork,
        limits: SymbolicMatrixLimits,
    ) -> Result<RationalFunction, SymbolicMatrixError> {
        let mut determinant = RationalFunction::one();
        // A nonzero diagonal coefficient block needs normalization but no
        // pivot search or off-diagonal updates, even with an augmented RHS.
        let diagonal = self
            .rows
            .iter()
            .enumerate()
            .all(|(i, row)| row.range(..columns).map(|(&column, _)| column).eq([i]));
        let mut prefer_constants = matches!(domain, PivotDomain::Nullspace);
        while self.pivots.len() < self.rows.len() {
            crate::check_cancelled()?;
            let target = self.pivots.len();
            let preferred = if diagonal {
                Some((target, target))
            } else if prefer_constants {
                self.rows[target..]
                    .iter()
                    .enumerate()
                    .filter_map(|(row, entries)| {
                        entries.range(..columns).find_map(|(&column, value)| {
                            work.is_constant(value).then_some((column, target + row))
                        })
                    })
                    .min_by_key(|&(column, _)| column)
            } else {
                None
            };
            let (column, pivot) = if let Some(preferred) = preferred {
                preferred
            } else {
                prefer_constants = false;
                // Prior pivots are absent from every remaining row. Only the leading
                // stored columns can be next, even when the shape has huge gaps.
                let mut best = None;
                for (offset, row) in self.rows[target..].iter().enumerate() {
                    crate::check_cancelled()?;
                    let Some((&column, value)) = row.first_key_value() else {
                        continue;
                    };
                    // Prefer a rational pivot at the leftmost column, breaking ties
                    // by row so the generic domain guard is stable.
                    let candidate = (column, !work.is_constant(value), target + offset);
                    if column < columns && best.is_none_or(|current| candidate < current) {
                        best = Some(candidate);
                    }
                }
                let Some((column, _, pivot)) = best else {
                    break;
                };
                (column, pivot)
            };
            self.rows.swap(pivot, target);
            let mut normalized = std::mem::take(&mut self.rows[target]);
            let value = normalized
                .remove(&column)
                .expect("selected pivot is stored");
            match domain {
                PivotDomain::Generic | PivotDomain::Nullspace => {
                    self.record_nonzero(&value, work, limits)?
                }
                PivotDomain::Determinant | PivotDomain::DeterminantGuard => {
                    if pivot != target {
                        determinant = determinant.neg();
                    }
                    if !value.is_one() {
                        determinant = work.mul(&determinant, &value)?;
                    }
                }
                _ => {}
            }
            if !value.is_one() && !normalized.is_empty() {
                let inverse = value.reciprocal()?;
                for entry in normalized.values_mut() {
                    *entry = work.mul(entry, &inverse)?;
                }
            }
            let start = if diagonal {
                self.rows.len()
            } else if matches!(domain, PivotDomain::Determinant) {
                target + 1
            } else {
                0
            };
            for row in &mut self.rows[start..] {
                crate::check_cancelled()?;
                let Some(factor) = row.remove(&column) else {
                    continue;
                };
                self.entry_count[0] -= 1;
                let factor = factor.neg();
                for (&index, pivot_entry) in &normalized {
                    let count = &mut self.entry_count[usize::from(index >= columns)];
                    let product = work.mul(&factor, pivot_entry)?;
                    work.accumulate(row, index, product, count)?;
                }
            }
            normalized.insert(column, RationalFunction::one());
            self.rows[target] = normalized;
            self.pivots.push(column);
        }
        if matches!(domain, PivotDomain::DeterminantGuard) && self.pivots.len() == columns {
            self.record_nonzero(&determinant, work, limits)?;
        }
        Ok(determinant)
    }

    fn record_nonzero(
        &mut self,
        value: &RationalFunction,
        work: &FieldWork,
        limits: SymbolicMatrixLimits,
    ) -> Result<(), SymbolicMatrixError> {
        let condition = work.nonzero_condition(value.numerator())?;
        if let Some(condition) = condition {
            extend_conditions(&mut self.conditions, &[condition], limits)?;
        }
        Ok(())
    }
}

// Given A_p x = A_f, the kernel generator is (-x, 1). Over a polynomial
// ring a nonzero constant numerator lets us exchange that pivot with f,
// provided every denominator divides its denominator. This keeps a unit
// coordinate while removing all poles, so expansion alone verifies A v = 0.
fn polynomial_pivot_exchange(
    solution: &[RationalFunction],
    work: &mut FieldWork,
) -> Result<Option<(usize, Vec<RationalFunction>)>, SymbolicMatrixError> {
    use super::field::is_constant;

    // A common multiple must have maximal total degree among the denominators.
    let candidate = solution
        .iter()
        .enumerate()
        .filter(|(_, x)| !is_constant(x.denominator()) && is_constant(x.numerator()))
        .max_by_key(|(_, x)| {
            x.denominator()
                .terms()
                .map(|(powers, _)| powers.iter().map(|&power| u64::from(power)).sum::<u64>())
                .max()
        });
    let Some((pivot, value)) = candidate else {
        return Ok(None);
    };
    let scale = value.reciprocal()?;
    let mut exchanged = Vec::with_capacity(solution.len());
    for (i, coefficient) in solution.iter().enumerate() {
        crate::check_cancelled()?;
        if i == pivot {
            exchanged.push(scale.clone());
        } else {
            let product = work.mul(coefficient, &scale)?;
            if !is_constant(product.denominator()) {
                return Ok(None);
            }
            exchanged.push(product.neg());
        }
    }
    Ok(Some((pivot, exchanged)))
}

#[cfg(test)]
mod tests {
    use crate::{Expr, SymbolicExprMatrix};
    use num_bigint::BigInt;

    fn binomial(n: usize, k: usize) -> BigInt {
        (1..=k).fold(BigInt::from(1), |value, j| value * (n + 1 - j) / j)
    }

    fn paired_operator() -> SymbolicExprMatrix {
        let a = Expr::symbol("a");
        let prefix: Vec<_> = (0..50)
            .map(|n| {
                Expr::add((0..=n).map(|k| {
                    let r = n - k;
                    let c = binomial(n, k).pow(2) * binomial(2 * k, k) * binomial(2 * r, r);
                    if k == 0 {
                        Expr::integer(c)
                    } else {
                        Expr::mul([Expr::integer(c), Expr::pow(a.clone(), k).unwrap()])
                    }
                }))
            })
            .collect();
        let rows = (0..50usize)
            .map(|i| {
                (0..45)
                    .map(|col| {
                        let Some(n) = i.checked_sub(col / 5) else {
                            return Expr::integer(0);
                        };
                        Expr::mul([prefix[n].clone(), Expr::integer(n.pow((col % 5) as u32))])
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        SymbolicExprMatrix::from_rows(rows).unwrap()
    }

    #[test]
    fn parametric_paired_operator() {
        let matrix = paired_operator();
        let basis = matrix.nullspace().unwrap();
        assert_eq!(basis.len(), 1);
        let v = &basis[0];
        assert!(v.iter_stored().all(|(_, _, x)| x.is_unguarded_polynomial()));
        let ratio = crate::RationalFunction::from_expr_algebraic(&v[(4, 0)]).unwrap();
        let normalization = ratio
            .div(&crate::RationalFunction::from_expr_algebraic(&v[(44, 0)]).unwrap())
            .unwrap();
        for (mass, expected) in [(2, (-3, 229376)), (11, (3, 100925440000i64))] {
            let point = std::collections::HashMap::from([(
                crate::Symbol::new("a"),
                num_rational::BigRational::from_integer(mass.into()),
            )]);
            assert_eq!(
                normalization.evaluate(&point).unwrap(),
                num_rational::BigRational::new(expected.0.into(), expected.1.into())
            );
        }
        let guard = v
            .domain_conditions()
            .iter()
            .find_map(|condition| match condition {
                crate::DomainCondition::Predicate { name, args }
                    if &**name == super::MATRIX_NONSINGULAR_DOMAIN_PREDICATE =>
                {
                    Some(args)
                }
                _ => None,
            })
            .expect("symbolic pivot minor remains guarded");
        let mut expected = vec![Expr::integer(44)];
        for (i, j, entry) in matrix.iter_stored().filter(|(i, j, _)| *i < 44 && *j < 44) {
            expected.extend([Expr::integer(i), Expr::integer(j), entry.clone()]);
        }
        assert_eq!(guard.as_ref(), expected);
    }

    #[test]
    fn parametric_banded_form() {
        // Fifteen blocks of ten coefficients linked by degree-eight shifts.
        // The leading square block is a scalar times a unit triangular matrix.
        let a = Expr::symbol("a");
        let scale = Expr::add([a.clone(), Expr::integer(1)]);
        let polynomials: Vec<_> = (0..149)
            .map(|i| {
                Expr::mul([
                    Expr::integer(i + 1),
                    Expr::pow(a.clone(), i / 10 + 1).unwrap(),
                ])
            })
            .collect();
        let mut rows = vec![vec![Expr::integer(0); 150]; 230];
        for (i, p) in polynomials.iter().enumerate() {
            for shift in 0..=8 {
                let r = i + shift * 10;
                let c = Expr::integer(shift + 1);
                rows[r][i] = Expr::mul([c.clone(), scale.clone()]);
                rows[r][149] = Expr::add([rows[r][149].clone(), Expr::mul([c, p.clone()])]);
            }
        }
        let matrix = SymbolicExprMatrix::from_rows(rows).unwrap();
        let basis = matrix.nullspace().unwrap();
        assert_eq!(basis.len(), 1);
        assert_eq!(basis[0][(149, 0)], Expr::integer(1));
        for (i, p) in polynomials.iter().enumerate() {
            let actual = Expr::mul([basis[0][(i, 0)].clone(), scale.clone()]);
            let residual = Expr::add([actual, p.clone()]);
            assert!(
                crate::RationalFunction::from_expr_algebraic(&residual)
                    .unwrap()
                    .is_zero()
            );
        }
    }

    #[test]
    fn parametric_small_minor_has_a_scalar_guard() {
        // A cyclic shift plus diag(a,1,...,1) has determinant a-1.
        let a = Expr::symbol("a");
        let matrix = SymbolicExprMatrix::from_triplets(
            8,
            9,
            (0..8).flat_map(|i| {
                let d = if i == 0 { a.clone() } else { Expr::integer(1) };
                [
                    (i, i, d.clone()),
                    (i, (i + 1) % 8, Expr::integer(1)),
                    (i, 8, Expr::add([d, Expr::integer(1)])),
                ]
            }),
        )
        .unwrap();
        let basis = matrix.nullspace().unwrap();
        assert_eq!(basis.len(), 1);
        let [crate::DomainCondition::NonZero(guard)] = basis[0].domain_conditions() else {
            panic!("expected a scalar pivot condition");
        };
        let det = crate::RationalFunction::from_expr_algebraic(&Expr::add([a, Expr::integer(-1)]))
            .unwrap();
        let guard = crate::RationalFunction::from_expr_algebraic(guard).unwrap();
        assert!(guard == det || guard == det.neg());
    }
}
