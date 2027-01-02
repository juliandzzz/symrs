//! Row-sparse elimination over 64-bit prime fields.

use std::alloc::Layout;

use rayon::prelude::*;
use symrs_core::{Cancelled, check_cancelled};

use crate::modular::Zp64;

type Entry = (usize, u64);
type Row = Vec<Entry>;

// A filled row can require many substitutions. Poll in blocks so the
// adaptive clock stride bounds scalar work, not the number of dense rows.
const POLL_BLOCK: usize = 64;

// Products are < p · 2^64. On carry, subtract that multiple of p from
// the unwrapped sum to get a congruent u128, even for full-width primes.
#[inline]
pub(crate) fn add_product(slot: &mut u128, a: u64, b: u64, p: u64) {
    let (sum, carry) = slot.overflowing_add(u128::from(a) * u128::from(b));
    *slot = if carry {
        sum.wrapping_sub(u128::from(p) << 64)
    } else {
        sum
    };
}

#[inline]
pub(crate) fn residue(slot: u128, p: u64) -> u64 {
    let p = u128::from(p);
    (if slot < p { slot } else { slot % p }) as u64
}

/// A matrix whose rows store only nonzero residues, ordered by column.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SparseMatrixZp64 {
    field: Zp64,
    columns: usize,
    rows: Vec<Row>,
}

impl SparseMatrixZp64 {
    /// Constructs a matrix, summing duplicate entries in the field.
    /// Returns `None` for out-of-bounds entries or an unrepresentable row index.
    pub fn from_triplets(
        field: Zp64,
        rows: usize,
        columns: usize,
        entries: impl IntoIterator<Item = (usize, usize, u64)>,
    ) -> Option<Self> {
        Self::assemble(field, rows, columns, entries, || {
            Ok::<_, std::convert::Infallible>(())
        })
        .unwrap_or_else(|never| match never {})
    }

    /// Like [`Self::from_triplets`], but polling cancellation while streaming the entries.
    ///
    /// # Errors
    /// Returns the active cancellation reason rather than a partial matrix.
    pub fn try_from_triplets(
        field: Zp64,
        rows: usize,
        columns: usize,
        entries: impl IntoIterator<Item = (usize, usize, u64)>,
    ) -> Result<Option<Self>, Cancelled> {
        Self::assemble(field, rows, columns, entries, check_cancelled)
    }

    fn assemble<E>(
        field: Zp64,
        rows: usize,
        columns: usize,
        entries: impl IntoIterator<Item = (usize, usize, u64)>,
        check: impl Fn() -> Result<(), E>,
    ) -> Result<Option<Self>, E> {
        check()?;
        if Layout::array::<Row>(rows).is_err() {
            return Ok(None);
        }
        let mut rows = vec![Row::new(); rows];
        for (row, column, value) in entries {
            check()?;
            if column >= columns || row >= rows.len() {
                return Ok(None);
            }
            let row = &mut rows[row];
            let value = if value < field.characteristic() {
                value
            } else {
                field.normalize(value)
            };
            if value != 0 {
                row.push((column, value));
            }
        }
        for row in &mut rows {
            check()?;
            // Projected systems already arrive in strict row-major order.
            if row.windows(2).all(|pair| pair[0].0 < pair[1].0) {
                continue;
            }
            row.sort_unstable_by_key(|&(column, _)| column);
            row.dedup_by(|later, first| {
                if later.0 != first.0 {
                    return false;
                }
                first.1 = field.add(first.1, later.1);
                true
            });
            row.retain(|&(_, value)| value != 0);
        }
        Ok(Some(Self {
            field,
            columns,
            rows,
        }))
    }

    /// Returns the number of rows and columns, including empty ones.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows.len(), self.columns)
    }

    /// Reads an entry, returning `None` only for an out-of-bounds index.
    pub fn get(&self, row: usize, column: usize) -> Option<u64> {
        (column < self.columns).then_some(())?;
        Some(coefficient(self.rows.get(row)?, column))
    }

    /// Nonzero `(column, residue)` entries in increasing column order.
    pub fn row(&self, index: usize) -> Option<&[(usize, u64)]> {
        self.rows.get(index).map(Vec::as_slice)
    }

    /// Writes `A * x` to `y`, overwriting every output coordinate.
    /// Inputs must be canonical field residues.
    ///
    /// # Panics
    /// Panics if the input or output length does not match the matrix.
    pub fn apply(&self, x: &[u64], y: &mut [u64]) {
        assert_eq!((y.len(), x.len()), self.shape());
        let p = self.field.characteristic();
        for (row, value) in self.rows.iter().zip(y) {
            let mut sum = 0;
            for &(column, coefficient) in row {
                add_product(&mut sum, coefficient, x[column], p);
            }
            *value = residue(sum, p);
        }
    }

    /// Canonical RREF via a sparse triangular solve and a hybrid Schur complement.
    /// The first `pivot_rows` rows must have distinct leftmost nonzero columns,
    /// in any order. Their leading coefficients need not be one. Use zero if
    /// there is no known triangular block. Invalid partitions return `Ok(None)`.
    ///
    /// `parallel` enables Rayon row blocks for large independent updates. Work
    /// buffers scale with the occupied columns, not the declared matrix width.
    ///
    /// # Errors
    /// Returns the active cancellation reason without exposing partial results.
    pub fn try_structured_rref(
        &self,
        pivot_rows: usize,
        parallel: bool,
    ) -> Result<Option<Self>, Cancelled> {
        check_cancelled()?;
        if pivot_rows > self.rows.len() || pivot_rows > self.columns {
            return Ok(None);
        }
        let mut matrix = self.clone();
        let original = matrix.compact_columns();
        let (top, bottom) = matrix.rows.split_at_mut(pivot_rows);
        if top.iter().any(Vec::is_empty) {
            return Ok(None);
        }
        let Some(plan) = BlockPlan::new(matrix.columns, top.iter().map(|r| r[0].0)) else {
            return Ok(None);
        };
        for row in &mut *top {
            check_cancelled()?;
            make_monic(self.field, row);
        }
        let mut kernel = BlockKernel::new(self.field, &plan, parallel);
        kernel.schur_rref(top, bottom, |_| Ok::<_, Cancelled>(()))?;
        kernel.clear_top(top, bottom)?;
        for row in bottom {
            plan.restore(row);
        }
        if !original.is_empty() {
            for (column, _) in matrix.rows.iter_mut().flatten() {
                *column = original[*column];
            }
        }
        matrix.columns = self.columns;
        matrix
            .rows
            .sort_unstable_by_key(|r| r.first().map_or(usize::MAX, |t| t.0));
        Ok(Some(matrix))
    }

    /// The canonical reduced row echelon form, with cooperative cancellation.
    ///
    /// # Errors
    /// Returns the cancellation reason if interrupted during elimination.
    pub fn try_rref(&self) -> Result<Self, Cancelled> {
        check_cancelled()?;
        let mut rows = Vec::with_capacity(self.rows.len());
        for pivot in self.clone().forward(&mut [])?.into_reduced()? {
            check_cancelled()?;
            let mut row = pivot.terms;
            row.push((pivot.column, 1));
            row.sort_unstable_by_key(|entry| entry.0);
            rows.push(row);
        }
        rows.resize_with(self.rows.len(), Row::new);
        Ok(Self {
            field: self.field,
            columns: self.columns,
            rows,
        })
    }

    /// Computes the rank, polling for cancellation during elimination.
    pub fn try_rank(&self) -> Result<usize, Cancelled> {
        check_cancelled()?;
        let mut rank = 0;
        self.clone()
            .forward_recording(&mut [], |_, _, _| rank += 1)?;
        Ok(rank)
    }

    /// Returns original row and column indices of a nonsingular minor of order
    /// `rank(A)` in elimination order. No backward reduction is needed.
    pub fn try_pivot_minor(self) -> Result<(Vec<usize>, Vec<usize>), Cancelled> {
        let mut rows = Vec::new();
        let mut columns = Vec::new();
        self.forward_recording(&mut [], |row, column, _| {
            rows.push(row);
            columns.push(column);
        })?;
        Ok((rows, columns))
    }

    // In sparse Dixon and Hensel solves, broad low-density rows risk filling
    // the active block. Elimination remains faster for narrow bands and below
    // the measured crossover on seven-entry rows. This is not a size limit.
    pub(super) fn prefers_krylov(&self) -> Result<bool, Cancelled> {
        const KRYLOV_CROSSOVER: usize = 256;
        if self.rows.len() != self.columns || self.columns < KRYLOV_CROSSOVER {
            return Ok(false);
        }
        let width = self.columns.isqrt();
        let mut broad = 0;
        for row in &self.rows {
            check_cancelled()?;
            if (4..=width).contains(&row.len()) && row[row.len() - 1].0 - row[0].0 > width {
                broad += 1;
            }
        }
        Ok(broad > self.columns / 2)
    }

    pub(super) fn column_profile(self) -> Option<Vec<usize>> {
        let columns = self.columns;
        let echelon = self.forward(&mut []).ok()?;
        if echelon.pivots.len() == columns {
            return Some((0..columns).collect());
        }
        let pivots = echelon.into_reduced().ok()?;
        Some(pivots.into_iter().map(|pivot| pivot.column).collect())
    }

    /// Solves `A x = b`, taking all free coordinates to be zero.
    /// Returns `None` for a mismatched right-hand side, inconsistent system,
    /// cancellation, or insufficient storage for the dense solution.
    pub fn solve(&self, rhs: &[u64]) -> Option<Vec<u64>> {
        symrs_core::check_cancelled().ok()?;
        if rhs.len() != self.rows.len() {
            return None;
        }
        let mut residues: Vec<_> = rhs
            .iter()
            .map(|&value| self.field.normalize(value))
            .collect();
        self.clone()
            .solve_with_profile(&mut residues)
            .map(|(values, _)| values)
    }

    /// A basis of the right nullspace, one dense vector per free column.
    /// Returns `Ok(None)` when a square basis is not addressable or output
    /// storage cannot be reserved, and `Err` if cancelled.
    pub fn try_nullspace(&self) -> Result<Option<Vec<Vec<u64>>>, Cancelled> {
        check_cancelled()?;
        let Some(cells) = self.columns.checked_mul(self.columns) else {
            return Ok(None);
        };
        if Layout::array::<u64>(cells).is_err() {
            return Ok(None);
        }
        let pivots = self.clone().forward(&mut [])?.into_reduced()?;
        if pivots.len() == self.columns {
            return Ok(Some(Vec::new()));
        }
        let mut basis = Vec::new();
        let mut free = Vec::new();
        if basis
            .try_reserve_exact(self.columns - pivots.len())
            .is_err()
            || free.try_reserve_exact(self.columns).is_err()
        {
            return Ok(None);
        }
        free.resize(self.columns, 0);
        for pivot in &pivots {
            free[pivot.column] = usize::MAX;
        }
        for (column, index) in free.iter_mut().enumerate() {
            check_cancelled()?;
            if *index == usize::MAX {
                continue;
            }
            *index = basis.len();
            let Some(mut vector) = dense_zeroes(self.columns) else {
                return Ok(None);
            };
            vector[column] = 1;
            basis.push(vector);
        }
        for pivot in pivots {
            check_cancelled()?;
            for (column, value) in pivot.terms {
                basis[free[column]][pivot.column] = self.field.neg(value);
            }
        }
        Ok(Some(basis))
    }

    // Evaluated images already contain canonical residues. Consume the sample
    // matrix and use its RHS slice in place rather than copying either one.
    pub(super) fn solve_with_profile(self, rhs: &mut [u64]) -> Option<(Vec<u64>, Vec<usize>)> {
        debug_assert_eq!(rhs.len(), self.rows.len());
        let field = self.field;
        let columns = self.columns;
        let echelon = self.forward(rhs).ok()?;
        if rhs.iter().any(|&value| value != 0) {
            return None;
        }
        let mut solution = dense_zeroes(columns)?;
        if echelon.pivots.len() == columns {
            for pivot in echelon.pivots.iter().rev() {
                symrs_core::check_cancelled().ok()?;
                solution[pivot.column] = pivot.solve(field, &solution);
            }
            return Some((solution, (0..columns).collect()));
        }
        let mut profile = Vec::with_capacity(echelon.pivots.len());
        for pivot in echelon.into_reduced().ok()? {
            solution[pivot.column] = pivot.rhs;
            profile.push(pivot.column);
        }
        Some((solution, profile))
    }

    // Pivot right-hand sides move into the factorization. Only residuals of
    // zero rows remain in rhs; rank and RREF pass no right-hand side.
    fn forward(self, rhs: &mut [u64]) -> Result<Echelon, Cancelled> {
        let field = self.field;
        let mut pivots = Vec::with_capacity(self.rows.len().min(self.columns));
        let (width, original) = self.forward_recording(rhs, |_, _, pivot| pivots.push(pivot))?;
        Ok(Echelon {
            field,
            width,
            original,
            pivots,
        })
    }

    fn forward_recording(
        mut self,
        rhs: &mut [u64],
        mut record: impl FnMut(usize, usize, Pivot),
    ) -> Result<(usize, Vec<usize>), Cancelled> {
        check_cancelled()?;
        let original = self.compact_columns();
        let mut columns = Columns::new(self.columns);
        let mut weights = RowBuckets::new(self.rows.len());
        for (index, row) in self.rows.iter().enumerate() {
            check_cancelled()?;
            weights.update(index, 0, row.len());
            for &(column, _) in row {
                columns.insert(column, index);
            }
        }
        let mut workspace = Workspace::new(self.field, self.columns);
        while let Some((index, column)) = weights.pop(&self.rows, &mut columns) {
            check_cancelled()?;
            let row = std::mem::take(&mut self.rows[index]);
            for &(col, _) in &row {
                columns.remove(col, index);
            }
            let value = rhs.get_mut(index).map_or(0, std::mem::take);
            let pivot = Pivot::new(self.field, row, column, value);
            for target in columns.take(column) {
                let row = &mut self.rows[target];
                let before = row.len();
                let factor = workspace.eliminate(row, target, &pivot, &mut columns)?;
                if pivot.rhs != 0 && factor != 0 {
                    rhs[target] = self
                        .field
                        .sub(rhs[target], self.field.mul(factor, pivot.rhs));
                }
                weights.update(target, before, row.len());
            }
            record(
                index,
                original.get(column).copied().unwrap_or(column),
                pivot,
            );
        }
        Ok((self.columns, original))
    }

    // Very wide matrices can have billions of empty columns. Bound the dense
    // scratch space by input nnz while preserving left-to-right pivot order.
    fn compact_columns(&mut self) -> Vec<usize> {
        let nnz: usize = self.rows.iter().map(Vec::len).sum();
        if self.columns <= nnz.saturating_mul(2) {
            return Vec::new();
        }
        let mut original: Vec<_> = self.rows.iter().flatten().map(|entry| entry.0).collect();
        original.sort_unstable();
        original.dedup();
        for (column, _) in self.rows.iter_mut().flatten() {
            *column = original.binary_search(column).expect("stored column");
        }
        self.columns = original.len();
        original
    }
}

fn dense_zeroes(columns: usize) -> Option<Vec<u64>> {
    let mut values = Vec::new();
    values.try_reserve_exact(columns).ok()?;
    values.resize(columns, 0);
    Some(values)
}

// x[column] + sum(terms[j] * x[j]) = rhs. Internal rows need not be sorted.
struct Pivot {
    column: usize,
    terms: Row,
    rhs: u64,
}

impl Pivot {
    fn new(field: Zp64, mut terms: Row, column: usize, rhs: u64) -> Self {
        let index = terms
            .iter()
            .position(|entry| entry.0 == column)
            .expect("active pivot");
        let (_, value) = terms.swap_remove(index);
        let mut pivot = Self { column, terms, rhs };
        pivot.normalize(field, value);
        pivot
    }

    fn normalize(&mut self, field: Zp64, value: u64) {
        if value == 1 {
            return;
        }
        let inverse = field.inv(value).expect("nonzero pivot");
        for (_, value) in &mut self.terms {
            *value = field.mul(*value, inverse);
        }
        if self.rhs != 0 {
            self.rhs = field.mul(self.rhs, inverse);
        }
    }

    fn solve(&self, field: Zp64, solution: &[u64]) -> u64 {
        let p = field.characteristic();
        let mut sum = 0;
        for &(column, coefficient) in &self.terms {
            add_product(&mut sum, coefficient, solution[column], p);
        }
        field.sub(self.rhs, residue(sum, p))
    }

    fn exchange_lead(&mut self, field: Zp64) -> bool {
        let Some((index, &(column, value))) = self
            .terms
            .iter()
            .enumerate()
            .min_by_key(|(_, entry)| entry.0)
        else {
            return false;
        };
        if column >= self.column {
            return false;
        }
        self.terms[index] = (self.column, 1);
        self.column = column;
        self.normalize(field, value);
        true
    }
}

struct Echelon {
    field: Zp64,
    width: usize,
    original: Vec<usize>,
    pivots: Vec<Pivot>,
}

impl Echelon {
    fn into_reduced(mut self) -> Result<Vec<Pivot>, Cancelled> {
        let mut workspace = Workspace::new(self.field, self.width);
        let mut owners = vec![usize::MAX; self.width];
        let mut free = Columns::new(self.width);
        self.pivots.reverse();
        for index in 0..self.pivots.len() {
            check_cancelled()?;
            let (basis, rest) = self.pivots.split_at_mut(index);
            let pivot = &mut rest[0];
            workspace.reduce(pivot, basis, &owners)?;
            // The old pivot is absent from every later equation. If a free
            // column precedes it, pivot there instead. Rows containing this
            // new lead start strictly earlier, so clearing it preserves theirs.
            if pivot.exchange_lead(self.field) {
                for target in free.take(pivot.column) {
                    let row = &mut basis[target];
                    let factor = workspace.eliminate(&mut row.terms, target, pivot, &mut free)?;
                    row.rhs = self.field.sub(row.rhs, self.field.mul(factor, pivot.rhs));
                }
            }
            owners[pivot.column] = index;
            for &(column, _) in &pivot.terms {
                free.insert(column, index);
            }
        }
        if !self.original.is_empty() {
            for pivot in &mut self.pivots {
                check_cancelled()?;
                pivot.column = self.original[pivot.column];
                for (column, _) in &mut pivot.terms {
                    *column = self.original[*column];
                }
            }
        }
        self.pivots.sort_unstable_by_key(|pivot| pivot.column);
        Ok(self.pivots)
    }
}

// Cancellations leave stale row IDs in the list. Degrees stay exact, and
// the XOR of live IDs identifies the last row without rescanning a column.
#[derive(Default)]
struct Column {
    rows: Vec<usize>,
    degree: usize,
    xor: usize,
}

struct Columns {
    entries: Vec<Column>,
    singletons: Vec<usize>,
}

impl Columns {
    fn new(width: usize) -> Self {
        Self {
            entries: (0..width).map(|_| Column::default()).collect(),
            singletons: Vec::new(),
        }
    }

    fn insert(&mut self, column: usize, row: usize) {
        let active = &mut self.entries[column];
        active.rows.push(row);
        active.xor ^= row;
        active.degree += 1;
        if active.degree == 1 {
            self.singletons.push(column);
        }
    }

    fn remove(&mut self, column: usize, row: usize) {
        let active = &mut self.entries[column];
        active.xor ^= row;
        active.degree -= 1;
        if active.degree == 1 {
            self.singletons.push(column);
        }
    }

    fn best_pivot(&self, row: &[Entry]) -> (u128, usize) {
        let (degree, column) = row
            .iter()
            .map(|&(column, _)| (self.entries[column].degree, column))
            .min()
            .expect("nonempty row");
        let score = (row.len() - 1) as u128 * (degree - 1) as u128;
        (score, column)
    }

    fn singleton(&mut self) -> Option<(usize, usize)> {
        while let Some(column) = self.singletons.pop() {
            let active = &self.entries[column];
            if active.degree == 1 {
                return Some((active.xor, column));
            }
        }
        None
    }

    fn take(&mut self, column: usize) -> Vec<usize> {
        let active = std::mem::take(&mut self.entries[column]);
        if active.degree == 0 {
            Vec::new()
        } else {
            active.rows
        }
    }
}

struct RowBuckets {
    weights: Vec<Vec<usize>>,
    slots: Vec<usize>,
    minimum: usize,
}

impl RowBuckets {
    fn new(rows: usize) -> Self {
        Self {
            weights: Vec::new(),
            slots: vec![0; rows],
            minimum: usize::MAX,
        }
    }

    fn update(&mut self, row: usize, before: usize, after: usize) {
        if before == after {
            return;
        }
        if before != 0 {
            let bucket = &mut self.weights[before];
            let slot = self.slots[row];
            bucket.swap_remove(slot);
            if let Some(&moved) = bucket.get(slot) {
                self.slots[moved] = slot;
            }
        }
        if after != 0 {
            if after >= self.weights.len() {
                self.weights.resize_with(after + 1, Vec::new);
            }
            let bucket = &mut self.weights[after];
            self.slots[row] = bucket.len();
            bucket.push(row);
            if after > 1 {
                self.minimum = self.minimum.min(after);
            }
        }
    }

    fn pop(&mut self, rows: &[Row], columns: &mut Columns) -> Option<(usize, usize)> {
        // Both kinds of singleton have zero fill. Exhaust them before scoring.
        let (row, column) = if let Some(&row) = self.weights.get(1).and_then(|b| b.last()) {
            (row, rows[row][0].0)
        } else if let Some(singleton) = columns.singleton() {
            singleton
        } else {
            self.markowitz(rows, columns)?
        };
        self.update(row, rows[row].len(), 0);
        Some((row, column))
    }

    fn markowitz(&mut self, rows: &[Row], columns: &Columns) -> Option<(usize, usize)> {
        while self.weights.get(self.minimum)?.is_empty() {
            self.minimum += 1;
        }
        // Bound both the number of degree buckets and the number of rows
        // inspected when many rows have the same weight.
        let (_, column, row) = self.weights[self.minimum..]
            .iter()
            .take(4)
            .flatten()
            .take(8)
            .map(|&row| {
                let (score, column) = columns.best_pivot(&rows[row]);
                (score, column, row)
            })
            .min()?;
        Some((row, column))
    }
}

struct Workspace {
    field: Zp64,
    acc: Vec<u64>,
    stamp: Vec<u32>,
    generation: u32,
    touched: Vec<usize>,
}

impl Workspace {
    fn new(field: Zp64, width: usize) -> Self {
        Self {
            field,
            acc: vec![0; width],
            stamp: vec![0; width],
            generation: 0,
            touched: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.touched.clear();
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.stamp.fill(0);
            self.generation = 1;
        }
    }

    fn get(&self, column: usize) -> u64 {
        if self.stamp[column] == self.generation {
            self.acc[column]
        } else {
            0
        }
    }

    fn set(&mut self, column: usize, value: u64) {
        if self.stamp[column] != self.generation {
            self.touched.push(column);
            self.stamp[column] = self.generation;
        }
        self.acc[column] = value;
    }

    fn gather(&self, row: &mut Row) {
        row.clear();
        for &column in &self.touched {
            let value = self.acc[column];
            if value != 0 {
                row.push((column, value));
            }
        }
    }

    // The pivot column was detached as a whole. A stale target or duplicate
    // from a cancellation followed by fill has zero coefficient and is skipped.
    fn eliminate(
        &mut self,
        row: &mut Row,
        index: usize,
        pivot: &Pivot,
        columns: &mut Columns,
    ) -> Result<u64, Cancelled> {
        check_cancelled()?;
        if row.is_empty() {
            return Ok(0);
        }
        if pivot.terms.is_empty() {
            return Ok(row
                .iter()
                .position(|entry| entry.0 == pivot.column)
                .map_or(0, |position| row.swap_remove(position).1));
        }
        self.reset();
        for block in row.chunks(POLL_BLOCK) {
            check_cancelled()?;
            for &(column, value) in block {
                self.set(column, value);
            }
        }
        let factor = self.get(pivot.column);
        if factor == 0 {
            return Ok(0);
        }
        self.acc[pivot.column] = 0;
        for block in pivot.terms.chunks(POLL_BLOCK) {
            check_cancelled()?;
            for &(column, value) in block {
                let before = self.get(column);
                let after = self.field.sub(before, self.field.mul(factor, value));
                if before == 0 {
                    columns.insert(column, index);
                } else if after == 0 {
                    columns.remove(column, index);
                }
                self.set(column, after);
            }
        }
        self.gather(row);
        Ok(factor)
    }

    // A reduced basis row contains only its own pivot and free columns.
    // Substitutions therefore commute and require just one gather per row.
    fn reduce(
        &mut self,
        pivot: &mut Pivot,
        basis: &[Pivot],
        owners: &[usize],
    ) -> Result<(), Cancelled> {
        self.reset();
        for &(column, factor) in &pivot.terms {
            check_cancelled()?;
            let Some(other) = basis.get(owners[column]) else {
                self.set(column, self.field.add(self.get(column), factor));
                continue;
            };
            for block in other.terms.chunks(POLL_BLOCK) {
                check_cancelled()?;
                for &(free, value) in block {
                    self.set(
                        free,
                        self.field
                            .sub(self.get(free), self.field.mul(factor, value)),
                    );
                }
            }
            if other.rhs != 0 {
                pivot.rhs = self.field.sub(pivot.rhs, self.field.mul(factor, other.rhs));
            }
        }
        self.gather(&mut pivot.terms);
        Ok(())
    }
}

// A reducer row can precede or follow a row it uses. Only the leading
// column determines its place in the triangular substitution order.
pub(crate) struct BlockPlan {
    columns: Vec<BlockColumn>,
    right: Vec<usize>,
    descending: Vec<(usize, usize)>,
}

#[derive(Clone, Copy)]
enum BlockColumn {
    Pivot(usize),
    Free(usize),
}

impl BlockPlan {
    pub(crate) fn new(width: usize, heads: impl ExactSizeIterator<Item = usize>) -> Option<Self> {
        let mut right = Vec::with_capacity(width.checked_sub(heads.len())?);
        let mut descending = Vec::with_capacity(heads.len());
        let mut columns = vec![BlockColumn::Free(0); width];
        for (row, column) in heads.enumerate() {
            let entry = columns.get_mut(column)?;
            if matches!(entry, BlockColumn::Pivot(_)) {
                return None;
            }
            *entry = BlockColumn::Pivot(row);
        }
        for (column, entry) in columns.iter_mut().enumerate() {
            match entry {
                BlockColumn::Pivot(row) => descending.push((*row, column)),
                BlockColumn::Free(i) => {
                    *i = right.len();
                    right.push(column);
                }
            }
        }
        descending.reverse();
        Some(Self {
            columns,
            right,
            descending,
        })
    }

    // F4 only needs the bottom rows, in the original target and column order.
    pub(crate) fn reduce<E: From<Cancelled>>(
        &self,
        field: Zp64,
        mut top: Vec<Row>,
        bottom: &mut [Row],
        charge: impl FnMut(usize) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut kernel = BlockKernel::new(field, self, true);
        kernel.schur_rref(&mut top, bottom, charge)?;
        for row in bottom {
            self.restore(row);
        }
        Ok(())
    }

    // Stop before echelonization when F4 needs the original target projections.
    pub(crate) fn project<E: From<Cancelled>>(
        &self,
        field: Zp64,
        mut top: Vec<Row>,
        bottom: &mut [Row],
        mut charge: impl FnMut(usize) -> Result<(), E>,
    ) -> Result<Vec<Row>, E> {
        BlockKernel::new(field, self, true).project(&mut top, bottom, &mut charge)?;
        for row in top.iter_mut().chain(bottom) {
            self.restore(row);
        }
        Ok(top)
    }

    fn restore(&self, row: &mut [Entry]) {
        for (column, _) in row {
            *column = self.right[*column];
        }
    }
}

fn make_monic(field: Zp64, row: &mut [Entry]) {
    if row[0].1 != 1 {
        let inv = field.inv(row[0].1).expect("nonzero pivot");
        row[0].1 = 1;
        for (_, value) in &mut row[1..] {
            *value = field.mul(*value, inv);
        }
    }
}

const PANEL_ROWS: usize = 32;
const PARALLEL_WORK: usize = 32_768;

struct BlockKernel<'a> {
    field: Zp64,
    plan: &'a BlockPlan,
    parallel: bool,
    owners: Vec<usize>,
    scratch: DeferredRow,
}

impl<'a> BlockKernel<'a> {
    fn new(field: Zp64, plan: &'a BlockPlan, parallel: bool) -> Self {
        Self {
            field,
            plan,
            parallel,
            owners: vec![usize::MAX; plan.right.len()],
            scratch: DeferredRow::new(field.characteristic(), plan.right.len()),
        }
    }

    fn schur_rref<E: From<Cancelled>>(
        &mut self,
        top: &mut [Row],
        bottom: &mut [Row],
        mut charge: impl FnMut(usize) -> Result<(), E>,
    ) -> Result<(), E> {
        self.project(top, bottom, &mut charge)?;
        self.schur_pivots(bottom, &mut charge)?;
        // A later pivot can be left of an earlier one. At this point
        // every row is already zero in all earlier pivot columns.
        for i in (0..bottom.len()).rev() {
            check_cancelled()?;
            if let Some(&(column, _)) = bottom[i].first() {
                let mut pivot = std::mem::take(&mut bottom[i]);
                charge(self.scratch.clear(&mut pivot, &self.owners, bottom)?)?;
                self.owners[column] = i;
                bottom[i] = pivot;
            }
        }
        Ok(())
    }

    fn project<E: From<Cancelled>>(
        &mut self,
        top: &mut [Row],
        bottom: &mut [Row],
        charge: &mut impl FnMut(usize) -> Result<(), E>,
    ) -> Result<(), E> {
        // Solve A B' = B once, from the last pivot upwards. Solved rows
        // contain only B' in compact free-column coordinates.
        let columns = &self.plan.columns;
        for &(index, _) in &self.plan.descending {
            check_cancelled()?;
            let mut row = std::mem::take(&mut top[index]);
            let (steps, _) = self.scratch.project(&mut row, 1, columns, top)?;
            charge(steps)?;
            top[index] = row;
        }
        if !top.is_empty() {
            let work = bottom.iter().flatten().fold(0usize, |n, &(col, _)| {
                n.saturating_add(match columns[col] {
                    BlockColumn::Pivot(i) => top[i].len(),
                    BlockColumn::Free(_) => 1,
                })
            });
            self.scratch
                .apply(bottom, self.parallel, work, charge, |s, row| {
                    let (steps, len) = s.project(row, 0, columns, top)?;
                    Ok(steps + len)
                })?;
        } else {
            for row in &*bottom {
                charge(row.len())?;
            }
        }
        Ok(())
    }

    fn schur_pivots<E: From<Cancelled>>(
        &mut self,
        mut rows: &mut [Row],
        charge: &mut impl FnMut(usize) -> Result<(), E>,
    ) -> Result<(), E> {
        let nnz = rows.iter().map(Vec::len).sum::<usize>();
        let blocked = rows.len() > PANEL_ROWS
            && nnz / rows.len() >= 8
            && nnz.saturating_mul(rows.len().min(PANEL_ROWS)) >= PARALLEL_WORK;
        while !rows.is_empty() {
            let size = if blocked {
                PANEL_ROWS.min(rows.len())
            } else {
                rows.len()
            };
            let (panel, rest) = rows.split_at_mut(size);
            for i in 0..size {
                check_cancelled()?;
                let (prefix, tail) = panel.split_at_mut(i);
                let row = &mut tail[0];
                charge(self.scratch.clear(row, &self.owners, prefix)?)?;
                if !row.is_empty() {
                    make_monic(self.field, row);
                    self.owners[row[0].0] = i;
                }
            }
            let work = rest.len().saturating_mul(panel.iter().map(Vec::len).sum());
            self.scratch
                .apply(rest, self.parallel, work, charge, |s, row| {
                    s.clear(row, &self.owners, panel)
                })?;
            for row in panel {
                if let Some(&(column, _)) = row.first() {
                    self.owners[column] = usize::MAX;
                }
            }
            rows = rest;
        }
        Ok(())
    }

    fn clear_top(&mut self, top: &mut [Row], bottom: &[Row]) -> Result<(), Cancelled> {
        let work = top.len().saturating_mul(bottom.iter().map(Vec::len).sum());
        self.scratch.apply(
            top,
            self.parallel,
            work,
            &mut |_| Ok::<_, Cancelled>(()),
            |s, row| s.clear(row, &self.owners, bottom),
        )?;
        for &(i, column) in &self.plan.descending {
            let row = &mut top[i];
            self.plan.restore(row);
            row.insert(0, (column, 1));
        }
        Ok(())
    }
}

// A row is sparse between updates. During substitution each active column
// accumulates a congruent u128; only the next pivot or final gather divides.
struct DeferredRow {
    prime: u64,
    values: Vec<u128>,
    marks: Vec<u64>,
    first: usize,
    end: usize,
}

impl DeferredRow {
    fn new(prime: u64, width: usize) -> Self {
        Self {
            prime,
            values: vec![0; width],
            marks: vec![0; width.div_ceil(64)],
            first: usize::MAX,
            end: 0,
        }
    }

    fn apply<E: From<Cancelled>>(
        &mut self,
        rows: &mut [Row],
        parallel: bool,
        work: usize,
        charge: &mut impl FnMut(usize) -> Result<(), E>,
        reduce: impl Fn(&mut Self, &mut Row) -> Result<usize, Cancelled> + Sync,
    ) -> Result<(), E> {
        if !parallel || rows.len() < 16 || work < PARALLEL_WORK || rayon::current_num_threads() == 1
        {
            for row in rows {
                check_cancelled()?;
                charge(reduce(self, row)?)?;
            }
            return Ok(());
        }
        let chunk = rows.len().div_ceil(rayon::current_num_threads());
        let active = symrs_core::ActiveCancellation::snapshot();
        let (p, width) = (self.prime, self.values.len());
        let charges = rows
            .par_chunks_mut(chunk)
            .map(|part| {
                active.enter(|| {
                    let mut local = Self::new(p, width);
                    part.iter_mut().try_fold(0usize, |total, row| {
                        check_cancelled()?;
                        Ok::<_, Cancelled>(total.saturating_add(reduce(&mut local, row)?))
                    })
                })
            })
            .collect::<Vec<_>>();
        for steps in charges {
            charge(steps?)?;
        }
        Ok(())
    }

    // Both sparse solves have the same operation: right - left * B'.
    fn project(
        &mut self,
        row: &mut Row,
        skip: usize,
        columns: &[BlockColumn],
        solved: &[Row],
    ) -> Result<(usize, usize), Cancelled> {
        let mut steps = 0;
        for &(col, value) in &row[skip..] {
            match columns[col] {
                BlockColumn::Pivot(i) => {
                    self.subtract(value, &solved[i])?;
                    steps += 1;
                }
                BlockColumn::Free(j) => self.add(j, 1, value),
            }
        }
        row.clear();
        while let Some(entry) = self.pop() {
            row.push(entry);
        }
        Ok((steps, row.len()))
    }

    fn clear(
        &mut self,
        row: &mut Row,
        owners: &[usize],
        pivots: &[Row],
    ) -> Result<usize, Cancelled> {
        if pivots.is_empty() || row.iter().all(|&(i, _)| owners[i] == usize::MAX) {
            return Ok(0);
        }
        for (i, value) in row.drain(..) {
            self.add(i, 1, value);
        }
        let mut steps = 0;
        while let Some((i, value)) = self.pop() {
            let pivot = owners[i];
            if pivot == usize::MAX {
                row.push((i, value));
            } else {
                self.subtract(value, &pivots[pivot][1..])?;
                steps += 1;
            }
        }
        Ok(steps)
    }

    #[inline]
    fn add(&mut self, column: usize, factor: u64, value: u64) {
        let word = column / 64;
        self.first = self.first.min(word);
        self.end = self.end.max(word + 1);
        self.marks[word] |= 1 << (column % 64);
        add_product(&mut self.values[column], factor, value, self.prime);
    }

    fn subtract(&mut self, factor: u64, tail: &[Entry]) -> Result<(), Cancelled> {
        let negative = self.prime - factor;
        for block in tail.chunks(POLL_BLOCK) {
            check_cancelled()?;
            for &(column, value) in block {
                self.add(column, negative, value);
            }
        }
        Ok(())
    }

    fn pop(&mut self) -> Option<Entry> {
        while self.first < self.end {
            let bits = &mut self.marks[self.first];
            if *bits == 0 {
                self.first += 1;
                continue;
            }
            let index = 64 * self.first + bits.trailing_zeros() as usize;
            *bits &= *bits - 1;
            let value = residue(std::mem::take(&mut self.values[index]), self.prime);
            if value != 0 {
                return Some((index, value));
            }
        }
        self.first = usize::MAX;
        self.end = 0;
        None
    }
}

fn coefficient(row: &[Entry], column: usize) -> u64 {
    row.binary_search_by_key(&column, |entry| entry.0)
        .map_or(0, |i| row[i].1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_reduce(field: Zp64, rows: &mut [Vec<u64>]) -> Vec<usize> {
        let mut pivots = Vec::new();
        for column in 0..rows[0].len() - 1 {
            let rank = pivots.len();
            let Some(index) = (rank..rows.len()).find(|&i| rows[i][column] != 0) else {
                continue;
            };
            rows.swap(rank, index);
            let inverse = field.inv(rows[rank][column]).unwrap();
            for value in &mut rows[rank] {
                *value = field.mul(*value, inverse);
            }
            let pivot = rows[rank].clone();
            for (i, row) in rows.iter_mut().enumerate() {
                if i == rank {
                    continue;
                }
                let factor = row[column];
                for (value, &coefficient) in row.iter_mut().zip(&pivot) {
                    *value = field.sub(*value, field.mul(factor, coefficient));
                }
            }
            pivots.push(column);
        }
        pivots
    }

    fn check_dense(field: Zp64, mut rows: Vec<Vec<u64>>, rhs: &[u64]) {
        let columns = rows[0].len();
        let entries = rows
            .iter()
            .enumerate()
            .flat_map(|(i, row)| row.iter().enumerate().map(move |(j, &value)| (i, j, value)));
        let matrix = SparseMatrixZp64::from_triplets(field, rows.len(), columns, entries).unwrap();
        for (row, &value) in rows.iter_mut().zip(rhs) {
            row.push(field.normalize(value));
        }
        let pivots = dense_reduce(field, &mut rows);
        assert_eq!(matrix.try_rank().unwrap(), pivots.len());
        let reduced = matrix.try_rref().unwrap();
        let mut heads = vec![false; columns];
        let top = matrix
            .rows
            .iter()
            .take_while(|r| {
                r.first()
                    .is_some_and(|&(j, _)| !std::mem::replace(&mut heads[j], true))
            })
            .count();
        assert_eq!(
            matrix.try_structured_rref(top, false).unwrap().unwrap(),
            reduced
        );
        for (i, row) in rows.iter().enumerate() {
            for (j, &value) in row[..columns].iter().enumerate() {
                assert_eq!(reduced.get(i, j), Some(value), "({i}, {j}) in {matrix:?}");
            }
        }
        let mut nullspace = Vec::new();
        for free in (0..columns).filter(|j| !pivots.contains(j)) {
            let mut vector = vec![0; columns];
            vector[free] = 1;
            for (&pivot, row) in pivots.iter().zip(&rows) {
                vector[pivot] = field.neg(row[free]);
            }
            nullspace.push(vector);
        }
        assert_eq!(matrix.try_nullspace().unwrap(), Some(nullspace));
        let solution = rows[pivots.len()..]
            .iter()
            .all(|row| row[columns] == 0)
            .then(|| {
                let mut values = vec![0; columns];
                for (&pivot, row) in pivots.iter().zip(&rows) {
                    values[pivot] = row[columns];
                }
                values
            });
        assert_eq!(matrix.solve(rhs), solution, "{matrix:?}, rhs {rhs:?}");
        let mut residues: Vec<_> = rhs.iter().map(|&value| field.normalize(value)).collect();
        assert_eq!(
            matrix.solve_with_profile(&mut residues),
            solution.map(|x| (x, pivots))
        );
    }

    #[test]
    fn deferred_products_fold_carries_for_full_width_primes() {
        for prime in [
            2,
            101,
            9_223_372_036_854_775_783,
            18_446_744_073_709_551_557,
        ] {
            let mut slot = 0;
            for n in 1..=512 {
                add_product(&mut slot, prime - 1, prime - 1, prime);
                assert_eq!(residue(slot, prime), n % prime);
            }
        }
    }

    #[test]
    fn structured_blocks_preserve_original_columns_and_reject_invalid_heads() {
        let p = Zp64::new(101).unwrap();
        let width = 1 << 29;
        let rows = [
            (0, 7, 3),
            (0, width - 1, 2),
            (1, 2, 4),
            (1, 7, 5),
            (1, 9, 6),
            (2, 7, 2),
            (2, 3, 5),
            (3, 3, 1),
            (3, 9, 99),
        ];
        let m = SparseMatrixZp64::from_triplets(p, 5, width, rows).unwrap();
        let expected = m.try_rref().unwrap();
        for count in 0..=3 {
            let reduced = m.try_structured_rref(count, false).unwrap().unwrap();
            assert_eq!(reduced, expected);
            assert_eq!(reduced.row(4), Some([].as_slice()));
            assert_eq!(reduced.row(5), None);
        }
        for count in [4, 5, 6] {
            assert_eq!(m.try_structured_rref(count, true), Ok(None));
        }
    }

    #[test]
    fn structured_panels_match_serial_and_markowitz_at_full_width() {
        let f = Zp64::new(18_446_744_073_709_551_557).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for size in [48usize, 96, 144] {
            let mut rows = Vec::new();
            let mut seed = 12_u64;
            for i in 0..2 * size {
                let first = if i < size { (size - i - 1) * 2 } else { 0 };
                for j in first..2 * size + 7 {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    if j == first || seed >> 62 == 0 {
                        rows.push((i, j, seed));
                    }
                }
            }
            let m = SparseMatrixZp64::from_triplets(f, size * 2, size * 2 + 7, rows).unwrap();
            let start = std::time::Instant::now();
            let serial = m.try_structured_rref(size, false).unwrap().unwrap();
            let single = start.elapsed();
            let start = std::time::Instant::now();
            let parallel = pool
                .install(|| m.try_structured_rref(size, true))
                .unwrap()
                .unwrap();
            let four = start.elapsed();
            let start = std::time::Instant::now();
            assert_eq!(parallel, serial);
            assert_eq!(parallel, m.try_rref().unwrap());
            let markowitz = start.elapsed();
            let mut dense = vec![vec![0; m.columns + 1]; m.rows.len()];
            for (sparse, row) in m.rows.iter().zip(&mut dense) {
                for &(col, value) in sparse {
                    row[col] = value;
                }
            }
            let start = std::time::Instant::now();
            let pivots = dense_reduce(f, &mut dense);
            let immediate = start.elapsed();
            assert_eq!(
                pivots.len(),
                serial.rows.iter().filter(|r| !r.is_empty()).count()
            );
            for (i, row) in dense.iter().enumerate() {
                for (j, value) in row[..m.columns].iter().enumerate() {
                    assert_eq!(serial.get(i, j), Some(*value));
                }
            }
            eprintln!(
                "{}x{}: serial {single:?}, 4 workers {four:?}, Markowitz {markowitz:?}, dense {immediate:?}",
                m.rows.len(),
                m.columns
            );
        }
    }

    #[test]
    fn dense_fill_observes_deadline_after_forward_elimination() {
        // Cauchy matrices have no singular minors, so Markowitz cannot
        // shortcut these rows with singleton pivots or early rank loss.
        let field = Zp64::new(65_537).unwrap();
        let size = 64;
        let entries = (0..size)
            .flat_map(|i| (0..size).map(move |j| (i, j, field.inv((i + j + 1) as u64).unwrap())));
        let matrix = SparseMatrixZp64::from_triplets(field, size, size, entries).unwrap();
        let echelon = matrix.forward(&mut []).unwrap();
        assert_eq!(echelon.pivots.len(), size);
        let reduced =
            symrs_core::with_timeout(std::time::Duration::ZERO, || echelon.into_reduced());
        assert!(matches!(reduced, Err(e) if e == Cancelled::timeout()));
    }

    #[test]
    fn cancelled_assembly_and_reduction_never_return_partial_rows() {
        let field = Zp64::new(97).unwrap();
        let token = symrs_core::CancellationToken::new();
        let entries = (0..256).map(|i| {
            if i == 127 {
                token.cancel();
            }
            (i, i, 1)
        });
        let empty = SparseMatrixZp64::from_triplets(field, 0, 0, []).unwrap();
        symrs_core::with_cancellation(&token, || {
            assert_eq!(
                SparseMatrixZp64::try_from_triplets(field, 256, 256, entries),
                Err(Cancelled::requested())
            );
            assert_eq!(empty.try_rref(), Err(Cancelled::requested()));
            assert_eq!(empty.try_rank(), Err(Cancelled::requested()));
            assert_eq!(empty.try_nullspace(), Err(Cancelled::requested()));
            assert_eq!(
                empty.try_structured_rref(0, true),
                Err(Cancelled::requested())
            );
        });
        assert_eq!(empty.try_rref().unwrap(), empty);
    }

    #[test]
    fn exhaustive_small_augmented_matrices_match_dense_canonical_forms() {
        for (prime, count) in [(2_u64, 3), (3, 2)] {
            let field = Zp64::new(prime).unwrap();
            for mut encoded in 0..prime.pow(4 * count) {
                let mut digit = || {
                    let value = encoded % prime;
                    encoded /= prime;
                    value
                };
                let rows = (0..count)
                    .map(|_| vec![digit(), digit(), digit()])
                    .collect();
                let rhs: Vec<_> = (0..count).map(|_| digit()).collect();
                check_dense(field, rows, &rhs);
            }
        }
    }

    #[test]
    fn rectangular_matrices_and_dependent_rows_match_dense_elimination() {
        let mut state = 0x4f19_804b_ac43_85b3_u64;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for prime in [2, 7, 101, 18_446_744_073_709_551_557] {
            let field = Zp64::new(prime).unwrap();
            for case in 0..80_u64 {
                let height = 2 + (draw() % 15) as usize;
                let width = 1 + (draw() % 21) as usize;
                let mut rows = vec![vec![0; width]; height];
                for value in rows.iter_mut().flatten() {
                    if draw() % 5 <= case % 4 {
                        *value = field.normalize(draw());
                    }
                }
                if !case.is_multiple_of(3) {
                    rows[height - 1] = rows[0].clone();
                }
                let x: Vec<_> = (0..width).map(|_| field.normalize(draw())).collect();
                let mut rhs: Vec<_> = rows
                    .iter()
                    .map(|row| {
                        row.iter()
                            .zip(&x)
                            .fold(0, |sum, (&a, &b)| field.add(sum, field.mul(a, b)))
                    })
                    .collect();
                if case % 3 == 2 {
                    rhs[height - 1] = field.add(rhs[height - 1], 1);
                }
                check_dense(field, rows, &rhs);
            }
        }
    }

    #[test]
    fn singleton_cascades_and_leftward_exchanges_preserve_free_columns() {
        let field = Zp64::new(7).unwrap();
        let mut rows = vec![vec![0; 31]; 3];
        rows[0][1] = 1;
        rows[0][7] = 1;
        rows[0][20] = 1;
        rows[1][1] = 1;
        rows[1][7] = 2;
        rows[1][30] = 1;
        check_dense(field, rows, &[2, 9, 0]);
        let cascade = vec![
            vec![0, 0, 3, 0],
            vec![1, 0, 1, 0],
            vec![0, 2, 1, 0],
            vec![1, 4, 0, 3],
            vec![0, 0, 1, 0],
        ];
        check_dense(field, cascade.clone(), &[3, 1, 4, 5, 1]);
        check_dense(field, cascade, &[3, 1, 4, 5, 0]);
    }

    #[test]
    fn triangular_dot_product_reduces_before_full_width_overflow() {
        let p = 18_446_744_073_709_551_557;
        let field = Zp64::new(p).unwrap();
        let rows = vec![vec![1, 1, 0], vec![1, 2, 0], vec![p - 1, p - 1, 1]];
        check_dense(field, rows, &[p - 2, p - 3, 1]);
    }

    #[test]
    fn sparse_sector_chain_with_feedback_has_a_unique_solution() {
        let field = Zp64::new(1_000_003).unwrap();
        let size = 200;
        let x: Vec<_> = (1..=size as u64).collect();
        let mut rhs = vec![0; size];
        let mut entries = Vec::new();
        for (i, value) in rhs.iter_mut().enumerate() {
            let couplings = [(i, 31 + i as u64), (i + 1, 7), (i + 3, 2 + i as u64 % 3)];
            for (column, factor) in couplings
                .into_iter()
                .chain((i % 2 == 1).then(|| (i - 1, 3)))
            {
                if column < size {
                    entries.push((i, column, factor));
                    *value = field.add(*value, field.mul(factor, x[column]));
                }
            }
        }
        let matrix = SparseMatrixZp64::from_triplets(field, size, size, entries).unwrap();
        let identity =
            SparseMatrixZp64::from_triplets(field, size, size, (0..size).map(|i| (i, i, 1)))
                .unwrap();
        assert_eq!(matrix.try_rank().unwrap(), size);
        assert_eq!(matrix.solve(&rhs), Some(x));
        assert_eq!(matrix.try_rref().unwrap(), identity);
        assert!(matrix.try_nullspace().unwrap().unwrap().is_empty());
    }

    #[test]
    fn rank_deficient_markowitz_pivots_keep_original_column_order() {
        let f = Zp64::new(7).unwrap();
        let matrix = SparseMatrixZp64::from_triplets(
            f,
            3,
            4,
            [(0, 0, 1), (0, 2, 1), (1, 0, 1), (1, 1, 1), (1, 3, 1)],
        )
        .unwrap();
        let expected = SparseMatrixZp64::from_triplets(
            f,
            3,
            4,
            [(0, 0, 1), (0, 2, 1), (1, 1, 1), (1, 2, 6), (1, 3, 1)],
        )
        .unwrap();
        assert_eq!(matrix.try_rref().unwrap(), expected);
        assert_eq!(matrix.try_rank().unwrap(), 2);
        assert_eq!(matrix.solve(&[3, 5, 0]), Some(vec![3, 2, 0, 0]));
        assert_eq!(
            matrix.try_nullspace().unwrap().unwrap(),
            vec![vec![6, 1, 1, 0], vec![0, 6, 0, 1]]
        );
        assert_eq!(matrix.solve(&[3, 5, 1]), None);
        assert_eq!(matrix.solve(&[3, 5]), None);
    }

    #[test]
    fn rref_and_solve_agree_with_dense_binary_enumeration() {
        let f = Zp64::new(2).unwrap();
        for bits in 0..64_u64 {
            let original = [bits & 7, bits >> 3];
            let entries = (0..2).flat_map(|i| (0..3).map(move |j| (i, j, (original[i] >> j) & 1)));
            let matrix = SparseMatrixZp64::from_triplets(f, 2, 3, entries).unwrap();
            let mut dense = original;
            let mut rank = 0;
            for col in 0..3 {
                if let Some(row) = (rank..2).find(|&row| dense[row] & (1 << col) != 0) {
                    dense.swap(row, rank);
                    let other = 1 - rank;
                    if dense[other] & (1 << col) != 0 {
                        dense[other] ^= dense[rank];
                    }
                    rank += 1;
                }
            }
            let rref = matrix.try_rref().unwrap();
            for (i, row) in dense.into_iter().enumerate() {
                for j in 0..3 {
                    assert_eq!(rref.get(i, j), Some((row >> j) & 1));
                }
            }
            assert_eq!(matrix.try_rank().unwrap(), rank);
            let applies =
                |value: u64| original.map(|row| u64::from((row & value).count_ones() % 2));
            let encode = |values: &[u64]| (0..3).map(|j| values[j] << j).sum::<u64>();
            let basis = matrix.try_nullspace().unwrap().unwrap();
            assert_eq!(basis.len(), 3 - rank);
            assert!(basis.iter().all(|v| applies(encode(v)) == [0, 0]));
            for rhs in [[0, 0], [1, 0], [0, 1], [1, 1]] {
                let solved = matrix.solve(&rhs);
                assert_eq!(solved.is_some(), (0..8).any(|x| applies(x) == rhs));
                if let Some(solution) = solved {
                    assert_eq!(applies(encode(&solution)), rhs);
                }
            }
        }
    }

    #[test]
    fn empty_columns_do_not_expand_the_elimination_workspace() {
        let f = Zp64::new(7).unwrap();
        let width = (isize::MAX as usize / size_of::<u64>()).isqrt();
        let a = SparseMatrixZp64::from_triplets(f, 2, width, [(1, width - 1, 5)]).unwrap();
        assert_eq!(a.try_rank().unwrap(), 1);
        assert_eq!(a.try_rref().unwrap().get(0, width - 1), Some(1));
    }

    #[test]
    fn impossible_dense_outputs_are_rejected_without_allocating() {
        let f = Zp64::new(7).unwrap();
        assert!(SparseMatrixZp64::from_triplets(f, usize::MAX, 0, []).is_none());
        let width = (isize::MAX as usize / size_of::<u64>()).isqrt();
        for cols in [width + 1, usize::MAX - 1, usize::MAX] {
            let sparse = SparseMatrixZp64::try_from_triplets(f, 1, cols, [(0, cols - 1, 5)])
                .unwrap()
                .unwrap();
            assert_eq!(sparse.try_rank(), Ok(1));
            assert_eq!(sparse.try_rref().unwrap().get(0, cols - 1), Some(1));
            assert_eq!(sparse.try_nullspace(), Ok(None));
        }
        let huge = SparseMatrixZp64::from_triplets(f, 0, usize::MAX, []).unwrap();
        assert_eq!(huge.solve(&[]), None);
        let wide = SparseMatrixZp64::from_triplets(f, 0, 2, []).unwrap();
        assert_eq!(wide.solve(&[]), Some(vec![0, 0]));
        assert_eq!(
            wide.try_nullspace().unwrap().unwrap(),
            vec![vec![1, 0], vec![0, 1]]
        );
        let tall = SparseMatrixZp64::from_triplets(f, 2, 0, []).unwrap();
        assert_eq!(tall.solve(&[0, 0]), Some(vec![]));
        assert_eq!(tall.solve(&[0, 1]), None);
        assert!(tall.try_nullspace().unwrap().unwrap().is_empty());
    }

    #[test]
    fn triplets_normalize_and_cancel_without_storing_zeroes() {
        let f = Zp64::new(2).unwrap();
        let a =
            SparseMatrixZp64::from_triplets(f, 2, 3, [(0, 1, 3), (0, 1, 1), (1, 2, 5)]).unwrap();
        assert_eq!(a.shape(), (2, 3));
        assert_eq!(a.get(0, 1), Some(0));
        assert_eq!(a.get(1, 2), Some(1));
        assert_eq!(a.get(1, 3), None);
        assert!(SparseMatrixZp64::from_triplets(f, 1, 2, [(1, 0, 1)]).is_none());
    }
}
