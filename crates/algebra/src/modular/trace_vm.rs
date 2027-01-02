//! Sparse homogeneous elimination learned at one prime and replayed without pivot search.
//!
//! A register holds one scalar, not a row. Pivot exchanges become the input permutation;
//! normalized tails and both elimination passes compile to straight-line arithmetic.
//! The backward slice retains not only the requested coefficients but also the guards
//! for the learned pivot profile (including dependent equations). A failed guard means
//! that the caller must solve afresh, not that the new system is inconsistent.

use std::collections::{BTreeMap, BTreeSet};

use symrs_core::{Cancelled, check_cancelled};

use super::half_gcd::{low_product, reciprocal};
use super::{KernelError, Zp64, ff_kernel};

/// Sorted, distinct `(column, coefficient)` pairs. Missing entries are exact zeros.
pub type TraceRow<T> = Vec<(usize, T)>;

/// Dense input or output window ε^start (c₀ + c₁ ε + ... + O(ε^len)).
/// A zero vector is a pure O-term, not an exact zero. For exact zero, omit
/// the corresponding entry from the sparse row.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EpsilonSeries {
    pub start: i64,
    pub coefficients: Vec<u64>,
}

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum TraceError {
    #[error("invalid sparse row, target, or noncanonical residue")]
    InvalidInput,
    #[error("input support differs from the learned layout")]
    LayoutChanged,
    #[error("learned pivot in column {column} is no longer invertible")]
    ZeroPivot { column: usize },
    #[error("a learned elimination zero became nonzero")]
    RankChanged,
    #[error("the supplied series do not determine the requested coefficients")]
    InsufficientPrecision,
    #[error("trace storage or precision overflow")]
    Overflow,
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
}

/// An immutable, shareable straight-line program for selected target expansions.
#[derive(Clone, Debug)]
pub struct EliminationTrace {
    inputs: Vec<InputRow>,
    pivots: Vec<usize>,
    targets: Vec<usize>,
    outputs: Vec<Option<TraceRow<Register>>>,
    instructions: Vec<Instruction>,
    registers: usize,
    guards: Vec<Guard>,
    recorded: usize,
}

impl EliminationTrace {
    /// Learn the leftmost pivot profile of `rows * x = 0`. Lower column numbers
    /// take precedence. Explicit zero entries declare support for future samples.
    pub fn record(
        field: Zp64,
        columns: usize,
        rows: &[TraceRow<u64>],
        targets: &[usize],
    ) -> Result<Self, TraceError> {
        Recorder::new(field, false).learn(columns, rows, targets)
    }

    /// As [`Self::record`], but also prune fill that cancels at the seed.
    /// Use for sparse syzygies with many repeated cancellations: every dropped
    /// term is checked on replay. A nonrecurring cancellation returns
    /// [`TraceError::RankChanged`] and requires a fresh solve.
    pub fn record_guarded(
        field: Zp64,
        columns: usize,
        rows: &[TraceRow<u64>],
        targets: &[usize],
    ) -> Result<Self, TraceError> {
        Recorder::new(field, true).learn(columns, rows, targets)
    }

    /// Evaluate over another prime. The result gives `x_target = sum c_j x_j`
    /// over free columns in target order, with unit rows for free targets.
    /// Rows may drop entries, but new structural columns require another trace.
    pub fn replay(
        &self,
        field: Zp64,
        rows: &[TraceRow<u64>],
    ) -> Result<Vec<TraceRow<u64>>, TraceError> {
        self.execute(field, rows)
    }

    /// Replay modulo ε^precision. Each pivot must have a nonzero constant term.
    /// Provide windows starting at zero. Higher input terms are ignored; shorter
    /// input windows are rejected.
    pub fn replay_taylor(
        &self,
        field: Zp64,
        rows: &[TraceRow<EpsilonSeries>],
        precision: usize,
    ) -> Result<Vec<TraceRow<EpsilonSeries>>, TraceError> {
        self.execute(SeriesDomain::new(field, precision, false)?, rows)
    }

    /// Replay over Laurent windows and return powers strictly below `precision`.
    /// Nonzero valuations are invertible. Provide guard digits beyond the requested
    /// order: poles can lower the first unknown exponent. Insufficient precision
    /// is an error, never implicit zero padding. Absent entries are exact zeros.
    /// If a guard drops a pure O-term in the presence of poles, replay also
    /// returns `InsufficientPrecision`; prefer [`Self::record`] for such inputs.
    pub fn replay_laurent(
        &self,
        field: Zp64,
        rows: &[TraceRow<EpsilonSeries>],
        precision: usize,
    ) -> Result<Vec<TraceRow<EpsilonSeries>>, TraceError> {
        self.execute(SeriesDomain::new(field, precision, true)?, rows)
    }

    #[must_use]
    pub fn pivots(&self) -> &[usize] {
        &self.pivots
    }

    #[must_use]
    pub fn targets(&self) -> &[usize] {
        &self.targets
    }

    /// Number of scalar arithmetic instructions after backward slicing.
    #[must_use]
    pub fn operation_count(&self) -> usize {
        self.instructions.len()
    }

    /// Number of arithmetic instructions emitted before backward slicing.
    #[must_use]
    pub fn recorded_operation_count(&self) -> usize {
        self.recorded
    }

    fn execute<D: Domain>(
        &self,
        domain: D,
        rows: &[TraceRow<D::Coefficient>],
    ) -> Result<Vec<TraceRow<D::Coefficient>>, TraceError> {
        check_cancelled()?;
        if rows.len() != self.inputs.len() {
            return Err(TraceError::LayoutChanged);
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(self.registers)
            .map_err(|_| TraceError::Overflow)?;
        values.push(domain.load(None)?);
        for input in &self.inputs {
            check_cancelled()?;
            let mut row = rows[input.source].iter().peekable();
            for &column in &input.columns {
                let value = row.next_if(|(j, _)| *j == column).map(|(_, x)| x);
                values.push(domain.load(value)?);
            }
            if row.next().is_some() {
                return Err(TraceError::LayoutChanged);
            }
        }
        for &op in &self.instructions {
            check_cancelled()?;
            values.push(domain.apply(op, &values)?);
        }
        domain.check(&self.guards, &values)?;
        self.outputs
            .iter()
            .zip(&self.targets)
            .map(|(output, &target)| {
                check_cancelled()?;
                let Some(entries) = output else {
                    return Ok(vec![(target, domain.one()?)]);
                };
                let mut result = Vec::new();
                for &(column, reg) in entries {
                    if let Some(value) = domain.negated_output(&values[reg])? {
                        result.push((column, value));
                    }
                }
                Ok(result)
            })
            .collect()
    }
}

// Register zero is the exact additive identity. Every other destination is
// implicit: one sequential register per input entry, then per instruction.
type Register = usize;
type Row = BTreeMap<usize, Register>;
type Pending = BTreeMap<usize, Vec<(usize, Row)>>;

#[derive(Clone, Debug)]
struct InputRow {
    source: usize,
    columns: Vec<usize>,
}

#[derive(Clone, Copy, Debug)]
enum Instruction {
    Invert { pivot: Register, column: usize },
    Scale(Register, Register),
    SubMul(Register, Register, Register),
}

impl Instruction {
    fn map(self, mut f: impl FnMut(Register) -> Register) -> Self {
        match self {
            Self::Invert { pivot, column } => Self::Invert {
                pivot: f(pivot),
                column,
            },
            Self::Scale(a, b) => Self::Scale(f(a), f(b)),
            Self::SubMul(c, a, b) => Self::SubMul(f(c), f(a), f(b)),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Guard {
    Zero(Register),
    Pivot { pivot: Register, column: usize },
}

struct Recorder {
    field: Zp64,
    prune_fill: bool,
    values: Vec<u64>,
    code: Vec<Instruction>,
    inputs: Vec<(Register, Vec<usize>)>,
    permutation: Vec<usize>,
    zeros: Vec<Register>,
}

impl Recorder {
    fn new(field: Zp64, prune_fill: bool) -> Self {
        Self {
            field,
            prune_fill,
            values: vec![0],
            code: Vec::new(),
            inputs: Vec::new(),
            permutation: Vec::new(),
            zeros: Vec::new(),
        }
    }

    fn learn(
        mut self,
        columns: usize,
        rows: &[TraceRow<u64>],
        targets: &[usize],
    ) -> Result<EliminationTrace, TraceError> {
        check_cancelled()?;
        if targets.iter().any(|&col| col >= columns) {
            return Err(TraceError::InvalidInput);
        }
        let active = self.load(columns, rows)?;
        let echelon = self.eliminate(active)?;
        let outputs = self.back_substitute(&echelon, targets)?;
        self.compile(echelon.into_keys().collect(), targets, outputs)
    }

    fn load(&mut self, columns: usize, rows: &[TraceRow<u64>]) -> Result<Pending, TraceError> {
        let mut pending = Pending::new();
        for (source, entries) in rows.iter().enumerate() {
            check_cancelled()?;
            let mut row = Row::new();
            let offset = self.values.len();
            for &(col, value) in entries {
                if col >= columns
                    || value >= self.field.characteristic()
                    || row.last_key_value().is_some_and(|(&last, _)| last >= col)
                {
                    return Err(TraceError::InvalidInput);
                }
                row.insert(col, self.values.len());
                self.values.push(value);
            }
            self.inputs.push((offset, row.keys().copied().collect()));
            self.enqueue(&mut pending, source, row);
        }
        Ok(pending)
    }

    fn enqueue(&mut self, pending: &mut Pending, source: usize, row: Row) {
        if let Some((&col, _)) = row.first_key_value() {
            pending.entry(col).or_default().push((source, row));
        } else {
            self.permutation.push(source);
        }
    }

    fn eliminate(&mut self, mut pending: Pending) -> Result<BTreeMap<usize, Row>, TraceError> {
        let mut echelon = BTreeMap::new();
        while let Some((column, mut group)) = pending.pop_first() {
            check_cancelled()?;
            // Buckets contain only rows with this leading column. Choosing the
            // shortest usable pivot avoids a scan through unrelated equations.
            let choice = group
                .iter()
                .enumerate()
                .filter(|(_, (_, row))| self.values[row[&column]] != 0)
                .min_by_key(|(_, (_, row))| row.len())
                .map(|(i, _)| i);
            if let Some(index) = choice {
                let (source, mut row) = group.swap_remove(index);
                self.permutation.push(source);
                let pivot = row.remove(&column).expect("bucket head");
                let inverse = self.emit(Instruction::Invert { pivot, column })?;
                for reg in row.values_mut() {
                    *reg = self.emit(Instruction::Scale(*reg, inverse))?;
                }
                echelon.insert(column, row);
            }
            for (source, mut row) in group {
                check_cancelled()?;
                let factor = row.remove(&column).expect("bucket head");
                if let Some(tail) = echelon.get(&column) {
                    self.subtract(&mut row, factor, tail)?;
                } else {
                    // This entire leading column vanished, possibly by coincidence.
                    self.zeros.push(factor);
                }
                self.enqueue(&mut pending, source, row);
            }
        }
        Ok(echelon)
    }

    fn back_substitute(
        &mut self,
        echelon: &BTreeMap<usize, Row>,
        targets: &[usize],
    ) -> Result<Vec<Option<TraceRow<Register>>>, TraceError> {
        // Mark reachable rows before emitting the backward pass. A zero
        // remains reachable unless a replay guard already accounts for it.
        let mut needed: BTreeSet<_> = targets.iter().copied().collect();
        for (&pivot, tail) in echelon {
            check_cancelled()?;
            if needed.contains(&pivot) {
                needed.extend(tail.keys().copied());
            }
        }
        let mut reduced = BTreeMap::new();
        for (&pivot, tail) in echelon.iter().rev() {
            check_cancelled()?;
            if !needed.contains(&pivot) {
                continue;
            }
            let mut row = tail.clone();
            for (&column, &factor) in tail {
                if let Some(solution) = reduced.get(&column) {
                    row.remove(&column);
                    self.subtract(&mut row, factor, solution)?;
                }
            }
            reduced.insert(pivot, row);
        }
        Ok(targets
            .iter()
            .map(|t| {
                reduced
                    .get(t)
                    .map(|row| row.iter().map(|(&col, &reg)| (col, reg)).collect())
            })
            .collect())
    }

    fn subtract(&mut self, row: &mut Row, factor: Register, tail: &Row) -> Result<(), TraceError> {
        for (&col, &reg) in tail {
            let dst = row.entry(col).or_default();
            *dst = self.emit(Instruction::SubMul(*dst, factor, reg))?;
            if self.prune_fill && self.values[*dst] == 0 {
                self.zeros.push(*dst);
                row.remove(&col);
            }
        }
        Ok(())
    }

    fn emit(&mut self, op: Instruction) -> Result<Register, TraceError> {
        check_cancelled()?;
        let reg = self.values.len();
        self.values.push(self.field.apply(op, &self.values)?);
        self.code.push(op);
        Ok(reg)
    }

    fn compile(
        mut self,
        pivots: Vec<usize>,
        targets: &[usize],
        mut outputs: Vec<Option<TraceRow<Register>>>,
    ) -> Result<EliminationTrace, TraceError> {
        let first = self.values.len() - self.code.len();
        let mut live = vec![false; self.values.len()];
        for &(_, reg) in outputs.iter().flatten().flatten() {
            live[reg] = true;
        }
        for &reg in &self.zeros {
            live[reg] = true;
        }
        for (index, &op) in self.code.iter().enumerate().rev() {
            check_cancelled()?;
            if live[first + index] {
                op.map(|reg| {
                    live[reg] = true;
                    reg
                });
            } else if let Instruction::Invert { pivot, .. } = op {
                live[pivot] = true;
            }
        }

        // Fold row swaps into the load schedule, then renumber the live DAG.
        let mut remap = vec![0; self.values.len()];
        let mut registers = 1;
        let mut inputs = Vec::with_capacity(self.inputs.len());
        for source in self.permutation {
            let (offset, columns) = &mut self.inputs[source];
            for slot in &mut remap[*offset..*offset + columns.len()] {
                *slot = registers;
                registers += 1;
            }
            inputs.push(InputRow {
                source,
                columns: std::mem::take(columns),
            });
        }
        let recorded = self.code.len();
        let mut instructions = Vec::new();
        let mut guards = Vec::new();
        for (index, op) in self.code.into_iter().enumerate() {
            check_cancelled()?;
            if live[first + index] {
                instructions.push(op.map(|reg| remap[reg]));
                remap[first + index] = registers;
                registers += 1;
            } else if let Instruction::Invert { pivot, column } = op {
                guards.push(Guard::Pivot {
                    pivot: remap[pivot],
                    column,
                });
            }
        }
        guards.extend(self.zeros.into_iter().map(|reg| Guard::Zero(remap[reg])));
        for (_, reg) in outputs.iter_mut().flatten().flatten() {
            *reg = remap[*reg];
        }
        Ok(EliminationTrace {
            inputs,
            pivots,
            targets: targets.to_vec(),
            outputs,
            instructions,
            registers,
            guards,
            recorded,
        })
    }
}

trait Domain {
    type Coefficient;
    type Slot;

    fn load(&self, value: Option<&Self::Coefficient>) -> Result<Self::Slot, TraceError>;
    fn one(&self) -> Result<Self::Coefficient, TraceError>;
    fn apply(
        &self,
        instruction: Instruction,
        values: &[Self::Slot],
    ) -> Result<Self::Slot, TraceError>;
    fn check(&self, guards: &[Guard], values: &[Self::Slot]) -> Result<(), TraceError>;
    fn negated_output(&self, value: &Self::Slot) -> Result<Option<Self::Coefficient>, TraceError>;
}

impl Domain for Zp64 {
    type Coefficient = u64;
    type Slot = u64;

    fn load(&self, value: Option<&u64>) -> Result<u64, TraceError> {
        let x = value.copied().unwrap_or_default();
        (x < self.characteristic())
            .then_some(x)
            .ok_or(TraceError::InvalidInput)
    }

    fn one(&self) -> Result<u64, TraceError> {
        Ok(1)
    }

    fn apply(&self, instruction: Instruction, values: &[u64]) -> Result<u64, TraceError> {
        Ok(match instruction {
            Instruction::Invert { pivot, column } => self
                .inv(values[pivot])
                .ok_or(TraceError::ZeroPivot { column })?,
            Instruction::Scale(a, b) => self.mul(values[a], values[b]),
            Instruction::SubMul(c, a, b) => self.sub(values[c], self.mul(values[a], values[b])),
        })
    }

    fn check(&self, guards: &[Guard], values: &[u64]) -> Result<(), TraceError> {
        for &guard in guards {
            check_cancelled()?;
            match guard {
                Guard::Zero(reg) if values[reg] != 0 => return Err(TraceError::RankChanged),
                Guard::Pivot { pivot, column } if values[pivot] == 0 => {
                    return Err(TraceError::ZeroPivot { column });
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn negated_output(&self, value: &u64) -> Result<Option<u64>, TraceError> {
        Ok((*value != 0).then(|| self.neg(*value)))
    }
}

// None is exact zero, distinct from a pure O-term. In particular a missing
// entry cannot lower the precision of a subtraction or invent a series pivot.
struct SeriesDomain {
    field: Zp64,
    precision: i64,
    laurent: bool,
}

impl SeriesDomain {
    fn new(field: Zp64, precision: usize, laurent: bool) -> Result<Self, TraceError> {
        if precision == 0 {
            return Err(TraceError::InsufficientPrecision);
        }
        let precision = i64::try_from(precision).map_err(|_| TraceError::Overflow)?;
        Ok(Self {
            field,
            precision,
            laurent,
        })
    }

    fn normalized(&self, mut series: EpsilonSeries) -> Result<EpsilonSeries, TraceError> {
        let end = series.end()?;
        if self.laurent && series.coefficients.first() == Some(&0) {
            let skip = series.coefficients.iter().take_while(|&&v| v == 0).count();
            series.coefficients.drain(..skip);
            series.start = end - series.coefficients.len() as i64;
        }
        Ok(series)
    }

    fn multiply(
        &self,
        a: &Option<EpsilonSeries>,
        b: &Option<EpsilonSeries>,
    ) -> Result<Option<EpsilonSeries>, TraceError> {
        let (Some(a), Some(b)) = (a, b) else {
            return Ok(None);
        };
        let start = a.start.checked_add(b.start).ok_or(TraceError::Overflow)?;
        let n = a.coefficients.len().min(b.coefficients.len());
        let coefficients = low_product(self.field, &a.coefficients, &b.coefficients, n)?;
        self.normalized(EpsilonSeries {
            start,
            coefficients,
        })
        .map(Some)
    }

    fn difference(
        &self,
        a: &EpsilonSeries,
        b: &EpsilonSeries,
    ) -> Result<EpsilonSeries, TraceError> {
        let start = a.start.min(b.start);
        let end = a.end()?.min(b.end()?);
        let n = usize::try_from(end.abs_diff(start)).map_err(|_| TraceError::Overflow)?;
        let mut coefficients = ff_kernel::zeroes(n)?;
        for (c, exponent) in coefficients.iter_mut().zip(start..end) {
            check_cancelled()?;
            *c = self.field.sub(a.at(exponent), b.at(exponent));
        }
        self.normalized(EpsilonSeries {
            start,
            coefficients,
        })
    }
}

impl Domain for SeriesDomain {
    type Coefficient = EpsilonSeries;
    type Slot = Option<EpsilonSeries>;

    fn load(&self, value: Option<&EpsilonSeries>) -> Result<Self::Slot, TraceError> {
        let Some(value) = value else { return Ok(None) };
        if value
            .coefficients
            .iter()
            .any(|&v| v >= self.field.characteristic())
        {
            return Err(TraceError::InvalidInput);
        }
        if self.laurent {
            return self.normalized(value.clone()).map(Some);
        }
        if value.start != 0 {
            return Err(TraceError::InvalidInput);
        }
        let len = value.output_len(self.precision)?;
        Ok(Some(EpsilonSeries {
            start: 0,
            coefficients: value.coefficients[..len].to_vec(),
        }))
    }

    fn one(&self) -> Result<EpsilonSeries, TraceError> {
        let n = usize::try_from(self.precision).map_err(|_| TraceError::Overflow)?;
        let mut coefficients = ff_kernel::zeroes(n)?;
        coefficients[0] = 1;
        Ok(EpsilonSeries {
            start: 0,
            coefficients,
        })
    }

    fn apply(&self, op: Instruction, values: &[Self::Slot]) -> Result<Self::Slot, TraceError> {
        match op {
            Instruction::Invert { pivot, column } => {
                let value = unit(&values[pivot], column)?;
                let start = value.start.checked_neg().ok_or(TraceError::Overflow)?;
                let coefficients =
                    reciprocal(self.field, &value.coefficients, value.coefficients.len())?;
                self.normalized(EpsilonSeries {
                    start,
                    coefficients,
                })
                .map(Some)
            }
            Instruction::Scale(a, b) => self.multiply(&values[a], &values[b]),
            Instruction::SubMul(c, a, b) => {
                let Some(mut term) = self.multiply(&values[a], &values[b])? else {
                    return Ok(values[c].clone());
                };
                if let Some(value) = &values[c] {
                    return self.difference(value, &term).map(Some);
                }
                term.negate(self.field);
                Ok(Some(term))
            }
        }
    }

    fn check(&self, guards: &[Guard], values: &[Self::Slot]) -> Result<(), TraceError> {
        let mut unknown_zero = false;
        let mut dropped_pole = false;
        for &guard in guards {
            check_cancelled()?;
            match guard {
                Guard::Pivot { pivot, column } => {
                    dropped_pole |= unit(&values[pivot], column)?.start > 0;
                }
                Guard::Zero(reg) => {
                    if let Some(value) = &values[reg] {
                        value.output_len(self.precision)?;
                        if value.coefficients.iter().any(|&x| x != 0) {
                            return Err(TraceError::RankChanged);
                        }
                        unknown_zero = true;
                    }
                }
            }
        }
        // A guarded O-term is not exact zero in a Laurent field. A pole,
        // including an inverse sliced away after pruning, could shift it
        // back into the output window. Relearn without pruning in that case.
        if self.laurent
            && unknown_zero
            && (dropped_pole || values.iter().flatten().any(|v| v.start < 0))
        {
            return Err(TraceError::InsufficientPrecision);
        }
        Ok(())
    }

    fn negated_output(&self, value: &Self::Slot) -> Result<Option<EpsilonSeries>, TraceError> {
        let Some(value) = value else { return Ok(None) };
        let len = value.output_len(self.precision)?;
        if value.coefficients[..len].iter().all(|&x| x == 0) {
            return Ok(None);
        }
        let mut result = EpsilonSeries {
            start: value.start,
            coefficients: value.coefficients[..len].to_vec(),
        };
        result.negate(self.field);
        Ok(Some(result))
    }
}

fn unit(value: &Option<EpsilonSeries>, column: usize) -> Result<&EpsilonSeries, TraceError> {
    value
        .as_ref()
        .filter(|x| x.coefficients.first().is_some_and(|&v| v != 0))
        .ok_or(TraceError::ZeroPivot { column })
}

impl EpsilonSeries {
    fn end(&self) -> Result<i64, TraceError> {
        let len = i64::try_from(self.coefficients.len()).map_err(|_| TraceError::Overflow)?;
        self.start.checked_add(len).ok_or(TraceError::Overflow)
    }

    fn output_len(&self, precision: i64) -> Result<usize, TraceError> {
        if self.end()? < precision {
            return Err(TraceError::InsufficientPrecision);
        }
        Ok(self.start.max(precision).abs_diff(self.start) as usize)
    }

    fn at(&self, exponent: i64) -> u64 {
        if exponent < self.start {
            0
        } else {
            self.coefficients[exponent.abs_diff(self.start) as usize]
        }
    }

    fn negate(&mut self, field: Zp64) {
        field.vec_mul_scalar_mod(&mut self.coefficients, field.neg(1));
    }
}

impl From<KernelError> for TraceError {
    fn from(error: KernelError) -> Self {
        match error {
            KernelError::Cancelled(reason) => Self::Cancelled(reason),
            KernelError::Allocation => Self::Overflow,
            _ => Self::InvalidInput,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SparseMatrixZp64, large_primes, series::TruncatedLaurentSeries};
    use std::time::Instant;

    fn matrix(f: Zp64, columns: usize, rows: &[TraceRow<u64>]) -> SparseMatrixZp64 {
        let entries = rows
            .iter()
            .enumerate()
            .flat_map(|(i, row)| row.iter().map(move |&(j, value)| (i, j, value)));
        SparseMatrixZp64::from_triplets(f, rows.len(), columns, entries).unwrap()
    }

    fn reference(
        f: Zp64,
        columns: usize,
        rows: &[TraceRow<u64>],
        targets: &[usize],
    ) -> Vec<TraceRow<u64>> {
        let reduced = matrix(f, columns, rows).try_rref().unwrap();
        let mut result = BTreeMap::new();
        for i in 0..rows.len() {
            let Some((&(pivot, _), tail)) = reduced.row(i).unwrap().split_first() else {
                continue;
            };
            result.insert(
                pivot,
                tail.iter()
                    .map(|&(j, x)| (j, f.neg(x)))
                    .collect::<TraceRow<_>>(),
            );
        }
        targets
            .iter()
            .map(|j| result.get(j).cloned().unwrap_or_else(|| vec![(*j, 1)]))
            .collect()
    }

    // Independent banded blocks sharing a small master basis. Reversed rows
    // exercise learned row exchanges; both elimination passes have fill-in.
    fn equations(n: usize, t: u64) -> Vec<TraceRow<u64>> {
        (0..n)
            .rev()
            .map(|i| {
                let mut row = vec![];
                if i % 16 != 0 {
                    row.push((i - 1, 1 + t));
                }
                row.push((i, 7 + 4 * t));
                if i % 16 != 15 {
                    row.push((i + 1, 2));
                }
                row.push((n + i % 4, i as u64 + t));
                row
            })
            .collect()
    }

    #[test]
    fn pruned_replay_matches_independent_sparse_rref_at_new_primes() {
        let fields = large_primes(5)
            .map(|p| Zp64::new(p).unwrap())
            .collect::<Vec<_>>();
        for n in [64, 256, 1024] {
            let targets = [0, n - 2, n + 3, 0];
            let trace =
                EliminationTrace::record(fields[0], n + 4, &equations(n, 1), &targets).unwrap();
            assert_eq!(trace.pivots(), (0..n).collect::<Vec<_>>());
            assert!(trace.operation_count() < trace.recorded_operation_count());
            for (i, &f) in fields.iter().enumerate().skip(1) {
                let rows = equations(n, 3 * i as u64);
                assert_eq!(
                    trace.replay(f, &rows).unwrap(),
                    reference(f, n + 4, &rows, &targets)
                );
            }
        }
    }

    #[test]
    fn rank_and_pivot_guards_survive_pruning() {
        let f = Zp64::new(101).unwrap();
        let rows = vec![
            vec![(0, 0), (1, 1)],
            vec![(0, 1), (2, 1)],
            vec![(0, 1), (2, 1)],
        ];
        let trace = EliminationTrace::record(f, usize::MAX, &rows, &[1, usize::MAX - 1]).unwrap();
        assert_eq!(trace.pivots(), &[0, 1]);
        let mut changed = rows.clone();
        changed[2][1].1 = 2;
        assert_eq!(trace.replay(f, &changed), Err(TraceError::RankChanged));
        changed[1].clear();
        assert_eq!(
            trace.replay(f, &changed),
            Err(TraceError::ZeroPivot { column: 0 })
        );
        changed[1].push((3, 3));
        assert_eq!(trace.replay(f, &changed), Err(TraceError::LayoutChanged));
        let mut changed = rows.clone();
        changed[0][0].1 = 3;
        assert_eq!(
            trace.replay(f, &changed).unwrap(),
            vec![vec![(2, 3)], vec![(usize::MAX - 1, 1)]]
        );
        changed[0][0].1 = 101;
        assert_eq!(trace.replay(f, &changed), Err(TraceError::InvalidInput));
        assert!(matches!(
            EliminationTrace::record(f, 2, &[vec![(0, 1), (0, 2)]], &[]),
            Err(TraceError::InvalidInput)
        ));
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let cancelled = symrs_core::with_cancellation(&token, || trace.replay(f, &rows));
        assert!(matches!(cancelled, Err(TraceError::Cancelled(_))));
    }

    #[test]
    fn a_seed_cancellation_does_not_remove_a_future_coefficient() {
        let f = Zp64::new(7).unwrap();
        let rows = vec![vec![(0, 1), (2, 1)], vec![(0, 2), (1, 1), (2, 2)]];
        let trace = EliminationTrace::record(f, 3, &rows, &[1]).unwrap();
        assert!(trace.replay(f, &rows).unwrap()[0].is_empty());
        let guarded = EliminationTrace::record_guarded(f, 3, &rows, &[1]).unwrap();
        assert_eq!(guarded.replay(f, &rows), trace.replay(f, &rows));
        let mut sparse = rows;
        sparse[1].pop();
        assert_eq!(trace.replay(f, &sparse).unwrap(), vec![vec![(2, 2)]]);
        assert_eq!(guarded.replay(f, &sparse), Err(TraceError::RankChanged));
    }

    #[test]
    fn random_rectangular_images_preserve_the_learned_profile_or_reject() {
        let mut seed = 109;
        for p in [2, 13, 65537] {
            let f = Zp64::new(p).unwrap();
            for n in [7, 17, 27] {
                let targets = (0..n).collect::<Vec<_>>();
                let mut generate = || {
                    (0..n - 2)
                        .map(|_| {
                            (0..n)
                                .map(|j| (j, ff_kernel::splitmix64(&mut seed) % p))
                                .collect::<TraceRow<_>>()
                        })
                        .collect::<Vec<_>>()
                };
                let rows = generate();
                let trace = EliminationTrace::record(f, n, &rows, &targets).unwrap();
                assert_eq!(
                    trace.replay(f, &rows).unwrap(),
                    reference(f, n, &rows, &targets)
                );
                for _ in 0..8 {
                    let rows = generate();
                    match trace.replay(f, &rows) {
                        Ok(result) => assert_eq!(result, reference(f, n, &rows, &targets)),
                        Err(TraceError::ZeroPivot { .. } | TraceError::RankChanged) => (),
                        Err(e) => panic!("unexpected trace error: {e}"),
                    }
                }
            }
        }
    }

    fn series(start: i64, data: &[u64], len: usize) -> EpsilonSeries {
        let mut coefficients = data.to_vec();
        coefficients.resize(len, 0);
        EpsilonSeries {
            start,
            coefficients,
        }
    }

    #[test]
    fn a_dropped_inverse_cannot_promote_a_laurent_remainder_to_exact_zero() {
        let f = Zp64::new(101).unwrap();
        let rows = vec![vec![(0, 1), (2, 1)], vec![(0, 1), (1, 1), (2, 1)]];
        let guarded = EliminationTrace::record_guarded(f, 3, &rows, &[1]).unwrap();
        let x = series(0, &[1], 4);
        let mut inputs = vec![
            vec![(0, x.clone()), (2, x.clone())],
            vec![(0, x.clone()), (1, x.clone()), (2, x)],
        ];
        assert_eq!(guarded.replay_taylor(f, &inputs, 4).unwrap(), [vec![]]);
        inputs[1][1].1.start = 1;
        // The unknown ε⁴ term in column 2 may appear at ε³ after division.
        assert_eq!(
            guarded.replay_laurent(f, &inputs, 4),
            Err(TraceError::InsufficientPrecision)
        );
    }

    #[test]
    fn laurent_poles_match_independent_series_division_and_require_guard_digits() {
        let f = Zp64::new(1_000_003).unwrap();
        let trace = EliminationTrace::record(f, 2, &[vec![(0, 3), (1, 2)]], &[0, 1]).unwrap();
        for n in [16, 128, 512] {
            let den = series(0, &[0, 0, 1, 5, 2], n + 5);
            let num = series(-1, &[1, 3], n + 3);
            let rows = vec![vec![(0, den.clone()), (1, num.clone())]];
            let replayed = trace.replay_laurent(f, &rows, n).unwrap();
            let expected = TruncatedLaurentSeries::new(-1, num.coefficients)
                .unwrap()
                .div(
                    &TruncatedLaurentSeries::new(0, den.coefficients).unwrap(),
                    &f,
                )
                .unwrap();
            assert_eq!(replayed[0][0].1.start, -3);
            assert_eq!(
                replayed[0][0].1.coefficients,
                expected
                    .coefficients()
                    .iter()
                    .map(|&x| f.neg(x))
                    .collect::<Vec<_>>()
            );
            assert_eq!(replayed[1], vec![(1, series(0, &[1], n))]);
            assert_eq!(
                trace.replay_laurent(f, &rows, n + 1),
                Err(TraceError::InsufficientPrecision)
            );
        }
        let rows = vec![vec![(0, series(0, &[0, 1], 8))]];
        assert_eq!(
            trace.replay_taylor(f, &rows, 8),
            Err(TraceError::ZeroPivot { column: 0 })
        );
        let overflow = vec![vec![(0, series(i64::MAX, &[1], 1))]];
        assert_eq!(
            trace.replay_laurent(f, &overflow, 1),
            Err(TraceError::Overflow)
        );
    }

    #[test]
    fn multistep_series_replay_matches_coefficientwise_sparse_solves() {
        // (A + εB) x + b = 0. Shift b by ε^-2 to test Laurent propagation
        // through subtraction as well as products and unit inverses.
        let f = Zp64::new(998244353).unwrap();
        for (n, order) in [(16, 8), (32, 24), (64, 48)] {
            let rows = (0..n)
                .map(|i| {
                    let mut row = vec![(i, 5), (n, 2 * i as u64 + 1)];
                    if i > 0 {
                        row.insert(0, (i - 1, 1));
                    }
                    if i + 1 < n {
                        row.insert(row.len() - 1, (i + 1, 1));
                    }
                    row
                })
                .collect::<Vec<_>>();
            let targets = (0..n).collect::<Vec<_>>();
            let trace = EliminationTrace::record(f, n + 1, &rows, &targets).unwrap();
            let mut inputs = rows
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    row.iter()
                        .map(|&(j, x)| (j, series(0, &[x, u64::from(i == j)], order)))
                        .collect::<TraceRow<_>>()
                })
                .collect::<Vec<_>>();
            let taylor = trace.replay_taylor(f, &inputs, order).unwrap();
            for row in &mut inputs {
                row.last_mut().unwrap().1.start = -2;
            }
            let laurent = trace.replay_laurent(f, &inputs, order - 2).unwrap();
            let a = matrix(
                f,
                n,
                &rows
                    .iter()
                    .map(|r| r[..r.len() - 1].to_vec())
                    .collect::<Vec<_>>(),
            );
            let mut rhs = rows
                .iter()
                .map(|row| f.neg(row.last().unwrap().1))
                .collect::<Vec<_>>();
            for k in 0..order {
                let solution = a.solve(&rhs).unwrap();
                for (i, &value) in solution.iter().enumerate() {
                    assert_eq!(taylor[i][0].1.at(k as i64), value);
                    assert_eq!(laurent[i][0].1.at(k as i64 - 2), value);
                    rhs[i] = f.neg(value);
                }
            }
        }
    }

    #[test]
    #[ignore = "manual replay timing against full sparse RREF"]
    fn trace_scaling_timings() {
        let f = Zp64::new(998244353).unwrap();
        for n in [64, 256, 1024, 4096] {
            let targets = [0, n - 1];
            let seed = equations(n, 1);
            let samples = (2..10).map(|t| equations(n, t)).collect::<Vec<_>>();
            let start = Instant::now();
            let trace = EliminationTrace::record(f, n + 4, &seed, &targets).unwrap();
            let record = start.elapsed();
            let start = Instant::now();
            let expected = samples
                .iter()
                .map(|rows| reference(f, n + 4, rows, &targets))
                .collect::<Vec<_>>();
            let solve = start.elapsed();
            let start = Instant::now();
            let actual = samples
                .iter()
                .map(|rows| trace.replay(f, rows).unwrap())
                .collect::<Vec<_>>();
            let replay = start.elapsed();
            assert_eq!(expected, actual);
            eprintln!(
                "trace rows={n} probes={} ops={}->{} record={record:?} rref={solve:?} replay={replay:?}",
                samples.len(),
                trace.recorded_operation_count(),
                trace.operation_count()
            );
        }
    }
}
