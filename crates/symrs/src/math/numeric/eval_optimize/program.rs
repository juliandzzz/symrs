//! Public SSA representation and positional binary64 evaluation.

use std::cell::RefCell;
use std::num::NonZeroUsize;

use rayon::prelude::*;

use crate::Symbol;

use super::kernel::Kernel;
use super::tuning::PointBlock;
use super::{CacheGeometry, OpCounts, OptOp, OptimizedEvaluationError};

const PARALLEL_BATCH_POINT_THRESHOLD: usize = 4_096;
const PARALLEL_BATCH_WORK_THRESHOLD: usize = 65_536;

thread_local! {
    static REGISTERS: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// A compiled SSA program optimized for repeated binary64 evaluation.
///
/// Batch and streamed evaluation preserve the scalar order of operations at
/// each point. Rust does not guarantee specific payload bits for NaNs produced
/// by floating-point arithmetic.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizedProgram {
    ssa: SsaProgram,
    kernel: Kernel,
}

// SSA is an inspectable compilation artifact independent of the runtime kernel.
#[derive(Clone, Debug, PartialEq)]
struct SsaProgram {
    variables: Vec<Symbol>,
    instructions: Vec<OptOp>,
    output: usize,
}

impl OptimizedProgram {
    /// Suggested maximum number of points in a streaming output chunk.
    /// Use [`Self::recommended_stream_chunk_size`] for a host-specific value.
    pub const DEFAULT_STREAM_CHUNK_SIZE: NonZeroUsize = NonZeroUsize::new(4_096).unwrap();

    pub(super) fn new(
        variables: Vec<Symbol>,
        instructions: Vec<OptOp>,
        output: usize,
        kernel: Kernel,
    ) -> Self {
        debug_assert!(kernel.scratch_slots() <= instructions.len());
        Self {
            ssa: SsaProgram {
                variables,
                instructions,
                output,
            },
            kernel,
        }
    }

    /// Returns the positional variables bound by this program.
    #[must_use]
    pub fn variables(&self) -> &[Symbol] {
        &self.ssa.variables
    }

    /// Returns the number of flat SSA instructions.
    #[must_use]
    pub fn instruction_count(&self) -> usize {
        self.ssa.instructions.len()
    }

    /// Returns primitive operation counts for this program.
    #[must_use]
    pub fn op_counts(&self) -> OpCounts {
        OpCounts::of(&self.ssa.instructions)
    }

    /// Returns the output register index in the public SSA representation.
    #[must_use]
    pub fn output_register(&self) -> usize {
        self.ssa.output
    }

    /// Returns the flat instruction list for deterministic code emission.
    #[must_use]
    pub fn instructions(&self) -> &[OptOp] {
        &self.ssa.instructions
    }

    /// Returns the number of live scratch slots allocated per evaluation worker.
    /// A block stores one binary64 value per point in each slot.
    #[must_use]
    pub fn scratch_slots(&self) -> usize {
        self.kernel.scratch_slots()
    }

    #[cfg(test)]
    pub(super) fn partition_shape(&self) -> Option<(usize, usize, bool)> {
        self.kernel.partition_shape()
    }

    /// Recommends a streaming chunk size for the host caches and current Rayon pool.
    #[must_use]
    pub fn recommended_stream_chunk_size(&self) -> NonZeroUsize {
        self.recommended_stream_chunk_size_for(
            CacheGeometry::detect(),
            rayon::current_num_threads(),
        )
    }

    /// Recommends between 1 and 65,536 points per chunk, budgeting half of L2 per
    /// worker for live block scratch and packed inputs and outputs.
    /// The recommendation uses one worker below the parallel batch threshold
    /// (except for partitioned expressions). A zero thread count is treated as
    /// one. Even if one point exceeds the cache budget, the result is nonzero.
    #[must_use]
    pub fn recommended_stream_chunk_size_for(
        &self,
        geometry: CacheGeometry,
        threads: usize,
    ) -> NonZeroUsize {
        geometry.stream_points(
            self.variables().len(),
            self.scratch_slots(),
            threads,
            self.parallel_threshold(),
        )
    }

    /// Returns the preferred point-block width for the host L1 data cache.
    #[must_use]
    pub fn recommended_point_block_width(&self) -> usize {
        self.recommended_point_block_width_for(CacheGeometry::detect())
    }

    /// Returns the largest of 16, 8 and 4 points whose block scratch fits in half
    /// of the supplied L1 data cache, or one point if no block fits.
    #[must_use]
    pub fn recommended_point_block_width_for(&self, geometry: CacheGeometry) -> usize {
        geometry.point_block(self.scratch_slots()) as usize
    }

    /// Evaluates one point given positional values in variable order.
    ///
    /// Large sums and products can evaluate their operands in the current Rayon
    /// pool. The fold retains the serial order regardless of the pool size.
    ///
    /// # Errors
    /// Returns [`OptimizedEvaluationError::ArityMismatch`] when `values` does not
    /// contain exactly one value per program variable.
    pub fn eval_point_f64(&self, values: &[f64]) -> Result<f64, OptimizedEvaluationError> {
        if values.len() != self.ssa.variables.len() {
            return Err(OptimizedEvaluationError::ArityMismatch {
                expected: self.ssa.variables.len(),
                actual: values.len(),
            });
        }
        Ok(self.eval_single(|index| values[index]))
    }

    /// Evaluates a column-major batch and returns outputs in point order.
    ///
    /// Sufficiently large batches are evaluated across the current Rayon pool.
    ///
    /// `columns[i]` holds the values of variable `i` for every point. A program
    /// with no variables is treated as a single constant point.
    ///
    /// # Errors
    /// Returns [`OptimizedEvaluationError`] for an inconsistent column count or
    /// ragged columns.
    pub fn eval_batch_columns_f64(
        &self,
        columns: &[&[f64]],
    ) -> Result<Vec<f64>, OptimizedEvaluationError> {
        let points = self.column_count(columns)?;
        Ok(self.eval_points(points, |point, index| columns[index][point]))
    }

    /// Evaluates a row-major batch and returns outputs in row order.
    ///
    /// Each row occupies `stride` consecutive entries; its first
    /// `variables().len()` entries are the positional values.
    ///
    /// Sufficiently large batches are evaluated across the current Rayon pool.
    ///
    /// # Errors
    /// Returns [`OptimizedEvaluationError`] when the stride cannot hold one row
    /// or the buffer length is not a multiple of the stride.
    pub fn eval_batch_rows_f64(
        &self,
        rows: &[f64],
        stride: usize,
    ) -> Result<Vec<f64>, OptimizedEvaluationError> {
        let points = self.row_count(rows, stride)?;
        Ok(self.eval_points(points, |point, index| rows[point * stride + index]))
    }

    /// Evaluates column-major input, passing ordered chunks of at most `chunk_size`
    /// outputs to `emit`. The borrowed output buffer is reused between calls.
    ///
    /// The input layout and values match [`Self::eval_batch_columns_f64`]. For
    /// streamed input, call this method on each input block as it arrives.
    ///
    /// # Errors
    /// Returns the same layout errors as [`Self::eval_batch_columns_f64`], before
    /// invoking `emit`.
    pub fn eval_stream_columns_f64(
        &self,
        columns: &[&[f64]],
        chunk_size: NonZeroUsize,
        emit: impl FnMut(&[f64]),
    ) -> Result<(), OptimizedEvaluationError> {
        let points = self.column_count(columns)?;
        self.stream_points(
            points,
            chunk_size,
            |point, index| columns[index][point],
            emit,
        );
        Ok(())
    }

    /// Evaluates a flat row-major buffer, passing ordered chunks of at most
    /// `chunk_size` outputs to `emit`. The borrowed buffer is reused between calls.
    ///
    /// The input layout and values match [`Self::eval_batch_rows_f64`]. For
    /// streamed input, call this method on each input block as it arrives.
    ///
    /// # Errors
    /// Returns the same layout errors as [`Self::eval_batch_rows_f64`], before
    /// invoking `emit`.
    pub fn eval_stream_rows_f64(
        &self,
        rows: &[f64],
        stride: usize,
        chunk_size: NonZeroUsize,
        emit: impl FnMut(&[f64]),
    ) -> Result<(), OptimizedEvaluationError> {
        let points = self.row_count(rows, stride)?;
        self.stream_points(
            points,
            chunk_size,
            |point, index| rows[point * stride + index],
            emit,
        );
        Ok(())
    }

    fn column_count(&self, columns: &[&[f64]]) -> Result<usize, OptimizedEvaluationError> {
        if columns.len() != self.ssa.variables.len() {
            return Err(OptimizedEvaluationError::ColumnCountMismatch {
                expected: self.ssa.variables.len(),
                actual: columns.len(),
            });
        }
        let points = columns.first().map_or(1, |column| column.len());
        if columns.iter().any(|column| column.len() != points) {
            return Err(OptimizedEvaluationError::RaggedColumns);
        }
        Ok(points)
    }

    fn row_count(&self, rows: &[f64], stride: usize) -> Result<usize, OptimizedEvaluationError> {
        if stride < self.ssa.variables.len().max(1) {
            return Err(OptimizedEvaluationError::InvalidStride {
                stride,
                variables: self.ssa.variables.len(),
            });
        }
        if !rows.len().is_multiple_of(stride) {
            return Err(OptimizedEvaluationError::InvalidRowBuffer {
                length: rows.len(),
                stride,
            });
        }
        Ok(rows.len() / stride)
    }

    fn eval_single(&self, read: impl Fn(usize) -> f64 + Sync) -> f64 {
        REGISTERS.with(|scratch| {
            let mut registers = scratch.borrow_mut();
            registers.resize(self.scratch_slots(), 0.0);
            self.kernel
                .eval_point(registers.as_chunks_mut::<1>().0, read)
        })
    }

    fn eval_points(&self, points: usize, read: impl Fn(usize, usize) -> f64 + Sync) -> Vec<f64> {
        let mut results = vec![0.0; points];
        let block = CacheGeometry::detect().point_block(self.scratch_slots());
        self.eval_points_into(&mut results, block, &read);
        results
    }

    fn stream_points(
        &self,
        points: usize,
        chunk_size: NonZeroUsize,
        read: impl Fn(usize, usize) -> f64 + Sync,
        mut emit: impl FnMut(&[f64]),
    ) {
        let chunk_size = chunk_size.get();
        let mut buffer = vec![0.0; points.min(chunk_size)];
        let block = CacheGeometry::detect().point_block(self.scratch_slots());
        for start in (0..points).step_by(chunk_size) {
            let chunk = &mut buffer[..(points - start).min(chunk_size)];
            self.eval_points_into(chunk, block, &|point, index| read(start + point, index));
            emit(chunk);
        }
    }

    pub(super) fn eval_points_into(
        &self,
        results: &mut [f64],
        block: PointBlock,
        read: &(impl Fn(usize, usize) -> f64 + Sync),
    ) {
        match results {
            [] => return,
            [result] => {
                *result = self.eval_single(|index| read(0, index));
                return;
            }
            _ => {}
        }
        let evaluate = |block, start, results: &mut [f64]| match block {
            PointBlock::Sixteen => self.eval_span::<16>(start, results, read),
            PointBlock::Eight => self.eval_span::<8>(start, results, read),
            PointBlock::Four => self.eval_span::<4>(start, results, read),
            PointBlock::Scalar => self.eval_span::<1>(start, results, read),
        };
        if results.len() >= self.parallel_threshold() {
            let threads = rayon::current_num_threads().min(results.len());
            if threads > 1 {
                let block = block.limited_to(results.len() / threads);
                let width = block as usize;
                let chunk_size = results.len().div_ceil(width).div_ceil(threads) * width;
                results
                    .par_chunks_mut(chunk_size)
                    .enumerate()
                    .for_each(|(chunk, results)| evaluate(block, chunk * chunk_size, results));
                return;
            }
        }
        evaluate(block, 0, results);
    }

    fn parallel_threshold(&self) -> usize {
        PARALLEL_BATCH_POINT_THRESHOLD.min(
            PARALLEL_BATCH_WORK_THRESHOLD
                .div_ceil(self.instruction_count())
                .max(2),
        )
    }

    fn eval_span<const B: usize>(
        &self,
        mut point: usize,
        results: &mut [f64],
        read: &impl Fn(usize, usize) -> f64,
    ) {
        REGISTERS.with(|scratch| {
            let mut registers = scratch.borrow_mut();
            let slots = self.scratch_slots();
            let (blocks, tail) = results.as_chunks_mut::<B>();
            registers.resize(slots * if blocks.is_empty() { 1 } else { B }, 0.0);
            if !blocks.is_empty() {
                let registers = registers.as_chunks_mut::<B>().0;
                for result in blocks {
                    *result = self.kernel.eval_block(registers, |index| {
                        std::array::from_fn(|lane| read(point + lane, index))
                    });
                    point += B;
                }
            }
            if !tail.is_empty() {
                let registers = registers[..slots].as_chunks_mut::<1>().0;
                for result in tail {
                    *result = self.kernel.eval(registers, |index| read(point, index));
                    point += 1;
                }
            }
        });
    }
}
