//! Public SSA representation and positional binary64 evaluation.

use std::cell::Cell;
use std::num::NonZeroUsize;

use rayon::prelude::*;

use crate::Symbol;

use super::kernel::{Kernel, MultiKernel};
use super::tuning::PointBlock;
use super::{CacheGeometry, OpCounts, OptOp, OptimizedEvaluationError};

const MIN_PARALLEL_POINTS: usize = 16;
const PARALLEL_BATCH_WORK_THRESHOLD: usize = 128 * 1_024;

thread_local! {
    static REGISTERS: Cell<Vec<f64>> = const { Cell::new(Vec::new()) };
}

// Rayon may run another evaluation on this worker while we await a join.
// Keep the active buffer off TLS and leave an empty one for reentry.
fn with_registers<T>(run: impl FnOnce(&mut Vec<f64>) -> T) -> T {
    REGISTERS.with(|scratch| {
        let mut registers = scratch.take();
        let result = run(&mut registers);
        scratch.set(registers);
        result
    })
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
    /// This excludes the input prefix. A block stores one value per point in each slot.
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

    /// Recommends between 1 and 65,536 points per chunk. Each worker budgets
    /// half of L2 for block scratch and packed inputs and outputs, reserving
    /// at least a quarter of L2 for I/O when scratch spills.
    /// Below the parallel batch threshold, or with zero threads, the
    /// recommendation uses one worker.
    #[must_use]
    pub fn recommended_stream_chunk_size_for(
        &self,
        geometry: CacheGeometry,
        threads: usize,
    ) -> NonZeroUsize {
        geometry.stream_points(
            self.variables().len() + 1,
            self.point_block(geometry),
            self.kernel.register_count(),
            threads,
            self.parallel_threshold(),
        )
    }

    /// Returns the preferred point-block width for the host caches.
    #[must_use]
    pub fn recommended_point_block_width(&self) -> usize {
        self.recommended_point_block_width_for(CacheGeometry::detect())
    }

    /// Selects 16, 8, 4 or 1 points. Small programs target half of L1d.
    /// Long programs amortize dispatch over at least eight points when possible,
    /// limiting packed registers (including inputs) to 1 MiB per worker.
    #[must_use]
    pub fn recommended_point_block_width_for(&self, geometry: CacheGeometry) -> usize {
        self.point_block(geometry) as usize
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
        let points = column_count(self.variables().len(), columns)?;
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
        let points = column_count(self.variables().len(), columns)?;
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
        with_registers(|registers| {
            registers.resize(self.kernel.register_count(), 0.0);
            self.kernel
                .eval_point(registers.as_chunks_mut::<1>().0, read)
        })
    }

    fn eval_points(&self, points: usize, read: impl Fn(usize, usize) -> f64 + Sync) -> Vec<f64> {
        let mut results = vec![0.0; points];
        let block = self.point_block(CacheGeometry::detect());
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
        let block = self.point_block(CacheGeometry::detect());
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
        let points = results.len();
        let (block, chunk_size) = batch_layout(points, block, self.parallel_threshold());
        if chunk_size >= points {
            evaluate(block, 0, results);
            return;
        }
        results
            .par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(chunk, results)| evaluate(block, chunk * chunk_size, results));
    }

    fn point_block(&self, geometry: CacheGeometry) -> PointBlock {
        geometry.point_block(
            self.scratch_slots(),
            self.kernel.register_count(),
            self.kernel.work_per_point(),
        )
    }

    fn parallel_threshold(&self) -> usize {
        parallel_threshold(self.kernel.work_per_point())
    }

    fn eval_span<const B: usize>(
        &self,
        mut point: usize,
        results: &mut [f64],
        read: &impl Fn(usize, usize) -> f64,
    ) {
        with_registers(|registers| {
            registers.resize(self.kernel.register_count() * B, 0.0);
            let registers = registers.as_chunks_mut::<B>().0;
            let (blocks, tail) = results.as_chunks_mut::<B>();
            for result in blocks {
                *result = self.kernel.eval_block(registers, |index| {
                    std::array::from_fn(|lane| read(point + lane, index))
                });
                point += B;
            }
            // A partial block still needs just one instruction pass. Duplicate
            // a valid lane after loading, never read beyond a chunk boundary.
            if !tail.is_empty() {
                let values = self.kernel.eval_block(registers, |index| {
                    let mut lanes = [read(point, index); B];
                    for (offset, lane) in lanes[1..tail.len()].iter_mut().enumerate() {
                        *lane = read(point + 1 + offset, index);
                    }
                    lanes
                });
                tail.copy_from_slice(&values[..tail.len()]);
            }
        });
    }
}

/// A shared register schedule for ordered, possibly repeated, binary64 outputs.
/// All input and output lengths are checked before evaluation writes any result.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizedMultiProgram {
    variables: Vec<Symbol>,
    instruction_count: usize,
    op_counts: OpCounts,
    kernel: MultiKernel,
}

impl OptimizedMultiProgram {
    pub(super) fn new(variables: Vec<Symbol>, instructions: &[OptOp], kernel: MultiKernel) -> Self {
        Self {
            variables,
            instruction_count: instructions.len(),
            op_counts: OpCounts::of(instructions),
            kernel,
        }
    }

    /// Positional input variables in the declared order, including unused variables.
    #[must_use]
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// Number of outputs, including duplicate roots.
    #[must_use]
    pub fn output_count(&self) -> usize {
        self.kernel.output_count()
    }

    /// Number of shared SSA instructions before register allocation.
    #[must_use]
    pub fn instruction_count(&self) -> usize {
        self.instruction_count
    }

    /// Counts operations only once for every shared computation.
    #[must_use]
    pub fn op_counts(&self) -> OpCounts {
        self.op_counts
    }

    /// Live slots per worker, excluding the dense prefix of used inputs.
    #[must_use]
    pub fn scratch_slots(&self) -> usize {
        self.kernel.scratch_slots()
    }

    /// Cache-sized streaming window accounting for every input and output.
    #[must_use]
    pub fn recommended_stream_chunk_size(&self) -> NonZeroUsize {
        let geometry = CacheGeometry::detect();
        geometry.stream_points(
            (self.variables.len() + self.output_count()).max(1),
            self.point_block(geometry),
            self.kernel.register_count(),
            rayon::current_num_threads(),
            parallel_threshold(self.kernel.work_per_point()),
        )
    }

    /// Preferred packed point width for this register schedule.
    #[must_use]
    pub fn recommended_point_block_width(&self) -> usize {
        self.point_block(CacheGeometry::detect()) as usize
    }

    /// Writes each expression value for one point, in expression order.
    ///
    /// # Errors
    /// Returns an error for an incorrect number of inputs or outputs.
    pub fn eval_point_f64(
        &self,
        values: &[f64],
        out: &mut [f64],
    ) -> Result<(), OptimizedEvaluationError> {
        if values.len() != self.variables.len() {
            return Err(OptimizedEvaluationError::ArityMismatch {
                expected: self.variables.len(),
                actual: values.len(),
            });
        }
        self.check_output_count(out.len())?;
        self.eval_span::<1>(
            1,
            |_, index| values[index],
            |_, index, block| out[index] = block[0],
        );
        Ok(())
    }

    /// Writes one output column per expression. With no variables there is one point.
    ///
    /// # Errors
    /// Returns an error if column counts or lengths disagree.
    pub fn eval_batch_columns_f64(
        &self,
        columns: &[&[f64]],
        outputs: &mut [&mut [f64]],
    ) -> Result<(), OptimizedEvaluationError> {
        let points = column_count(self.variables.len(), columns)?;
        self.check_output_count(outputs.len())?;
        if outputs.iter().any(|column| column.len() != points) {
            return Err(OptimizedEvaluationError::RaggedColumns);
        }
        if points == 0 || outputs.is_empty() {
            return Ok(());
        }
        let (block, chunk) = self.layout(points);
        let evaluate = |start: usize, out: &mut [&mut [f64]]| {
            self.eval_chunk(
                out[0].len(),
                block,
                |point, index| columns[index][start + point],
                |point, index, values| {
                    out[index][point..point + values.len()].copy_from_slice(values);
                },
            );
        };
        if chunk >= points {
            evaluate(0, outputs);
        } else {
            let mut chunks: Vec<_> = (0..points.div_ceil(chunk))
                .map(|_| Vec::with_capacity(outputs.len()))
                .collect();
            for column in outputs {
                for (target, slice) in chunks.iter_mut().zip(column.chunks_mut(chunk)) {
                    target.push(slice);
                }
            }
            chunks
                .into_par_iter()
                .enumerate()
                .for_each(|(i, mut out)| evaluate(i * chunk, &mut out));
        }
        Ok(())
    }

    /// Evaluates `num_points` tightly packed input rows. Output row `i` contains
    /// the expression values for point `i`, in expression order.
    ///
    /// # Errors
    /// Returns an error unless both buffers have exactly the declared row count and width.
    pub fn eval_batch_rows_f64(
        &self,
        rows: &[f64],
        num_points: usize,
        outputs: &mut [f64],
    ) -> Result<(), OptimizedEvaluationError> {
        let width = self.variables.len();
        let count = self.output_count();
        for (buffer, length, stride) in [
            ("input", rows.len(), width),
            ("output", outputs.len(), count),
        ] {
            if num_points.checked_mul(stride) != Some(length) {
                return Err(OptimizedEvaluationError::RowShapeMismatch {
                    buffer,
                    length,
                    points: num_points,
                    stride,
                });
            }
        }
        if outputs.is_empty() {
            return Ok(());
        }
        let (block, chunk) = self.layout(num_points);
        let evaluate = |start: usize, out: &mut [f64]| {
            self.eval_chunk(
                out.len() / count,
                block,
                |point, index| rows[(start + point) * width + index],
                |point, index, values| {
                    for (lane, &value) in values.iter().enumerate() {
                        out[(point + lane) * count + index] = value;
                    }
                },
            );
        };
        if chunk >= num_points {
            evaluate(0, outputs);
        } else {
            outputs
                .par_chunks_mut(chunk * count)
                .enumerate()
                .for_each(|(i, out)| evaluate(i * chunk, out));
        }
        Ok(())
    }

    fn check_output_count(&self, actual: usize) -> Result<(), OptimizedEvaluationError> {
        if actual != self.output_count() {
            return Err(OptimizedEvaluationError::OutputCountMismatch {
                expected: self.output_count(),
                actual,
            });
        }
        Ok(())
    }

    fn point_block(&self, geometry: CacheGeometry) -> PointBlock {
        geometry.point_block(
            self.scratch_slots(),
            self.kernel.register_count(),
            self.kernel.work_per_point(),
        )
    }

    fn layout(&self, points: usize) -> (PointBlock, usize) {
        batch_layout(
            points,
            self.point_block(CacheGeometry::detect()),
            parallel_threshold(self.kernel.work_per_point()),
        )
    }

    fn eval_chunk(
        &self,
        points: usize,
        block: PointBlock,
        read: impl Fn(usize, usize) -> f64,
        emit: impl FnMut(usize, usize, &[f64]),
    ) {
        match block {
            PointBlock::Sixteen => self.eval_span::<16>(points, read, emit),
            PointBlock::Eight => self.eval_span::<8>(points, read, emit),
            PointBlock::Four => self.eval_span::<4>(points, read, emit),
            PointBlock::Scalar => self.eval_span::<1>(points, read, emit),
        }
    }

    fn eval_span<const B: usize>(
        &self,
        points: usize,
        read: impl Fn(usize, usize) -> f64,
        mut emit: impl FnMut(usize, usize, &[f64]),
    ) {
        with_registers(|registers| {
            registers.resize(self.kernel.register_count() * B, 0.0);
            let registers = registers.as_chunks_mut::<B>().0;
            for point in (0..points).step_by(B) {
                let lanes = (points - point).min(B);
                self.kernel.eval_block(
                    registers,
                    |index| std::array::from_fn(|lane| read(point + lane.min(lanes - 1), index)),
                    |index, values| emit(point, index, &values[..lanes]),
                );
            }
        });
    }
}

// Keep at least two blocks, but do not shrink to scalar just to occupy every worker.
fn batch_layout(points: usize, block: PointBlock, threshold: usize) -> (PointBlock, usize) {
    let threads = if points >= threshold {
        rayon::current_num_threads()
    } else {
        1
    };
    if threads <= 1 {
        return (block.limited_to(points), points);
    }
    let block = block.limited_to(points / 2);
    let chunk = points
        .div_ceil(4 * threads)
        .next_multiple_of(block as usize);
    (block, chunk)
}

fn parallel_threshold(work: usize) -> usize {
    PARALLEL_BATCH_WORK_THRESHOLD
        .div_ceil(work.max(1))
        .max(MIN_PARALLEL_POINTS)
}

fn column_count(variables: usize, columns: &[&[f64]]) -> Result<usize, OptimizedEvaluationError> {
    if columns.len() != variables {
        return Err(OptimizedEvaluationError::ColumnCountMismatch {
            expected: variables,
            actual: columns.len(),
        });
    }
    let points = columns.first().map_or(1, |column| column.len());
    if columns.iter().any(|column| column.len() != points) {
        return Err(OptimizedEvaluationError::RaggedColumns);
    }
    Ok(points)
}

#[cfg(test)]
mod tests {
    use super::super::{linearizer, optimize_for_evaluation};
    use super::*;
    use crate::Expr;

    #[test]
    fn scratch_is_reentrant_while_a_point_is_being_evaluated() {
        let x = Expr::symbol("x");
        let program = optimize_for_evaluation(&Expr::pow(x, 2).unwrap()).unwrap();
        let value = program.eval_single(|_| program.eval_point_f64(&[3.0]).unwrap());
        assert_eq!(value, 81.0);
        assert_eq!(program.eval_point_f64(&[2.0]).unwrap(), 4.0);
    }

    #[test]
    fn large_live_set_preserves_scalar_bits_in_batches_and_streams() {
        let program = power_sum(4_096);
        assert!(program.scratch_slots() >= 4_000);
        let width = program.recommended_point_block_width_for(CacheGeometry::DEFAULT);
        assert!(width >= 8);
        let chunk = program.recommended_stream_chunk_size_for(CacheGeometry::DEFAULT, 4);
        assert!(chunk.get() >= width && chunk.get().is_multiple_of(width));

        let x: [f64; 51] = std::array::from_fn(|i| (i as f64 - 25.0) / 25.0);
        let rows = x.map(|value| [value, f64::NAN]);
        let scalar = x.map(|value| program.eval_point_f64(&[value]).unwrap().to_bits());
        let batch = program.eval_batch_rows_f64(rows.as_flattened(), 2).unwrap();
        assert_eq!(bits(&batch), scalar);
        let batch = program.eval_batch_columns_f64(&[&x]).unwrap();
        assert_eq!(bits(&batch), scalar);

        let chunk = NonZeroUsize::new(23).unwrap();
        let mut streamed = Vec::new();
        program
            .eval_stream_rows_f64(rows.as_flattened(), 2, chunk, |values| {
                streamed.extend_from_slice(values);
            })
            .unwrap();
        assert_eq!(bits(&streamed), scalar);
        streamed.clear();
        program
            .eval_stream_columns_f64(&[&x], chunk, |values| streamed.extend_from_slice(values))
            .unwrap();
        assert_eq!(bits(&streamed), scalar);
    }

    #[test]
    fn thousand_point_heavy_batch_matches_one_worker() {
        let program = power_sum(4_096);
        assert_eq!(program.parallel_threshold(), MIN_PARALLEL_POINTS);
        assert!(power_sum(2).parallel_threshold() > 4_096);
        let rows: Vec<_> = (0..1_000).map(|i| 0.999 + f64::from(i) * 1.0e-6).collect();
        let evaluate = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| program.eval_batch_rows_f64(&rows, 1).unwrap())
        };
        assert_eq!(bits(&evaluate(4)), bits(&evaluate(1)));
    }

    fn power_sum(terms: usize) -> OptimizedProgram {
        // The descending sum needs every power live until the last multiplication.
        let mut ops = vec![OptOp::Variable(0)];
        ops.extend((0..terms).map(|base| OptOp::Multiply(vec![base, 0])));
        let output = ops.len();
        ops.push(OptOp::Add((1..output).rev().collect()));
        let kernel = linearizer::compile(&ops, output).unwrap();
        OptimizedProgram::new(vec![Symbol::new("x")], ops, output, kernel)
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|x| x.to_bits()).collect()
    }
}
