//! Exact tensor components in a coordinate basis.

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;
use symrs::{Expr, Symbol};

use crate::GeometryError;
use crate::chart::Chart;
use crate::scalar::{check_expression, is_zero, negate, normalize, partial};

const PARALLEL_COMPONENTS: usize = 1_024;

pub(crate) mod sealed {
    pub trait Sealed {}
}

/// The two metric tensors used for lowering and raising coordinate indices.
pub trait IndexMetric: sealed::Sealed {
    fn covariant_tensor(&self) -> Result<CoordinateTensor, GeometryError>;
    fn contravariant_tensor(&self) -> Result<CoordinateTensor, GeometryError>;
}

/// A dense coordinate tensor of variance (p, q). Upper slots precede lower
/// slots, and the final slot varies fastest in row-major component order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CoordinateTensor {
    chart: Chart,
    upper: usize,
    lower: usize,
    components: Vec<Expr>,
}

impl CoordinateTensor {
    pub fn from_components(
        chart: Chart,
        upper: usize,
        lower: usize,
        components: Vec<Expr>,
    ) -> Result<Self, GeometryError> {
        let (_, expected) = layout(chart.dimension(), upper, lower)?;
        if components.len() != expected {
            return Err(GeometryError::Shape {
                expected,
                actual: components.len(),
            });
        }
        let components = components
            .into_iter()
            .map(normalize)
            .collect::<Result<_, _>>()?;
        Ok(Self {
            chart,
            upper,
            lower,
            components,
        })
    }

    /// Builds all components by evaluating a function of the ordered slot indices.
    /// The callback may run concurrently on larger tensors.
    pub fn from_fn(
        chart: Chart,
        upper: usize,
        lower: usize,
        function: impl Fn(&[usize]) -> Expr + Sync,
    ) -> Result<Self, GeometryError> {
        Self::try_from_fn(chart, upper, lower, |indices| normalize(function(indices)))
    }

    pub fn vector(chart: Chart, components: Vec<Expr>) -> Result<Self, GeometryError> {
        Self::from_components(chart, 1, 0, components)
    }

    pub fn chart(&self) -> &Chart {
        &self.chart
    }

    pub fn variance(&self) -> (usize, usize) {
        (self.upper, self.lower)
    }

    pub fn component(&self, indices: &[usize]) -> Result<&Expr, GeometryError> {
        let expected = self.upper + self.lower;
        if indices.len() != expected {
            return Err(GeometryError::Rank {
                expected,
                actual: indices.len(),
            });
        }
        for &index in indices {
            self.chart.coordinate(index)?;
        }
        Ok(self.at(indices))
    }

    /// Tests whether every component has exact zero value on its domain.
    pub fn is_zero(&self) -> bool {
        self.components.iter().all(is_zero)
    }

    /// Trace two zero-based slots of opposite variance in either order.
    /// A complete contraction is a rank-zero tensor with component `[]`.
    pub fn contract(&self, slot_a: usize, slot_b: usize) -> Result<Self, GeometryError> {
        let (a, b) = (slot_a.min(slot_b), slot_a.max(slot_b));
        self.check_slot(b)?;
        if a == b {
            return Err(GeometryError::RepeatedSlot(a));
        }
        if a >= self.upper || b < self.upper {
            return Err(GeometryError::SlotVariance);
        }
        let mut free = self.strides()?;
        let diagonal = free.remove(b) + free.remove(a);
        Self::try_from_fn(
            self.chart.clone(),
            self.upper - 1,
            self.lower - 1,
            |indices| {
                let start: usize = indices.iter().zip(&free).map(|(i, s)| i * s).sum();
                let mut terms = Vec::new();
                for i in 0..self.chart.dimension() {
                    symrs::check_cancelled()?;
                    let value = &self.components[start + i * diagonal];
                    if !is_zero(value) || !value.domain_conditions().is_empty() {
                        terms.try_reserve(1)?;
                        terms.push(value.clone());
                    }
                }
                normalize(Expr::add(terms))
            },
        )
    }

    /// Contract distinct opposite-variance `(self_slot, other_slot)` pairs.
    /// Slots are zero-based in the original tensors. Within each variance, free
    /// slots of `self` precede those of `other`. No pairs gives the tensor product.
    pub fn contract_with(
        &self,
        other: &Self,
        pairs: &[(usize, usize)],
    ) -> Result<Self, GeometryError> {
        self.require_chart(other.chart())?;
        let mut left = self.strides()?;
        let mut right = other.strides()?;
        let mut summed = Vec::new();
        summed.try_reserve_exact(pairs.len())?;
        for &(a, b) in pairs {
            self.check_slot(a)?;
            other.check_slot(b)?;
            if (a < self.upper) == (b < other.upper) {
                return Err(GeometryError::SlotVariance);
            }
            summed.push((take_stride(&mut left, a)?, take_stride(&mut right, b)?));
        }

        let dim = self.chart.dimension();
        let upper = self
            .upper
            .checked_add(other.upper)
            .ok_or(GeometryError::SizeOverflow)?
            - pairs.len();
        let lower = self
            .lower
            .checked_add(other.lower)
            .ok_or(GeometryError::SizeOverflow)?
            - pairs.len();
        let (_, count) = layout(dim, upper, lower)?;
        let offsets = contracted_offsets(dim, &summed)?;

        // Treat each free tuple as a row (left) or column (right). The shared
        // key is the contracted tuple encoded in the caller's pair order.
        let left_lower =
            component_count(dim, left[self.upper..].iter().filter(|&&s| s != 0).count())?;
        let right_lower = component_count(
            dim,
            right[other.upper..].iter().filter(|&&s| s != 0).count(),
        )?;
        left.retain(|&s| s != 0);
        right.retain(|&s| s != 0);
        let mut components = zero_buffer(count)?;
        let index = ColumnIndex::build(other, &right, &offsets)?;
        let columns = index.zeros.len();
        fill_chunks(&mut components, columns, |start, chunk| {
            for (i, row) in chunk.chunks_mut(columns).enumerate() {
                let base = free_offset(start / columns + i, dim, &left);
                index.join_row(
                    offsets.iter().map(|&(a, _)| &self.components[base + a]),
                    row,
                )?;
            }
            Ok(())
        })?;

        Ok(Self {
            chart: self.chart.clone(),
            upper,
            lower,
            components: order_free_slots(components, columns, left_lower, right_lower)?,
        })
    }

    /// Raise a lower slot with the inverse metric, placing it last among upper slots.
    pub fn raise_index(
        &self,
        slot: usize,
        metric: &impl IndexMetric,
    ) -> Result<Self, GeometryError> {
        self.contract_with(&metric.contravariant_tensor()?, &[(slot, 0)])
    }

    /// Lower an upper slot with the metric, placing it first among lower slots.
    pub fn lower_index(
        &self,
        slot: usize,
        metric: &impl IndexMetric,
    ) -> Result<Self, GeometryError> {
        metric.covariant_tensor()?.contract_with(self, &[(0, slot)])
    }

    /// The coordinate Lie derivative along a contravariant vector field.
    pub fn lie_derivative(&self, vector: &Self) -> Result<Self, GeometryError> {
        vector.require_vector_on(&self.chart)?;
        let chart = &self.chart;
        let dim = chart.dimension();
        let jacobian = Self::try_from_fn(chart.clone(), 1, 1, |indices| {
            partial(vector.at(&indices[..1]), &chart.coordinates()[indices[1]])
        })?;
        Self::try_from_fn(chart.clone(), self.upper, self.lower, |indices| {
            let mut terms = Vec::new();
            for (axis, coordinate) in chart.coordinates().iter().enumerate() {
                let velocity = vector.at(&[axis]);
                if !is_zero(velocity) {
                    terms.push(Expr::mul([
                        velocity.clone(),
                        self.partial_at(indices, coordinate)?,
                    ]));
                }
            }
            let mut replaced = indices.to_vec();
            for (slot, &index) in indices.iter().enumerate() {
                for axis in 0..dim {
                    replaced[slot] = axis;
                    let upper = slot < self.upper;
                    let jac = if upper {
                        jacobian.at(&[index, axis])
                    } else {
                        jacobian.at(&[axis, index])
                    };
                    let term = Expr::mul([jac.clone(), self.at(&replaced).clone()]);
                    terms.push(if upper { negate(term) } else { term });
                }
                replaced[slot] = index;
            }
            normalize(Expr::add(terms))
        })
    }

    fn check_slot(&self, slot: usize) -> Result<(), GeometryError> {
        let rank = self.upper + self.lower;
        if slot >= rank {
            return Err(GeometryError::TensorSlot { slot, rank });
        }
        Ok(())
    }

    fn strides(&self) -> Result<Vec<usize>, GeometryError> {
        let rank = self.upper + self.lower;
        let mut strides = Vec::new();
        strides.try_reserve_exact(rank)?;
        let mut stride = self.components.len();
        for _ in 0..rank {
            stride /= self.chart.dimension();
            strides.push(stride);
        }
        Ok(strides)
    }

    pub(crate) fn try_from_fn(
        chart: Chart,
        upper: usize,
        lower: usize,
        function: impl Fn(&[usize]) -> Result<Expr, GeometryError> + Sync,
    ) -> Result<Self, GeometryError> {
        let (rank, count) = layout(chart.dimension(), upper, lower)?;
        let mut components = zero_buffer(count)?;
        let fill = |start: usize, chunk: &mut [Expr]| {
            let mut indices = index_buffer(rank)?;
            for (offset, value) in chunk.iter_mut().enumerate() {
                symrs::check_cancelled()?;
                unravel(start + offset, chart.dimension(), &mut indices);
                *value = function(&indices)?;
            }
            Ok::<_, GeometryError>(())
        };
        fill_chunks(&mut components, 1, fill)?;
        Ok(Self {
            chart,
            upper,
            lower,
            components,
        })
    }

    pub(crate) fn try_map_components(
        &self,
        f: impl Fn(&[usize], &Expr) -> Result<Expr, GeometryError> + Sync,
    ) -> Result<Self, GeometryError> {
        let (upper, lower) = self.variance();
        Self::try_from_fn(self.chart.clone(), upper, lower, |indices| {
            f(indices, self.at(indices))
        })
    }

    pub(crate) fn at(&self, indices: &[usize]) -> &Expr {
        let n = self.chart.dimension();
        &self.components[indices.iter().fold(0, |offset, &index| offset * n + index)]
    }

    pub(crate) fn partial_at(
        &self,
        indices: &[usize],
        coordinate: &Symbol,
    ) -> Result<Expr, GeometryError> {
        partial(self.at(indices), coordinate)
    }

    pub(crate) fn require_vector_on(&self, chart: &Chart) -> Result<(), GeometryError> {
        self.require_chart(chart)?;
        if self.variance() != (1, 0) {
            return Err(GeometryError::Variance {
                expected_upper: 1,
                expected_lower: 0,
                actual_upper: self.upper,
                actual_lower: self.lower,
            });
        }
        Ok(())
    }

    pub(crate) fn require_chart(&self, chart: &Chart) -> Result<(), GeometryError> {
        if &self.chart != chart {
            return Err(GeometryError::ChartMismatch);
        }
        Ok(())
    }
}

#[derive(Default)]
struct ColumnIndex<'a> {
    by_key: HashMap<usize, Vec<(usize, &'a Expr)>>,
    zeros: Vec<Expr>,
}

impl<'a> ColumnIndex<'a> {
    fn build(
        tensor: &'a CoordinateTensor,
        free: &[usize],
        offsets: &[(usize, usize)],
    ) -> Result<Self, GeometryError> {
        let mut index = Self::default();
        let columns = tensor.components.len() / offsets.len();
        index.zeros.try_reserve_exact(columns)?;
        for col in 0..columns {
            let base = free_offset(col, tensor.chart.dimension(), free);
            let values = offsets.iter().map(|&(_, b)| &tensor.components[base + b]);
            let zero = scan_fiber(values, |key, value| {
                index.by_key.try_reserve(1)?;
                let matches = index.by_key.entry(key).or_default();
                matches.try_reserve(1)?;
                matches.push((col, value));
                Ok(())
            })?;
            index.zeros.push(zero);
        }
        Ok(index)
    }

    fn join_row(
        &self,
        values: impl Iterator<Item = &'a Expr>,
        row: &mut [Expr],
    ) -> Result<(), GeometryError> {
        // Buffer just one row of products per worker, never the outer product.
        let mut sums = Vec::new();
        sums.try_reserve_exact(row.len())?;
        sums.resize_with(row.len(), Vec::new);
        let zero = scan_fiber(values, |key, left| {
            if let Some(matches) = self.by_key.get(&key) {
                for &(col, right) in matches {
                    symrs::check_cancelled()?;
                    sums[col].try_reserve(1)?;
                    sums[col].push(Expr::mul([left.clone(), right.clone()]));
                }
            }
            Ok(())
        })?;
        for ((value, terms), other) in row.iter_mut().zip(sums).zip(&self.zeros) {
            symrs::check_cancelled()?;
            *value = guarded_sum(terms, &zero, other)?;
        }
        Ok(())
    }
}

fn guarded_sum(terms: Vec<Expr>, row_zero: &Expr, col_zero: &Expr) -> Result<Expr, GeometryError> {
    let row = row_zero.domain_conditions();
    let col = col_zero.domain_conditions();
    if terms.is_empty() {
        if row.is_empty() {
            return Ok(col_zero.clone());
        }
        if col.is_empty() || row == col {
            return Ok(row_zero.clone());
        }
        return Ok(row_zero.with_conditions(col.iter().cloned()));
    }
    let sum = Expr::add(terms);
    if row.is_empty() && col.is_empty() {
        return normalize(sum);
    }
    normalize(sum.with_conditions(row.iter().chain(col).cloned()))
}

// Even 0 * x inherits the guards of x. Every dot product needs the union
// from its entire row and column, independent of which keys match.
fn scan_fiber<'a>(
    values: impl Iterator<Item = &'a Expr>,
    mut visit: impl FnMut(usize, &'a Expr) -> Result<(), GeometryError>,
) -> Result<Expr, GeometryError> {
    let mut guards = HashSet::new();
    for (key, value) in values.enumerate() {
        symrs::check_cancelled()?;
        if !is_zero(value) {
            visit(key, value)?;
        }
        let conditions = value.domain_conditions();
        guards.try_reserve(conditions.len())?;
        guards.extend(conditions);
    }
    Ok(Expr::integer(0).with_conditions(guards.into_iter().cloned()))
}

// Move right upper slots before left lower slots, preserving each group’s order.
fn order_free_slots(
    components: Vec<Expr>,
    columns: usize,
    left_lower: usize,
    right_lower: usize,
) -> Result<Vec<Expr>, GeometryError> {
    let right_upper = columns / right_lower;
    if left_lower == 1 || right_upper == 1 {
        return Ok(components);
    }
    let mut ordered = Vec::new();
    ordered.try_reserve_exact(components.len())?;
    for block in components.chunks_exact(left_lower * columns) {
        for upper in 0..right_upper {
            let start = upper * right_lower;
            for row in block.chunks_exact(columns) {
                symrs::check_cancelled()?;
                ordered.extend_from_slice(&row[start..start + right_lower]);
            }
        }
    }
    Ok(ordered)
}

fn free_offset(mut tuple: usize, dim: usize, strides: &[usize]) -> usize {
    let mut offset = 0;
    for &stride in strides.iter().rev() {
        offset += tuple % dim * stride;
        tuple /= dim;
    }
    offset
}

fn fill_chunks(
    components: &mut [Expr],
    row_size: usize,
    fill: impl Fn(usize, &mut [Expr]) -> Result<(), GeometryError> + Sync,
) -> Result<(), GeometryError> {
    if components.len() < PARALLEL_COMPONENTS {
        return fill(0, components);
    }
    let cancellation = symrs::ActiveCancellation::snapshot();
    let chunk_size = PARALLEL_COMPONENTS
        .div_ceil(rayon::current_num_threads())
        .next_multiple_of(row_size);
    let error = components
        .par_chunks_mut(chunk_size)
        .enumerate()
        .find_map_first(|(i, chunk)| cancellation.enter(|| fill(i * chunk_size, chunk)).err());
    error.map_or(Ok(()), Err)
}

fn take_stride(strides: &mut [usize], slot: usize) -> Result<usize, GeometryError> {
    match std::mem::take(&mut strides[slot]) {
        0 => Err(GeometryError::RepeatedSlot(slot)),
        stride => Ok(stride),
    }
}

fn contracted_offsets(
    dim: usize,
    strides: &[(usize, usize)],
) -> Result<Vec<(usize, usize)>, GeometryError> {
    let terms = component_count(dim, strides.len())?;
    let mut offsets = Vec::new();
    offsets.try_reserve_exact(terms)?;
    let mut indices = index_buffer(strides.len())?;
    for key in 0..terms {
        symrs::check_cancelled()?;
        unravel(key, dim, &mut indices);
        offsets.push(
            indices
                .iter()
                .zip(strides)
                .fold((0, 0), |(a, b), (&i, &(s, t))| (a + i * s, b + i * t)),
        );
    }
    Ok(offsets)
}

fn layout(dimension: usize, upper: usize, lower: usize) -> Result<(usize, usize), GeometryError> {
    let rank = upper
        .checked_add(lower)
        .ok_or(GeometryError::SizeOverflow)?;
    std::alloc::Layout::array::<usize>(rank).map_err(|_| GeometryError::SizeOverflow)?;
    let count = component_count(dimension, rank)?;
    Ok((rank, count))
}

fn component_count(dimension: usize, rank: usize) -> Result<usize, GeometryError> {
    if dimension == 1 {
        return Ok(1);
    }
    let power = u32::try_from(rank).map_err(|_| GeometryError::SizeOverflow)?;
    let count = dimension
        .checked_pow(power)
        .ok_or(GeometryError::SizeOverflow)?;
    std::alloc::Layout::array::<Expr>(count).map_err(|_| GeometryError::SizeOverflow)?;
    Ok(count)
}

pub(crate) fn zero_components(dimension: usize, rank: usize) -> Result<Vec<Expr>, GeometryError> {
    zero_buffer(component_count(dimension, rank)?)
}

fn zero_buffer(count: usize) -> Result<Vec<Expr>, GeometryError> {
    symrs::check_cancelled()?;
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(count)?;
    for start in (0..count).step_by(PARALLEL_COMPONENTS) {
        symrs::check_cancelled()?;
        buffer.resize((start + PARALLEL_COMPONENTS).min(count), Expr::integer(0));
    }
    Ok(buffer)
}

fn index_buffer(rank: usize) -> Result<Vec<usize>, GeometryError> {
    let mut indices = Vec::new();
    indices.try_reserve_exact(rank)?;
    indices.resize(rank, 0);
    Ok(indices)
}

fn unravel(mut offset: usize, dimension: usize, indices: &mut [usize]) {
    for index in indices.iter_mut().rev() {
        *index = offset % dimension;
        offset /= dimension;
    }
}

pub(crate) fn check_vector_values(dimension: usize, values: &[Expr]) -> Result<(), GeometryError> {
    if values.len() != dimension {
        return Err(GeometryError::Shape {
            expected: dimension,
            actual: values.len(),
        });
    }
    for value in values {
        check_expression(value)?;
    }
    Ok(())
}
