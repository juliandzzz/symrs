//! Orbit bases of linear maps between tensor powers of the permutation representation.

use std::collections::HashSet;

use num_bigint::BigUint;
use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

/// A set partition in restricted-growth notation: the first block is 0,
/// and each new block is numbered in order of its first appearance.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SetPartition {
    labels: Vec<usize>,
    blocks: usize,
}

/// Maron orbit basis for linear maps from rank `input_rank` to rank
/// `output_rank` tensors on `nodes` labels, with the same permutation acting
/// on every index. The maps have no feature channels or affine bias.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PermutationBasis {
    nodes: usize,
    input_rank: usize,
    output_rank: usize,
}

/// A 0/1 basis tensor indicating exactly one equality orbit of the combined
/// indices. Distinct blocks must take distinct vertex labels.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PartitionTensor {
    basis: PermutationBasis,
    partition: SetPartition,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum PartitionError {
    #[error(transparent)]
    Cancelled(#[from] symrs::Cancelled),
    #[error("combined tensor rank does not fit usize")]
    RankOverflow,
    #[error("partition label {label} at position {position} exceeds the next block {next}")]
    InvalidLabel {
        position: usize,
        label: usize,
        next: usize,
    },
    #[error("partition has order {actual}, but the combined rank is {expected}")]
    PartitionOrder { expected: usize, actual: usize },
    #[error("{blocks} distinct blocks cannot be realized on {nodes} vertices")]
    TooManyBlocks { nodes: usize, blocks: usize },
    #[error("{side} index has length {actual}, expected rank {expected}")]
    IndexRank {
        side: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("vertex {vertex} is outside 0..{nodes}")]
    VertexRange { vertex: usize, nodes: usize },
    #[error("the number of tensor entries does not fit usize")]
    TensorSizeOverflow,
    #[error("flat input has length {actual}, expected {expected}")]
    InputLength { expected: usize, actual: usize },
    #[error("flat input entry {index} has a zero denominator")]
    InvalidRational { index: usize },
    #[error("cannot reserve a flat output with {entries} rational entries")]
    OutputCapacity { entries: usize },
}

impl SetPartition {
    pub fn new(labels: Vec<usize>) -> Result<Self, PartitionError> {
        let mut blocks = 0;
        for (position, &label) in labels.iter().enumerate() {
            if label > blocks {
                return Err(PartitionError::InvalidLabel {
                    position,
                    label,
                    next: blocks,
                });
            }
            blocks = blocks.max(label + 1);
        }
        Ok(Self { labels, blocks })
    }

    pub fn labels(&self) -> &[usize] {
        &self.labels
    }

    fn advance(&mut self, max_blocks: usize) -> bool {
        let mut opened = 0;
        let mut pivot = None;
        for (i, &label) in self.labels.iter().enumerate() {
            if label < opened && label + 1 < max_blocks {
                pivot = Some((i, opened));
            }
            opened = opened.max(label + 1);
        }
        let Some((i, opened)) = pivot else {
            return false;
        };
        self.labels[i] += 1;
        self.labels[i + 1..].fill(0);
        self.blocks = opened.max(self.labels[i] + 1);
        true
    }
}

impl PermutationBasis {
    pub fn new(
        nodes: usize,
        input_rank: usize,
        output_rank: usize,
    ) -> Result<Self, PartitionError> {
        input_rank
            .checked_add(output_rank)
            .ok_or(PartitionError::RankOverflow)?;
        Ok(Self {
            nodes,
            input_rank,
            output_rank,
        })
    }

    /// The sum of Stirling numbers of the second kind through `nodes`
    /// blocks, equal to the full Bell number when `nodes` is at least the
    /// combined rank. For zero vertices only the scalar-to-scalar basis has
    /// a nonzero dimension.
    pub fn dimension(self) -> BigUint {
        count_partitions(self.order(), self.nodes)
    }

    /// Enumerate the basis in lexicographic restricted-growth label order.
    pub fn tensors(self) -> impl Iterator<Item = PartitionTensor> {
        let order = self.order();
        let mut current = (order == 0 || self.nodes != 0).then(|| SetPartition {
            labels: vec![0; order],
            blocks: usize::from(order != 0),
        });
        std::iter::from_fn(move || {
            let partition = current.as_mut()?;
            let tensor = PartitionTensor {
                basis: self,
                partition: partition.clone(),
            };
            if !partition.advance(self.nodes) {
                current = None;
            }
            Some(tensor)
        })
    }

    /// Construct a specific basis tensor, with labels ordered output first
    /// and input second.
    pub fn tensor(self, partition: SetPartition) -> Result<PartitionTensor, PartitionError> {
        let expected = self.order();
        let actual = partition.labels.len();
        if actual != expected {
            return Err(PartitionError::PartitionOrder { expected, actual });
        }
        if partition.blocks > self.nodes {
            return Err(PartitionError::TooManyBlocks {
                nodes: self.nodes,
                blocks: partition.blocks,
            });
        }
        Ok(PartitionTensor {
            basis: self,
            partition,
        })
    }

    fn order(self) -> usize {
        self.input_rank + self.output_rank
    }
}

impl PartitionTensor {
    pub fn partition(&self) -> &SetPartition {
        &self.partition
    }

    /// Return whether the entry at `(output, input)` equals one.
    pub fn contains(&self, output: &[usize], input: &[usize]) -> Result<bool, PartitionError> {
        let basis = self.basis;
        validate_index(output, basis.output_rank, basis.nodes, "output")?;
        validate_index(input, basis.input_rank, basis.nodes, "input")?;
        let mut values = vec![None; self.partition.blocks];
        let mut used = HashSet::with_capacity(self.partition.blocks);
        for (&block, &vertex) in self.partition.labels.iter().zip(output.iter().chain(input)) {
            match values[block] {
                Some(previous) if previous == vertex => (),
                None if used.insert(vertex) => values[block] = Some(vertex),
                _ => return Ok(false),
            }
        }
        Ok(true)
    }

    /// Contract the input indices against a row-major rational tensor.
    /// This visits the orbit support by assigning distinct labels to blocks;
    /// it never constructs the dense linear operator. Rank-zero data has one entry.
    pub fn apply(&self, input: &[BigRational]) -> Result<Vec<BigRational>, PartitionError> {
        let basis = self.basis;
        let expected = tensor_size(basis.nodes, basis.input_rank)?;
        if input.len() != expected {
            return Err(PartitionError::InputLength {
                expected,
                actual: input.len(),
            });
        }
        if let Some(index) = input.iter().position(|value| value.denom().is_zero()) {
            return Err(PartitionError::InvalidRational { index });
        }
        let entries = tensor_size(basis.nodes, basis.output_rank)?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(entries)
            .map_err(|_| PartitionError::OutputCapacity { entries })?;
        output.resize_with(entries, BigRational::zero);
        let (output_labels, input_labels) = self.partition.labels.split_at(basis.output_rank);
        let mut assignment: Vec<_> = (0..self.partition.blocks).collect();
        loop {
            symrs::check_cancelled()?;
            let row = flat_index(output_labels, &assignment, basis.nodes);
            let col = flat_index(input_labels, &assignment, basis.nodes);
            output[row] += &input[col];
            if !advance_assignment(&mut assignment, basis.nodes) {
                return Ok(output);
            }
        }
    }
}

/// Count every set partition of `order`, without a bound on the number of blocks.
pub fn bell_number(order: usize) -> BigUint {
    count_partitions(order, order)
}

fn count_partitions(order: usize, max_blocks: usize) -> BigUint {
    if order == 0 {
        return BigUint::one();
    }
    let max_blocks = max_blocks.min(order);
    if max_blocks == 0 {
        return BigUint::zero();
    }
    let mut counts = vec![BigUint::one()];
    for _ in 0..order {
        if counts.len() <= max_blocks {
            counts.push(BigUint::zero());
        }
        for k in (1..counts.len()).rev() {
            counts[k] = &counts[k] * k + &counts[k - 1];
        }
        counts[0].set_zero();
    }
    counts.into_iter().sum()
}

fn validate_index(
    index: &[usize],
    rank: usize,
    nodes: usize,
    side: &'static str,
) -> Result<(), PartitionError> {
    if index.len() != rank {
        return Err(PartitionError::IndexRank {
            side,
            expected: rank,
            actual: index.len(),
        });
    }
    if let Some(&vertex) = index.iter().find(|&&vertex| vertex >= nodes) {
        return Err(PartitionError::VertexRange { vertex, nodes });
    }
    Ok(())
}

fn tensor_size(mut nodes: usize, mut rank: usize) -> Result<usize, PartitionError> {
    let mut size = 1_usize;
    while rank != 0 {
        if rank & 1 == 1 {
            size = size
                .checked_mul(nodes)
                .ok_or(PartitionError::TensorSizeOverflow)?;
        }
        rank >>= 1;
        if rank != 0 {
            nodes = nodes
                .checked_mul(nodes)
                .ok_or(PartitionError::TensorSizeOverflow)?;
        }
    }
    Ok(size)
}

fn flat_index(labels: &[usize], assignment: &[usize], nodes: usize) -> usize {
    labels
        .iter()
        .fold(0, |index, &block| index * nodes + assignment[block])
}

fn advance_assignment(assignment: &mut [usize], nodes: usize) -> bool {
    for i in (0..assignment.len()).rev() {
        let Some(value) = ((assignment[i] + 1)..nodes).find(|v| !assignment[..i].contains(v))
        else {
            continue;
        };
        assignment[i] = value;
        let mut available = 0;
        for j in i + 1..assignment.len() {
            while assignment[..j].contains(&available) {
                available += 1;
            }
            assignment[j] = available;
            available += 1;
        }
        return true;
    }
    false
}
