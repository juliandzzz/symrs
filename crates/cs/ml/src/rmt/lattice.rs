use std::collections::HashMap;

use num_bigint::BigInt;
use num_traits::One;
use thiserror::Error;

/// An element of `NC(n)`, ordered by refinement on the vertices `0..n` in circular order.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct NonCrossingPartition {
    labels: Vec<usize>,
}

/// Invalid input to a non-crossing partition constructor.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum PartitionError {
    #[error("a partition block is empty")]
    EmptyBlock,
    #[error("vertex {0} is outside the ground set")]
    VertexOutOfRange(usize),
    #[error("vertex {0} appears in more than one position")]
    RepeatedVertex(usize),
    #[error("vertex {0} is not in any block")]
    MissingVertex(usize),
    #[error("two partition blocks cross in circular vertex order")]
    Crossing,
}

impl NonCrossingPartition {
    /// Construct a partition from unordered nonempty blocks covering `0..n` exactly once.
    ///
    /// Returns an error for an invalid cover or if two blocks interleave.
    pub fn from_blocks(n: usize, blocks: &[Vec<usize>]) -> Result<Self, PartitionError> {
        let mut labels = vec![usize::MAX; n];
        let mut right_edges = Vec::with_capacity(blocks.len());
        for (block_id, block) in blocks.iter().enumerate() {
            let end = *block.iter().max().ok_or(PartitionError::EmptyBlock)?;
            right_edges.push(end);
            for &vertex in block {
                let label = labels
                    .get_mut(vertex)
                    .ok_or(PartitionError::VertexOutOfRange(vertex))?;
                if *label != usize::MAX {
                    return Err(PartitionError::RepeatedVertex(vertex));
                }
                *label = block_id;
            }
        }
        if let Some(vertex) = labels.iter().position(|&id| id == usize::MAX) {
            return Err(PartitionError::MissingVertex(vertex));
        }
        validate_nesting(&labels, &right_edges)?;
        Ok(Self::canonicalize(labels, blocks.len()))
    }

    /// The blocks in order of least vertex, each written in increasing order.
    pub fn blocks(&self) -> Vec<Vec<usize>> {
        let mut blocks = Vec::<Vec<usize>>::new();
        for (vertex, &label) in self.labels.iter().enumerate() {
            if label == blocks.len() {
                blocks.push(Vec::new());
            }
            blocks[label].push(vertex);
        }
        blocks
    }

    /// Iterate over `NC(n)`, from the one-block partition to the discrete partition.
    ///
    /// Includes the empty partition for `n = 0`. The output count is Catalan;
    /// the iterator stores only the current partition and uses `O(n)` work per step.
    pub fn enumerate(n: usize) -> impl Iterator<Item = Self> {
        std::iter::successors(Some(Self { labels: vec![0; n] }), Self::lex_successor)
    }

    /// Whether every block of `self` is contained in a block of `upper`.
    /// Partitions of different ground sets are never comparable.
    pub fn refines(&self, upper: &Self) -> bool {
        if self.labels.len() != upper.labels.len() {
            return false;
        }
        let mut containers = Vec::new();
        for (&lower, &upper) in self.labels.iter().zip(&upper.labels) {
            if lower == containers.len() {
                containers.push(upper);
            } else if containers[lower] != upper {
                return false;
            }
        }
        true
    }

    /// Greatest common refinement, or `None` for different ground sets.
    pub fn meet(&self, other: &Self) -> Option<Self> {
        if self.labels.len() != other.labels.len() {
            return None;
        }
        let mut ids = HashMap::new();
        let labels = self.labels.iter().zip(&other.labels).map(|pair| {
            let next_id = ids.len();
            *ids.entry(pair).or_insert(next_id)
        });
        Some(Self {
            labels: labels.collect(),
        })
    }

    /// Least common coarsening in `NC(n)`, or `None` for different ground sets.
    pub fn join(&self, other: &Self) -> Option<Self> {
        let mut result = self
            .kreweras_complement()
            .meet(&other.kreweras_complement())?
            .kreweras_complement();
        // K² rotates the vertex labels one step counterclockwise.
        if !result.labels.is_empty() {
            result.labels.rotate_right(1);
        }
        let n = result.labels.len();
        Some(Self::canonicalize(result.labels, n))
    }

    /// Right Kreweras complement, given by the cycles of `p⁻¹ γ`,
    /// where `p` cycles each block forward and `γ = (0 1 … n−1)`.
    pub fn kreweras_complement(&self) -> Self {
        let (forward, backward) = self.block_cycles();
        let complement = backward.iter().copied().cycle().skip(1).take(forward.len());
        Self::from_cycles(&complement.collect::<Vec<_>>())
    }

    /// The incidence Möbius function `μ(self, upper)`, extended by zero off intervals.
    pub fn mobius_to(&self, upper: &Self) -> BigInt {
        if !self.refines(upper) {
            return BigInt::from(0);
        }
        // The interval factors over cycles of p⁻¹q; each size k gives NC(k).
        let (_, backward) = self.block_cycles();
        let (forward, _) = upper.block_cycles();
        let relative = forward
            .into_iter()
            .map(|next| backward[next])
            .collect::<Vec<_>>();
        Self::from_cycles(&relative)
            .blocks()
            .into_iter()
            .map(|block| signed_catalan(block.len() - 1))
            .product()
    }

    fn canonicalize(mut labels: Vec<usize>, id_bound: usize) -> Self {
        let mut ids = vec![usize::MAX; id_bound];
        let mut next = 0;
        for label in &mut labels {
            let id = &mut ids[*label];
            if *id == usize::MAX {
                *id = next;
                next += 1;
            }
            *label = *id;
        }
        Self { labels }
    }

    fn lex_successor(&self) -> Option<Self> {
        let mut active = Vec::new();
        let mut next_id = 0;
        let mut pivot = None;
        for (vertex, &label) in self.labels.iter().enumerate() {
            if label == next_id {
                active.push(label);
                next_id += 1;
                continue;
            }
            // Reusing a block prevents later reuse of blocks nested after it.
            let mut successor = next_id;
            while let Some(last) = active.last().copied().filter(|&last| last > label) {
                active.pop();
                successor = last;
            }
            pivot = Some((vertex, successor));
        }
        let (vertex, successor) = pivot?;
        let mut labels = self.labels.clone();
        labels[vertex] = successor;
        labels[vertex + 1..].fill(0);
        Some(Self { labels })
    }

    fn block_cycles(&self) -> (Vec<usize>, Vec<usize>) {
        let mut forward = vec![0; self.labels.len()];
        let mut backward = vec![0; self.labels.len()];
        for block in self.blocks() {
            for (&from, &to) in block.iter().zip(block.iter().cycle().skip(1)) {
                forward[from] = to;
                backward[to] = from;
            }
        }
        (forward, backward)
    }

    fn from_cycles(permutation: &[usize]) -> Self {
        let mut labels = vec![usize::MAX; permutation.len()];
        let mut next_id = 0;
        for start in 0..permutation.len() {
            if labels[start] == usize::MAX {
                let mut vertex = start;
                while labels[vertex] == usize::MAX {
                    labels[vertex] = next_id;
                    vertex = permutation[vertex];
                }
                next_id += 1;
            }
        }
        Self { labels }
    }
}

fn validate_nesting(labels: &[usize], right_edges: &[usize]) -> Result<(), PartitionError> {
    let mut seen = vec![false; right_edges.len()];
    let mut open = Vec::new();
    for (vertex, &label) in labels.iter().enumerate() {
        if !seen[label] {
            open.push(label);
            seen[label] = true;
        } else if open.last() != Some(&label) {
            return Err(PartitionError::Crossing);
        }
        if vertex == right_edges[label] {
            open.pop();
        }
    }
    Ok(())
}

fn signed_catalan(n: usize) -> BigInt {
    let mut value = BigInt::one();
    for k in 0..n {
        let k = BigInt::from(k);
        value = value * (4 * &k + 2) / (k + 2);
    }
    if n.is_multiple_of(2) { value } else { -value }
}
