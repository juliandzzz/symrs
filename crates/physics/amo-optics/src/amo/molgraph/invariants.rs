//! Exact unweighted graph invariants of the molecular skeleton.

use std::collections::{HashMap, VecDeque};

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::UniPolynomial;

use super::{MolGraphError, MolecularGraph, Result, check_order};

const MAX_ATOMS: usize = u128::BITS as usize;

/// Limits for matching enumeration by memoized vertex deletion.
#[derive(Clone, Copy, Debug)]
pub struct MatchingLimits {
    max_atoms: usize,
    max_states: usize,
}

impl Default for MatchingLimits {
    fn default() -> Self {
        Self {
            max_atoms: 64,
            max_states: 100_000,
        }
    }
}

impl MatchingLimits {
    /// Bounds graph order, with a hard ceiling of 128 atoms.
    #[must_use]
    pub const fn with_max_atoms(mut self, limit: usize) -> Self {
        self.max_atoms = limit;
        self
    }

    /// Bounds the number of distinct nonempty induced subgraphs visited.
    #[must_use]
    pub const fn with_max_states(mut self, limit: usize) -> Self {
        self.max_states = limit;
        self
    }
}

/// Exact counts of k-edge matchings of a graph, including the empty matching.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MatchingNumbers {
    order: usize,
    coefficients: Vec<BigUint>,
}

impl MatchingNumbers {
    /// Returns counts in ascending matching size; entries beyond the slice are zero.
    pub fn coefficients(&self) -> &[BigUint] {
        &self.coefficients
    }

    /// The Hosoya index `Z = sum_k m_k`, including the empty matching.
    pub fn hosoya_index(&self) -> BigUint {
        self.coefficients.iter().sum()
    }

    /// The signed matching polynomial `sum_k (-1)^k m_k x^(n-2k)`.
    pub fn matching_polynomial(&self) -> UniPolynomial {
        let mut coeffs = vec![BigRational::zero(); self.order + 1];
        for (k, count) in self.coefficients.iter().enumerate() {
            let count = BigInt::from(count.clone());
            coeffs[self.order - 2 * k] =
                BigRational::from_integer(if k % 2 == 0 { count } else { -count });
        }
        UniPolynomial::from_coefficients(coeffs)
    }
}

/// Counts matchings in the underlying simple graph, ignoring labels and bond orders.
pub fn matching_numbers(graph: &MolecularGraph, limits: MatchingLimits) -> Result<MatchingNumbers> {
    let order = graph.order();
    check_order(order, limits.max_atoms.min(MAX_ATOMS))?;
    let adjacency: Vec<u128> = (0..order)
        .map(|atom| {
            graph
                .neighbors(atom)
                .iter()
                .fold(0, |mask, &(neighbor, _)| mask | (1 << neighbor))
        })
        .collect();
    let vertices = if order == MAX_ATOMS {
        u128::MAX
    } else {
        (1 << order) - 1
    };
    let mut counter = MatchingCounter {
        adjacency: &adjacency,
        memo: HashMap::new(),
        states_left: limits.max_states,
        max_states: limits.max_states,
    };
    let coefficients = counter.count(vertices)?;
    Ok(MatchingNumbers {
        order,
        coefficients,
    })
}

/// Sums the unweighted shortest-path distances over unordered atom pairs.
///
/// Returns zero for order zero or one and an error for a disconnected graph
/// of greater order.
pub fn wiener_index(graph: &MolecularGraph) -> Result<BigUint> {
    let mut total = BigUint::zero();
    let mut distance = vec![usize::MAX; graph.order()];
    let mut queue = VecDeque::new();
    for source in 0..graph.order() {
        distance.fill(usize::MAX);
        distance[source] = 0;
        queue.push_back(source);
        while let Some(atom) = queue.pop_front() {
            for &(neighbor, _) in graph.neighbors(atom) {
                if distance[neighbor] == usize::MAX {
                    distance[neighbor] = distance[atom] + 1;
                    queue.push_back(neighbor);
                }
            }
        }
        for &d in &distance[source + 1..] {
            if d == usize::MAX {
                return Err(MolGraphError::DisconnectedGraph);
            }
            total += d;
        }
    }
    Ok(total)
}

struct MatchingCounter<'a> {
    adjacency: &'a [u128],
    memo: HashMap<u128, Vec<BigUint>>,
    states_left: usize,
    max_states: usize,
}

impl MatchingCounter<'_> {
    fn count(&mut self, vertices: u128) -> Result<Vec<BigUint>> {
        if vertices == 0 {
            return Ok(vec![BigUint::one()]);
        }
        if let Some(counts) = self.memo.get(&vertices) {
            return Ok(counts.clone());
        }
        self.states_left = self
            .states_left
            .checked_sub(1)
            .ok_or(MolGraphError::MatchingLimit(self.max_states))?;
        let first = vertices.trailing_zeros() as usize;
        let remaining = vertices & (vertices - 1);
        let mut counts = self.count(remaining)?;
        let mut partners = self.adjacency[first] & remaining;
        while partners != 0 {
            let partner = partners.trailing_zeros();
            partners &= partners - 1;
            let paired = self.count(remaining ^ (1 << partner))?;
            if counts.len() <= paired.len() {
                counts.resize_with(paired.len() + 1, BigUint::zero);
            }
            for (out, rhs) in counts[1..].iter_mut().zip(paired) {
                *out += rhs;
            }
        }
        self.memo.insert(vertices, counts.clone());
        Ok(counts)
    }
}
