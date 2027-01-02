//! Exact unweighted graph invariants of the molecular skeleton.

use std::collections::{HashMap, VecDeque};

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::UniPolynomial;
use symrs_core::WorkGuard;

use super::{MolGraphError, MolecularGraph, Result, check_order};

/// Limits for matching enumeration by memoized vertex deletion.
#[derive(Clone, Copy, Debug)]
pub struct MatchingLimits {
    max_atoms: usize,
    max_states: usize,
}

impl Default for MatchingLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl MatchingLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_atoms: usize::MAX,
            max_states: usize::MAX,
        }
    }

    /// Bounds graph order.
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
    check_order(order, limits.max_atoms)?;
    let mut states = WorkGuard::with_limit(Some(limits.max_states));
    let vertices = (BigUint::one() << order) - 1u8;
    let mut memo = HashMap::from([(BigUint::zero(), vec![BigUint::one()])]);
    // Postorder evaluation keeps vertex deletion off the call stack.
    let mut pending = vec![(vertices.clone(), false)];
    while let Some((set, expanded)) = pending.pop() {
        if memo.contains_key(&set) {
            continue;
        }
        let first = set.trailing_zeros().expect("nonempty vertex set");
        let mut remaining = set.clone();
        remaining.set_bit(first, false);
        let paired = graph
            .neighbors(first as usize)
            .iter()
            .filter_map(|&(neighbor, _)| {
                let bit = neighbor as u64;
                if !remaining.bit(bit) {
                    return None;
                }
                let mut child = remaining.clone();
                child.set_bit(bit, false);
                Some(child)
            });
        if !expanded {
            states
                .tick()
                .map_err(|error| MolGraphError::work(error, MolGraphError::MatchingLimit))?;
            pending.push((set, true));
            pending.extend(paired.map(|child| (child, false)));
            pending.push((remaining, false));
            continue;
        }
        let mut counts = memo[&remaining].clone();
        for child in paired {
            let weights = &memo[&child];
            if counts.len() <= weights.len() {
                counts.resize_with(weights.len() + 1, BigUint::zero);
            }
            for (out, rhs) in counts[1..].iter_mut().zip(weights) {
                *out += rhs;
            }
        }
        memo.insert(set, counts);
    }
    let coefficients = memo.remove(&vertices).expect("initial graph evaluated");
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
