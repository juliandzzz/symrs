//! Cost-guided contraction of arbitrary-valence edges, including implicit slice axes.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use num_bigint::BigUint;
use num_traits::{One, Zero};

use super::super::contraction::ContractionTree;
use super::{Network, NetworkError};

/// Choose an exact subset search or an explicitly heuristic schedule. Neither
/// representation limits the number of factors to the word size.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Planning {
    Optimal,
    Greedy,
}

/// Factor IDs refer to the network passed to [`Network::plan`]. FLOPs count
/// one multiplication per joined point, plus n−1 additions for a reduction
/// of length n. Input/output reads, broadcasting and final scaling are free.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Plan {
    pub tree: Arc<ContractionTree>,
    pub flops: BigUint,
}

impl Network {
    /// Plan binary products and reductions at specified positive axis extents.
    /// A local extent is the common size (or a user estimate) per slice. The
    /// optimal strategy minimizes total arithmetic with leaf-local sums done
    /// eagerly. Greedy minimizes each next step, breaking ties by output size.
    ///
    /// # Errors
    /// Returns an error for inconsistent metadata, an unused dummy axis, a
    /// non-scalar operator factor, an invalid shape, or cancellation.
    pub fn plan(&self, extents: &[usize], strategy: Planning) -> Result<Plan, NetworkError> {
        self.validate()?;
        if self.factors.iter().any(|factor| factor.is_operator()) {
            return Err(NetworkError::OperatorProduct);
        }
        if extents.len() != self.axes.len() || extents.contains(&0) {
            return Err(NetworkError::Shape);
        }
        let mut incidence = vec![BigUint::zero(); self.axes.len()];
        let mut leaves = Vec::new();
        for (i, factor) in self.factors.iter().enumerate() {
            symrs_core::check_cancelled()?;
            let mut active = BTreeSet::new();
            let mut stack = factor.axes.clone();
            let mask = BigUint::one() << i;
            while let Some(axis) = stack.pop() {
                if active.insert(axis) {
                    incidence[axis] |= &mask;
                    stack.extend(&self.axes[axis].parents);
                }
            }
            leaves.push((i, mask, active));
        }
        if incidence[self.output_rank..].iter().any(Zero::is_zero) {
            return Err(NetworkError::Shape);
        }
        if leaves.is_empty() {
            return Ok(Plan {
                tree: Arc::new(ContractionTree::Unit),
                flops: BigUint::zero(),
            });
        }
        let planner = Planner {
            extents,
            incidence,
            output_rank: self.output_rank,
        };
        let nodes = leaves
            .into_iter()
            .map(|(i, mask, axes)| planner.leaf(i, mask, axes))
            .collect();
        match strategy {
            Planning::Optimal => planner.optimal(nodes),
            Planning::Greedy => planner.greedy(nodes),
        }
    }
}

struct Planner<'a> {
    extents: &'a [usize],
    incidence: Vec<BigUint>,
    output_rank: usize,
}

struct Node {
    mask: BigUint,
    axes: BTreeSet<usize>,
    plan: Plan,
}

impl Planner<'_> {
    fn optimal(&self, leaves: Vec<Node>) -> Result<Plan, NetworkError> {
        let all = (BigUint::one() << leaves.len()) - 1u8;
        let mut table: BTreeMap<_, _> = leaves
            .into_iter()
            .map(|node| (node.mask.clone(), node))
            .collect();
        let mut mask = BigUint::one();
        while mask <= all {
            symrs_core::check_cancelled()?;
            if !table.contains_key(&mask) {
                let mut best: Option<Node> = None;
                let mut left = (&mask - 1u8) & &mask;
                loop {
                    let right = &mask ^ &left;
                    if left < right {
                        break;
                    }
                    symrs_core::check_cancelled()?;
                    let candidate = self.merge(&table[&left], &table[&right]);
                    if best
                        .as_ref()
                        .is_none_or(|old| candidate.plan.flops < old.plan.flops)
                    {
                        best = Some(candidate);
                    }
                    left = (&left - 1u8) & &mask;
                }
                table.insert(
                    mask.clone(),
                    best.expect("non-singleton mask has a partition"),
                );
            }
            mask += 1u8;
        }
        Ok(table.remove(&all).expect("final subset").plan)
    }

    fn greedy(&self, nodes: Vec<Node>) -> Result<Plan, NetworkError> {
        let mut live = BTreeMap::new();
        let mut choices = BTreeSet::new();
        let mut pending = nodes;
        let mut id = 0usize;
        loop {
            while let Some(node) = pending.pop() {
                for (&other, partner) in &live {
                    symrs_core::check_cancelled()?;
                    let candidate = self.merge(&node, partner);
                    let step = candidate.plan.flops - &node.plan.flops - &partner.plan.flops;
                    choices.insert((step, self.volume(&candidate.axes), id, other));
                }
                live.insert(id, node);
                id += 1;
            }
            if live.len() == 1 {
                return Ok(live.pop_first().expect("one live node").1.plan);
            }
            while let Some((_, _, a, b)) = choices.pop_first() {
                symrs_core::check_cancelled()?;
                if live.contains_key(&a) && live.contains_key(&b) {
                    pending.push(self.merge(&live[&a], &live[&b]));
                    live.remove(&a);
                    live.remove(&b);
                    break;
                }
            }
        }
    }

    fn leaf(&self, factor: usize, mask: BigUint, active: BTreeSet<usize>) -> Node {
        let (axes, reduced) = self.boundary(&mask, &active);
        let flops = self.volume(&active) - self.volume(&axes);
        let kept = axes.iter().copied().collect();
        let tree = Arc::new(ContractionTree::Factor {
            factor,
            kept,
            reduced,
        });
        Node {
            mask,
            axes,
            plan: Plan { tree, flops },
        }
    }

    fn merge(&self, a: &Node, b: &Node) -> Node {
        let mask = &a.mask | &b.mask;
        let active = &a.axes | &b.axes;
        let (axes, reduced) = self.boundary(&mask, &active);
        let flops = &a.plan.flops + &b.plan.flops + self.volume(&active) * 2u8 - self.volume(&axes);
        let tree = Arc::new(ContractionTree::Contract {
            left: a.plan.tree.clone(),
            right: b.plan.tree.clone(),
            kept: axes.iter().copied().collect(),
            reduced,
        });
        Node {
            mask,
            axes,
            plan: Plan { tree, flops },
        }
    }

    fn boundary(&self, mask: &BigUint, active: &BTreeSet<usize>) -> (BTreeSet<usize>, Vec<usize>) {
        let mut kept = BTreeSet::new();
        let mut reduced = Vec::new();
        for &axis in active {
            let occurrences = &self.incidence[axis];
            if axis < self.output_rank || &(occurrences & mask) != occurrences {
                kept.insert(axis);
            } else {
                reduced.push(axis);
            }
        }
        (kept, reduced)
    }

    fn volume(&self, axes: &BTreeSet<usize>) -> BigUint {
        axes.iter()
            .fold(BigUint::one(), |size, &axis| size * self.extents[axis])
    }
}
