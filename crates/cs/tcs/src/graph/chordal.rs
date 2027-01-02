//! Chordal graph recognition and maximal-clique trees via maximum cardinality search.

use std::cmp::Reverse;
use std::collections::BTreeSet;

use super::UndirectedGraph;
use super::simple::inverse_permutation;
use super::treewidth::TreeDecomposition;
use crate::{Result, TcsError, TcsLimits};
use symrs_core::WorkGuard;

/// A perfect elimination order and a tree whose bags are exactly the maximal cliques.
/// For a disconnected graph, arbitrary edges join its components' clique trees.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChordalDecomposition {
    order: Vec<usize>,
    clique_tree: TreeDecomposition,
}

impl ChordalDecomposition {
    /// The order runs from the first eliminated vertex to the last.
    #[must_use]
    pub fn perfect_elimination_order(&self) -> &[usize] {
        &self.order
    }

    #[must_use]
    pub fn clique_tree(&self) -> &TreeDecomposition {
        &self.clique_tree
    }

    /// Check the order, verify the tree decomposition, and check maximality of its bags.
    pub fn verify(&self, graph: &UndirectedGraph, limits: TcsLimits) -> Result<()> {
        let mut work = limits.work_guard();
        verify_order(graph, &self.order, limits, &mut work)?;
        self.clique_tree
            .verify_with_budget(graph, limits, &mut work)?;
        let bags = self.clique_tree.bags();
        let lookup = lookup_cost(graph.order());
        for bag in bags {
            work.charge(bag.len())?;
            if bag.is_empty() {
                return Err(TcsError::InvalidCertificate("clique bags must be nonempty"));
            }
            for (i, &v) in bag.iter().enumerate() {
                for &w in &bag[i + 1..] {
                    work.charge(lookup)?;
                    if !graph.has_edge(v, w) {
                        return Err(TcsError::InvalidCertificate(
                            "clique bag contains a nonedge",
                        ));
                    }
                }
            }
        }
        // Every clique is contained in some bag. If a bag is contained in
        // another bag, running intersection forces containment at its next edge.
        for &(u, v) in self.clique_tree.tree_edges() {
            let (small, big) = if bags[u].len() <= bags[v].len() {
                (&bags[u], &bags[v])
            } else {
                (&bags[v], &bags[u])
            };
            let mut contained = true;
            for vertex in small {
                work.charge(lookup)?;
                if big.binary_search(vertex).is_err() {
                    contained = false;
                    break;
                }
            }
            if contained {
                return Err(TcsError::InvalidCertificate(
                    "clique bag is not maximal or is repeated",
                ));
            }
        }
        Ok(())
    }
}

/// Run maximum cardinality search. Return `None` exactly for a nonchordal graph.
pub fn chordal_decomposition(
    graph: &UndirectedGraph,
    limits: TcsLimits,
) -> Result<Option<ChordalDecomposition>> {
    limits.require_states(graph.order())?;
    let mut work = limits.work_guard();
    let (order, position) = maximum_cardinality_order(graph, &mut work)?;
    let Some(parents) = elimination_parents(graph, &order, &position, &mut work)? else {
        return Ok(None);
    };
    let clique_tree = maximal_clique_tree(graph, &order, &position, parents, &mut work)?;
    Ok(Some(ChordalDecomposition { order, clique_tree }))
}

/// Check that a supplied permutation of the vertices is a perfect elimination order.
pub fn verify_perfect_elimination_order(
    graph: &UndirectedGraph,
    order: &[usize],
    limits: TcsLimits,
) -> Result<()> {
    verify_order(graph, order, limits, &mut limits.work_guard())
}

fn verify_order(
    graph: &UndirectedGraph,
    order: &[usize],
    limits: TcsLimits,
    work: &mut WorkGuard,
) -> Result<()> {
    let n = graph.order();
    limits.require_states(n)?;
    work.charge(n)?;
    let position = inverse_permutation(n, order).ok_or(TcsError::InvalidCertificate(
        "elimination order must be a vertex permutation",
    ))?;
    elimination_parents(graph, order, &position, work)?.ok_or(TcsError::InvalidCertificate(
        "elimination order is not perfect",
    ))?;
    Ok(())
}

fn maximum_cardinality_order(
    graph: &UndirectedGraph,
    work: &mut WorkGuard,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let n = graph.order();
    let lookup = lookup_cost(n);
    work.charge(n)?;
    let mut queue: BTreeSet<_> = (0..n).map(|v| (Reverse(0usize), v)).collect();
    let mut scores = vec![Some(0); n];
    let mut order = vec![0; n];
    let mut position = vec![0; n];
    for i in (0..n).rev() {
        work.charge(lookup)?;
        let (_, v) = queue
            .pop_first()
            .expect("unselected vertices stay in the queue");
        scores[v] = None;
        order[i] = v;
        position[v] = i;
        for &u in graph
            .neighbors(v)
            .expect("queued vertices lie in the graph")
        {
            work.charge(1)?;
            if let Some(score) = &mut scores[u] {
                work.charge(2 * lookup)?;
                queue.remove(&(Reverse(*score), u));
                *score += 1;
                queue.insert((Reverse(*score), u));
            }
        }
    }
    Ok((order, position))
}

fn elimination_parents(
    graph: &UndirectedGraph,
    order: &[usize],
    position: &[usize],
    work: &mut WorkGuard,
) -> Result<Option<Vec<Option<usize>>>> {
    work.charge(order.len())?;
    let mut parents = Vec::with_capacity(order.len());
    let lookup = lookup_cost(order.len());
    for (i, &v) in order.iter().enumerate() {
        let neighbors = graph.neighbors(v).expect("order is a vertex permutation");
        work.charge(neighbors.len())?;
        let parent = neighbors
            .iter()
            .map(|&u| position[u])
            .filter(|&j| j > i)
            .min();
        if let Some(p) = parent {
            work.charge(neighbors.len())?;
            for &w in neighbors.iter().filter(|&&w| position[w] > p) {
                work.charge(lookup)?;
                if !graph.has_edge(order[p], w) {
                    return Ok(None);
                }
            }
        }
        parents.push(parent);
    }
    Ok(Some(parents))
}

fn maximal_clique_tree(
    graph: &UndirectedGraph,
    order: &[usize],
    position: &[usize],
    parents: Vec<Option<usize>>,
    work: &mut WorkGuard,
) -> Result<TreeDecomposition> {
    let n = order.len();
    work.charge(n)?;
    let mut bags = Vec::with_capacity(n);
    for (i, &v) in order.iter().enumerate() {
        let neighbors = graph.neighbors(v).expect("order is a vertex permutation");
        work.charge(neighbors.len())?;
        let mut bag: Vec<_> = neighbors
            .iter()
            .copied()
            .filter(|&u| position[u] > i)
            .collect();
        bag.insert(bag.partition_point(|&u| u < v), v);
        bags.push(bag);
    }
    // If a bag is nonmaximal, its parent-path from a larger containing bag
    // witnesses a direct child containing it. A child adds only its own vertex.
    let mut representative: Vec<_> = (0..n).collect();
    for (i, &parent) in parents.iter().enumerate() {
        if let Some(p) = parent
            && bags[i].len() == bags[p].len() + 1
        {
            representative[p] = representative[i];
        }
    }
    let mut index = vec![0; n];
    let mut maximal = Vec::new();
    for (i, bag) in bags.into_iter().enumerate() {
        if representative[i] == i {
            index[i] = maximal.len();
            maximal.push(bag);
        } else {
            index[i] = index[representative[i]];
        }
    }
    let mut clique_parents = vec![None; maximal.len()];
    for (i, parent) in parents.into_iter().enumerate() {
        if let Some(p) = parent
            && index[i] != index[p]
        {
            clique_parents[index[i]] = Some(index[p]);
        }
    }
    Ok(TreeDecomposition::from_bag_forest(maximal, clique_parents))
}

fn lookup_cost(order: usize) -> usize {
    (usize::BITS - order.leading_zeros()) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlapping_cliques_and_disconnected_components() {
        let limits = TcsLimits::default();
        let graph = UndirectedGraph::new(
            8,
            &[
                (0, 1),
                (0, 2),
                (1, 2),
                (1, 3),
                (2, 3),
                (2, 4),
                (3, 4),
                (5, 6),
            ],
            limits,
        )
        .unwrap();
        let cert = chordal_decomposition(&graph, limits).unwrap().unwrap();
        cert.verify(&graph, limits).unwrap();
        let mut bags = cert.clique_tree().bags().to_vec();
        bags.sort_unstable();
        assert_eq!(
            bags,
            [
                vec![0, 1, 2],
                vec![1, 2, 3],
                vec![2, 3, 4],
                vec![5, 6],
                vec![7]
            ]
        );
        assert_eq!(cert.clique_tree().width(), 2);
    }

    #[test]
    fn rejects_valid_tree_decompositions_that_are_not_maximal_clique_trees() {
        let limits = TcsLimits::default();
        let graph = UndirectedGraph::new(3, &[(0, 1), (1, 2)], limits).unwrap();
        for (bags, edges) in [
            (vec![vec![0, 1, 2]], vec![]),
            (vec![vec![0, 1], vec![1], vec![1, 2]], vec![(0, 1), (1, 2)]),
        ] {
            let clique_tree = TreeDecomposition::new(&graph, bags, edges, limits).unwrap();
            let cert = ChordalDecomposition {
                order: vec![0, 1, 2],
                clique_tree,
            };
            assert!(matches!(
                cert.verify(&graph, limits),
                Err(TcsError::InvalidCertificate(_))
            ));
        }
    }

    #[test]
    fn rejects_chordless_cycle_and_nonperfect_or_malformed_orders() {
        let limits = TcsLimits::default();
        let cycle = UndirectedGraph::new(4, &[(0, 1), (1, 2), (2, 3), (3, 0)], limits).unwrap();
        assert_eq!(chordal_decomposition(&cycle, limits).unwrap(), None);
        let diamond =
            UndirectedGraph::new(4, &[(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)], limits).unwrap();
        verify_perfect_elimination_order(&diamond, &[1, 0, 2, 3], limits).unwrap();
        for order in [[0, 1, 2, 3], [1, 2, 2, 3], [1, 2, 3, 4]] {
            assert!(matches!(
                verify_perfect_elimination_order(&diamond, &order, limits),
                Err(TcsError::InvalidCertificate(_))
            ));
        }
        let empty = UndirectedGraph::new(0, &[], limits).unwrap();
        chordal_decomposition(&empty, limits)
            .unwrap()
            .unwrap()
            .verify(&empty, limits)
            .unwrap();
        assert!(matches!(
            chordal_decomposition(&diamond, limits.with_max_work(1)),
            Err(TcsError::LimitExceeded(_))
        ));
    }
}
