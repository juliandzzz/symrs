//! Closed D=4 logarithmic periods of two infinite families of primitive graphs.

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_core::Expr;

use crate::graph::{FeynmanGraph, SymanzikPolynomials};

use super::GraphPeriodOptions;

/// Only for polynomials just computed from `graph`: arbitrary precomputed U
/// need not match its topology. Unit powers and E=2L in D=4 give Ω/U²,
/// independent of all masses, cuts and external legs.
pub(super) fn family_period<K>(
    graph: &FeynmanGraph,
    symanzik: &SymanzikPolynomials,
    options: &GraphPeriodOptions<K>,
) -> Result<Option<Expr>, symrs_core::Cancelled> {
    let n = graph.vertex_count().saturating_sub(1);
    if options.dimension != 4 || n < 3 || n.checked_mul(2) != Some(graph.internal_edge_count()) {
        return Ok(None);
    }
    let mut neighbors = vec![Vec::new(); n + 1];
    for (_, edge) in graph.internal_edges() {
        symrs_core::check_cancelled()?;
        let (a, b) = edge.endpoints();
        let (i, j) = (a.index(), b.index());
        if i == j || neighbors[i].contains(&j) {
            return Ok(None);
        }
        neighbors[i].push(j);
        neighbors[j].push(i);
    }
    let wheel = is_wheel(&neighbors);
    if !wheel && !is_zigzag(&neighbors) {
        return Ok(None);
    }
    if symanzik
        .graph_period_convergence(&[-2, 0].map(BigInt::from), options.limits)?
        .is_none()
    {
        return Ok(None);
    }

    // Wheel with n spokes (Broadhurst, Phys. Lett. B 164 (1985) 356):
    // C(2n-2, n-1) ζ(2n-3). Zig-zags: Brown–Schnetz, arXiv:1208.1890, Thm 1.1.
    let weight = 2 * n - 3;
    let binomial = (1..n).fold(BigInt::from(1u8), |c, i| c * (n - 1 + i) / i);
    let mut coefficient = BigRational::from_integer(binomial);
    if !wheel {
        coefficient *= BigRational::new(4.into(), n.into());
        if !n.is_multiple_of(2) {
            let scale = BigInt::from(1u8) << (weight - 1);
            coefficient *= BigRational::new(&scale - 1, scale);
        }
    }
    Ok(Some(Expr::mul([
        Expr::from(coefficient),
        Expr::apply("Zeta", [Expr::integer(weight)]),
    ])))
}

fn is_wheel(neighbors: &[Vec<usize>]) -> bool {
    let Some(hub) = neighbors
        .iter()
        .position(|row| row.len() == neighbors.len() - 1)
    else {
        return false;
    };
    // Check that removing the hub leaves a single cycle, not disjoint cycles.
    let mut visited = vec![false; neighbors.len()];
    visited[hub] = true;
    let mut stack = vec![neighbors[hub][0]];
    while let Some(vertex) = stack.pop() {
        if std::mem::replace(&mut visited[vertex], true) {
            continue;
        }
        if neighbors[vertex].len() != 3 {
            return false;
        }
        stack.extend(neighbors[vertex].iter().copied());
    }
    visited.into_iter().all(|seen| seen)
}

fn is_zigzag(neighbors: &[Vec<usize>]) -> bool {
    // Deleting one vertex from the square of C_(n+2) gives the square of
    // a path plus its closing edge. Each next vertex is the unseen common
    // neighbor of the last pair. A complete walk accounts for all 2n edges.
    let ends = (0..neighbors.len()).filter(|&v| neighbors[v].len() == 3);
    for first in ends {
        for &second in &neighbors[first] {
            if neighbors[second].len() != 3 {
                continue;
            }
            let mut used = vec![false; neighbors.len()];
            used[first] = true;
            used[second] = true;
            let (mut a, mut b) = (first, second);
            while let Some(&next) = neighbors[a]
                .iter()
                .find(|&&v| !used[v] && neighbors[b].contains(&v))
            {
                used[next] = true;
                (a, b) = (b, next);
            }
            if used.into_iter().all(|seen| seen) && neighbors[first].contains(&b) {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn degree_sequences_alone_do_not_trigger_either_period() {
        // A hub joined to two disjoint triangles has the degree sequence of W6.
        let split_rim = vec![
            vec![1, 2, 3, 4, 5, 6],
            vec![0, 2, 3],
            vec![0, 1, 3],
            vec![0, 1, 2],
            vec![0, 5, 6],
            vec![0, 4, 6],
            vec![0, 4, 5],
        ];
        assert!(!is_wheel(&split_rim));
        // K3,3 with a single extra edge has the degree sequence of Z5.
        let bipartite = vec![
            vec![1, 3, 4, 5],
            vec![0, 3, 4, 5],
            vec![3, 4, 5],
            vec![0, 1, 2],
            vec![0, 1, 2],
            vec![0, 1, 2],
        ];
        assert!(!is_zigzag(&bipartite));
    }
}
