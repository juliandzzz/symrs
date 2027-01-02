//! Exact planarity testing with independently verifiable certificates.

mod certificate;
mod left_right;

pub use certificate::{KuratowskiKind, KuratowskiSubdivision, PlanarEmbedding};

use super::UndirectedGraph;
use crate::{Result, TcsLimits};
use symrs_core::WorkGuard;

/// Either a spherical rotation system or a forbidden subdivision.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PlanarityCertificate {
    /// The graph is planar, with one rotation for each vertex.
    Planar(PlanarEmbedding),
    /// The graph is not planar, because it contains this subdivision.
    NonPlanar(KuratowskiSubdivision),
}

impl PlanarityCertificate {
    /// Checks the certificate against the graph without running a planarity test.
    ///
    /// # Errors
    /// Returns an error if verification exceeds the resource limits.
    pub fn verify(&self, graph: &UndirectedGraph, limits: TcsLimits) -> Result<bool> {
        match self {
            Self::Planar(embedding) => embedding.verify(graph, limits),
            Self::NonPlanar(subdivision) => subdivision.verify(graph, limits),
        }
    }
}

/// Determines exact planarity and returns a certificate of the result.
///
/// The Left-Right test and planar embedding run in `O(n + m)` time and space.
/// For a nonplanar graph, at most `m` extra tests isolate an edge-minimal
/// nonplanar subgraph; its non-isolated vertices and edges form a subdivision
/// of `K5` or `K3,3` by Kuratowski's theorem.
///
/// # Errors
/// `max_states` bounds the sum of input vertices and darts (two per edge).
/// Each test and certificate construction charges one work unit per vertex and
/// dart in its working graph. Running out of work returns a limit error, never
/// an uncertified verdict.
pub fn certify_planarity(
    graph: &UndirectedGraph,
    limits: TcsLimits,
) -> Result<PlanarityCertificate> {
    let order = graph.order();
    let edges = graph.edges();
    let size = order + 2 * edges.len();
    limits.require_states(size)?;
    let mut work = limits.work_guard();
    work.charge(size)?;
    if let Some(embedding) = left_right::analyze(order, edges) {
        work.charge(size)?;
        Ok(PlanarityCertificate::Planar(PlanarEmbedding {
            rotations: embedding.rotations(),
        }))
    } else {
        let minimal = minimize_nonplanar(order, edges, &mut work)?;
        work.charge(order + 2 * minimal.len())?;
        Ok(PlanarityCertificate::NonPlanar(
            KuratowskiSubdivision::from_minimal_edges(order, &minimal),
        ))
    }
}

fn minimize_nonplanar(
    order: usize,
    edges: &[(usize, usize)],
    work: &mut WorkGuard,
) -> Result<Vec<(usize, usize)>> {
    // If the graph violates Euler's edge bound, this prefix still violates it.
    let mut edges = edges[..edges.len().min(3 * order - 5)].to_vec();
    // Planarity is preserved by deletion, so each edge needs at most one test.
    for index in (0..edges.len()).rev() {
        let edge = edges.swap_remove(index);
        work.charge(order + 2 * edges.len())?;
        if left_right::analyze(order, &edges).is_some() {
            edges.push(edge);
        }
    }
    Ok(edges)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TcsError;

    const K33: [(usize, usize); 9] = [
        (0, 1),
        (0, 3),
        (0, 5),
        (2, 1),
        (2, 3),
        (2, 5),
        (4, 1),
        (4, 3),
        (4, 5),
    ];

    #[test]
    fn empty_forests_and_disconnected_planar_graphs() {
        let limits = TcsLimits::default();
        let tetrahedron = complete_edges(4);
        let disconnected: Vec<_> = tetrahedron
            .iter()
            .copied()
            .chain([
                (4, 5),
                (5, 6),
                (6, 7),
                (7, 4),
                (5, 7),
                (7, 8),
                (8, 9),
                (8, 10),
                (11, 12),
            ])
            .collect();
        for (order, edges) in [
            (0, &[][..]),
            (7, &[(0, 2), (2, 4), (2, 3), (1, 5)][..]),
            (14, &disconnected),
        ] {
            let graph = UndirectedGraph::new(order, edges, limits).unwrap();
            let PlanarityCertificate::Planar(embedding) =
                certify_planarity(&graph, limits).unwrap()
            else {
                panic!("a planar graph was rejected");
            };
            assert!(embedding.verify(&graph, limits).unwrap());
        }
    }

    #[test]
    fn planar_grid_and_deep_tree() {
        let limits = TcsLimits::default();
        let (width, height) = (11, 13);
        let mut edges = Vec::new();
        for v in 0..width * height {
            if v % width + 1 < width {
                edges.push((v, v + 1));
            }
            if v / width + 1 < height {
                edges.push((v, v + width));
            }
        }
        let grid = UndirectedGraph::new(width * height, &edges, limits).unwrap();
        let order = 20_000;
        let path: Vec<_> = (1..order).map(|v| (v - 1, v)).collect();
        let path = UndirectedGraph::new(order, &path, limits).unwrap();
        for graph in [grid, path] {
            let result = certify_planarity(&graph, limits).unwrap();
            assert!(matches!(result, PlanarityCertificate::Planar(_)));
            assert!(result.verify(&graph, limits).unwrap());
        }
    }

    #[test]
    fn extracts_both_subdivisions_with_attachments() {
        let limits = TcsLimits::default();
        for (n, original) in [(5, complete_edges(5)), (6, K33.to_vec())] {
            let mut subdivided = Vec::new();
            for (i, &(u, v)) in original.iter().enumerate() {
                subdivided.extend([
                    (u, n + 2 * i),
                    (n + 2 * i, n + 2 * i + 1),
                    (n + 2 * i + 1, v),
                ]);
            }
            let extra = n + 2 * original.len();
            subdivided.extend([
                (0, extra),
                (extra + 1, extra + 2),
                (extra + 2, extra + 3),
                (extra + 1, extra + 3),
            ]);
            let graph = UndirectedGraph::new(extra + 5, &subdivided, limits).unwrap();
            let PlanarityCertificate::NonPlanar(witness) =
                certify_planarity(&graph, limits).unwrap()
            else {
                panic!("a Kuratowski subdivision was accepted");
            };
            assert_eq!(matches!(witness.kind, KuratowskiKind::K5(_)), n == 5);
            assert!(witness.paths.iter().all(|path| path.len() == 4));
            assert!(witness.verify(&graph, limits).unwrap());
            for removed in 0..3 * original.len() {
                let mut planar = subdivided.clone();
                planar.swap_remove(removed);
                let planar = UndirectedGraph::new(extra + 5, &planar, limits).unwrap();
                assert!(!witness.verify(&planar, limits).unwrap());
                assert!(matches!(
                    certify_planarity(&planar, limits).unwrap(),
                    PlanarityCertificate::Planar(_)
                ));
            }
        }
    }

    #[test]
    fn verifies_topology_and_rejects_malformed_certificates() {
        let limits = TcsLimits::default();
        let graph = UndirectedGraph::new(4, &complete_edges(4), limits).unwrap();
        let PlanarityCertificate::Planar(mut embedding) =
            certify_planarity(&graph, limits).unwrap()
        else {
            panic!("K4 must be planar");
        };
        embedding.rotations[0].swap(0, 1);
        assert!(!embedding.verify(&graph, limits).unwrap());
        embedding.rotations[0][0] = embedding.rotations[0][1];
        assert!(!embedding.verify(&graph, limits).unwrap());
        embedding.rotations[0][0] = usize::MAX;
        assert!(!embedding.verify(&graph, limits).unwrap());
        embedding.rotations.pop();
        assert!(!embedding.verify(&graph, limits).unwrap());

        let mut edges = K33.to_vec();
        edges.extend([(0, 6), (6, 1), (2, 6), (6, 3)]);
        let graph = UndirectedGraph::new(8, &edges, limits).unwrap();
        let mut witness = KuratowskiSubdivision {
            kind: KuratowskiKind::K33 {
                left: [0, 2, 4],
                right: [1, 3, 5],
            },
            paths: K33.into_iter().map(|(u, v)| vec![u, v]).collect(),
        };
        witness.paths[0].insert(1, 6);
        assert!(witness.verify(&graph, limits).unwrap());
        witness.paths[4].insert(1, 6);
        assert!(!witness.verify(&graph, limits).unwrap());
        witness.paths[4][1] = usize::MAX;
        assert!(!witness.verify(&graph, limits).unwrap());
        witness.paths[4].clear();
        assert!(!witness.verify(&graph, limits).unwrap());
    }

    #[test]
    fn budgets_distinguish_exhaustion_from_nonplanarity() {
        let limits = TcsLimits::default();
        let graph = UndirectedGraph::new(6, &K33, limits).unwrap();
        for constrained in [limits.with_max_states(23), limits.with_max_work(24)] {
            assert!(matches!(
                certify_planarity(&graph, constrained),
                Err(TcsError::LimitExceeded(_))
            ));
        }
        let result = certify_planarity(&graph, limits).unwrap();
        assert!(matches!(
            result.verify(&graph, limits.with_max_work(0)),
            Err(TcsError::LimitExceeded(_))
        ));
        let edge = UndirectedGraph::new(2, &[(0, 1)], limits).unwrap();
        assert!(matches!(
            certify_planarity(&edge, limits.with_max_work(4)),
            Err(TcsError::LimitExceeded(_))
        ));
    }

    #[test]
    fn six_vertex_graphs_match_forbidden_subgraph_classification() {
        let complete = complete_edges(6);
        let mask_of = |(u, v): (usize, usize)| {
            1_u16 << complete.binary_search(&(u.min(v), u.max(v))).unwrap()
        };
        let mut forbidden = Vec::new();
        // Only these subdivisions fit on six vertices: K5 (with or without one
        // subdivided edge) and K3,3. Enumerate their labelled edge masks directly.
        for unused in 0..6 {
            let edges: Vec<_> = complete
                .iter()
                .copied()
                .filter(|&(u, v)| u != unused && v != unused)
                .collect();
            let k5 = edges
                .iter()
                .copied()
                .map(mask_of)
                .fold(0, |set, edge| set | edge);
            forbidden.push(k5);
            for (u, v) in edges {
                forbidden.push(k5 ^ mask_of((u, v)) | mask_of((u, unused)) | mask_of((unused, v)));
            }
        }
        for part in 0_u8..64 {
            if part.count_ones() == 3 && part & 1 == 1 {
                let k33 = complete
                    .iter()
                    .copied()
                    .filter(|&(u, v)| (part >> u ^ part >> v) & 1 != 0)
                    .map(mask_of)
                    .fold(0, |set, edge| set | edge);
                forbidden.push(k33);
            }
        }
        let limits = TcsLimits::default();
        for mask in 0_u16..1 << complete.len() {
            let edges: Vec<_> = complete
                .iter()
                .copied()
                .filter(|&e| mask & mask_of(e) != 0)
                .collect();
            let graph = UndirectedGraph::new(6, &edges, limits).unwrap();
            let certificate = certify_planarity(&graph, limits).unwrap();
            let planar = !forbidden
                .iter()
                .any(|&subdivision| mask & subdivision == subdivision);
            assert_eq!(
                matches!(certificate, PlanarityCertificate::Planar(_)),
                planar,
                "{edges:?}"
            );
            assert!(
                certificate.verify(&graph, limits).unwrap(),
                "{edges:?}: {certificate:?}"
            );
        }
    }

    fn complete_edges(n: usize) -> Vec<(usize, usize)> {
        (0..n)
            .flat_map(|u| (u + 1..n).map(move |v| (u, v)))
            .collect()
    }
}
