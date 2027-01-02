use std::collections::BTreeMap;

use super::UndirectedGraph;
use super::chordal::chordal_decomposition;
use super::isomorphism::{CanonicalLabeling, canonical_labeling, verify_isomorphism};
use super::treewidth::exact_treewidth;
use crate::TcsLimits;

const ORDER: usize = 5;
const ALL_VERTICES: u8 = (1 << ORDER) - 1;

#[test]
fn all_five_vertex_graphs_have_correct_width_and_chordality() {
    let limits = TcsLimits::default();
    let mut isomorphism_classes = BTreeMap::<_, (UndirectedGraph, CanonicalLabeling)>::new();
    for_each_five_vertex_graph(|graph| {
        let mut adjacency = [0; ORDER];
        for &(u, v) in graph.edges() {
            adjacency[u] |= 1 << v;
            adjacency[v] |= 1 << u;
        }
        let decomposition = exact_treewidth(&graph, limits).unwrap();
        decomposition.verify(&graph, limits).unwrap();
        assert_eq!(
            decomposition.width(),
            brute_elimination_width(adjacency, ALL_VERTICES)
        );

        let chordal = chordal_decomposition(&graph, limits).unwrap();
        assert_eq!(chordal.is_some(), !has_induced_cycle(adjacency));
        if let Some(chordal) = chordal {
            chordal.verify(&graph, limits).unwrap();
            assert_eq!(chordal.clique_tree().width(), decomposition.width());
        }

        let labels = canonical_labeling(&graph, limits).unwrap();
        labels.verify(&graph, limits).unwrap();
        let (representative, representative_labels) = isomorphism_classes
            .entry(labels.canonical_edges().to_vec())
            .or_insert_with(|| (graph.clone(), labels.clone()));
        let mut image = [0; ORDER];
        for (&u, &v) in labels
            .vertex_order()
            .iter()
            .zip(representative_labels.vertex_order())
        {
            image[u] = v;
        }
        verify_isomorphism(&graph, representative, &image, limits).unwrap();
    });
    assert_eq!(isomorphism_classes.len(), 34);
}

fn for_each_five_vertex_graph(mut test: impl FnMut(UndirectedGraph)) {
    let edges: Vec<_> = (0..ORDER)
        .flat_map(|u| (u + 1..ORDER).map(move |v| (u, v)))
        .collect();
    for mask in 0..1 << edges.len() {
        let present: Vec<_> = edges
            .iter()
            .enumerate()
            .filter_map(|(i, &edge)| (mask & (1 << i) != 0).then_some(edge))
            .collect();
        test(UndirectedGraph::new(ORDER, &present, TcsLimits::default()).unwrap());
    }
}

fn brute_elimination_width(adjacency: [u8; ORDER], active: u8) -> usize {
    if active == 0 {
        return 0;
    }
    (0..ORDER)
        .filter(|&v| active & (1 << v) != 0)
        .map(|v| {
            let neighbors = adjacency[v] & active;
            let mut filled = adjacency;
            for (u, row) in filled.iter_mut().enumerate() {
                if neighbors & (1 << u) != 0 {
                    *row |= neighbors & !(1 << u);
                }
            }
            (neighbors.count_ones() as usize)
                .max(brute_elimination_width(filled, active & !(1 << v)))
        })
        .min()
        .unwrap()
}

fn has_induced_cycle(adjacency: [u8; ORDER]) -> bool {
    // A simple 2-regular graph on four or five vertices can only be one cycle.
    (0..=ALL_VERTICES).any(|mask| {
        mask.count_ones() >= 4
            && adjacency
                .iter()
                .enumerate()
                .all(|(v, &row)| mask & (1 << v) == 0 || (row & mask).count_ones() == 2)
    })
}
