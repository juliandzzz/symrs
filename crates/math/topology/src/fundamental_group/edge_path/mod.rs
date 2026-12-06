//! Spanning-tree presentations and maps induced by simplicial inclusions.

use crate::complex::{CwComplex, OrientedEdge, SimplicialComplex};
use crate::{Result, TopologyError};

use super::{GroupLetter, GroupPresentation, van_kampen};

/// Present the fundamental group of a nonempty connected simplicial complex.
///
/// Non-tree edges give the generators in simplex order; each triangle gives
/// an oriented boundary word. Higher simplices do not change the presentation.
///
/// # Errors
/// Returns [`TopologyError::Disconnected`] for an empty or disconnected complex.
pub fn simplicial_fundamental_group(complex: &SimplicialComplex) -> Result<GroupPresentation> {
    let skeleton = SimplicialSkeleton::new(complex);
    let tree = skeleton.tree([])?;
    Ok(skeleton.presentation(&tree))
}

/// Present the fundamental group of a nonempty connected CW complex from its 2-skeleton.
///
/// Non-tree edges give generators in cell order; relators are the oriented
/// attaching words projected through the spanning tree. Incidence matrices
/// alone do not retain the order of the letters in an attaching word.
///
/// # Errors
/// Returns an error for an empty or disconnected complex, or for nonempty
/// 1- or 2-cell sets without explicit attaching data.
pub fn cw_fundamental_group(complex: &CwComplex) -> Result<GroupPresentation> {
    let (vertices, edges, words) = complex.two_skeleton()?;
    let tree = TreeProjection::new(vertices, edges, [])?;
    let relators = words
        .iter()
        .map(|word| word.iter().filter_map(|&edge| tree.letter(edge)).collect());
    Ok(GroupPresentation::from_relators(
        tree.generator_count,
        relators,
    ))
}

/// Present the group of two connected simplicial complexes glued along a nonempty subcomplex.
///
/// Vertex labels specify both inclusions; only simplices in `common` are glued.
/// Each side uses a spanning tree extending the chosen forest in `common`.
/// When the overlap is disconnected, each component after the first contributes
/// a bridge generator, used to identify its generator images up to conjugation.
///
/// # Errors
/// Returns an error if `left` or `right` is empty or disconnected, `common` is
/// empty or not included in both sides, or the combined generator count overflows.
pub fn simplicial_van_kampen(
    left: &SimplicialComplex,
    right: &SimplicialComplex,
    common: &SimplicialComplex,
) -> Result<GroupPresentation> {
    let common = SimplicialSkeleton::new(common);
    let (forest, components) =
        TreeProjection::forest(common.complex.simplices(0).len(), &common.edges, [])?;
    let left_edges = included_edges(common.complex, left)?;
    let right_edges = included_edges(common.complex, right)?;
    let left = SimplicialSkeleton::new(left);
    let right = SimplicialSkeleton::new(right);
    let left_tree = left.tree(forest.image_tree_edges(&left_edges))?;
    let right_tree = right.tree(forest.image_tree_edges(&right_edges))?;
    let mut right_group = right.presentation(&right_tree);
    let mut right_images = forest.generator_images(&right_tree, &right_edges);
    add_bridges(
        &common,
        &forest,
        &components,
        &mut right_group,
        &mut right_images,
    )?;
    van_kampen(
        &left.presentation(&left_tree),
        &right_group,
        &forest.generator_images(&left_tree, &left_edges),
        &right_images,
    )
}

fn add_bridges(
    common: &SimplicialSkeleton<'_>,
    forest: &TreeProjection,
    components: &[usize],
    right: &mut GroupPresentation,
    images: &mut [Vec<GroupLetter>],
) -> Result<()> {
    let base_component = components[0];
    let mut bridges = vec![None; components.len()];
    for (vertex, &root) in components.iter().enumerate() {
        if vertex == root && root != base_component {
            bridges[root] = Some(GroupLetter {
                generator: right.generator_count,
                inverse: false,
            });
            right.generator_count = right
                .generator_count
                .checked_add(1)
                .ok_or(TopologyError::SizeOverflow)?;
        }
    }
    let non_tree_edges = common
        .edges
        .iter()
        .zip(&forest.generators)
        .filter_map(|(edge, id)| id.map(|_| edge));
    for (&[vertex, _], image) in non_tree_edges.zip(images) {
        if let Some(bridge) = bridges[components[vertex]] {
            image.insert(0, bridge);
            image.push(bridge.inverted());
        }
    }
    Ok(())
}

struct SimplicialSkeleton<'a> {
    complex: &'a SimplicialComplex,
    edges: Vec<[usize; 2]>,
}

impl<'a> SimplicialSkeleton<'a> {
    fn new(complex: &'a SimplicialComplex) -> Self {
        let edges = (0..complex.simplices(1).len())
            .map(|index| {
                let mut endpoints = [0; 2];
                for (vertex, negative) in complex.facets_of(1, index) {
                    endpoints[usize::from(!negative)] = vertex;
                }
                endpoints
            })
            .collect();
        Self { complex, edges }
    }

    fn tree(&self, first: impl IntoIterator<Item = usize>) -> Result<TreeProjection> {
        TreeProjection::new(self.complex.simplices(0).len(), &self.edges, first)
    }

    fn presentation(&self, tree: &TreeProjection) -> GroupPresentation {
        let relators = (0..self.complex.simplices(2).len()).map(|index| {
            // Deleting vertices 0, 1, 2 gives the closed walk bc, ca, ab with incidence signs.
            self.complex
                .facets_of(2, index)
                .filter_map(|(edge, reversed)| tree.letter(OrientedEdge { edge, reversed }))
                .collect()
        });
        GroupPresentation::from_relators(tree.generator_count, relators)
    }
}

struct TreeProjection {
    generators: Vec<Option<usize>>,
    generator_count: usize,
}

impl TreeProjection {
    fn new(
        vertices: usize,
        edges: &[[usize; 2]],
        first: impl IntoIterator<Item = usize>,
    ) -> Result<Self> {
        let (tree, roots) = Self::forest(vertices, edges, first)?;
        if roots.iter().any(|&root| root != roots[0]) {
            return Err(TopologyError::Disconnected);
        }
        Ok(tree)
    }

    fn forest(
        vertices: usize,
        edges: &[[usize; 2]],
        first: impl IntoIterator<Item = usize>,
    ) -> Result<(Self, Vec<usize>)> {
        if vertices == 0 {
            return Err(TopologyError::Disconnected);
        }
        let mut tree = vec![false; edges.len()];
        let mut roots: Vec<_> = (0..vertices).collect();
        let mut sizes = vec![1usize; vertices];
        let mut components = vertices;
        for edge in first.into_iter().chain(0..edges.len()) {
            let [from, to] = edges[edge];
            let (mut a, mut b) = (root(&mut roots, from), root(&mut roots, to));
            if a == b {
                continue;
            }
            if sizes[a] < sizes[b] {
                std::mem::swap(&mut a, &mut b);
            }
            roots[b] = a;
            sizes[a] += sizes[b];
            tree[edge] = true;
            components -= 1;
            if components == 1 {
                break;
            }
        }
        for vertex in 0..vertices {
            roots[vertex] = root(&mut roots, vertex);
        }
        let mut generator_count = 0;
        let generators = tree
            .into_iter()
            .map(|in_tree| {
                if in_tree {
                    None
                } else {
                    let id = generator_count;
                    generator_count += 1;
                    Some(id)
                }
            })
            .collect();
        Ok((
            Self {
                generators,
                generator_count,
            },
            roots,
        ))
    }

    fn letter(&self, edge: OrientedEdge) -> Option<GroupLetter> {
        self.generators[edge.edge].map(|generator| GroupLetter {
            generator,
            inverse: edge.reversed,
        })
    }

    fn image_tree_edges<'a>(&'a self, edges: &'a [usize]) -> impl Iterator<Item = usize> + 'a {
        self.generators
            .iter()
            .zip(edges)
            .filter_map(|(generator, &edge)| generator.is_none().then_some(edge))
    }

    fn generator_images(&self, target: &Self, edges: &[usize]) -> Vec<Vec<GroupLetter>> {
        self.generators
            .iter()
            .zip(edges)
            .filter_map(|(generator, &edge)| {
                generator.map(|_| {
                    target
                        .letter(OrientedEdge {
                            edge,
                            reversed: false,
                        })
                        .into_iter()
                        .collect()
                })
            })
            .collect()
    }
}

fn included_edges(common: &SimplicialComplex, target: &SimplicialComplex) -> Result<Vec<usize>> {
    common
        .validate_inclusion(target)
        .map_err(|_| TopologyError::InvalidGroupHomomorphism)?;
    Ok(common
        .simplices(1)
        .iter()
        .map(|edge| {
            target
                .simplices(1)
                .binary_search(edge)
                .expect("validated inclusion")
        })
        .collect())
}

fn root(roots: &mut [usize], mut index: usize) -> usize {
    while roots[index] != index {
        roots[index] = roots[roots[index]];
        index = roots[index];
    }
    index
}
