//! Borrowed, densely indexed graphs and cancellable combinatorial algorithms.

use std::collections::BTreeSet;
use std::convert::Infallible;

use crate::{Cancelled, check_cancelled};

/// Tarjan component IDs and the inverse mapping, in reverse topological order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StrongComponents {
    /// `labels[v]` indexes the component of vertex `v` in `groups`.
    pub labels: Vec<usize>,
    /// Vertices of each component in ascending order.
    pub groups: Vec<Vec<usize>>,
}

/// Directed adjacency lists on `0..edges.len()`. Targets must be in that range.
#[derive(Debug)]
pub struct DirectedGraph<'a, Row = Vec<usize>> {
    edges: &'a [Row],
}

impl<'a, Row> DirectedGraph<'a, Row>
where
    &'a Row: IntoIterator<Item = &'a usize>,
{
    pub const fn new(edges: &'a [Row]) -> Self {
        Self { edges }
    }

    /// Tarjan components, sinks first, with vertices in ascending order.
    pub fn strongly_connected_components(&self) -> Result<StrongComponents, Cancelled> {
        self.components_with(check_cancelled)
    }

    /// For infallible structural queries that cannot return an interruption.
    #[must_use]
    pub fn components_uninterruptible(&self) -> StrongComponents {
        let Ok(groups) = self.components_with(|| Ok::<_, Infallible>(()));
        groups
    }

    fn components_with<E>(
        &self,
        poll: impl FnMut() -> Result<(), E>,
    ) -> Result<StrongComponents, E> {
        let mut membership = vec![0; self.edges.len()];
        let mut groups = Vec::new();
        lowlink(
            self.edges.len(),
            |v| (&self.edges[v]).into_iter().map(|&w| (w, None::<()>)),
            poll,
            |members, _| {
                for &v in members {
                    membership[v] = groups.len();
                }
                groups.push(Vec::with_capacity(members.len()));
            },
        )?;
        for (v, group) in membership.iter().copied().enumerate() {
            groups[group].push(v);
        }
        Ok(StrongComponents {
            labels: membership,
            groups,
        })
    }

    /// Reflexive reachability, one bit per ordered pair of vertices.
    pub fn reachability(&self) -> Result<Vec<Vec<bool>>, Cancelled> {
        let mut stack = Vec::new();
        (0..self.edges.len())
            .map(|root| {
                let mut seen = vec![false; self.edges.len()];
                seen[root] = true;
                stack.push(root);
                while let Some(v) = stack.pop() {
                    check_cancelled()?;
                    for &w in &self.edges[v] {
                        if !std::mem::replace(&mut seen[w], true) {
                            stack.push(w);
                        }
                    }
                }
                Ok(seen)
            })
            .collect()
    }
}

/// Components of an undirected graph on `0..node_count`, ordered by least vertex.
/// Each component is ascending. Neighbors must be in range and symmetric;
/// their iterators are consumed directly, without allocating adjacency lists.
#[must_use]
pub fn connected_components<I: IntoIterator<Item = usize>>(
    node_count: usize,
    neighbors: impl Fn(usize) -> I,
) -> Vec<Vec<usize>> {
    let mut seen = vec![false; node_count];
    let mut groups = Vec::new();
    for start in 0..node_count {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut group = vec![start];
        let mut cursor = 0;
        while cursor < group.len() {
            for next in neighbors(group[cursor]) {
                if !seen[next] {
                    seen[next] = true;
                    group.push(next);
                }
            }
            cursor += 1;
        }
        group.sort_unstable();
        groups.push(group);
    }
    groups
}

/// Sorted bridge identifiers in an undirected multigraph. Each vertex yields
/// `(neighbor, edge_id)` pairs; parallel edges must have distinct IDs, and
/// both ends of an edge must agree on its ID.
pub fn bridges<Id: Copy + Ord, I: Iterator<Item = (usize, Id)>>(
    vertices: usize,
    incident: impl Fn(usize) -> I,
) -> Result<Vec<Id>, Cancelled> {
    bridges_with(vertices, incident, check_cancelled)
}

/// The same bridge query for infallible structural APIs.
pub fn bridges_uninterruptible<Id: Copy + Ord, I: Iterator<Item = (usize, Id)>>(
    vertices: usize,
    incident: impl Fn(usize) -> I,
) -> Vec<Id> {
    let Ok(ids) = bridges_with(vertices, incident, || Ok::<_, Infallible>(()));
    ids
}

fn bridges_with<Id: Copy + Ord, I: Iterator<Item = (usize, Id)>, E>(
    vertices: usize,
    incident: impl Fn(usize) -> I,
    poll: impl FnMut() -> Result<(), E>,
) -> Result<Vec<Id>, E> {
    let mut ids = Vec::new();
    lowlink(
        vertices,
        |v| incident(v).map(|(w, id)| (w, Some(id))),
        poll,
        |_, incoming| ids.extend(incoming),
    )?;
    ids.sort_unstable();
    Ok(ids)
}

// Directed arcs have no ID. For an undirected DFS, ignoring just the reverse
// of the incoming tree edge makes each non-root SCC start at a bridge.
fn lowlink<Id: Copy + Eq, I: Iterator<Item = (usize, Option<Id>)>, E>(
    vertices: usize,
    adjacent: impl Fn(usize) -> I,
    mut poll: impl FnMut() -> Result<(), E>,
    mut finish: impl FnMut(&[usize], Option<Id>),
) -> Result<(), E> {
    let mut index = vec![usize::MAX; vertices];
    let mut low = vec![0; vertices];
    let mut active = Vec::new();
    let mut stacked = vec![false; vertices];
    let mut frames = Vec::new();
    let mut clock = 0;
    for root in 0..vertices {
        if index[root] != usize::MAX {
            continue;
        }
        frames.push((root, None, adjacent(root)));
        while let Some((vertex, incoming, neighbors)) = frames.last_mut() {
            poll()?;
            let v = *vertex;
            if index[v] == usize::MAX {
                index[v] = clock;
                low[v] = clock;
                clock += 1;
                active.push(v);
                stacked[v] = true;
            }
            if let Some((w, id)) = neighbors.next() {
                if id.is_some() && id == *incoming {
                    continue;
                }
                if index[w] == usize::MAX {
                    frames.push((w, id, adjacent(w)));
                } else if stacked[w] {
                    low[v] = low[v].min(index[w]);
                }
                continue;
            }
            if low[v] == index[v] {
                let start = active
                    .iter()
                    .rposition(|&w| w == v)
                    .expect("active DFS root");
                finish(&active[start..], *incoming);
                for w in active.drain(start..) {
                    stacked[w] = false;
                }
            }
            frames.pop();
            if let Some((parent, ..)) = frames.last() {
                low[*parent] = low[*parent].min(low[v]);
            }
        }
    }
    Ok(())
}

/// Additive costs for primal-dual assignment. `Default` must be zero.
/// Costs must be totally ordered; `None` signals nonrepresentable arithmetic.
pub trait AssignmentWeight: Default + Clone + PartialOrd {
    fn checked_sum(&self, rhs: &Self) -> Option<Self>;
    fn checked_difference(&self, rhs: &Self) -> Option<Self>;
}

impl AssignmentWeight for i128 {
    fn checked_sum(&self, rhs: &Self) -> Option<Self> {
        self.checked_add(*rhs)
    }
    fn checked_difference(&self, rhs: &Self) -> Option<Self> {
        self.checked_sub(*rhs)
    }
}

impl AssignmentWeight for f64 {
    fn checked_sum(&self, rhs: &Self) -> Option<Self> {
        let sum = self + rhs;
        sum.is_finite().then_some(sum)
    }
    fn checked_difference(&self, rhs: &Self) -> Option<Self> {
        let difference = self - rhs;
        difference.is_finite().then_some(difference)
    }
}

/// Failure distinct from a graph having no perfect matching.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AssignmentError {
    Cancelled(Cancelled),
    SizeOverflow,
    InvalidCost,
}

/// A square bipartite graph viewed through a `(row, column) -> Option<cost>`
/// accessor. Missing edges are forbidden; no numeric sentinel is reserved.
#[derive(Clone, Copy, Debug)]
pub struct WeightedGraph<F> {
    size: usize,
    cost: F,
}

impl<F> WeightedGraph<F> {
    pub const fn new(size: usize, cost: F) -> Self {
        Self { size, cost }
    }

    /// Hungarian assignment, returning the zero-based row matched to each
    /// column, or `None` if the graph has no perfect matching.
    pub fn minimum_assignment<W: AssignmentWeight>(
        &self,
    ) -> Result<Option<Vec<usize>>, AssignmentError>
    where
        F: Fn(usize, usize) -> Option<W>,
    {
        use AssignmentError::{InvalidCost, SizeOverflow};

        check_cancelled().map_err(AssignmentError::Cancelled)?;
        let len = self.size.checked_add(1).ok_or(SizeOverflow)?;
        let mut rows = filled(len, 0usize)?;
        let mut previous = filled(len, 0usize)?;
        let mut row_dual = filled(len, W::default())?;
        let mut col_dual = filled(len, W::default())?;
        let mut slack = filled(len, None::<W>)?;
        let mut used = filled(len, false)?;
        for row in 1..len {
            // Column zero is the unmatched root, not a priced column.
            rows[0] = row;
            slack.fill(None);
            used.fill(false);
            let mut column = 0;
            while rows[column] != 0 {
                check_cancelled().map_err(AssignmentError::Cancelled)?;
                used[column] = true;
                let active = rows[column];
                let mut next = None;
                for j in 1..len {
                    if used[j] {
                        continue;
                    }
                    if let Some(weight) = (self.cost)(active - 1, j - 1) {
                        let reduced = weight
                            .checked_difference(&row_dual[active])
                            .and_then(|d| d.checked_difference(&col_dual[j]))
                            .ok_or(InvalidCost)?;
                        if slack[j].as_ref().is_none_or(|old| &reduced < old) {
                            slack[j] = Some(reduced);
                            previous[j] = column;
                        }
                    }
                    if slack[j].is_some() && next.is_none_or(|k| slack[j] < slack[k]) {
                        next = Some(j);
                    }
                }
                let Some(next) = next else { return Ok(None) };
                let delta = slack[next].take().expect("chosen column has finite slack");
                for j in 0..len {
                    if used[j] {
                        let dual = &mut row_dual[rows[j]];
                        *dual = dual.checked_sum(&delta).ok_or(InvalidCost)?;
                        if j != 0 {
                            col_dual[j] =
                                col_dual[j].checked_difference(&delta).ok_or(InvalidCost)?;
                        }
                    } else if let Some(value) = &mut slack[j] {
                        *value = value.checked_difference(&delta).ok_or(InvalidCost)?;
                    }
                }
                column = next;
            }
            while column != 0 {
                let parent = previous[column];
                rows[column] = rows[parent];
                column = parent;
            }
        }
        rows.remove(0);
        for row in &mut rows {
            *row -= 1;
        }
        Ok(Some(rows))
    }
}

fn filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>, AssignmentError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| AssignmentError::SizeOverflow)?;
    values.resize(len, value);
    Ok(values)
}

/// A perfect elimination order of the completion and its sorted maximal cliques.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChordalFill {
    pub order: Vec<usize>,
    pub cliques: Vec<Vec<usize>>,
}

/// Eliminate by minimum live degree, breaking ties by index. The adjacency
/// sets must describe a simple undirected graph. Charge `degree²` before
/// each fill so that callers can enforce an existing domain work budget.
pub fn chordal_fill<E: From<Cancelled>>(
    mut graph: Vec<BTreeSet<usize>>,
    mut charge: impl FnMut(usize) -> Result<(), E>,
) -> Result<ChordalFill, E> {
    let mut live: BTreeSet<_> = graph
        .iter()
        .enumerate()
        .map(|(i, row)| (row.len(), i))
        .collect();
    let mut order = Vec::with_capacity(graph.len());
    let mut cliques: Vec<Vec<usize>> = Vec::new();
    while let Some((degree, v)) = live.pop_first() {
        check_cancelled()?;
        charge(degree.saturating_mul(degree))?;
        order.push(v);
        let mut neighbors = std::mem::take(&mut graph[v]);
        for &u in &neighbors {
            check_cancelled()?;
            live.remove(&(graph[u].len(), u));
            graph[u].remove(&v);
            graph[u].extend(neighbors.iter().copied().filter(|&w| w != u));
            live.insert((graph[u].len(), u));
        }
        neighbors.insert(v);
        // A larger clique covering this candidate must occur earlier.
        if !cliques.iter().any(|c| {
            c.len() >= neighbors.len() && neighbors.iter().all(|i| c.binary_search(i).is_ok())
        }) {
            cliques.push(neighbors.into_iter().collect());
        }
    }
    cliques.sort_unstable();
    Ok(ChordalFill { order, cliques })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn undirected_components_are_independent_of_neighbor_order() {
        let edges: [&[usize]; 6] = [&[5, 0, 5], &[4], &[], &[5], &[1], &[3, 0, 0]];
        let groups = connected_components(edges.len(), |v| edges[v].iter().copied());
        assert_eq!(groups, [vec![0, 3, 5], vec![1, 4], vec![2]]);
        assert!(connected_components(0, |_| []).is_empty());
    }

    #[test]
    fn components_follow_reachability_and_reverse_topological_order() {
        for mask in 0..512 {
            let edges: Vec<Vec<_>> = (0..3)
                .map(|i| (0..3).filter(|j| mask & (1 << (3 * i + j)) != 0).collect())
                .collect();
            let graph = DirectedGraph::new(&edges);
            let partition = graph.strongly_connected_components().unwrap();
            let reach = graph.reachability().unwrap();
            let mut labels = [usize::MAX; 3];
            for (id, members) in partition.groups.iter().enumerate() {
                assert!(members.is_sorted());
                for &v in members {
                    assert_eq!(std::mem::replace(&mut labels[v], id), usize::MAX);
                }
            }
            assert_eq!(partition.labels, labels);
            for i in 0..3 {
                assert_ne!(labels[i], usize::MAX);
                for j in 0..3 {
                    assert_eq!(labels[i] == labels[j], reach[i][j] && reach[j][i]);
                    assert!(!reach[i][j] || labels[i] >= labels[j]);
                }
            }
        }
    }

    #[test]
    fn deep_dfs_does_not_use_the_call_stack() {
        for n in [1024, 16384, 65536] {
            let edges: Vec<_> = (0..n).map(|i| vec![(i + 1) % n]).collect();
            let groups = DirectedGraph::new(&edges)
                .strongly_connected_components()
                .unwrap()
                .groups;
            assert_eq!(groups.len(), 1);
            assert_eq!(groups[0].len(), n);
        }
    }

    #[test]
    fn only_a_single_connecting_edge_is_a_bridge() {
        let edges = [
            vec![(1, 0), (1, 1)],
            vec![(0, 0), (0, 1), (2, 2)],
            vec![(1, 2), (2, 3)],
            vec![(4, 4)],
            vec![(3, 4)],
        ];
        let edges_at = |v: usize| edges[v].iter().copied();
        assert_eq!(bridges(edges.len(), edges_at).unwrap(), [2, 4]);
    }

    #[test]
    fn forbidden_edges_keep_slack_from_earlier_rows() {
        let weights = [[Some(-9_i128), None], [Some(-5), Some(4)]];
        let graph = WeightedGraph::new(2, |i: usize, j: usize| weights[i][j]);
        assert_eq!(graph.minimum_assignment().unwrap(), Some(vec![0, 1]));
        let missing = WeightedGraph::new(2, |_, j| (j == 0).then_some(0_i128));
        assert_eq!(missing.minimum_assignment(), Ok(None));
        let large = WeightedGraph::new(1, |_, _| Some(i128::MIN));
        assert_eq!(large.minimum_assignment().unwrap(), Some(vec![0]));
        let invalid = WeightedGraph::new(1, |_, _| Some(f64::NAN));
        assert_eq!(
            invalid.minimum_assignment(),
            Err(AssignmentError::InvalidCost)
        );
        let huge = WeightedGraph::new(usize::MAX, |_, _| Some(1_i128));
        assert_eq!(
            huge.minimum_assignment(),
            Err(AssignmentError::SizeOverflow)
        );
    }

    #[test]
    fn a_four_cycle_needs_one_fill_edge() {
        let cycle = vec![[1, 3].into(), [0, 2].into(), [1, 3].into(), [0, 2].into()];
        let mut work = crate::WorkGuard::unbounded();
        let fill = chordal_fill(cycle, |n| work.charge(n)).unwrap();
        assert_eq!(fill.order, [0, 1, 2, 3]);
        assert_eq!(fill.cliques, [vec![0, 1, 3], vec![1, 2, 3]]);
        assert_eq!(work.used(), 9);
    }

    #[test]
    fn interruption_is_not_an_empty_graph_or_an_infeasible_matching() {
        crate::with_timeout(Duration::ZERO, || {
            let edges = [vec![]];
            let graph = DirectedGraph::new(&edges);
            assert_eq!(
                graph.strongly_connected_components(),
                Err(Cancelled::timeout())
            );
            assert_eq!(
                bridges(1, |_| std::iter::empty::<(usize, usize)>()),
                Err(Cancelled::timeout())
            );
            let costs = WeightedGraph::new(1, |_, _| None::<i128>);
            assert_eq!(
                costs.minimum_assignment(),
                Err(AssignmentError::Cancelled(Cancelled::timeout()))
            );
            assert_eq!(
                chordal_fill(vec![BTreeSet::new()], |_| Ok(())),
                Err(Cancelled::timeout())
            );
        });
    }
}
