//! Symbolic KKT elimination. Each column includes its (possibly zero) diagonal.

use std::ops::Range;

use crate::ad::SparsityPattern;

use super::linear::{Degrees, IndexSet};

pub(super) struct Columns {
    order: Vec<usize>,
    rows: Vec<usize>,
    offsets: Vec<usize>,
    pairs: Vec<bool>,
    updates: Vec<Range<usize>>,
    starts: Vec<usize>,
    hessian: Vec<(usize, usize)>,
    jacobian: Vec<(usize, usize)>,
    diagonal: Vec<usize>,
}

impl Columns {
    pub(super) fn analyze(hessian: &SparsityPattern, jacobian: &SparsityPattern) -> Self {
        let n = hessian.rows();
        let mut graph = adjacency(hessian, jacobian);
        let size = graph.len();
        let mut lengths = Degrees::new(graph.iter().map(IndexSet::len));
        let mut order = Vec::with_capacity(size);
        let mut offsets = Vec::with_capacity(size + 1);
        let mut rows = Vec::with_capacity(
            hessian.column_indices().len() + jacobian.column_indices().len() + size,
        );
        while let Some(i) = lengths.pop() {
            let (front, partner) = eliminate_front(i, n, &mut graph, &mut lengths);
            offsets.push(rows.len());
            order.push(i);
            rows.push(i);
            if let Some(j) = partner {
                rows.push(j);
                rows.extend(front.indices());
                offsets.push(rows.len());
                order.push(j);
                rows.push(j);
            }
            rows.extend(front.indices());
        }
        offsets.push(rows.len());
        let mut inverse = vec![0; size];
        for (k, &original) in order.iter().enumerate() {
            inverse[original] = k;
        }
        for row in &mut rows {
            *row = inverse[*row];
        }
        for bounds in offsets.windows(2) {
            rows[bounds[0]..bounds[1]].sort_unstable();
        }
        // Adjacent columns can pivot together whenever their tails match,
        // even at a boundary between two reserved fronts.
        let pairs = offsets
            .windows(3)
            .map(|w| rows[w[0] + 1..w[1]] == rows[w[1]..w[2]])
            .chain([false])
            .collect();
        // Resolve every source coordinate once, never during numerical assembly.
        let slot = |i: usize, j: usize| {
            let (i, j) = (inverse[i], inverse[j]);
            let col = i.min(j);
            let base = offsets[col];
            base + rows[base..offsets[col + 1]]
                .binary_search(&i.max(j))
                .expect("original entry in filled pattern")
        };
        let hessian = entries(hessian)
            .filter(|&(i, j, _)| i >= j)
            .map(|(i, j, src)| (slot(i, j), src))
            .collect();
        let jacobian = entries(jacobian)
            .map(|(i, j, _)| (slot(n + i, j), i))
            .collect();
        let diagonal = inverse.into_iter().map(|j| offsets[j]).collect();
        let (starts, updates) = update_schedule(&rows, &offsets);
        Self {
            order,
            rows,
            offsets,
            pairs,
            updates,
            starts,
            hessian,
            jacobian,
            diagonal,
        }
    }

    pub(super) fn scatter(
        &self,
        values: &mut [f64],
        hessian: &[f64],
        jacobian: &[f64],
        scales: &[f64],
        diagonal: &[f64],
    ) {
        for &(slot, src) in &self.hessian {
            values[slot] = hessian[src];
        }
        for (&(slot, i), &value) in self.jacobian.iter().zip(jacobian) {
            values[slot] = scales[i] * value;
        }
        let primal = self.order.len() - diagonal.len();
        for (&slot, &entry) in self.diagonal[primal..].iter().zip(diagonal) {
            values[slot] = entry;
        }
    }

    pub(super) fn value_buffer(&self) -> Vec<f64> {
        vec![0.0; self.rows.len()]
    }

    pub(super) fn permutation(&self) -> impl ExactSizeIterator<Item = (usize, usize)> {
        self.order.iter().copied().enumerate()
    }

    pub(super) fn original(&self, column: usize) -> usize {
        self.order[column]
    }

    pub(super) fn slots(&self, range: Range<usize>) -> impl Iterator<Item = (usize, usize)> {
        range.clone().zip(self.rows[range].iter().copied())
    }

    pub(super) fn column(&self, k: usize) -> Range<usize> {
        self.offsets[k]..self.offsets[k + 1]
    }

    pub(super) fn updates(&self, k: usize) -> &[Range<usize>] {
        &self.updates[self.starts[k]..self.starts[k + 1]]
    }

    pub(super) fn can_pair(&self, k: usize) -> bool {
        self.pairs[k]
    }
}

fn adjacency(hessian: &SparsityPattern, jacobian: &SparsityPattern) -> Vec<IndexSet> {
    let n = hessian.rows();
    let size = n + jacobian.rows();
    let mut graph = vec![IndexSet::default(); size];
    // Self edges keep isolated unknowns in the queue, including free multipliers.
    for (i, neighbors) in graph.iter_mut().enumerate() {
        neighbors.toggle(i);
    }
    for (row, col, _) in entries(hessian).filter(|&(i, j, _)| i > j) {
        graph[row].toggle(col);
        graph[col].toggle(row);
    }
    for (row, col, _) in entries(jacobian) {
        graph[n + row].toggle(col);
        graph[col].toggle(n + row);
    }
    graph
}

fn eliminate_front(
    i: usize,
    primal: usize,
    graph: &mut [IndexSet],
    lengths: &mut Degrees,
) -> (IndexSet, Option<usize>) {
    let mut front = std::mem::take(&mut graph[i]);
    front.remove(i);
    // Reserve a second pivot for a small/zero diagonal, but never pull a
    // wide constraint or arrowhead hub forward just to enable a swap.
    // Prefer a primal-dual pair among equally sparse candidates.
    let partner = lengths
        .shortest(&front, |j| (i < primal) != (j < primal))
        .filter(|&j| graph[j].len() <= 2 * front.len() + 2);
    if let Some(j) = partner {
        lengths.set(j, 0);
        front.union(&graph[j]);
        front.remove(i);
        front.remove(j);
    }
    for k in front.indices() {
        let neighbors = &mut graph[k];
        neighbors.remove(i);
        if let Some(j) = partner {
            neighbors.remove(j);
        }
        neighbors.union(&front);
        lengths.set(k, neighbors.len());
    }
    (front, partner)
}

fn entries(pattern: &SparsityPattern) -> impl Iterator<Item = (usize, usize, usize)> {
    pattern
        .row_offsets()
        .windows(2)
        .enumerate()
        .flat_map(move |(i, bounds)| {
            (bounds[0]..bounds[1]).map(move |p| (i, pattern.column_indices()[p], p))
        })
}

// A previous column contributes its suffix starting at row k to Schur column k.
// Transpose these links once in elimination order, excluding the diagonal itself.
fn update_schedule(rows: &[usize], offsets: &[usize]) -> (Vec<usize>, Vec<Range<usize>>) {
    let mut starts = vec![0; offsets.len()];
    for &i in rows {
        starts[i + 1] += 1;
    }
    for i in 1..starts.len() {
        starts[i] = starts[i] - 1 + starts[i - 1];
    }
    let mut cursor = starts.clone();
    let mut updates = vec![0..0; rows.len() + 1 - offsets.len()];
    for span in offsets.windows(2) {
        for p in span[0] + 1..span[1] {
            let next = &mut cursor[rows[p]];
            updates[*next] = p..span[1];
            *next += 1;
        }
    }
    (starts, updates)
}
