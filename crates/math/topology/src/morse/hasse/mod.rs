//! Sparse, signed codimension-one incidences and acyclic orientation.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::ops::Range;

use symrs_core::check_cancelled;

use crate::complex::SimplicialComplex;
use crate::{Result, TopologyError};

use super::Cell;

#[derive(Clone, Copy, Debug)]
pub(super) struct Arrow {
    pub(super) target: usize,
    pub(super) negative: bool,
}

#[derive(Clone, Debug)]
pub(super) struct HasseGraph {
    offsets: Vec<usize>,
    outgoing: Vec<Vec<Arrow>>,
}

impl HasseGraph {
    pub(super) fn from_complex(complex: &SimplicialComplex) -> Result<Self> {
        check_cancelled()?;
        let degrees = complex.dimension().map_or(0, |degree| degree + 1);
        let mut offsets = vec![0usize];
        let mut outgoing = Vec::new();
        for degree in 0..degrees {
            let count = complex.simplices(degree).len();
            let end = offsets[degree]
                .checked_add(count)
                .ok_or(TopologyError::SizeOverflow)?;
            offsets.push(end);
            if degree == 0 {
                outgoing.resize_with(count, Vec::new);
                continue;
            }
            let start = offsets[degree - 1];
            for index in 0..count {
                check_cancelled()?;
                outgoing.push(
                    complex
                        .facets_of(degree, index)
                        .map(|(face, negative)| Arrow {
                            target: start + face,
                            negative,
                        })
                        .collect(),
                );
            }
        }
        Ok(Self { offsets, outgoing })
    }

    pub(super) fn degrees(&self) -> usize {
        self.offsets.len() - 1
    }

    pub(super) fn len(&self) -> usize {
        self.outgoing.len()
    }

    pub(super) fn degree_range(&self, degree: usize) -> Range<usize> {
        self.offsets[degree]..self.offsets[degree + 1]
    }

    pub(super) fn id(&self, cell: Cell) -> Result<usize> {
        let Cell { degree, index } = cell;
        if degree < self.degrees() && index < self.degree_range(degree).len() {
            Ok(self.offsets[degree] + index)
        } else {
            Err(TopologyError::InvalidCell { degree, index })
        }
    }

    pub(super) fn arrows(&self, id: usize) -> &[Arrow] {
        &self.outgoing[id]
    }

    pub(super) fn reverse(&mut self, high: usize, low: usize) -> bool {
        let Some(position) = self.outgoing[high]
            .iter()
            .position(|arrow| arrow.target == low)
        else {
            return false;
        };
        self.reverse_at(high, position);
        true
    }

    pub(super) fn topological_order(&self) -> Result<Vec<usize>> {
        let mut indegree = vec![0usize; self.len()];
        for arrow in self.outgoing.iter().flatten() {
            indegree[arrow.target] += 1;
        }
        let mut ready: VecDeque<_> = (0..self.len()).filter(|&id| indegree[id] == 0).collect();
        let mut order = Vec::with_capacity(self.len());
        while let Some(id) = ready.pop_front() {
            check_cancelled()?;
            order.push(id);
            for arrow in &self.outgoing[id] {
                let degree = &mut indegree[arrow.target];
                *degree -= 1;
                if *degree == 0 {
                    ready.push_back(arrow.target);
                }
            }
        }
        if order.len() != self.len() {
            return Err(TopologyError::MorseCycle);
        }
        Ok(order)
    }

    pub(super) fn greedy(&mut self) -> (Vec<(Cell, Cell)>, Vec<bool>) {
        let mut pairs = Vec::new();
        let mut matched = vec![false; self.len()];
        let mut seen = vec![0; self.len()];
        let mut search_id = 0;
        let mut stack = Vec::new();
        for high in 0..self.len() {
            if matched[high] {
                continue;
            }
            for position in 0..self.outgoing[high].len() {
                let low = self.outgoing[high][position].target;
                if matched[low] {
                    continue;
                }
                search_id += 1;
                if self.has_alternate_path(high, low, &mut seen, search_id, &mut stack) {
                    continue;
                }
                self.reverse_at(high, position);
                matched[low] = true;
                matched[high] = true;
                pairs.push((self.cell(low), self.cell(high)));
                break;
            }
        }
        (pairs, matched)
    }

    pub(super) fn coreduction(&self) -> Result<Vec<(Cell, Cell)>> {
        let mut cofaces = vec![Vec::new(); self.len()];
        for (high, facets) in self.outgoing.iter().enumerate() {
            check_cancelled()?;
            for arrow in facets {
                cofaces[arrow.target].push(high);
            }
        }
        let mut remaining: Vec<_> = self.outgoing.iter().map(Vec::len).collect();
        let mut retired = vec![false; self.len()];
        let mut frontier: BinaryHeap<_> = remaining
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, count)| count <= 1)
            .map(|(id, count)| (count, Reverse(id)))
            .collect();
        let mut pairs = Vec::new();
        while let Some((count, Reverse(high))) = frontier.pop() {
            check_cancelled()?;
            if retired[high] || remaining[high] != count {
                continue;
            }
            let low = self.outgoing[high]
                .iter()
                .map(|arrow| arrow.target)
                .find(|&id| !retired[id]);
            if let Some(low) = low {
                pairs.push((self.cell(low), self.cell(high)));
            }
            for id in std::iter::once(high).chain(low) {
                retired[id] = true;
                for &coface in &cofaces[id] {
                    if !retired[coface] {
                        remaining[coface] -= 1;
                        if remaining[coface] <= 1 {
                            frontier.push((remaining[coface], Reverse(coface)));
                        }
                    }
                }
            }
        }
        debug_assert!(retired.into_iter().all(|is_retired| is_retired));
        Ok(pairs)
    }

    fn cell(&self, id: usize) -> Cell {
        let degree = self.offsets.partition_point(|&offset| offset <= id) - 1;
        Cell {
            degree,
            index: id - self.offsets[degree],
        }
    }

    fn reverse_at(&mut self, high: usize, position: usize) {
        let arrow = self.outgoing[high].swap_remove(position);
        self.outgoing[arrow.target].push(Arrow {
            target: high,
            negative: !arrow.negative,
        });
    }

    fn has_alternate_path(
        &self,
        high: usize,
        low: usize,
        seen: &mut [usize],
        search_id: usize,
        stack: &mut Vec<usize>,
    ) -> bool {
        stack.clear();
        stack.push(high);
        while let Some(id) = stack.pop() {
            for arrow in &self.outgoing[id] {
                let next = arrow.target;
                if next == low {
                    if id != high {
                        return true;
                    }
                    continue;
                }
                if seen[next] != search_id {
                    seen[next] = search_id;
                    stack.push(next);
                }
            }
        }
        false
    }
}
