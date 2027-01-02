//! Schouten selections on metric contractions. A row is a signed sum of
//! bijections between the two sides of a cut, not a particular matching.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;

use crate::budget::{Budget, TensorError};
use crate::group::next_subset;
use crate::model::{Label, TensorHead, TensorProduct, Variance};

/// A trace word g_{uv} (R_{ab}{}^{ab})^k seeds a (2k+1)-minor.
/// Alternating the first pair of every curvature and u gives an identity
/// in *every* dimension below 2k+1, not just the adjacent dimension.
pub(super) fn curvature_minor(product: &TensorProduct, dimension: usize) -> Option<Vec<usize>> {
    Diagram::new(product, Variance::Covariant)?.curvature_minor(dimension)
}

/// Selected skew pairs already act on rows. The opposite skew pairs act
/// on adjacent values, preserving signed summands. Only double links fix a
/// row coset under these swaps. Double pairs precede single endpoints.
pub(super) fn column_orbit(permutation: &[usize], [rows, cols]: [usize; 2]) -> Option<BigRational> {
    let mut seen = vec![false; 2 * cols];
    for &value in permutation.iter().filter(|&&v| v < 2 * cols) {
        if value % 2 == 1 && !seen[value - 1] {
            return None;
        }
        seen[value] = true;
    }
    let fixed = permutation[..2 * rows]
        .as_chunks::<2>()
        .0
        .iter()
        .filter(|[a, b]| a / 2 == b / 2 && a / 2 < cols)
        .count();
    Some(BigRational::from_integer(BigInt::from(1) << (cols - fixed)))
}

#[derive(Default)]
pub(super) struct Cuts {
    by_heads: BTreeMap<Vec<TensorHead>, BTreeSet<Vec<usize>>>,
}

pub(super) enum Selections<'a> {
    General,
    Metric(Vec<Vec<usize>>),
    Curvature(Diagram<'a>),
}

impl Cuts {
    /// If one side consists solely of inverse metric bridges, alternating
    /// their endpoints is the transpose of alternating the opposite slots.
    /// Selecting both ends of a symmetric bridge gives zero identically.
    pub(super) fn selections<'a>(
        &mut self,
        product: &'a TensorProduct,
        rank: usize,
        budget: &mut Budget,
    ) -> Result<Selections<'a>, TensorError> {
        for variance in [Variance::Covariant, Variance::Contravariant] {
            let Some(graph) = Diagram::new(product, variance) else {
                continue;
            };
            if let Some(cuts) = graph.top_form_cuts(rank)? {
                return Ok(Selections::Metric(cuts));
            }
            let heads = product.factors().iter().map(|f| f.head().clone()).collect();
            if graph.closed_curvature() {
                if rank == 2 {
                    return Ok(Selections::Metric(vec![graph.first_skew_pair()]));
                }
                // These cuts span the whole block, not just this matching.
                if self.by_heads.insert(heads, BTreeSet::new()).is_some() {
                    return Ok(Selections::Metric(Vec::new()));
                }
                return Ok(Selections::Curvature(graph));
            }
            let seen = self.by_heads.entry(heads).or_default();
            return graph
                .representatives(rank, seen, budget)
                .map(Selections::Metric);
        }
        Ok(Selections::General)
    }
}

impl Diagram<'_> {
    fn first_skew_pair(&self) -> Vec<usize> {
        let start = self.heads[0].1 - 4;
        self.slots[start..start + 2].to_vec()
    }

    /// Closed metric words in R and ∇R share a single cut space per multiset
    /// of heads. The two sides of the determinant are independently skew.
    pub(super) fn visit_curvature(
        &self,
        rank: usize,
        labels: &[Label],
        budget: &mut Budget,
        mut visit: impl FnMut(&[Label], &[usize], [usize; 2], &mut Budget) -> Result<(), TensorError>,
    ) -> Result<(), TensorError> {
        if self.groups.len() < rank || self.heads.len() * 2 < rank {
            return Ok(());
        }
        // Each local skew set has size at most two. A spanning layout puts
        // one color on each curvature pair, leaving every derivative uncut.
        // See the exhaustive local Bianchi span test for the rank-4/5 proof.
        let mut counts = vec![[0, 0]; self.heads.len()];
        let pairs = self
            .groups
            .iter()
            .map(|edge| {
                [
                    labels[self.slots[edge[0]]].clone(),
                    labels[self.slots[edge[1]]].clone(),
                ]
            })
            .collect::<Vec<_>>();
        let mut labels = labels.to_vec();
        let mut remaining = [rank; 2];
        let mut depth = 0;
        let mut choice = 0;
        loop {
            budget.relation_steps(1)?;
            if depth == counts.len() {
                if self.first_orientation(&counts) {
                    let layout = CutLayout::new(&self.heads, &counts);
                    layout.matchings(&self.slots, &pairs, &mut labels, budget, &mut visit)?;
                }
            } else if choice < 9 {
                let pair = [choice / 3, choice % 3];
                choice += 1;
                let capacity = 2 * (counts.len() - depth - 1);
                if (0..2).any(|s| pair[s] > remaining[s] || remaining[s] - pair[s] > capacity)
                    || (depth > 0
                        && self.heads[depth - 1] == self.heads[depth]
                        && pair < counts[depth - 1])
                {
                    continue;
                }
                counts[depth] = pair;
                for s in 0..2 {
                    remaining[s] -= pair[s];
                }
                depth += 1;
                choice = 0;
                continue;
            }
            if depth == 0 {
                return Ok(());
            }
            depth -= 1;
            let pair = counts[depth];
            for s in 0..2 {
                remaining[s] += pair[s];
            }
            choice = 3 * pair[0] + pair[1] + 1;
        }
    }

    // Transposition has no effect on a determinant. Sort the two-color
    // counts again within equal heads to compare the two representatives.
    fn first_orientation(&self, counts: &[[usize; 2]]) -> bool {
        let mut transpose: Vec<_> = counts.iter().map(|&[a, b]| [b, a]).collect();
        let mut rest = transpose.as_mut_slice();
        for group in self.heads.chunk_by(|a, b| a == b) {
            let (block, tail) = rest.split_at_mut(group.len());
            block.sort_unstable();
            rest = tail;
        }
        counts <= transpose.as_slice()
    }
}

struct CutLayout {
    sides: [Vec<usize>; 2],
    doubles: [usize; 2],
    uncut: Vec<usize>,
    skew: Vec<[usize; 2]>,
}

impl CutLayout {
    fn new(heads: &[(&TensorHead, usize)], counts: &[[usize; 2]]) -> Self {
        let mut sides = [Vec::new(), Vec::new()];
        let mut singles = [Vec::new(), Vec::new()];
        let mut uncut = Vec::new();
        let mut skew = Vec::new();
        let mut start = 0;
        for ((_, width), count) in heads.iter().zip(counts) {
            let end = start + width;
            uncut.extend(start..end - 4);
            for side in 0..2 {
                let i = end - 4 + side * 2;
                match count[side] {
                    2 => sides[side].extend([i, i + 1]),
                    1 => {
                        singles[side].push(i);
                        uncut.push(i + 1);
                    }
                    _ => {
                        skew.push([i, i + 1]);
                        uncut.extend([i, i + 1]);
                    }
                }
            }
            start = end;
        }
        let doubles = sides.each_ref().map(|slots| slots.len() / 2);
        for (side, tail) in sides.iter_mut().zip(singles) {
            side.extend(tail);
        }
        Self {
            sides,
            doubles,
            uncut,
            skew,
        }
    }

    fn matchings(
        &self,
        slots: &[usize],
        pairs: &[[Label; 2]],
        labels: &mut [Label],
        budget: &mut Budget,
        visit: &mut impl FnMut(&[Label], &[usize], [usize; 2], &mut Budget) -> Result<(), TensorError>,
    ) -> Result<(), TensorError> {
        let rank = self.sides[0].len();
        let selected: Vec<_> = self.sides[0].iter().map(|&i| slots[i]).collect();
        for (side, axes) in self.sides.iter().enumerate() {
            for (i, &axis) in axes.iter().enumerate() {
                labels[slots[axis]] = pairs[i][side].clone();
            }
        }
        // Mixed radices m−1, m−3, … choose the partner of the next unused
        // endpoint. A lex-minimal matching has ordered partners at each
        // untouched skew pair. A self-loop on such a pair vanishes.
        let mut digits = vec![0; self.uncut.len() / 2];
        let mut order = self.uncut.clone();
        let mut mate = vec![0; slots.len()];
        loop {
            budget.relation_steps(1)?;
            order.copy_from_slice(&self.uncut);
            for (i, &digit) in digits.iter().enumerate() {
                let j = 2 * i + 1;
                order.swap(j, j + digit);
                let [a, b] = [order[j - 1], order[j]];
                mate[a] = b;
                mate[b] = a;
            }
            if self.skew.iter().all(|&[a, b]| mate[a] < mate[b]) {
                for (&[a, b], edge) in order.as_chunks::<2>().0.iter().zip(&pairs[rank..]) {
                    labels[slots[a]] = edge[0].clone();
                    labels[slots[b]] = edge[1].clone();
                }
                visit(labels, &selected, self.doubles, budget)?;
            }
            let Some(i) = digits
                .iter()
                .enumerate()
                .rposition(|(i, &d)| d + 2 < order.len() - 2 * i)
            else {
                return Ok(());
            };
            digits[i] += 1;
            digits[i + 1..].fill(0);
        }
    }
}

pub(super) struct Diagram<'a> {
    groups: Vec<Vec<usize>>,
    slots: Vec<usize>,
    heads: Vec<(&'a TensorHead, usize)>,
    tags: Vec<usize>,
    free: usize,
}

impl<'a> Diagram<'a> {
    fn new(product: &'a TensorProduct, variance: Variance) -> Option<Self> {
        let mut positions = BTreeMap::new();
        let mut heads = Vec::new();
        let mut edges = Vec::new();
        let mut slots = Vec::new();
        let mut bridge = None;
        let mut offset = 0;
        for factor in product.factors() {
            let indices = factor.indices();
            if indices.iter().all(|index| index.variance() == variance) {
                heads.push((factor.head(), indices.len()));
                for (i, index) in indices.iter().enumerate() {
                    positions.insert(index.label(), slots.len());
                    slots.push(offset + i);
                }
            } else if factor.head().is_metric()
                && *bridge.get_or_insert(factor.head()) == factor.head()
            {
                edges.push([indices[0].label(), indices[1].label()]);
            } else {
                return None;
            }
            offset += indices.len();
        }
        if edges.is_empty() {
            return None;
        }
        let mut groups = Vec::new();
        let mut tags = vec![0; slots.len()];
        for [left, right] in edges {
            groups.push(vec![positions.remove(left)?, positions.remove(right)?]);
        }
        // 0 and 1 mark the cut sides; free labels are ordered as in the
        // common signature. Uncut edges are exchangeable anonymous pairs.
        let free = positions.len() + 2;
        for (i, &slot) in positions.values().enumerate() {
            tags[slot] = 2 + i;
            groups.push(vec![slot]);
        }
        for (i, group) in groups
            .iter()
            .enumerate()
            .filter(|(_, group)| group.len() == 2)
        {
            for &slot in group {
                tags[slot] = free + i;
            }
        }
        Some(Self {
            groups,
            slots,
            heads,
            tags,
            free,
        })
    }

    fn closed_curvature(&self) -> bool {
        self.groups.iter().all(|edge| edge.len() == 2)
            && self.heads.iter().all(|(head, _)| {
                head.bianchi_offset() == Some(0)
                    || (head.bianchi_offset() == Some(1)
                        && head.differential_bianchi_slot() == Some(0))
            })
    }

    fn curvature_minor(self, dimension: usize) -> Option<Vec<usize>> {
        let mut partner = vec![None; self.slots.len()];
        for group in &self.groups {
            if let &[a, b] = group.as_slice() {
                partner[a] = Some(b);
                partner[b] = Some(a);
            }
        }
        let mut start = 0;
        let mut selected = Vec::new();
        let mut free = None;
        for (head, width) in self.heads {
            if head.is_metric() && free.is_none() && partner[start..start + 2] == [None, None] {
                free = Some(self.slots[start]);
            } else if head.bianchi_offset() == Some(0)
                && (start + 2..start + 4).contains(&partner[start]?)
                && (start + 2..start + 4).contains(&partner[start + 1]?)
            {
                selected.extend_from_slice(&self.slots[start..start + 2]);
            } else {
                return None;
            }
            start += width;
        }
        selected.push(free?);
        (selected.len() > dimension).then_some(selected)
    }

    /// For an alternating d-slot block A, only A plus one outside axis x is
    /// needed. Its Schouten identity is T = sum_{a in A} (a x)T. Applying
    /// Alt(S) with x in S minus A moves |S intersection A| copies of -Alt(S)T
    /// to the left; every remaining term increases the overlap with A by one.
    fn top_form_cuts(&self, rank: usize) -> Result<Option<Vec<Vec<usize>>>, TensorError> {
        let mut start = 0;
        for &(head, width) in &self.heads {
            let end = start + width;
            if width + 1 == rank && head.is_alternating()? {
                let mut cuts = Vec::new();
                for group in &self.groups {
                    symrs::check_cancelled()?;
                    if group.iter().any(|slot| (start..end).contains(slot)) {
                        continue;
                    }
                    for &slot in group {
                        let mut cut = self.slots[start..end].to_vec();
                        cut.push(self.slots[slot]);
                        cuts.push(cut);
                    }
                }
                return Ok(Some(cuts));
            }
            start = end;
        }
        Ok(None)
    }

    fn representatives(
        &self,
        rank: usize,
        seen: &mut BTreeSet<Vec<usize>>,
        budget: &mut Budget,
    ) -> Result<Vec<Vec<usize>>, TensorError> {
        let mut selections = Vec::new();
        if self.groups.len() >= rank {
            let mut groups: Vec<_> = (0..rank).collect();
            loop {
                self.orient(&groups, seen, &mut selections, budget)?;
                if !next_subset(&mut groups, self.groups.len()) {
                    break;
                }
            }
        }
        Ok(selections)
    }

    fn orient(
        &self,
        groups: &[usize],
        seen: &mut BTreeSet<Vec<usize>>,
        selections: &mut Vec<Vec<usize>>,
        budget: &mut Budget,
    ) -> Result<(), TensorError> {
        // Iterate endpoint choices without a stack frame per slot. The groups
        // list pairs before singletons; on a closed cut, transposition lets us
        // fix the first pair and enumerate only the other orientations.
        let pairs = groups.partition_point(|&i| self.groups[i].len() == 2);
        let fixed = usize::from(pairs == groups.len());
        let mut selected: Vec<_> = groups.iter().map(|&i| self.groups[i][0]).collect();
        loop {
            budget.relation_steps(1)?;
            let mut tags = self.tags.clone();
            for (&slot, &group) in selected.iter().zip(groups) {
                for &end in &self.groups[group] {
                    tags[end] = usize::from(end != slot);
                }
            }
            self.normalize(&mut tags)?;
            if seen.insert(tags) {
                selections.push(selected.iter().map(|&i| self.slots[i]).collect());
            }
            let mut cursor = pairs;
            loop {
                if cursor <= fixed {
                    return Ok(());
                }
                cursor -= 1;
                let endpoints = &self.groups[groups[cursor]];
                if selected[cursor] == endpoints[0] {
                    selected[cursor] = endpoints[1];
                    break;
                }
                selected[cursor] = endpoints[0];
            }
        }
    }

    /// Equivalent cut diagrams induce the same row up to an overall sign.
    /// Only actual slot actions and identical-factor exchanges are used, so
    /// incomplete orientation can cost work but cannot merge distinct rows.
    fn normalize(&self, tags: &mut [usize]) -> Result<(), TensorError> {
        let mut start = 0;
        for (i, &(head, rank)) in self.heads.iter().enumerate() {
            if rank == 0 {
                continue;
            }
            let block = &mut tags[start..start + rank];
            for _ in 0..rank {
                symrs::check_cancelled()?;
                let mut changed = false;
                for action in head.generators() {
                    let images = action.images();
                    if images
                        .iter()
                        .map(|&j| block[j])
                        .cmp(block.iter().copied())
                        .is_lt()
                    {
                        let next: Vec<_> = images.iter().map(|&j| block[j]).collect();
                        block.copy_from_slice(&next);
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            let mut pos = start;
            for &(previous, _) in self.heads[..i].iter().rev() {
                if previous != head || tags[pos - rank..pos] <= tags[pos..pos + rank] {
                    break;
                }
                tags[pos - rank..pos + rank].rotate_left(rank);
                pos -= rank;
            }
            start += rank;
        }
        let mut names = BTreeMap::new();
        for tag in tags.iter_mut().filter(|tag| **tag >= self.free) {
            let next = self.free + names.len();
            *tag = *names.entry(*tag).or_insert(next);
        }
        Ok(())
    }
}
