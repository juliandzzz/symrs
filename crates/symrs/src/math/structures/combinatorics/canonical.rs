//! Canonical labelings of colored incidence structures.

use num_bigint::BigUint;
use std::{cmp::Ordering, collections::BTreeMap};

/// Ordered color classes on vertices `0..n`. Refinement only splits classes.
#[derive(Clone, Debug)]
pub struct ColorPartition {
    cells: Vec<Vec<usize>>,
    order: usize,
}

impl ColorPartition {
    /// Number vertices by input position and group them by increasing color.
    pub fn new<C: Ord>(colors: impl IntoIterator<Item = C>) -> Self {
        let mut cells = BTreeMap::<_, Vec<usize>>::new();
        for (v, color) in colors.into_iter().enumerate() {
            cells.entry(color).or_default().push(v);
        }
        let order = cells.values().map(Vec::len).sum();
        Self {
            cells: cells.into_values().collect(),
            order,
        }
    }

    pub fn cell_sizes(&self) -> impl Iterator<Item = usize> + '_ {
        self.cells.iter().map(Vec::len)
    }

    /// Refine to a fixed point. Each round must return one invariant profile per
    /// vertex, indexed by vertex, given the current color map and ordered cells.
    pub fn refine<P: Ord, E>(
        &mut self,
        mut profiles: impl FnMut(&[usize], &[Vec<usize>]) -> Result<Vec<P>, E>,
    ) -> Result<(), E> {
        let mut colors = vec![0; self.order];
        loop {
            for (color, cell) in self.cells.iter().enumerate() {
                for &v in cell {
                    colors[v] = color;
                }
            }
            let keys = profiles(&colors, &self.cells)?;
            assert_eq!(keys.len(), self.order, "one profile per vertex");
            let mut split = Vec::with_capacity(self.cells.len());
            for cell in &mut self.cells {
                cell.sort_by_key(|&v| &keys[v]);
                split.extend(
                    cell.chunk_by(|&u, &v| keys[u] == keys[v])
                        .map(<[usize]>::to_vec),
                );
            }
            let stable = split.len() == self.cells.len();
            self.cells = split;
            if stable || self.cells.len() == self.order {
                return Ok(());
            }
        }
    }

    /// Individualize the smallest nonsingleton cell, refining after each split.
    /// Returns the least code, its vertex order and the exact number of labelings
    /// producing it. `twins` may only merge vertices whose transposition is an
    /// automorphism. `enter` is charged once per search node before allocation.
    pub fn canonical<C, P: Ord, K: Ord, E>(
        self,
        ctx: &mut C,
        mut enter: impl FnMut(&mut C) -> Result<(), E>,
        mut profiles: impl FnMut(&mut C, &[usize], &[Vec<usize>]) -> Result<Vec<P>, E>,
        mut twins: impl FnMut(&mut C, usize, usize) -> Result<bool, E>,
        mut encode: impl FnMut(&mut C, &[usize], &[usize]) -> Result<K, E>,
    ) -> Result<(K, Vec<usize>, BigUint), E> {
        enter(ctx)?;
        let mut stack = Vec::<Branch>::new();
        let mut pending = Some((self, BigUint::from(1u8)));
        let mut best: Option<(K, Vec<usize>, BigUint)> = None;
        while let Some((mut partition, weight)) = pending.take() {
            if partition.cells.len() < partition.order {
                partition.refine(|colors, cells| profiles(ctx, colors, cells))?;
            }
            if let Some((target, cell)) = partition
                .cells
                .iter()
                .enumerate()
                .filter(|(_, c)| c.len() > 1)
                .min_by_key(|(_, c)| c.len())
            {
                let candidates = representatives(cell, |u, v| twins(ctx, u, v))?.into_iter();
                stack.push(Branch {
                    partition,
                    target,
                    candidates,
                    weight,
                });
            } else {
                let mut labels = vec![0; partition.order];
                partition.fill_labels(&mut labels);
                let order: Vec<_> = partition.cells.into_iter().flatten().collect();
                let code = encode(ctx, &order, &labels)?;
                match &mut best {
                    Some((current, _, count)) if code == *current => *count += weight,
                    Some((current, _, _)) if code > *current => {}
                    _ => best = Some((code, order, weight)),
                }
            }
            while let Some(frame) = stack.last_mut() {
                if let Some((vertex, multiplicity)) = frame.candidates.next() {
                    enter(ctx)?;
                    let mut split = frame.partition.clone();
                    split.cells[frame.target].retain(|&v| v != vertex);
                    split.cells.insert(frame.target, vec![vertex]);
                    pending = Some((split, &frame.weight * multiplicity));
                    break;
                }
                stack.pop();
            }
        }
        Ok(best.expect("every finite partition has a discrete labeling"))
    }

    /// Minimize a signed code over all permutations within the current cells.
    /// The callback takes old vertex → new label. A zero code or a stabilizer
    /// with opposite signs annihilates the entire orbit.
    pub fn signed_minimum<K: Ord, S: Eq, E>(
        mut self,
        mut encode: impl FnMut(&[usize]) -> Result<Option<(K, S)>, E>,
    ) -> Result<Option<(K, S)>, E> {
        let mut best: Option<(K, S)> = None;
        let mut labels = vec![0; self.order];
        loop {
            self.fill_labels(&mut labels);
            let Some((candidate, sign)) = encode(&labels)? else {
                return Ok(None);
            };
            if let Some((key, prior)) = &best {
                match candidate.cmp(key) {
                    Ordering::Equal if *prior != sign => return Ok(None),
                    Ordering::Less => best = Some((candidate, sign)),
                    _ => {}
                }
            } else {
                best = Some((candidate, sign));
            }
            if !self
                .cells
                .iter_mut()
                .rev()
                .any(|cell| next_permutation(cell))
            {
                return Ok(best);
            }
        }
    }

    fn fill_labels(&self, labels: &mut [usize]) {
        for (label, &vertex) in self.cells.iter().flatten().enumerate() {
            labels[vertex] = label;
        }
    }
}

struct Branch {
    partition: ColorPartition,
    target: usize,
    candidates: std::vec::IntoIter<(usize, usize)>,
    weight: BigUint,
}

fn representatives<E>(
    cell: &[usize],
    mut twins: impl FnMut(usize, usize) -> Result<bool, E>,
) -> Result<Vec<(usize, usize)>, E> {
    let mut reps = Vec::<(usize, usize)>::new();
    'vertex: for &v in cell {
        for (u, count) in &mut reps {
            if twins(*u, v)? {
                *count += 1;
                continue 'vertex;
            }
        }
        reps.push((v, 1));
    }
    Ok(reps)
}

fn next_permutation(group: &mut [usize]) -> bool {
    let Some(pivot) = group.windows(2).rposition(|pair| pair[0] < pair[1]) else {
        group.reverse();
        return false;
    };
    let successor = group
        .iter()
        .rposition(|value| &group[pivot] < value)
        .expect("ascent exists");
    group.swap(pivot, successor);
    group[pivot + 1..].reverse();
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    #[test]
    fn twin_cells_contribute_multiplicatively() {
        let cells = ColorPartition::new([2, 1, 1, 2, 1]);
        let (key, order, count) = cells
            .canonical(
                &mut (),
                |_| Ok::<_, Infallible>(()),
                |_, colors, _| Ok(colors.to_vec()),
                |_, _, _| Ok(true),
                |_, order, _| Ok(order.len()),
            )
            .unwrap();
        assert_eq!(key, 5);
        assert_eq!(order, [1, 2, 4, 0, 3]);
        assert_eq!(count, BigUint::from(12u8));
    }

    #[test]
    fn opposite_signs_annihilate_an_orbit_and_errors_propagate() {
        let cells = ColorPartition::new([0, 0]);
        assert_eq!(
            cells
                .clone()
                .signed_minimum(|map| Ok::<_, Infallible>(Some((0, map[0] == 0)))),
            Ok(None)
        );
        assert_eq!(
            cells.signed_minimum(|map| if map[0] == 0 {
                Ok(Some((0, true)))
            } else {
                Err("stop")
            }),
            Err("stop")
        );
    }
}
