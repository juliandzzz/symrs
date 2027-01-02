//! Geometric evaluation, multipoint interpolation and transposed Vandermonde recovery for Zippel.

use super::Zp64;
use crate::modular::ff_kernel::splitmix64;

pub(super) type Slice = Vec<(Box<[u32]>, u64)>;
pub(super) type SparseLine = Vec<(u32, u64)>;

pub(super) struct Points {
    field: Zp64,
    state: u64,
}

impl Points {
    pub(super) fn new(field: Zp64, state: u64) -> Self {
        Self { field, state }
    }

    pub(super) fn vector(&mut self, n: usize) -> Vec<u64> {
        (0..n)
            .map(|_| 1 + splitmix64(&mut self.state) % (self.field.characteristic() - 1))
            .collect()
    }
}

/// Specialize fixed axes once. Each remaining term is c * step^h at the
/// h-th probe, or its independently evaluated value at the holdout.
pub(super) struct GeometricRows {
    entries: Vec<Entry>,
    degree: u32,
}

impl GeometricRows {
    pub(super) fn new<'a>(
        field: Zp64,
        terms: impl Iterator<Item = (&'a [u32], u64)>,
        [x, y]: [usize; 2],
        degree: u32,
        previous: &[usize],
        [origin, anchor, holdout]: [&[u64]; 3],
    ) -> Self {
        let mut active = vec![false; origin.len()];
        for &i in previous {
            active[i] = true;
        }
        let mut entries: Vec<_> = terms
            .map(|(row, mut base)| {
                let mut step = 1;
                let mut check = 1;
                for (i, &e) in row.iter().enumerate() {
                    if e == 0 || i == x || i == y {
                        continue;
                    }
                    if active[i] {
                        step = field.mul(step, field.pow(anchor[i], u64::from(e)));
                        check = field.mul(check, field.pow(holdout[i], u64::from(e)));
                    } else {
                        base = field.mul(base, field.pow(origin[i], u64::from(e)));
                    }
                }
                Entry {
                    x: row[x],
                    y: row[y],
                    base,
                    step,
                    check: field.mul(base, check),
                }
            })
            .collect();
        entries.sort_unstable_by_key(|e| (e.x, e.y));
        Self { entries, degree }
    }

    pub(super) fn leading_degree(&self) -> u32 {
        self.entries.last().map_or(0, |e| e.y)
    }

    pub(super) fn state_bytes(&self) -> usize {
        self.entries.len() * size_of::<u64>()
    }

    pub(super) fn sequence(&self, field: Zp64, start: usize) -> RowSequence<'_> {
        let current = self
            .entries
            .iter()
            .map(|term| start_value(field, term.base, term.step, start))
            .collect();
        RowSequence {
            rows: self,
            field,
            current,
        }
    }

    pub(super) fn holdout(&self, field: Zp64) -> Option<Vec<(u32, SparseLine)>> {
        self.evaluate(field, |term| term.check)
    }

    fn evaluate(
        &self,
        field: Zp64,
        mut coefficient: impl FnMut(&Entry) -> u64,
    ) -> Option<Vec<(u32, SparseLine)>> {
        let mut rows = Vec::new();
        for group in self.entries.chunk_by(|a, b| a.x == b.x) {
            let mut row = Vec::new();
            for terms in group.chunk_by(|a, b| a.y == b.y) {
                let value = terms
                    .iter()
                    .fold(0, |sum, term| field.add(sum, coefficient(term)));
                if value != 0 {
                    row.push((terms[0].y, value));
                }
            }
            if !row.is_empty() {
                rows.push((group[0].x, row));
            }
        }
        (rows.last()?.0 == self.degree).then_some(rows)
    }
}

pub(super) struct RowSequence<'a> {
    rows: &'a GeometricRows,
    field: Zp64,
    current: Vec<u64>,
}

impl RowSequence<'_> {
    pub(super) fn next(&mut self) -> Option<Vec<(u32, SparseLine)>> {
        let mut current = self.current.iter_mut();
        self.rows.evaluate(self.field, |term| {
            let value = current.next().expect("one running value per term");
            let c = *value;
            *value = self.field.mul(c, term.step);
            c
        })
    }
}

pub(super) struct LeadingSequence {
    terms: Vec<(u64, u64)>,
}

impl LeadingSequence {
    pub(super) fn new(field: Zp64, slice: &Slice, anchor: &[u64], start: usize) -> Self {
        let terms = slice
            .iter()
            .map(|(e, c)| {
                let step = monomial_value(field, e, anchor);
                (start_value(field, *c, step, start), step)
            })
            .collect();
        Self { terms }
    }

    pub(super) fn next(&mut self, field: Zp64) -> u64 {
        self.terms.iter_mut().fold(0, |sum, (value, step)| {
            let c = *value;
            *value = field.mul(c, *step);
            field.add(sum, c)
        })
    }
}

fn start_value(field: Zp64, base: u64, step: u64, start: usize) -> u64 {
    match (start, step) {
        (_, 1) => base,
        (1, _) => field.mul(base, step),
        _ => field.mul(base, field.pow(step, start as u64)),
    }
}

struct Entry {
    x: u32,
    y: u32,
    base: u64,
    step: u64,
    check: u64,
}

// Sparse exponents can imply a multi-gigabyte dense table even when the
// input is tiny. Validate its storage separately from caller work budgets.
pub(super) fn check_dense_table(rows: usize, columns: usize) -> Option<()> {
    let layout = std::alloc::Layout::array::<u64>(rows.checked_mul(columns)?).ok()?;
    (layout.size() <= crate::MAX_DENSE_WORKSPACE_BYTES).then_some(())
}

// Each x-power needs only its own t samples, not max(t) across all powers.
// The samples are packed consecutively, followed by an optional holdout.
pub(super) struct Samples {
    columns: usize,
    holdout_columns: usize,
    rows: Vec<Vec<u64>>,
}

impl Samples {
    pub(super) fn new(
        skeleton: &[Slice],
        columns: usize,
        check: bool,
        bytes: usize,
    ) -> Option<(Self, usize)> {
        let count = skeleton
            .iter()
            .try_fold(0usize, |n, s| n.checked_add(s.len() + usize::from(check)))?;
        let max = skeleton.iter().map(Vec::len).max()?;
        let table = count
            .checked_mul(columns)?
            .checked_mul(size_of::<u64>())?
            .checked_add(skeleton.len().checked_mul(size_of::<Vec<u64>>())?)?;
        let remaining = bytes.checked_sub(table)?;
        // Nodes and master polynomial; one output row and one check row.
        let scratch = max.checked_add(columns)?.checked_mul(2)?.checked_add(1)?;
        if scratch > remaining / size_of::<u64>() {
            return None;
        }
        check_dense_table(count, columns)?;
        let rows = skeleton
            .iter()
            .map(|s| vec![0; (s.len() + usize::from(check)) * columns])
            .collect();
        Some((
            Self {
                columns,
                rows,
                holdout_columns: usize::from(check) * columns,
            },
            remaining,
        ))
    }

    pub(super) fn chunk_bytes(&self) -> usize {
        size_of::<SampleChunk>() + self.rows.len() * size_of::<&mut [u64]>()
    }

    // Workers own disjoint contiguous subslices of the single packed sample
    // table. Short coefficient slices stop consuming probes after their t-th.
    pub(super) fn chunks(&mut self, width: usize, count: usize) -> Vec<SampleChunk<'_>> {
        let mut chunks: Vec<_> = (0..count)
            .map(|i| SampleChunk {
                probes: (1 + i * width / count)..(1 + (i + 1) * width / count),
                rows: Vec::with_capacity(self.rows.len()),
            })
            .collect();
        for row in &mut self.rows {
            let end = row.len() - self.holdout_columns;
            let mut rest = &mut row[..end];
            for chunk in &mut chunks {
                let n = (self.columns * chunk.probes.len()).min(rest.len());
                let (owned, tail) = rest.split_at_mut(n);
                chunk.rows.push(owned);
                rest = tail;
            }
        }
        chunks
    }

    pub(super) fn set_holdout(&mut self, values: Vec<Vec<u64>>) {
        for (target, row) in self.rows.iter_mut().zip(values) {
            let start = target.len() - self.holdout_columns;
            target[start..].copy_from_slice(&row);
        }
    }

    pub(super) fn recover(
        self,
        field: Zp64,
        skeleton: &mut [Slice],
        axis: usize,
        anchor: &[u64],
        holdout: &[u64],
    ) -> Option<()> {
        let mut row = vec![0; self.columns];
        let mut check = vec![0; self.columns];
        for (slice, values) in skeleton.iter_mut().zip(self.rows) {
            symrs_core::check_cancelled().ok()?;
            let (samples, expected) = values.split_at(slice.len() * self.columns);
            let nodes: Vec<_> = slice
                .iter()
                .map(|(e, _)| monomial_value(field, e, anchor))
                .collect();
            let master = Master::new(field, &nodes)?;
            let mut next = Vec::with_capacity(slice.len());
            check.fill(0);
            for ((mut powers, _), node) in slice.drain(..).zip(nodes) {
                symrs_core::check_cancelled().ok()?;
                master.solve_row(node, samples, &mut row)?;
                if !expected.is_empty() {
                    let at_holdout = monomial_value(field, &powers, holdout);
                    field.vec_fma_mod(&mut check, &row, at_holdout);
                }
                let mut nonzero = row
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, c)| c != 0)
                    .peekable();
                while let Some((i, c)) = nonzero.next() {
                    powers[axis] = i as u32;
                    if nonzero.peek().is_none() {
                        next.push((powers, c));
                        break;
                    }
                    next.push((powers.clone(), c));
                }
            }
            if next.is_empty() || (!expected.is_empty() && check != expected) {
                return None;
            }
            *slice = next;
        }
        Some(())
    }
}

pub(super) struct SampleChunk<'a> {
    pub probes: std::ops::Range<usize>,
    rows: Vec<&'a mut [u64]>,
}

impl SampleChunk<'_> {
    pub(super) fn write(&mut self, h: usize, values: Vec<Vec<u64>>) {
        for (target, row) in self.rows.iter_mut().zip(values) {
            let start = (h - self.probes.start) * row.len();
            if start < target.len() {
                target[start..start + row.len()].copy_from_slice(&row);
            }
        }
    }
}

pub(super) fn eval_sparse(field: Zp64, p: &[(u32, u64)], v: u64) -> u64 {
    p.iter().fold(0, |sum, &(e, c)| {
        field.add(sum, field.mul(c, field.pow(v, u64::from(e))))
    })
}

// For consecutive nodes, the Newton coefficients are forward differences
// divided by factorials. Recycle the nodes as scratch for overlapping shifts
// so the transform needs one extra row regardless of the number of powers.
pub(super) fn interpolate_rows(
    field: Zp64,
    mut nodes: Vec<u64>,
    rows: &mut [Vec<u64>],
) -> Option<()> {
    let n = nodes.len();
    let origin = nodes[0];
    if !nodes
        .windows(2)
        .all(|pair| field.add(pair[0], 1) == pair[1])
    {
        return interpolate_gapped(field, &nodes, rows);
    }
    let factorial = (1..n).fold(1, |a, k| field.mul(a, k as u64));
    let inverse = field.inv(factorial)?;
    for row in rows {
        let mut scale = inverse;
        for order in 1..n {
            symrs_core::check_cancelled().ok()?;
            let prior = &mut nodes[..n - order];
            prior.copy_from_slice(&row[order - 1..n - 1]);
            field.vec_sub_mod(&mut row[order..], prior);
        }
        for k in (1..n).rev() {
            row[k] = field.mul(row[k], scale);
            scale = field.mul(scale, k as u64);
        }
        for k in (0..n - 1).rev() {
            symrs_core::check_cancelled().ok()?;
            let higher = &mut nodes[..n - k - 1];
            higher.copy_from_slice(&row[k + 1..]);
            let root = field.add(origin, k as u64);
            field.vec_fma_mod(&mut row[k..n - 1], higher, field.neg(root));
        }
    }
    Some(())
}

// A vanished leading coefficient or accidental GCD can leave holes in the
// grid. Solve the triangular Newton system with one inversion per node,
// shared by all x-powers, rather than restarting or interpolating aliases.
fn interpolate_gapped(field: Zp64, nodes: &[u64], rows: &mut [Vec<u64>]) -> Option<()> {
    for (i, &v) in nodes.iter().enumerate().skip(1) {
        symrs_core::check_cancelled().ok()?;
        let basis = nodes[..i]
            .iter()
            .fold(1, |p, &x| field.mul(p, field.sub(v, x)));
        let inv = field.inv(basis)?;
        for row in &mut *rows {
            let prior = (0..i).rev().fold(0, |acc, j| {
                field.add(row[j], field.mul(acc, field.sub(v, nodes[j])))
            });
            row[i] = field.mul(field.sub(row[i], prior), inv);
        }
    }
    for (i, &root) in nodes.iter().enumerate().rev().skip(1) {
        symrs_core::check_cancelled().ok()?;
        for row in &mut *rows {
            for j in i..row.len() - 1 {
                row[j] = field.sub(row[j], field.mul(root, row[j + 1]));
            }
        }
    }
    Some(())
}

pub(super) fn eval(field: Zp64, coefficients: &[u64], v: u64) -> u64 {
    coefficients
        .iter()
        .rev()
        .fold(0, |s, &c| field.add(field.mul(s, v), c))
}

// Transposed Vandermonde: P(z)/(z-v) annihilates all other nodes. Take
// its dot product with samples as synthetic division emits each weight.
// Powers start at one, so normalize by v P′(v). No inverse matrix or
// second t-by-RHS output table is materialized.
struct Master {
    field: Zp64,
    polynomial: Vec<u64>,
}

impl Master {
    fn new(field: Zp64, nodes: &[u64]) -> Option<Self> {
        let mut polynomial = Vec::with_capacity(nodes.len() + 1);
        polynomial.push(1);
        for &node in nodes {
            symrs_core::check_cancelled().ok()?;
            multiply_linear(field, &mut polynomial, node);
        }
        Some(Self { field, polynomial })
    }

    fn solve_row(&self, node: u64, samples: &[u64], row: &mut [u64]) -> Option<()> {
        let field = self.field;
        let mut weight = 0;
        let mut denominator = 0;
        row.fill(0);
        for (&c, values) in self.polynomial[1..]
            .iter()
            .zip(samples.chunks_exact(row.len()))
            .rev()
        {
            weight = field.add(c, field.mul(node, weight));
            denominator = field.add(weight, field.mul(node, denominator));
            field.vec_fma_mod(row, values, weight);
        }
        let inverse = field.inv(field.mul(node, denominator))?;
        field.vec_mul_scalar_mod(row, inverse);
        Some(())
    }
}

pub(super) fn monomial_value(field: Zp64, powers: &[u32], point: &[u64]) -> u64 {
    powers.iter().zip(point).fold(1, |value, (&e, &v)| {
        if e == 0 {
            value
        } else {
            field.mul(value, field.pow(v, u64::from(e)))
        }
    })
}

pub(super) fn multiply_linear(field: Zp64, p: &mut Vec<u64>, root: u64) {
    p.push(0);
    for i in (1..p.len()).rev() {
        p[i] = field.sub(p[i - 1], field.mul(p[i], root));
    }
    p[0] = field.neg(field.mul(p[0], root));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modular::large_prime_fields;

    #[test]
    fn zippel_batch_transposed_solve_matches_direct_power_sums() {
        let field = large_prime_fields(1).next().unwrap();
        for (t, columns) in [(7, 4), (32, 17), (129, 65)] {
            let nodes: Vec<_> = (1..=t as u64).map(|i| field.neg(i)).collect();
            let coefficient = |v, j: usize| field.add(v, (3 * j) as u64);
            let mut samples = vec![0; t * columns];
            for (i, sample) in samples.chunks_exact_mut(columns).enumerate() {
                for &v in &nodes {
                    let power = field.pow(v, (i + 1) as u64);
                    for (j, value) in sample.iter_mut().enumerate() {
                        *value = field.add(*value, field.mul(coefficient(v, j), power));
                    }
                }
            }
            let master = Master::new(field, &nodes).unwrap();
            let mut row = vec![0; columns];
            for v in nodes {
                master.solve_row(v, &samples, &mut row).unwrap();
                assert!(
                    row.iter()
                        .copied()
                        .eq((0..columns).map(|j| coefficient(v, j)))
                );
            }
        }
    }

    #[test]
    fn consecutive_probe_chunks_match_direct_powers_and_independent_holdout() {
        let field = Zp64::new(101).unwrap();
        let rows = GeometricRows::new(
            field,
            [
                (&[1, 0, 2][..], 3),
                (&[1, 0, 1][..], 7),
                (&[0, 2, 0][..], 4),
            ]
            .into_iter(),
            [0, 1],
            1,
            &[2],
            [&[1, 1, 1], &[1, 1, 3], &[1, 1, 7]],
        );
        let leading = vec![
            (Box::from(&[0, 0, 2][..]), 3),
            (Box::from(&[0, 0, 1][..]), 7),
        ];
        let expected = |v| field.add(field.mul(3, field.mul(v, v)), field.mul(7, v));
        for start in [1, 8, 15] {
            let mut seq = rows.sequence(field, start);
            let mut lc = LeadingSequence::new(field, &leading, &[1, 1, 3], start);
            for h in start..start + 7 {
                let c = expected(field.pow(3, h as u64));
                assert_eq!(lc.next(field), c);
                assert_eq!(
                    seq.next(),
                    (c != 0).then_some(vec![(0, vec![(2, 4)]), (1, vec![(0, c)])])
                );
            }
        }
        assert_eq!(rows.holdout(field).unwrap()[1].1[0].1, expected(7));
    }

    #[test]
    fn streamed_power_sums_recover_thousand_node_slice() {
        let field = large_prime_fields(1).next().unwrap();
        for t in [128, 512, 1024] {
            let nodes: Vec<_> = (1..=t as u64).collect();
            let mut powers = nodes.clone();
            let mut samples = Vec::with_capacity(t);
            for _ in 0..t {
                let mut sum = 0;
                for (value, &node) in powers.iter_mut().zip(&nodes) {
                    sum = field.add(sum, field.mul(*value, node + 1));
                    *value = field.mul(*value, node);
                }
                samples.push(sum);
            }
            let start = std::time::Instant::now();
            let master = Master::new(field, &nodes).unwrap();
            let mut row = [0];
            for node in nodes {
                master.solve_row(node, &samples, &mut row).unwrap();
                assert_eq!(row[0], node + 1);
            }
            eprintln!(
                "{t} nodes, {} master coefficients: {:?}",
                master.polynomial.len(),
                start.elapsed()
            );
        }
    }

    #[test]
    fn repeated_nodes_and_inconsistent_holdouts_are_rejected() {
        let field = Zp64::new(101).unwrap();
        let master = Master::new(field, &[3, 3]).unwrap();
        assert_eq!(master.solve_row(3, &[9, 27], &mut [0]), None);
        let mut skeleton = [vec![(vec![1, 0].into_boxed_slice(), 1)]];
        let (mut samples, _) = Samples::new(&skeleton, 1, true, 1024).unwrap();
        samples.chunks(1, 1)[0].write(1, vec![vec![3]]);
        samples.set_holdout(vec![vec![99]]);
        assert_eq!(
            samples.recover(field, &mut skeleton, 1, &[3, 1], &[7, 1]),
            None
        );
    }
}
