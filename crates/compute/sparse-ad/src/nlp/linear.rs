//! Threshold-pivoted sparse elimination of a Newton system.

use crate::kkt::MAX_KKT_FILL;

pub(super) struct SparseSystem {
    rows: Vec<Row>,
}

#[derive(Default)]
struct Row {
    entries: Vec<(usize, f64)>,
    rhs: f64,
    rhs_error: f64,
}

#[derive(Debug)]
pub(super) enum LinearFailure {
    Inconsistent,
    Singular,
    Nonfinite,
    FillLimit,
}

impl SparseSystem {
    pub(super) fn new(rhs: Vec<f64>) -> Self {
        Self {
            rows: rhs
                .into_iter()
                .map(|rhs| Row {
                    rhs,
                    ..Row::default()
                })
                .collect(),
        }
    }

    pub(super) fn set(&mut self, row: usize, column: usize, value: f64) {
        if value == 0.0 {
            return;
        }
        let entries = &mut self.rows[row].entries;
        if entries.last().is_none_or(|&(j, _)| j < column) {
            entries.push((column, value));
        } else {
            match entries.binary_search_by_key(&column, |&(j, _)| j) {
                Ok(k) => entries[k].1 = value,
                Err(k) => entries.insert(k, (column, value)),
            }
        }
    }

    pub(super) fn solve(mut self) -> Result<Vec<f64>, LinearFailure> {
        let pivots = self.factorize(MAX_KKT_FILL)?;
        // Columns left without incidence are free (e.g. redundant multipliers).
        let mut solution = vec![0.0; self.rows.len()];
        for pivot in pivots.into_iter().rev() {
            let value = pivot
                .row
                .entries
                .iter()
                .fold(pivot.row.rhs, |acc, &(j, a)| (-a).mul_add(solution[j], acc))
                / pivot.diagonal;
            if !value.is_finite() {
                return Err(LinearFailure::Nonfinite);
            }
            solution[pivot.column] = value;
        }
        Ok(solution)
    }

    fn factorize(&mut self, limit: usize) -> Result<Vec<Pivot>, LinearFailure> {
        if self.rows.iter().any(|row| {
            !row.rhs.is_finite() || row.entries.iter().any(|&(_, value)| !value.is_finite())
        }) {
            return Err(LinearFailure::Nonfinite);
        }
        let mut incidence = Incidence::new(&self.rows, limit)?;
        let mut workspace = Workspace::new(self.rows.len());
        let mut pivots = Vec::with_capacity(self.rows.len());
        while let Some((column, candidates)) = incidence.pop(&self.rows) {
            let (i, diagonal) = workspace.select(&self.rows, &candidates, column)?;
            let pivot = Pivot::new(column, diagonal, std::mem::take(&mut self.rows[i]));
            incidence.retire(&pivot, candidates.len() - 1);
            for target in candidates {
                if target != i {
                    workspace.eliminate(target, &mut self.rows[target], &pivot, &mut incidence)?;
                }
            }
            pivots.push(pivot);
        }
        if self.rows.iter().any(|row| !row.entries.is_empty()) {
            return Err(LinearFailure::Singular);
        }
        if self.rows.iter().any(|row| row.rhs.abs() > row.rhs_error) {
            return Err(LinearFailure::Inconsistent);
        }
        Ok(pivots)
    }
}

struct Pivot {
    column: usize,
    diagonal: f64,
    row: Row,
}

impl Pivot {
    fn new(column: usize, diagonal: f64, mut row: Row) -> Self {
        // Sort only once, when freezing the factor. This fixes both the order
        // of fill-limit checks and the summation order in back substitution.
        row.entries.retain(|&(j, _)| j != column);
        row.entries.sort_unstable_by_key(|&(j, _)| j);
        row.rhs_error += f64::EPSILON * row.rhs.abs();
        Self {
            column,
            diagonal,
            row,
        }
    }
}

struct Workspace {
    acc: Vec<f64>,
    stamp: Vec<u32>,
    epoch: u32,
    touched: Vec<usize>,
}

impl Workspace {
    fn new(n: usize) -> Self {
        Self {
            acc: vec![0.0; n],
            stamp: vec![0; n],
            epoch: 0,
            touched: Vec::with_capacity(n),
        }
    }

    fn select(
        &mut self,
        rows: &[Row],
        candidates: &[usize],
        column: usize,
    ) -> Result<(usize, f64), LinearFailure> {
        // Cache the pivot column in the scratch space before the first scatter.
        // At fixed column degree, the shortest eligible row minimizes Markowitz cost.
        const PIVOT_THRESHOLD: f64 = 0.1;
        let mut maximum = 0.0_f64;
        for &i in candidates {
            let &(_, value) = rows[i]
                .entries
                .iter()
                .find(|&&(j, _)| j == column)
                .ok_or(LinearFailure::Singular)?;
            self.acc[i] = value;
            maximum = maximum.max(value.abs());
        }
        let threshold = PIVOT_THRESHOLD * maximum;
        candidates
            .iter()
            .copied()
            .filter(|&i| self.acc[i].abs() >= threshold)
            .min_by(|&i, &j| {
                rows[i]
                    .entries
                    .len()
                    .cmp(&rows[j].entries.len())
                    .then_with(|| self.acc[j].abs().total_cmp(&self.acc[i].abs()))
            })
            .map(|i| (i, self.acc[i]))
            .ok_or(LinearFailure::Singular)
    }

    fn eliminate(
        &mut self,
        i: usize,
        target: &mut Row,
        pivot: &Pivot,
        incidence: &mut Incidence,
    ) -> Result<(), LinearFailure> {
        self.scatter(target);
        let factor = self.acc[pivot.column] / pivot.diagonal;
        self.acc[pivot.column] = 0.0;
        target.rhs = (-factor).mul_add(pivot.row.rhs, target.rhs);
        // A large, unrelated equation must not mask a dependent row with a bad RHS.
        target.rhs_error = factor.abs().mul_add(pivot.row.rhs_error, target.rhs_error)
            + f64::EPSILON * target.rhs.abs();
        if !target.rhs.is_finite() || !target.rhs_error.is_finite() {
            return Err(LinearFailure::Nonfinite);
        }
        for &(j, coefficient) in &pivot.row.entries {
            let present = self.stamp[j] == self.epoch;
            let old = if present { self.acc[j] } else { 0.0 };
            let value = (-factor).mul_add(coefficient, old);
            if !value.is_finite() {
                return Err(LinearFailure::Nonfinite);
            }
            self.acc[j] = value;
            if present && value == 0.0 {
                incidence.cancel(i, j);
            } else if !present && value != 0.0 {
                incidence.insert(i, j)?;
                self.touched.push(j);
            }
        }
        target.entries.clear();
        for &j in &self.touched {
            let value = self.acc[j];
            if value != 0.0 {
                target.entries.push((j, value));
            }
        }
        Ok(())
    }

    fn scatter(&mut self, row: &Row) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamp.fill(0);
            self.epoch = 1;
        }
        self.touched.clear();
        for &(j, value) in &row.entries {
            self.acc[j] = value;
            self.stamp[j] = self.epoch;
            self.touched.push(j);
        }
    }
}

struct Incidence {
    columns: Vec<Vec<usize>>,
    lengths: Degrees,
    stored: usize,
    limit: usize,
}

impl Incidence {
    fn new(rows: &[Row], limit: usize) -> Result<Self, LinearFailure> {
        let stored = rows.iter().map(|row| row.entries.len()).sum::<usize>();
        if stored > limit {
            return Err(LinearFailure::FillLimit);
        }
        let n = rows.len();
        let mut columns = vec![Vec::new(); n];
        for (i, row) in rows.iter().enumerate() {
            for &(j, _) in &row.entries {
                columns[j].push(i);
            }
        }
        Ok(Self {
            lengths: Degrees::new(columns.iter().map(Vec::len)),
            columns,
            stored,
            limit,
        })
    }

    fn pop(&mut self, rows: &[Row]) -> Option<(usize, Vec<usize>)> {
        let j = self.lengths.pop()?;
        let mut candidates = std::mem::take(&mut self.columns[j]);
        candidates.retain(|&i| !rows[i].entries.is_empty());
        candidates.sort_unstable();
        Some((j, candidates))
    }

    fn retire(&mut self, pivot: &Pivot, targets: usize) {
        // Frozen rows (including their diagonals) still count against the limit.
        // Their column links can wait until pop: these rows never become live again.
        self.stored -= targets;
        for &(j, _) in &pivot.row.entries {
            self.lengths.adjust(j, -1);
        }
    }

    fn cancel(&mut self, i: usize, j: usize) {
        // Unlike a retired row, a cancellation can be followed by fill at (i, j).
        let column = &mut self.columns[j];
        let slot = column.iter().position(|&r| r == i).expect("live incidence");
        column.swap_remove(slot);
        self.lengths.adjust(j, -1);
        self.stored -= 1;
    }

    fn insert(&mut self, i: usize, j: usize) -> Result<(), LinearFailure> {
        if self.stored == self.limit {
            return Err(LinearFailure::FillLimit);
        }
        self.stored += 1;
        self.columns[j].push(i);
        self.lengths.adjust(j, 1);
        Ok(())
    }
}

/// Active column lengths, with zero denoting a retired column.
pub(super) struct Degrees {
    degree: Vec<usize>,
    buckets: Vec<IndexSet>,
    minimum: usize,
}

impl Degrees {
    pub(super) fn new(lengths: impl ExactSizeIterator<Item = usize>) -> Self {
        let n = lengths.len();
        let mut queue = Self {
            degree: vec![0; n],
            buckets: vec![IndexSet::default(); n + 1],
            minimum: n + 1,
        };
        for (j, len) in lengths.enumerate() {
            queue.set(j, len);
        }
        queue
    }

    pub(super) fn pop(&mut self) -> Option<usize> {
        while self.minimum < self.buckets.len() {
            if let Some(j) = self.buckets[self.minimum].first() {
                self.set(j, 0);
                return Some(j);
            }
            self.minimum += 1;
        }
        None
    }

    pub(super) fn shortest(
        &self,
        candidates: &IndexSet,
        preferred: impl Fn(usize) -> bool,
    ) -> Option<usize> {
        candidates
            .indices()
            .min_by_key(|&j| (self.degree[j], !preferred(j)))
    }

    fn adjust(&mut self, j: usize, delta: isize) {
        self.set(j, self.degree[j].strict_add_signed(delta));
    }

    pub(super) fn set(&mut self, j: usize, degree: usize) {
        if self.degree[j] == degree {
            return;
        }
        let old = std::mem::replace(&mut self.degree[j], degree);
        if old != 0 {
            self.buckets[old].toggle(j);
        }
        if degree != 0 {
            self.buckets[degree].toggle(j);
            self.minimum = self.minimum.min(degree);
        }
    }
}

// Two levels of bits preserve the lowest-column tie break in constant time.
// Only degrees actually reached during elimination allocate any words.
#[derive(Clone, Default)]
pub(super) struct IndexSet {
    words: Vec<u64>,
    occupied: u64,
}

const WORD_BITS: usize = u64::BITS as usize;
const _: () = assert!(crate::kkt::MAX_KKT_DIMENSION <= WORD_BITS * WORD_BITS);

impl IndexSet {
    pub(super) fn toggle(&mut self, column: usize) {
        let word = column / WORD_BITS;
        if self.words.len() <= word {
            self.words.resize(word + 1, 0);
        }
        self.words[word] ^= 1 << (column % WORD_BITS);
        if self.words[word] == 0 {
            self.occupied &= !(1 << word);
        } else {
            self.occupied |= 1 << word;
        }
    }

    pub(super) fn remove(&mut self, column: usize) {
        let word = column / WORD_BITS;
        if self.occupied & (1 << word) != 0 {
            self.words[word] &= !(1 << (column % WORD_BITS));
            if self.words[word] == 0 {
                self.occupied &= !(1 << word);
            }
        }
    }

    pub(super) fn union(&mut self, other: &Self) {
        if self.words.len() < other.words.len() {
            self.words.resize(other.words.len(), 0);
        }
        for i in bits(other.occupied) {
            self.words[i] |= other.words[i];
        }
        self.occupied |= other.occupied;
    }

    pub(super) fn len(&self) -> usize {
        bits(self.occupied)
            .map(|w| self.words[w].count_ones() as usize)
            .sum()
    }

    pub(super) fn indices(&self) -> impl Iterator<Item = usize> {
        bits(self.occupied).flat_map(|w| bits(self.words[w]).map(move |bit| w * WORD_BITS + bit))
    }

    fn first(&self) -> Option<usize> {
        if self.occupied == 0 {
            return None;
        }
        let word = self.occupied.trailing_zeros() as usize;
        Some(word * WORD_BITS + self.words[word].trailing_zeros() as usize)
    }
}

fn bits(mut word: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if word == 0 {
            return None;
        }
        let bit = word.trailing_zeros() as usize;
        word &= word - 1;
        Some(bit)
    })
}

#[cfg(test)]
mod tests {
    use super::{LinearFailure, SparseSystem};

    #[test]
    fn pivots_indefinite_saddle_point_and_restores_column_order() {
        let mut system = SparseSystem::new(vec![5.0, 7.0, 4.0]);
        for (i, j, a) in [
            (0, 1, 1.0),
            (0, 2, 2.0),
            (1, 0, 1.0),
            (1, 1, 2.0),
            (2, 0, 2.0),
        ] {
            system.set(i, j, a);
        }
        let x = system.solve().unwrap();
        for (actual, expected) in x.into_iter().zip([2.0, 2.5, 1.25]) {
            assert!((actual - expected).abs() < 1e-14);
        }
    }

    #[test]
    fn dependent_row_consistency_is_local_to_its_elimination_scale() {
        for scale in [1e-100, 1.0, 1e100] {
            for factor in [3.0, 4.0] {
                let mut system = SparseSystem::new(vec![scale, factor * scale, 1e200]);
                system.set(0, 0, 1.0);
                system.set(1, 0, 3.0);
                system.set(2, 2, 1.0);
                let solution = system.solve();
                if factor == 3.0 {
                    assert!((solution.unwrap()[0] / scale - 1.0).abs() <= f64::EPSILON);
                } else {
                    assert!(matches!(solution, Err(LinearFailure::Inconsistent)));
                }
            }
        }
    }

    #[test]
    fn drops_consistent_dependent_rows_and_rejects_inconsistent_ones() {
        let mut consistent = SparseSystem::new(vec![1.0, 2.0]);
        for (i, j, a) in [(0, 0, 1.0), (0, 1, 1.0), (1, 0, 2.0), (1, 1, 2.0)] {
            consistent.set(i, j, a);
        }
        assert_eq!(consistent.solve().unwrap(), vec![1.0, 0.0]);

        let mut inconsistent = SparseSystem::new(vec![1.0, 3.0]);
        for (i, j, a) in [(0, 0, 1.0), (0, 1, 1.0), (1, 0, 2.0), (1, 1, 2.0)] {
            inconsistent.set(i, j, a);
        }
        assert!(matches!(
            inconsistent.solve(),
            Err(LinearFailure::Inconsistent)
        ));
    }

    #[test]
    fn last_nonzero_write_wins_even_for_out_of_order_entries() {
        let mut system = SparseSystem::new(vec![8.0, 3.0]);
        system.set(0, 1, f64::NAN);
        system.set(0, 0, 4.0);
        system.set(0, 1, 2.0);
        system.set(0, 0, 1.0);
        system.set(0, 1, 0.0);
        system.set(0, 0, -0.0);
        system.set(1, 1, 1.0);
        assert_eq!(system.solve().unwrap(), vec![2.0, 3.0]);
    }

    #[test]
    fn singular_systems_fix_free_variables_but_check_empty_equations() {
        assert!(SparseSystem::new(Vec::new()).solve().unwrap().is_empty());
        let mut system = SparseSystem::new(vec![0.0, 6.0, 0.0]);
        system.set(1, 2, 2.0);
        assert_eq!(system.solve().unwrap(), vec![0.0, 0.0, 3.0]);
        assert!(matches!(
            SparseSystem::new(vec![f64::MIN_POSITIVE]).solve(),
            Err(LinearFailure::Inconsistent)
        ));
    }

    #[test]
    fn rejects_nonfinite_data_and_overflow_in_each_solve_phase() {
        let mut invalid_entry = SparseSystem::new(vec![1.0]);
        invalid_entry.set(0, 0, f64::INFINITY);
        let mut rhs_overflow = SparseSystem::new(vec![f64::MAX, -f64::MAX]);
        let mut matrix_overflow = SparseSystem::new(vec![0.0; 2]);
        for row in 0..2 {
            rhs_overflow.set(row, 0, 1.0);
            matrix_overflow.set(row, 0, 1.0);
        }
        matrix_overflow.set(0, 1, f64::MAX);
        matrix_overflow.set(1, 1, -f64::MAX);
        let mut division_overflow = SparseSystem::new(vec![f64::MAX]);
        division_overflow.set(0, 0, f64::MIN_POSITIVE);
        for system in [
            SparseSystem::new(vec![f64::NAN]),
            invalid_entry,
            rhs_overflow,
            matrix_overflow,
            division_overflow,
        ] {
            assert!(matches!(system.solve(), Err(LinearFailure::Nonfinite)));
        }
    }

    #[test]
    fn solves_triangular_kkt_system_beyond_the_ad_pattern_limit() {
        let n = 1_500;
        let mut system = SparseSystem::new((1..=n).rev().map(f64::from).collect());
        for i in 0..system.rows.len() {
            for j in i..system.rows.len() {
                system.set(i, j, 1.0);
            }
        }
        assert_eq!(system.solve().unwrap(), vec![1.0; 1_500]);
    }

    #[test]
    fn fill_limit_counts_input_and_retained_factors() {
        // Ten input entries. The first step eliminates (1, 0) but fills
        // (1, 1) and (1, 2), so the peak including the pivot row is eleven.
        for limit in 9..=11 {
            let mut system = SparseSystem::new(vec![0.0; 5]);
            let pattern: [&[usize]; 5] = [&[0, 1, 2], &[0, 3, 4], &[1], &[2, 3], &[4]];
            for (i, columns) in pattern.into_iter().enumerate() {
                for &j in columns {
                    system.set(i, j, 1.0);
                }
            }
            let result = system.factorize(limit);
            if limit < 11 {
                assert!(matches!(result, Err(LinearFailure::FillLimit)));
            } else {
                assert_eq!(result.unwrap().len(), 5);
            }
        }
    }

    #[test]
    fn tiny_entry_cannot_win_a_pivot_just_because_its_row_is_short() {
        assert_solution(
            3,
            &[
                (0, 0, 1e-30),
                (0, 1, 1.0),
                (1, 0, 1.0),
                (1, 1, 1.0),
                (1, 2, 1.0),
                (2, 1, 1.0),
                (2, 2, 1.0),
            ],
        );
    }

    #[test]
    fn cancelled_entry_can_reappear_as_fill() {
        // Eliminating column 0 cancels (2, 2); eliminating column 1 restores it.
        assert_solution(
            4,
            &[
                (0, 0, 1.0),
                (0, 2, 1.0),
                (0, 3, -1.0),
                (1, 1, 1.0),
                (1, 2, -1.0),
                (2, 0, 1.0),
                (2, 1, 1.0),
                (2, 2, 1.0),
                (3, 2, 1.0),
                (3, 3, -1.0),
            ],
        );
    }

    #[test]
    fn solves_banded_and_arrowhead_systems() {
        let mut band = Vec::new();
        let mut arrow = Vec::new();
        for i in 0..200 {
            band.push((i, i, 4.0));
            if i > 0 {
                band.extend([(i - 1, i, -1.0), (i, i - 1, -1.0)]);
                arrow.extend([(i, i, 2.0), (0, i, 1.0), (i, 0, 1.0)]);
            }
        }
        assert_solution(200, &band);
        assert_solution(200, &arrow);
    }

    #[test]
    fn solves_cyclic_saddle_point_with_zero_multiplier_block() {
        let mut entries = Vec::new();
        for i in 0..100 {
            let next = (i + 1) % 100;
            let dual = i + 100;
            entries.extend([
                (i, i, 4.0),
                (i, next, -1.0),
                (next, i, -1.0),
                (dual, i, 1.0),
                (i, dual, 1.0),
                (dual, next, -0.5),
                (next, dual, -0.5),
            ]);
        }
        assert_solution(200, &entries);
    }

    fn assert_solution(n: usize, entries: &[(usize, usize, f64)]) {
        let exact: Vec<_> = (0..n).map(|i| (i % 11) as f64 * 0.25 - 1.25).collect();
        let product = |x: &[f64]| {
            let mut y = vec![0.0; n];
            for &(i, j, a) in entries {
                y[i] = a.mul_add(x[j], y[i]);
            }
            y
        };
        let rhs = product(&exact);
        let mut system = SparseSystem::new(rhs.clone());
        for &(i, j, a) in entries {
            system.set(i, j, a);
        }
        let solution = system.solve().unwrap();
        let residual = product(&solution)
            .iter()
            .zip(rhs)
            .map(|(ax, b)| (ax - b).abs())
            .fold(0.0, f64::max);
        assert!(residual < 1e-11, "||Ax - b||_inf = {residual}");
        for (x, expected) in solution.into_iter().zip(exact) {
            assert!((x - expected).abs() < 1e-11, "{x} != {expected}");
        }
    }
}
