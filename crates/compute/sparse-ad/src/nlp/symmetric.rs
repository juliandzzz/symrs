//! Repeated KKT solves with a fixed symmetric envelope and threshold block LDLᵀ.

use crate::ad::SparsityPattern;

use super::linear::{LinearFailure, SparseSystem};
use super::ordering::Columns;

pub(super) struct SymmetricKktSolver {
    pattern: Columns,
    matrix: Vec<f64>,
    factors: Factors,
    solution: Vec<f64>,
    correction: Vec<f64>,
    primal: usize,
    previous_shift: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Inertia {
    positive: usize,
    negative: usize,
    zero: usize,
}

#[derive(Clone, Copy, Default)]
struct Shift {
    primal: f64,
    dual: f64,
}

impl SymmetricKktSolver {
    pub(super) fn new(hessian: &SparsityPattern, jacobian: &SparsityPattern) -> Self {
        let pattern = Columns::analyze(hessian, jacobian);
        let n = pattern.permutation().len();
        Self {
            matrix: pattern.value_buffer(),
            factors: Factors::new(&pattern),
            solution: vec![0.0; n],
            correction: vec![0.0; n],
            pattern,
            primal: hessian.rows(),
            previous_shift: 0.0,
        }
    }

    pub(super) fn assemble(
        &mut self,
        hessian: &[f64],
        jacobian: &[f64],
        scales: &[f64],
        diagonal: &[f64],
    ) {
        self.pattern
            .scatter(&mut self.matrix, hessian, jacobian, scales, diagonal);
    }

    pub(super) fn solve(
        &mut self,
        rhs: &[f64],
        output: &mut [f64],
        barrier: f64,
    ) -> Result<(), LinearFailure> {
        let target = Inertia {
            positive: self.primal,
            negative: rhs.len() - self.primal,
            zero: 0,
        };
        let mut shift = Shift::default();
        let mut upper = None;
        loop {
            let Some(inertia) =
                self.factors
                    .factor(&self.pattern, &self.matrix, self.primal, shift)
            else {
                // An out-of-envelope pivot gives no inertia certificate. If H
                // is not diagonally dominant, first make its primal part positive
                // definite, then use unrestricted LU only if still necessary.
                let bound = *upper.get_or_insert_with(|| self.positive_shift_bound());
                if shift.primal < bound {
                    shift.primal = bound;
                    continue;
                }
                return self.pivoted(rhs, output, shift);
            };
            if inertia == target {
                self.previous_shift = shift.primal;
                return self.refined(rhs, output, shift);
            }
            if inertia.zero > 0 && inertia.negative < target.negative {
                // A dual perturbation must not turn inconsistent equations into
                // a successful step. Check the original rows at their local scales.
                self.pivoted(rhs, output, shift)?;
                if shift.dual > 0.0 {
                    return Ok(());
                }
                shift.dual = 1e-8 * barrier.clamp(1e-12, 1.0).powf(0.25);
                if inertia.positive == target.positive {
                    continue;
                }
            }
            // Increase curvature on the nullspace only when inertia requires it.
            // The Gershgorin bound caps retries, rather than dictating every shift.
            let bound = (*upper.get_or_insert_with(|| self.positive_shift_bound())).max(1e-6);
            if !bound.is_finite() || shift.primal >= bound {
                return Err(LinearFailure::Singular);
            }
            let next = if shift.primal == 0.0 {
                (self.previous_shift / 3.0).max(1e-4).max(1e-8 * bound)
            } else {
                shift.primal * 10.0
            };
            shift.primal = next.min(bound);
        }
    }

    fn positive_shift_bound(&mut self) -> f64 {
        let radii = &mut self.correction;
        radii.fill(0.0);
        for (k, i) in self.pattern.permutation() {
            if i < self.primal {
                let mut column = self.pattern.column(k);
                radii[k] -= self.matrix[column.start];
                column.start += 1;
                for (p, row) in self.pattern.slots(column) {
                    if self.pattern.original(row) < self.primal {
                        let weight = self.matrix[p].abs();
                        radii[row] += weight;
                        radii[k] += weight;
                    }
                }
            }
        }
        let bound = radii.iter().copied().fold(0.0, f64::max);
        if bound > 0.0 {
            bound + 1e-6 * bound.max(1.0)
        } else {
            0.0
        }
    }

    fn refined(
        &mut self,
        rhs: &[f64],
        output: &mut [f64],
        shift: Shift,
    ) -> Result<(), LinearFailure> {
        let pattern = &self.pattern;
        let x = &mut self.solution;
        let residual = &mut self.correction;
        for (k, i) in pattern.permutation() {
            x[k] = rhs[i];
            residual[k] = rhs[i];
        }
        self.factors.solve(pattern, x);
        // Evaluate b - (P A Pᵀ + Δ)x from the original entries, not L and D.
        for (k, i) in pattern.permutation() {
            let range = pattern.column(k);
            // Keep the primal curvature correction, but refine any dual
            // perturbation away to preserve the original feasibility equations.
            let diag = self.matrix[range.start] + if i < self.primal { shift.primal } else { 0.0 };
            let mut r = (-diag).mul_add(x[k], residual[k]);
            for (p, j) in pattern.slots(range.start + 1..range.end) {
                r = (-self.matrix[p]).mul_add(x[j], r);
                residual[j] = (-self.matrix[p]).mul_add(x[k], residual[j]);
            }
            residual[k] = r;
        }
        if residual.iter().any(|&v| v != 0.0) {
            self.factors.solve(pattern, residual);
        }
        for (k, i) in pattern.permutation() {
            let value = x[k] + residual[k];
            if !value.is_finite() {
                return Err(LinearFailure::Nonfinite);
            }
            output[i] = value;
        }
        Ok(())
    }

    fn pivoted(&self, rhs: &[f64], output: &mut [f64], shift: Shift) -> Result<(), LinearFailure> {
        let mut system = SparseSystem::new(rhs.to_vec());
        for (k, i) in self.pattern.permutation() {
            let range = self.pattern.column(k);
            system.set(i, i, self.matrix[range.start] + shift.at(i, self.primal));
            for (p, row) in self.pattern.slots(range.start + 1..range.end) {
                let j = self.pattern.original(row);
                system.set(i, j, self.matrix[p]);
                system.set(j, i, self.matrix[p]);
            }
        }
        output.copy_from_slice(&system.solve()?);
        Ok(())
    }
}

impl Shift {
    fn at(self, i: usize, primal: usize) -> f64 {
        if i < primal { self.primal } else { -self.dual }
    }
}

struct Factors {
    lower: Vec<f64>,
    weighted: Vec<f64>,
    pivots: Vec<Pivot>,
    scratch: Vec<f64>,
}

enum Pivot {
    Scalar(f64),
    Pair(Block),
}

impl Factors {
    fn new(pattern: &Columns) -> Self {
        Self {
            lower: pattern.value_buffer(),
            weighted: pattern.value_buffer(),
            pivots: Vec::with_capacity(pattern.permutation().len()),
            scratch: vec![0.0; pattern.permutation().len()],
        }
    }

    fn factor(
        &mut self,
        pattern: &Columns,
        matrix: &[f64],
        primal: usize,
        shift: Shift,
    ) -> Option<Inertia> {
        const THRESHOLD: f64 = 0.1;
        self.pivots.clear();
        let mut inertia = Inertia::default();
        let mut k = 0;
        while k < pattern.permutation().len() {
            let column = pattern.column(k);
            let p = column.start;
            let maximum = self.schur(pattern, matrix, k, shift.at(pattern.original(k), primal))?;
            let a = self.weighted[p];
            if a.abs() >= THRESHOLD * maximum && a != 0.0 {
                for t in p + 1..column.end {
                    self.lower[t] = self.weighted[t] / a;
                }
                self.pivots.push(Pivot::Scalar(a));
                inertia.positive += usize::from(a > 0.0);
                inertia.negative += usize::from(a < 0.0);
                k += 1;
            } else if maximum == 0.0 {
                self.lower[p + 1..column.end].fill(0.0);
                inertia.zero += 1;
                k += 1;
            } else if pattern.can_pair(k) {
                // The two columns have identical tails. The cross-entry belongs
                // to D, so the first column contributes nothing to the second.
                self.lower[p + 1] = 0.0;
                self.schur(
                    pattern,
                    matrix,
                    k + 1,
                    shift.at(pattern.original(k + 1), primal),
                )?;
                let q = column.end;
                let block = Block::new(a, self.weighted[p + 1], self.weighted[q])?;
                for (u, v) in (p + 2..q).zip(q + 1..) {
                    let (l, r) = block.solve(self.weighted[u], self.weighted[v]);
                    if !l.is_finite() || !r.is_finite() || l.abs().max(r.abs()) > THRESHOLD.recip()
                    {
                        return None;
                    }
                    self.lower[u] = l;
                    self.lower[v] = r;
                }
                if block.det < 0.0 {
                    inertia.positive += 1;
                    inertia.negative += 1;
                } else if a > 0.0 {
                    inertia.positive += 2;
                } else {
                    inertia.negative += 2;
                }
                self.pivots.push(Pivot::Pair(block));
                k += 2;
            } else {
                return None;
            }
        }
        Some(inertia)
    }

    // Left-looking updates use W = L D. Each previous column contributes
    // W[k.., j] L[k, j], irrespective of whether it belongs to a 2×2 block.
    fn schur(&mut self, pattern: &Columns, matrix: &[f64], k: usize, shift: f64) -> Option<f64> {
        let column = pattern.column(k);
        for (p, row) in pattern.slots(column.clone()) {
            self.scratch[row] = matrix[p];
        }
        self.scratch[k] += shift;
        for prev in pattern.updates(k) {
            let coefficient = -self.lower[prev.start];
            if coefficient != 0.0 {
                for (p, row) in pattern.slots(prev.clone()) {
                    let y = &mut self.scratch[row];
                    *y = coefficient.mul_add(self.weighted[p], *y);
                }
            }
        }
        let mut maximum = 0.0_f64;
        for (p, row) in pattern.slots(column) {
            let value = self.scratch[row];
            if !value.is_finite() {
                return None;
            }
            maximum = maximum.max(value.abs());
            self.weighted[p] = value;
        }
        Some(maximum)
    }

    fn solve(&self, pattern: &Columns, rhs: &mut [f64]) {
        for k in 0..rhs.len() {
            let x = -rhs[k];
            let column = pattern.column(k);
            for (p, row) in pattern.slots(column.start + 1..column.end) {
                let y = &mut rhs[row];
                *y = self.lower[p].mul_add(x, *y);
            }
        }
        let mut k = 0;
        for pivot in &self.pivots {
            match pivot {
                Pivot::Scalar(d) => rhs[k] /= d,
                Pivot::Pair(block) => {
                    (rhs[k], rhs[k + 1]) = block.solve(rhs[k], rhs[k + 1]);
                    k += 1;
                }
            }
            k += 1;
        }
        for k in (0..rhs.len()).rev() {
            let mut x = rhs[k];
            let column = pattern.column(k);
            for (p, row) in pattern.slots(column.start + 1..column.end) {
                x = (-self.lower[p]).mul_add(rhs[row], x);
            }
            rhs[k] = x;
        }
    }
}

// Normalize before taking a determinant: b² may overflow or underflow even
// for the perfectly conditioned saddle block [[0, b], [b, 0]].
struct Block {
    a: f64,
    b: f64,
    c: f64,
    scale: f64,
    det: f64,
}

impl Block {
    fn new(a: f64, b: f64, c: f64) -> Option<Self> {
        let scale = a.abs().max(b.abs()).max(c.abs());
        let (a, b, c) = (a / scale, b / scale, c / scale);
        let det = a.mul_add(c, -b * b);
        (det.abs() > f64::EPSILON).then_some(Self {
            a,
            b,
            c,
            scale,
            det,
        })
    }

    fn solve(&self, x: f64, y: f64) -> (f64, f64) {
        let (x, y) = (x / self.scale, y / self.scale);
        (
            self.c.mul_add(x, -self.b * y) / self.det,
            self.a.mul_add(y, -self.b * x) / self.det,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::scaling::median;
    use super::{Inertia, Shift, SparsityPattern, SymmetricKktSolver};

    fn diagonal(n: usize) -> SparsityPattern {
        SparsityPattern::from_sorted_rows(n, (0..n).map(|i| [i]))
    }

    fn inertia(solver: &mut SymmetricKktSolver) -> Option<Inertia> {
        solver.factors.factor(
            &solver.pattern,
            &solver.matrix,
            solver.primal,
            Shift::default(),
        )
    }

    #[test]
    fn scaled_saddle_blocks_and_free_columns_report_all_three_signs() {
        let hessian = diagonal(3);
        let jacobian = SparsityPattern::from_sorted_rows(3, [[0]]);
        let mut solver = SymmetricKktSolver::new(&hessian, &jacobian);
        for b in [1e-250, 1.0, -1e250] {
            solver.assemble(&[0.0, -7.0, 0.0], &[b], &[1.0], &[0.0]);
            assert_eq!(
                inertia(&mut solver),
                Some(Inertia {
                    positive: 1,
                    negative: 2,
                    zero: 1
                })
            );
            solver.assemble(&[0.0, 7.0, 1.0], &[b], &[1.0], &[0.0]);
            let mut x = [0.0; 4];
            solver.solve(&[-2.0 * b, 7.0, 4.0, b], &mut x, 0.0).unwrap();
            assert_eq!(x, [1.0, 1.0, 4.0, -2.0]);
        }
    }

    #[test]
    fn shifts_negative_curvature_only_on_the_equality_nullspace() {
        let jacobian = SparsityPattern::from_sorted_rows(2, [[1]]);
        let mut solver = SymmetricKktSolver::new(&diagonal(2), &jacobian);
        let mut x = [0.0; 3];
        solver.assemble(&[-4.0, 2.0], &[1.0], &[1.0], &[0.0]);
        assert_eq!(
            inertia(&mut solver),
            Some(Inertia {
                positive: 1,
                negative: 2,
                zero: 0
            })
        );
        solver.solve(&[1.0, 0.0, 0.0], &mut x, 0.0).unwrap();
        assert!(solver.previous_shift > 4.0 && x[0] > 0.0);
        solver.assemble(&[4.0, -2.0], &[1.0], &[1.0], &[0.0]);
        assert_eq!(
            inertia(&mut solver),
            Some(Inertia {
                positive: 2,
                negative: 1,
                zero: 0
            })
        );
        solver.solve(&[1.0, 0.0, 1.0], &mut x, 0.0).unwrap();
        assert_eq!(solver.previous_shift, 0.0);
        assert_eq!(x, [0.25, 1.0, 2.0]);
    }

    #[test]
    fn unpaired_zero_diagonal_uses_lu_without_forming_a_dense_hub_clique() {
        let n = 512;
        let wide = SparsityPattern::from_sorted_rows(n, std::iter::once(0..n));
        let mut solver = SymmetricKktSolver::new(&diagonal(n), &wide);
        assert!(solver.matrix.len() < 3 * n);
        let mut h = vec![2.0; n];
        h[0] = 0.0;
        solver.assemble(&h, &vec![1.0; n], &[1.0], &[0.0]);
        assert_eq!(inertia(&mut solver), None);
        let mut rhs = vec![5.0; n + 1];
        rhs[0] = 3.0;
        rhs[n] = n as f64;
        let mut x = vec![0.0; n + 1];
        solver.solve(&rhs, &mut x, 0.0).unwrap();
        assert!(x[..n].iter().all(|&v| (v - 1.0).abs() < 1e-12));
        assert!((x[n] - 3.0).abs() < 1e-12);

        // With an additional negative mode we must not accept an unchecked
        // LU ascent step just because the zero pivot lies outside the envelope.
        h[1] = -4.0;
        solver.assemble(&h, &vec![1.0; n], &[1.0], &[0.0]);
        rhs.fill(0.0);
        rhs[1] = 1.0;
        solver.solve(&rhs, &mut x, 0.0).unwrap();
        assert!(x[1] > 0.0);
    }

    #[test]
    fn repeated_active_bound_and_shooting_factors_have_linear_work() {
        for n in [40_usize, 160, 512] {
            let band = SparsityPattern::from_sorted_rows(
                n,
                (0..n).map(|i| i.saturating_sub(1)..(i + 2).min(n)),
            );
            let h: Vec<_> = (0..n)
                .flat_map(|i| {
                    band.row(i)
                        .iter()
                        .map(move |&j| if i == j { 4.0 } else { -1.0 })
                })
                .collect();
            check_reuse(
                &band,
                &diagonal(n),
                &h,
                &vec![1.0; n],
                &[-1.0, -1e-14, 0.0, -0.5],
            );
            let defects = SparsityPattern::from_sorted_rows(
                n + 1,
                (0..=n / 2).map(|i| (2 * i).saturating_sub(2)..=2 * i),
            );
            let jac: Vec<_> = std::iter::once(1.0)
                .chain((0..n / 2).flat_map(|_| [-1.0, -1.0, 1.0]))
                .collect();
            check_reuse(
                &diagonal(n + 1),
                &defects,
                &vec![2.0; n + 1],
                &jac,
                &[0.0, -1e-12, 0.0],
            );
        }
    }

    fn check_reuse(
        h: &SparsityPattern,
        jac: &SparsityPattern,
        h_values: &[f64],
        j_values: &[f64],
        dual: &[f64],
    ) {
        let n = h.rows();
        let m = jac.rows();
        let mut solver = SymmetricKktSolver::new(h, jac);
        // A column of width w contributes at most w(w-1)/2 Schur updates.
        // Test actual fill/work growth rather than relying on wall-clock ratios.
        let work: usize = (0..n + m)
            .map(|k| {
                let width = solver.pattern.column(k).len();
                width * (width - 1) / 2
            })
            .sum();
        assert!(work <= 6 * (n + m), "n={n} work={work}");
        let expected: Vec<_> = (0..n + m).map(|i| (i as f64).cos()).collect();
        let mut rhs = vec![0.0; n + m];
        let mut actual = vec![0.0; n + m];
        let mut diagonal = vec![0.0; m];
        let scale = vec![1.0; m];
        for &d in dual {
            diagonal.fill(d);
            solver.assemble(h_values, j_values, &scale, &diagonal);
            assert_eq!(
                inertia(&mut solver),
                Some(Inertia {
                    positive: n,
                    negative: m,
                    zero: 0
                })
            );
            for (i, y) in rhs[..n].iter_mut().enumerate() {
                *y = h
                    .row(i)
                    .iter()
                    .enumerate()
                    .map(|(p, &j)| h_values[h.row_offsets()[i] + p] * expected[j])
                    .sum();
            }
            for i in 0..m {
                rhs[n + i] = d * expected[n + i];
                for (p, &j) in jac.row(i).iter().enumerate() {
                    let a = j_values[jac.row_offsets()[i] + p];
                    rhs[j] += a * expected[n + i];
                    rhs[n + i] += a * expected[j];
                }
            }
            solver.solve(&rhs, &mut actual, 0.0).unwrap();
            for (&x, &y) in actual.iter().zip(&expected) {
                assert!((x - y).abs() < 2e-13, "n={n}, d={d}: {x} != {y}");
            }
        }
        // Same CSC coefficients and RHS: reused LDLᵀ vs. rebuilding and
        // solving with the threshold-pivoted LU path. Timing is diagnostic.
        let ldl = median(|| solver.solve(&rhs, &mut actual, 0.0).unwrap());
        let lu = median(|| solver.pivoted(&rhs, &mut actual, Shift::default()).unwrap());
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(&x, &y)| (x - y).abs() < 2e-13)
        );
        eprintln!("KKT ({n}+{m}) work={work} LDL={ldl:?} LU={lu:?}");
    }
}
