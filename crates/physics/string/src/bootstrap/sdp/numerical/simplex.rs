//! Dense two-phase simplex on normalized inequalities with nonnegative variables.

use super::Row;

pub(super) enum LpOutcome {
    Optimal(Vec<f64>),
    Infeasible,
    Failure,
}

pub(super) fn maximize(rows: &[Row], objective: &[f64]) -> LpOutcome {
    let mut tableau = Tableau::new(rows, objective);
    match tableau.phase_one() {
        Some(true) => {}
        Some(false) => return LpOutcome::Infeasible,
        None => return LpOutcome::Failure,
    }
    if tableau.optimize(tableau.constraints()).is_none() {
        return LpOutcome::Failure;
    }
    LpOutcome::Optimal(tableau.solution())
}

const EPSILON: f64 = 1e-11;
const MAX_PIVOTS: usize = 4096;
const ARTIFICIAL: usize = usize::MAX;

struct Tableau {
    cells: Vec<Vec<f64>>,
    basic: Vec<usize>,
    nonbasic: Vec<usize>,
    pivots: usize,
}

impl Tableau {
    fn new(rows: &[Row], objective: &[f64]) -> Self {
        let n = objective.len();
        let m = rows.len();
        // Each constraint is x_basic = rhs - sum(a_j x_j). The artificial
        // variable relaxes every inequality uniformly in phase I.
        let mut cells = Vec::with_capacity(m + 2);
        for row in rows {
            let mut cells_row = row.weights.clone();
            cells_row.extend([-1.0, row.right]);
            cells.push(cells_row);
        }
        cells.push(objective.iter().map(|c| -c).chain([0.0, 0.0]).collect());
        let mut phase_one = vec![0.0; n + 2];
        phase_one[n] = 1.0;
        cells.push(phase_one);
        Self {
            cells,
            basic: (n..n + m).collect(),
            nonbasic: (0..n).chain([ARTIFICIAL]).collect(),
            pivots: 0,
        }
    }

    fn phase_one(&mut self) -> Option<bool> {
        let rhs = self.nonbasic.len();
        let Some(row) = (0..self.constraints())
            .filter(|&i| self.cells[i][rhs] < -EPSILON)
            .min_by(|&i, &j| self.cells[i][rhs].total_cmp(&self.cells[j][rhs]))
        else {
            return Some(true);
        };
        self.pivot(row, rhs - 1)?;
        let objective = self.constraints() + 1;
        self.optimize(objective)?;
        let value = self.cells[objective][rhs];
        if value < -EPSILON {
            return Some(false);
        }
        if value > EPSILON {
            return None;
        }
        if let Some(row) = self.basic.iter().position(|&id| id == ARTIFICIAL) {
            let column = (0..rhs)
                .filter(|&j| self.cells[row][j].abs() > EPSILON)
                .max_by(|&a, &b| {
                    self.cells[row][a]
                        .abs()
                        .total_cmp(&self.cells[row][b].abs())
                });
            if let Some(column) = column {
                self.pivot(row, column)?;
            }
        }
        Some(true)
    }

    fn optimize(&mut self, objective: usize) -> Option<()> {
        let rhs = self.nonbasic.len();
        loop {
            let entering = (0..rhs)
                .filter(|&j| self.nonbasic[j] != ARTIFICIAL && self.cells[objective][j] < -EPSILON)
                .min_by_key(|&j| self.nonbasic[j]);
            let Some(column) = entering else {
                return Some(());
            };
            self.pivot(self.leaving_row(column, rhs)?, column)?;
        }
    }

    fn leaving_row(&self, column: usize, rhs: usize) -> Option<usize> {
        // Harris' two-pass ratio test permits a small primal perturbation
        // so near ties use a stronger pivot instead of amplifying roundoff.
        let eligible = || {
            (0..self.constraints())
                .map(|i| (i, self.cells[i][column], self.cells[i][rhs].max(0.0)))
                .filter(|&(_, slope, _)| slope > EPSILON)
        };
        let step = eligible()
            .map(|(_, slope, value)| (value + EPSILON) / slope)
            .fold(f64::INFINITY, f64::min);
        if !step.is_finite() {
            return None;
        }
        eligible()
            .filter(|&(_, slope, value)| value / slope <= step)
            .max_by(|&(i, a, _), &(j, b, _)| {
                a.total_cmp(&b)
                    .then_with(|| self.basic[j].cmp(&self.basic[i]))
            })
            .map(|(i, _, _)| i)
    }

    fn pivot(&mut self, row: usize, column: usize) -> Option<()> {
        if self.pivots >= MAX_PIVOTS {
            return None;
        }
        self.pivots += 1;
        let reciprocal = self.cells[row][column].recip();
        let mut pivot_row: Vec<_> = self.cells[row].iter().map(|v| v * reciprocal).collect();
        pivot_row[column] = reciprocal;
        for (i, cells) in self.cells.iter_mut().enumerate() {
            if i == row {
                continue;
            }
            let factor = -cells[column];
            for (j, (cell, &entry)) in cells.iter_mut().zip(&pivot_row).enumerate() {
                *cell = if j == column {
                    factor * reciprocal
                } else {
                    factor.mul_add(entry, *cell)
                };
            }
        }
        self.cells[row] = pivot_row;
        std::mem::swap(&mut self.basic[row], &mut self.nonbasic[column]);
        self.cells
            .iter()
            .flatten()
            .all(|v| v.is_finite())
            .then_some(())
    }

    fn constraints(&self) -> usize {
        self.basic.len()
    }

    fn solution(&self) -> Vec<f64> {
        let rhs = self.nonbasic.len();
        let mut point = vec![0.0; rhs - 1];
        for (&id, row) in self.basic.iter().zip(&self.cells) {
            if let Some(value) = point.get_mut(id) {
                *value = row[rhs];
            }
        }
        point
    }
}
