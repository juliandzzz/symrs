//! Recover a basic lift from the public exact simplex certificates.

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::super::linear_program::{LinearProgramOutcome, StandardFormLinearProgram};
use super::{
    F, ParametricLp, ParametricLpError, ParametricLpLimits, ParametricLpOutcome, Result, Symbol,
    basis::Minor,
};

pub(super) fn solve(
    problem: &ParametricLp,
    parameter: &Symbol,
    sample: &BigRational,
    limits: ParametricLpLimits,
) -> Result<ParametricLpOutcome> {
    crate::check_cancelled()?;
    limits
        .lp_limits
        .check_dimensions(problem.objective.len(), problem.rhs.len())?;
    let point = HashMap::from([(parameter.clone(), sample.clone())]);
    let specialize = |values: &[F]| -> Result<Vec<BigRational>> {
        values
            .iter()
            .map(|value| {
                crate::check_cancelled()?;
                if let Some(q) = value.as_rational() {
                    return Ok(q);
                }
                Ok(value.evaluate(&point)?)
            })
            .collect()
    };
    let matrix = problem
        .matrix
        .iter()
        .map(|row| specialize(row))
        .collect::<Result<Vec<_>>>()?;
    let costs = specialize(&problem.objective)?;
    let lp =
        StandardFormLinearProgram::new(matrix.clone(), specialize(&problem.rhs)?, costs.clone())?;
    let n = costs.len();
    match lp.solve_with_limits(limits.lp_limits)? {
        LinearProgramOutcome::Optimal(optimal) => {
            let y = optimal.boundedness.dual_multipliers;
            // A basic dual is tight on a spanning set. Extend the positive
            // support only with tight columns, including zero-valued basics.
            let mut profile = ColumnProfile::new(matrix.len());
            let tight = (0..n)
                .filter(|&j| optimal.primal[j].is_zero() && price(&matrix, j, &y) == costs[j]);
            profile.complete(&matrix, support(&optimal.primal).chain(tight), limits)?;
            let minor = profile.minor(problem, limits)?;
            Ok(ParametricLpOutcome::Optimal(Box::new(
                minor.certificate(problem, limits)?,
            )))
        }
        LinearProgramOutcome::Unbounded(ray) => {
            let mut profile = ColumnProfile::new(matrix.len());
            profile.complete(&matrix, support(&ray.feasible_point), limits)?;
            // The simplex ray is a single circuit. Whichever dependent
            // nonbasic column closes it gives the same positively scaled ray.
            let mut entering = None;
            for j in support(&ray.improving_ray) {
                if ray.feasible_point[j].is_zero() && !profile.insert(&matrix, j, limits)? {
                    entering = Some(j);
                    break;
                }
            }
            let entering =
                entering.ok_or(ParametricLpError::Invariant("no dependent ray column"))?;
            profile.complete(&matrix, (0..n).filter(|&j| j != entering), limits)?;
            profile.minor(problem, limits)?.unbounded(problem, entering)
        }
        LinearProgramOutcome::Infeasible(farkas) => {
            let y = farkas.multipliers;
            let mut lift: Vec<_> = y.iter().cloned().map(F::from_rational).collect();
            if problem
                .matrix
                .iter()
                .flatten()
                .any(|a| a.as_rational().is_none())
            {
                ColumnProfile::farkas(&matrix, n, &y, limits)?
                    .minor(problem, limits)?
                    .continue_farkas(problem, &mut lift)?;
            }
            Ok(ParametricLpOutcome::Infeasible { multipliers: lift })
        }
    }
}

fn support(values: &[BigRational]) -> impl Iterator<Item = usize> {
    values
        .iter()
        .enumerate()
        .filter_map(|(j, value)| (!value.is_zero()).then_some(j))
}

fn price(matrix: &[Vec<BigRational>], j: usize, y: &[BigRational]) -> BigRational {
    matrix
        .iter()
        .zip(y)
        .filter(|(row, v)| !row[j].is_zero() && !v.is_zero())
        .map(|(row, v)| &row[j] * v)
        .sum()
}

/// Incremental echelon form of selected *columns*, retaining the original
/// equation indices of their pivots. Never enumerates combinatorial bases.
struct ColumnProfile {
    rows: Vec<usize>,
    columns: Vec<usize>,
    echelon: Vec<Vec<BigRational>>,
    pivot_order: Vec<usize>,
}

impl ColumnProfile {
    fn new(m: usize) -> Self {
        Self {
            rows: Vec::new(),
            columns: Vec::new(),
            echelon: Vec::new(),
            pivot_order: (0..m).collect(),
        }
    }

    fn complete(
        &mut self,
        matrix: &[Vec<BigRational>],
        columns: impl Iterator<Item = usize>,
        limits: ParametricLpLimits,
    ) -> Result<()> {
        for j in columns {
            crate::check_cancelled()?;
            if self.rows.len() == matrix.len() {
                break;
            }
            if !self.columns.contains(&j) {
                self.insert(matrix, j, limits)?;
            }
        }
        Ok(())
    }

    fn farkas(
        matrix: &[Vec<BigRational>],
        n: usize,
        y: &[BigRational],
        limits: ParametricLpLimits,
    ) -> Result<Self> {
        // The tight original and signed artificial columns span the row
        // space. Pivot first on coordinates not fixed by a unit price:
        // then every free price is ±1, so only finitely many distinct
        // lifts can arise, independently of the rational samples.
        let mut profile = Self::new(matrix.len());
        profile.pivot_order.sort_by_key(|&i| y[i].abs().is_one());
        let tight = (0..n).filter(|&j| price(matrix, j, y).is_zero());
        profile.complete(matrix, tight, limits)?;
        Ok(profile)
    }

    fn insert(
        &mut self,
        matrix: &[Vec<BigRational>],
        j: usize,
        limits: ParametricLpLimits,
    ) -> Result<bool> {
        let mut column: Vec<_> = matrix.iter().map(|row| row[j].clone()).collect();
        for (&pivot, previous) in self.rows.iter().zip(&self.echelon) {
            crate::check_cancelled()?;
            if column[pivot].is_zero() {
                continue;
            }
            let factor = column[pivot].clone();
            for (entry, coefficient) in column.iter_mut().zip(previous) {
                if !coefficient.is_zero() {
                    *entry -= &factor * coefficient;
                }
            }
        }
        let Some(&i) = self.pivot_order.iter().find(|&&i| !column[i].is_zero()) else {
            return Ok(false);
        };
        let pivot = column[i].clone();
        for entry in &mut column {
            if !entry.is_zero() {
                *entry /= &pivot;
            }
            if entry.numer().bits().max(entry.denom().bits())
                > limits.lp_limits.max_coefficient_bits
            {
                return Err(ParametricLpError::Limit("basis profile coefficient bits"));
            }
        }
        self.rows.push(i);
        self.columns.push(j);
        self.echelon.push(column);
        Ok(true)
    }

    fn minor(mut self, problem: &ParametricLp, limits: ParametricLpLimits) -> Result<Minor> {
        self.rows.sort_unstable();
        Minor::new(problem, self.rows, self.columns, limits)
    }
}
