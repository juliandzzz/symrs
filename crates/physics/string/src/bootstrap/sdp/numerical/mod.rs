//! Bounded Gram-lift optimization by eigenvector separation and dense simplex.

use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use symrs_algebra::linear::numeric::dot;

use super::{AffinePolynomialMatrix, GramPair, PmpError};
use eigen::Spectrum;
use simplex::LpOutcome;

mod eigen;
mod simplex;

/// Limits for the floating-point cutting-plane search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NumericalOptions {
    /// Absolute tolerance on coefficient, box, and PSD residuals.
    pub tolerance: f64,
    /// Maximum number of LP solves. Must be positive.
    pub max_rounds: usize,
    /// Finite, positive bound on the magnitude of every Gram entry. Its
    /// double must be finite to represent the full off-diagonal interval.
    pub gram_entry_bound: f64,
}

/// Floating-point outcome for the bounded lift, never an exact certificate.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum NumericalOutcome {
    /// The LP objective estimate was attained by a candidate meeting the
    /// numerical residual tolerance. No rigorous objective bound is implied.
    Approximate(NumericalSolution),
    /// The floating-point LP detected infeasibility inside the supplied box.
    BoundedRelaxationInfeasible { rounds: usize },
    /// The last candidate did not meet the numerical residual tolerance.
    RoundLimit(NumericalSolution),
    /// Numerical breakdown or exhaustion of the inner LP pivot budget.
    NumericalFailure { rounds: usize },
}

/// Floating-point point and residual diagnostics for the bounded Gram lift.
#[derive(Clone, Debug, PartialEq)]
pub struct NumericalSolution {
    pub parameters: Vec<f64>,
    pub grams: Vec<GramPair<f64>>,
    pub objective: f64,
    /// Largest absolute coefficient equation residual.
    pub coefficient_residual: f64,
    /// Largest estimated PSD violation, using Gershgorin on Jacobi iterates.
    pub psd_residual: f64,
    /// Largest violation of the search box in original coordinates.
    pub box_residual: f64,
    pub rounds: usize,
}

impl Default for NumericalOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-8,
            max_rounds: 128,
            gram_entry_bound: 100.0,
        }
    }
}

pub(super) fn solve(
    objective: &[BigRational],
    constraints: &[AffinePolynomialMatrix],
    ranges: &[(f64, f64)],
    options: NumericalOptions,
) -> Result<NumericalOutcome, PmpError> {
    symrs_core::check_cancelled()?;
    let lift = GramLift::new(objective, constraints, ranges, options)?;
    let outcome = lift.solve(options)?;
    symrs_core::check_cancelled()?;
    Ok(outcome)
}

const MAX_GRAM_ORDER: usize = 32;
const MAX_TABLEAU_CELLS: usize = 1 << 18;

struct GramLift {
    ranges: Vec<Range>,
    grams: Vec<[GramBlock; 2]>,
    equations: Vec<Row>,
    objective: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Range {
    lower: f64,
    upper: f64,
}

#[derive(Clone, Copy)]
struct GramBlock {
    order: usize,
    offset: usize,
}

struct Row {
    weights: Vec<f64>,
    right: f64,
}

impl GramLift {
    fn new(
        objective: &[BigRational],
        constraints: &[AffinePolynomialMatrix],
        ranges: &[(f64, f64)],
        options: NumericalOptions,
    ) -> Result<Self, PmpError> {
        if !options.tolerance.is_finite()
            || options.tolerance <= 0.0
            || options.max_rounds == 0
            || options.gram_entry_bound <= 0.0
            || !(2.0 * options.gram_entry_bound).is_finite()
        {
            return Err(PmpError::NumericalOptions);
        }
        if ranges.len() != objective.len() {
            return Err(PmpError::RangeCount {
                expected: objective.len(),
                actual: ranges.len(),
            });
        }
        let mut variables = ranges.len();
        let mut equations = 0usize;
        for constraint in constraints {
            let order = constraint.constant.order;
            for n in constraint.gram_orders() {
                if n > MAX_GRAM_ORDER {
                    return Err(PmpError::NumericalSize);
                }
                variables = variables.saturating_add(triangle(n));
            }
            equations =
                equations.saturating_add((constraint.degree + 1).saturating_mul(triangle(order)));
        }
        check_size(
            variables,
            variables.saturating_add(equations.saturating_mul(2)),
        )?;

        let mut bounds = Vec::with_capacity(variables);
        for (parameter, &(lower, upper)) in ranges.iter().enumerate() {
            let bound = Range { lower, upper };
            if lower > upper || !bound.width().is_finite() {
                return Err(PmpError::ParameterRange { parameter });
            }
            bounds.push(bound);
        }
        let bound = options.gram_entry_bound;
        let grams: Vec<_> = constraints
            .iter()
            .map(|constraint| GramBlock::for_constraint(constraint, bound, &mut bounds))
            .collect();
        let mut rows = Vec::with_capacity(equations);
        for (constraint, blocks) in constraints.iter().zip(&grams) {
            for entry in constraint.entries() {
                let mut weights = vec![0.0; variables];
                for (weight, term) in weights.iter_mut().zip(&constraint.linear) {
                    *weight = coefficient(term.coefficient(entry))?;
                }
                for (shift, block) in blocks.iter().enumerate() {
                    for (row, column) in
                        entry.gram_entries(constraint.constant.order, block.order, shift)
                    {
                        weights[block.index(row, column)] -= 1.0;
                    }
                }
                rows.push(Row {
                    weights,
                    right: -coefficient(constraint.constant.coefficient(entry))?,
                });
            }
        }
        let objective = objective
            .iter()
            .map(|value| coefficient(Some(value)))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            ranges: bounds,
            grams,
            equations: rows,
            objective,
        })
    }

    fn solve(&self, options: NumericalOptions) -> Result<NumericalOutcome, PmpError> {
        let Some(mut lp) = self.initialize_lp() else {
            return Ok(NumericalOutcome::NumericalFailure { rounds: 0 });
        };
        for rounds in 1..=options.max_rounds {
            symrs_core::check_cancelled()?;
            let unit_point = match simplex::maximize(&lp.rows, &lp.objective) {
                LpOutcome::Optimal(point) => point,
                LpOutcome::Infeasible => {
                    return Ok(NumericalOutcome::BoundedRelaxationInfeasible { rounds });
                }
                LpOutcome::Failure => return Ok(NumericalOutcome::NumericalFailure { rounds }),
            };
            let Some((candidate, cuts)) = self.probe(&unit_point, options.tolerance, rounds) else {
                return Ok(NumericalOutcome::NumericalFailure { rounds });
            };
            if candidate.coefficient_residual > options.tolerance
                || candidate.box_residual > options.tolerance
            {
                return Ok(NumericalOutcome::NumericalFailure { rounds });
            }
            if candidate.psd_residual <= options.tolerance {
                return Ok(NumericalOutcome::Approximate(candidate));
            }
            if rounds == options.max_rounds {
                return Ok(NumericalOutcome::RoundLimit(candidate));
            }
            if cuts.is_empty()
                || check_size(self.ranges.len(), lp.rows.len().saturating_add(cuts.len())).is_err()
            {
                return Ok(NumericalOutcome::NumericalFailure { rounds });
            }
            for cut in cuts {
                if lp.push(cut, 0.0, &self.ranges).is_none() {
                    return Ok(NumericalOutcome::NumericalFailure { rounds });
                }
            }
        }
        Ok(NumericalOutcome::NumericalFailure {
            rounds: options.max_rounds,
        })
    }

    fn initialize_lp(&self) -> Option<BoxLp> {
        let mut objective = vec![0.0; self.ranges.len()];
        for (out, (c, bound)) in objective
            .iter_mut()
            .zip(self.objective.iter().zip(&self.ranges))
        {
            *out = c * bound.width();
        }
        normalize(&mut objective, 0.0)?;
        let mut lp = BoxLp {
            objective,
            rows: Vec::new(),
        };
        for variable in 0..self.ranges.len() {
            let mut row = vec![0.0; self.ranges.len()];
            row[variable] = 1.0;
            lp.rows.push(Row {
                weights: row,
                right: 1.0,
            });
        }
        for Row { weights, right } in &self.equations {
            lp.push(weights.clone(), *right, &self.ranges)?;
            lp.push(weights.iter().map(|w| -w).collect(), -*right, &self.ranges)?;
        }
        Some(lp)
    }

    fn probe(
        &self,
        unit_point: &[f64],
        tolerance: f64,
        rounds: usize,
    ) -> Option<(NumericalSolution, Vec<Vec<f64>>)> {
        let point: Vec<_> = unit_point
            .iter()
            .zip(&self.ranges)
            .map(|(&t, range)| t.mul_add(range.width(), range.lower))
            .collect();
        let box_residual = max_finite(
            point
                .iter()
                .zip(&self.ranges)
                .map(|(&x, range)| (range.lower - x).max(x - range.upper)),
        )?;
        let coefficient_residual = max_finite(
            self.equations
                .iter()
                .map(|row| (dot(&row.weights, &point) - row.right).abs()),
        )?;
        let objective = dot(&self.objective, &point[..self.objective.len()]);
        if !objective.is_finite() {
            return None;
        }
        let mut grams = Vec::with_capacity(self.grams.len());
        let mut cuts = Vec::new();
        let mut psd_residual: f64 = 0.0;
        for pair in &self.grams {
            let [unweighted, weighted] = pair.map(|block| block.dense(&point));
            for (block, matrix) in pair.iter().zip([&unweighted, &weighted]) {
                if block.order > 0 {
                    let Spectrum {
                        lower,
                        direction,
                        rayleigh,
                    } = eigen::probe(matrix, block.order, tolerance)?;
                    psd_residual = psd_residual.max(-lower);
                    if lower < -tolerance && rayleigh < 0.0 {
                        cuts.push(block.cut(&direction, point.len()));
                    }
                }
            }
            grams.push(GramPair {
                unweighted,
                weighted,
            });
        }
        let parameters = point[..self.objective.len()].to_vec();
        Some((
            NumericalSolution {
                parameters,
                grams,
                objective,
                coefficient_residual,
                psd_residual,
                box_residual,
                rounds,
            },
            cuts,
        ))
    }
}

struct BoxLp {
    rows: Vec<Row>,
    objective: Vec<f64>,
}

impl BoxLp {
    fn push(&mut self, mut weights: Vec<f64>, mut right: f64, bounds: &[Range]) -> Option<()> {
        for (weight, bound) in weights.iter_mut().zip(bounds) {
            right = (-*weight).mul_add(bound.lower, right);
            *weight *= bound.width();
        }
        right = normalize(&mut weights, right)?;
        self.rows.push(Row { weights, right });
        Some(())
    }
}

impl GramBlock {
    fn for_constraint(
        constraint: &AffinePolynomialMatrix,
        bound: f64,
        ranges: &mut Vec<Range>,
    ) -> [Self; 2] {
        let matrix_order = constraint.constant.order;
        let diagonal_degrees: Vec<_> = (0..matrix_order)
            .map(|i| constraint.diagonal_degree(i))
            .collect();
        let [unweighted, weighted] = constraint.gram_orders();
        [(unweighted, 0), (weighted, 1)].map(|(order, shift)| {
            let offset = ranges.len();
            // The highest nonzero Gram diagonal in each polynomial diagonal
            // contributes a unique leading term (even/odd). Missing degrees
            // therefore force zero rows, not near-zero pivots.
            let active = |i: usize| {
                diagonal_degrees[i % matrix_order]
                    .is_some_and(|degree| 2 * (i / matrix_order) + shift <= degree)
            };
            for col in 0..order {
                for row in 0..=col {
                    let upper = if active(row) && active(col) {
                        bound
                    } else {
                        0.0
                    };
                    ranges.push(Range {
                        lower: if row == col { 0.0 } else { -upper },
                        upper,
                    });
                }
            }
            Self { order, offset }
        })
    }

    fn index(self, row: usize, column: usize) -> usize {
        self.offset + triangle(row.max(column)) + row.min(column)
    }

    fn dense(self, point: &[f64]) -> Vec<f64> {
        (0..self.order)
            .flat_map(|row| (0..self.order).map(move |col| point[self.index(row, col)]))
            .collect()
    }

    fn cut(self, direction: &[f64], variables: usize) -> Vec<f64> {
        let mut weights = vec![0.0; variables];
        for (row, &v_row) in direction.iter().enumerate() {
            weights[self.index(row, row)] = -v_row * v_row;
            for (col, &v_col) in direction.iter().enumerate().take(row) {
                weights[self.index(row, col)] = -2.0 * v_row * v_col;
            }
        }
        weights
    }
}

impl Range {
    fn width(self) -> f64 {
        self.upper - self.lower
    }
}

fn triangle(n: usize) -> usize {
    n * (n + 1) / 2
}

fn check_size(variables: usize, rows: usize) -> Result<(), PmpError> {
    if rows
        .saturating_add(2)
        .saturating_mul(variables.saturating_add(2))
        > MAX_TABLEAU_CELLS
    {
        return Err(PmpError::NumericalSize);
    }
    Ok(())
}

fn coefficient(coefficient: Option<&BigRational>) -> Result<f64, PmpError> {
    let Some(value) = coefficient else {
        return Ok(0.0);
    };
    value
        .to_f64()
        .filter(|x| x.is_finite() && (*x != 0.0 || value.is_zero()))
        .ok_or(PmpError::FloatConversion)
}

fn normalize(weights: &mut [f64], right: f64) -> Option<f64> {
    let scale = max_finite(weights.iter().map(|w| w.abs()).chain([right.abs()]))?;
    if scale > 0.0 {
        for weight in weights {
            *weight /= scale;
        }
        Some(right / scale)
    } else {
        Some(right)
    }
}

fn max_finite(mut values: impl Iterator<Item = f64>) -> Option<f64> {
    values.try_fold(0.0_f64, |max, value| {
        value.is_finite().then(|| max.max(value))
    })
}

#[test]
fn positive_round_limits_allow_early_convergence() {
    let run = |max_rounds| {
        let options = NumericalOptions {
            max_rounds,
            ..NumericalOptions::default()
        };
        solve(
            &[BigRational::from_integer(1.into())],
            &[],
            &[(0.0, 1.0)],
            options,
        )
    };
    assert!(matches!(run(0), Err(PmpError::NumericalOptions)));
    let NumericalOutcome::Approximate(solution) = run(usize::MAX).unwrap() else {
        panic!("expected a feasible box optimum");
    };
    assert_eq!(solution.rounds, 1);
}
