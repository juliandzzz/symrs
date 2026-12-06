//! Two-stage Gauss–Legendre collocation with an exact state Jacobian for Newton.

use symrs::math::{OptimizedProgram, optimize_for_evaluation_with_variables};
use symrs_core::{Expr, Symbol};

use super::{IntegratorError, evaluate, finite, validate_state, validate_step};
use crate::ad::{SparsityPattern, sparse_jacobian};

/// Fourth-order, A-stable (not L-stable) fixed-step implicit Runge–Kutta.
///
/// The two stage equations are solved together by Newton iteration using
/// the graph-colored exact symbolic state Jacobian, compiled for binary64
/// evaluation. Time, when declared, is evaluated at the collocation nodes
/// and is not included in the Jacobian. The Newton linear solve uses dense
/// storage and partial pivoting.
#[derive(Debug)]
pub struct GaussLegendre4 {
    rhs: Vec<OptimizedProgram>,
    jacobian: Vec<OptimizedProgram>,
    pattern: SparsityPattern,
    has_time_variable: bool,
}

/// Convergence criteria and correction budget for Gauss–Legendre Newton iterations.
///
/// Each stage residual must be at most `atol + rtol * max(|y|, |stage|)`
/// componentwise. The default tolerances are both `1e-12` and the default
/// correction budget is 16. These are not estimates of timestep error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NewtonOptions {
    absolute_tolerance: f64,
    relative_tolerance: f64,
    max_iterations: usize,
}

impl NewtonOptions {
    /// Sets the positive absolute tolerance, nonnegative relative tolerance,
    /// and maximum Newton corrections.
    ///
    /// # Errors
    /// Returns an error for nonfinite or invalid tolerances or a zero budget.
    pub fn new(
        absolute_tolerance: f64,
        relative_tolerance: f64,
        max_iterations: usize,
    ) -> Result<Self, IntegratorError> {
        if !absolute_tolerance.is_finite()
            || absolute_tolerance <= 0.0
            || !relative_tolerance.is_finite()
            || relative_tolerance < 0.0
            || max_iterations == 0
        {
            return Err(IntegratorError::InvalidNewtonOptions);
        }
        Ok(Self {
            absolute_tolerance,
            relative_tolerance,
            max_iterations,
        })
    }
}

impl Default for NewtonOptions {
    fn default() -> Self {
        Self {
            absolute_tolerance: 1e-12,
            relative_tolerance: 1e-12,
            max_iterations: 16,
        }
    }
}

impl GaussLegendre4 {
    /// Compiles `y' = f(t, y)` with components in the supplied state-symbol order.
    ///
    /// Use `None` for an autonomous system. For fixed parameters, substitute
    /// their values into the expressions before compilation.
    ///
    /// # Errors
    /// The dense Newton solve limits this integrator to 1–256 state variables.
    /// Undeclared or repeated symbols, an incorrect number of equations, and
    /// unsupported expressions or derivatives (including symbolic domain
    /// conditions) are errors.
    pub fn compile(
        state_variables: &[Symbol],
        time_variable: Option<&Symbol>,
        rhs: &[Expr],
    ) -> Result<Self, IntegratorError> {
        // Bound the dense (2n)² Newton matrix to 2 MiB.
        const MAX_DIMENSION: usize = 256;
        let states = state_variables.len();
        if !(1..=MAX_DIMENSION).contains(&states) {
            return Err(IntegratorError::OdeDimension {
                actual: states,
                maximum: MAX_DIMENSION,
            });
        }
        if rhs.len() != states {
            return Err(IntegratorError::EquationCount {
                states,
                equations: rhs.len(),
            });
        }
        let variables: Vec<_> = state_variables
            .iter()
            .chain(time_variable)
            .cloned()
            .collect();
        let compile = |expressions: &[Expr]| {
            expressions
                .iter()
                .map(|expr| optimize_for_evaluation_with_variables(expr, &variables))
                .collect::<Result<Vec<_>, _>>()
        };
        let rhs_programs = compile(rhs)?;
        let jacobian = sparse_jacobian(rhs, state_variables)?;
        Ok(Self {
            rhs: rhs_programs,
            jacobian: compile(jacobian.values())?,
            pattern: jacobian.pattern().clone(),
            has_time_variable: time_variable.is_some(),
        })
    }

    /// Returns the number of state components.
    pub fn dimension(&self) -> usize {
        self.rhs.len()
    }

    /// Evaluates the compiled right-hand side at `(time, state)`.
    ///
    /// # Errors
    /// Returns an error for a wrong state length or nonfinite inputs or results.
    pub fn evaluate(&self, time: f64, state: &[f64]) -> Result<Vec<f64>, IntegratorError> {
        self.validate_point(time, state)?;
        let point = self.point(time, state);
        self.rhs
            .iter()
            .map(|program| evaluate(program, &point))
            .collect()
    }

    /// Takes one signed step from `time` to `time + step`, returning the new state.
    ///
    /// # Errors
    /// Returns an error for invalid inputs, nonfinite intermediate/output values,
    /// a singular Newton matrix, or exhaustion of the correction budget.
    pub fn step(
        &self,
        time: f64,
        state: &[f64],
        step: f64,
        options: NewtonOptions,
    ) -> Result<Vec<f64>, IntegratorError> {
        self.validate_point(time, state)?;
        validate_step(step)?;
        finite(time + step)?;
        let mut points = C.map(|node| self.point(step.mul_add(node, time), state));
        let n = self.dimension();
        let mut rates = [vec![0.0; n], vec![0.0; n]];
        let mut correction = vec![0.0; 2 * n];
        let mut matrix = Vec::new();
        for iteration in 0..=options.max_iterations {
            self.stage_rates(&points, &mut rates)?;
            if stage_defects(state, step, &points, &rates, options, &mut correction)? {
                return state
                    .iter()
                    .zip(rates[0].iter().zip(&rates[1]))
                    .map(|(&initial, (&first, &second))| {
                        finite(step.mul_add(0.5 * first + 0.5 * second, initial))
                    })
                    .collect();
            }
            if iteration == options.max_iterations {
                break;
            }
            self.newton_matrix(step, &points, &mut matrix)?;
            solve(&mut matrix, &mut correction)?;
            for (point, delta) in points.iter_mut().zip(correction.chunks_exact(n)) {
                for (value, delta) in point.iter_mut().zip(delta) {
                    *value = finite(*value + delta)?;
                }
            }
        }
        Err(IntegratorError::NewtonDidNotConverge {
            iterations: options.max_iterations,
        })
    }

    fn validate_point(&self, time: f64, state: &[f64]) -> Result<(), IntegratorError> {
        if !time.is_finite() {
            return Err(IntegratorError::NonFiniteInput("time"));
        }
        validate_state(state, self.dimension(), "state")
    }

    fn point(&self, time: f64, state: &[f64]) -> Vec<f64> {
        state
            .iter()
            .copied()
            .chain(self.has_time_variable.then_some(time))
            .collect()
    }

    fn stage_rates(
        &self,
        points: &[Vec<f64>; 2],
        rates: &mut [Vec<f64>; 2],
    ) -> Result<(), IntegratorError> {
        for (point, rate) in points.iter().zip(rates) {
            for (program, value) in self.rhs.iter().zip(rate) {
                *value = evaluate(program, point)?;
            }
        }
        Ok(())
    }

    fn newton_matrix(
        &self,
        step: f64,
        points: &[Vec<f64>; 2],
        matrix: &mut Vec<f64>,
    ) -> Result<(), IntegratorError> {
        let n = self.dimension();
        let width = 2 * n;
        matrix.resize(width * width, 0.0);
        matrix.fill(0.0);
        for i in 0..width {
            matrix[i * (width + 1)] = 1.0;
        }
        // Block (i,j) is δ_ij I - h a_ij f_y(t + c_j h, Y_j).
        let columns = self.pattern.column_indices();
        for (j, point) in points.iter().enumerate() {
            for (row, offsets) in self.pattern.row_offsets().windows(2).enumerate() {
                for entry in offsets[0]..offsets[1] {
                    let derivative = evaluate(&self.jacobian[entry], point)?;
                    let column = j * n + columns[entry];
                    for (i, weights) in A.iter().enumerate() {
                        let value = &mut matrix[(i * n + row) * width + column];
                        *value = finite((-step * weights[j]).mul_add(derivative, *value))?;
                    }
                }
            }
        }
        Ok(())
    }
}

const SQRT_THREE_OVER_SIX: f64 = 0.288_675_134_594_812_87;
const C: [f64; 2] = [0.5 - SQRT_THREE_OVER_SIX, 0.5 + SQRT_THREE_OVER_SIX];
const A: [[f64; 2]; 2] = [
    [0.25, 0.25 - SQRT_THREE_OVER_SIX],
    [0.25 + SQRT_THREE_OVER_SIX, 0.25],
];

fn stage_defects(
    state: &[f64],
    step: f64,
    points: &[Vec<f64>; 2],
    rates: &[Vec<f64>; 2],
    options: NewtonOptions,
    defects: &mut [f64],
) -> Result<bool, IntegratorError> {
    let n = state.len();
    let mut converged = true;
    for (i, (point, defects)) in points.iter().zip(defects.chunks_exact_mut(n)).enumerate() {
        for (k, defect) in defects.iter_mut().enumerate() {
            let weighted = A[i][0] * rates[0][k] + A[i][1] * rates[1][k];
            *defect = finite(step.mul_add(weighted, state[k] - point[k]))?;
            let magnitude = state[k].abs().max(point[k].abs());
            let tolerance = options
                .relative_tolerance
                .mul_add(magnitude, options.absolute_tolerance);
            converged &= defect.abs() <= tolerance;
        }
    }
    Ok(converged)
}

fn solve(matrix: &mut [f64], rhs: &mut [f64]) -> Result<(), IntegratorError> {
    let n = rhs.len();
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&a, &b| {
                matrix[a * n + column]
                    .abs()
                    .total_cmp(&matrix[b * n + column].abs())
            })
            .expect("at least the diagonal is a pivot candidate");
        if matrix[pivot * n + column] == 0.0 {
            return Err(IntegratorError::SingularNewtonMatrix);
        }
        if pivot != column {
            for j in column..n {
                matrix.swap(column * n + j, pivot * n + j);
            }
            rhs.swap(column, pivot);
        }
        let diagonal = matrix[column * n + column];
        for i in column + 1..n {
            let factor = matrix[i * n + column] / diagonal;
            for j in column + 1..n {
                matrix[i * n + j] =
                    finite((-factor).mul_add(matrix[column * n + j], matrix[i * n + j]))?;
            }
            rhs[i] = finite((-factor).mul_add(rhs[column], rhs[i]))?;
        }
    }
    for i in (0..n).rev() {
        let mut value = rhs[i];
        for j in i + 1..n {
            value = (-matrix[i * n + j]).mul_add(rhs[j], value);
        }
        rhs[i] = finite(value / matrix[i * n + i])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn singular_newton_matrix_is_rejected_after_pivoting() {
        let mut matrix = [1.0, 2.0, 2.0, 4.0];
        let mut rhs = [1.0, 2.0];
        assert!(matches!(
            solve(&mut matrix, &mut rhs),
            Err(IntegratorError::SingularNewtonMatrix)
        ));
    }
}
