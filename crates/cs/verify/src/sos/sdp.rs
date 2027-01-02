//! Dense phase-I SDP for numerical Gram candidates, not certificates.

use super::SosError;
use symrs_algebra::linear::numeric::{
    HouseholderQr, NumericDecompositionError as NumericError, axpy, cholesky_in_place, dot,
    hermitian_part_in_place, inverse_lower_adjoint, multiply_into, positive_definite_step,
    solve_lower_in_place,
};
use symrs_algebra::linear::{DenseMatrix, MatrixView, MatrixViewMut};

type Result<T> = std::result::Result<T, NumericError>;

/// Find an affine candidate; neither a candidate nor its absence proves feasibility.
pub(super) fn solve(
    dimensions: &[usize],
    constant: &[f64],
    directions: &[Vec<f64>],
    max_iterations: usize,
    tolerance: f64,
) -> super::Result<Option<Vec<f64>>> {
    symrs_core::check_cancelled()?;
    assert!(dimensions.iter().all(|&n| n > 0));
    let entries = dimensions
        .iter()
        .try_fold(0usize, |total, &n| total.checked_add(n.checked_mul(n)?));
    assert_eq!(entries, Some(constant.len()));
    assert!(directions.iter().all(|a| a.len() == constant.len()));

    let count = directions
        .len()
        .checked_add(1)
        .ok_or(SosError::AllocationLimit)?;
    let width = constant
        .len()
        .checked_add(1)
        .ok_or(SosError::AllocationLimit)?;
    super::check_workspace::<f64>(count, width)?;
    let Some(phase) = PhaseOne::new(dimensions, constant, directions) else {
        return Ok(None);
    };
    match iterate(&phase, max_iterations, tolerance) {
        Ok(candidate) => Ok(candidate),
        Err(NumericError::Cancelled(cancelled)) => Err(cancelled.into()),
        Err(NumericError::Shape(_)) => Err(SosError::AllocationLimit),
        Err(_) => Ok(None),
    }
}

fn iterate(phase: &PhaseOne, max_iterations: usize, tolerance: f64) -> Result<Option<Vec<f64>>> {
    let mut iterate = phase.initial_iterate();
    for iteration in 0..=max_iterations {
        symrs_core::check_cancelled()?;
        if phase.near_feasible(&iterate, tolerance)? {
            break;
        }
        if iteration == max_iterations || phase.positive_optimum(&iterate, tolerance) {
            return Ok(None);
        }
        let Some(next) = phase.advance(&iterate)? else {
            return Ok(None);
        };
        if iterate.parameters == next.parameters && iterate.dual == next.dual {
            return Ok(None);
        }
        iterate = next;
    }
    let result: Vec<_> = iterate
        .parameters
        .iter()
        .zip(&phase.direction_scales)
        .map(|(&y, &scale)| undo_scale(y, phase.constant_scale, scale))
        .collect();
    Ok(result.iter().all(|y| y.is_finite()).then_some(result))
}

struct PhaseOne {
    cone: Cone,
    constant: Vec<f64>,
    directions: Vec<Vec<f64>>,
    constant_scale: f64,
    direction_scales: Vec<f64>,
}

struct Iterate {
    parameters: Vec<f64>,
    primal: Vec<f64>,
    dual: Vec<f64>,
}

impl PhaseOne {
    fn new(dimensions: &[usize], constant: &[f64], directions: &[Vec<f64>]) -> Option<Self> {
        let constant_scale = max_abs(constant).max(f64::MIN_POSITIVE);
        let direction_scales: Vec<_> = directions.iter().map(|a| max_abs(a)).collect();
        if direction_scales.iter().any(|&s| s <= 0.0) {
            return None; // A direction can vanish in the exact-to-f64 conversion.
        }
        let mut constant: Vec<_> = constant.iter().map(|v| v / constant_scale).collect();
        let mut directions: Vec<Vec<_>> = directions
            .iter()
            .zip(&direction_scales)
            .map(|(a, scale)| a.iter().map(|v| v / scale).chain([0.0]).collect())
            .collect();

        // Minimize t with F(x) + t I ≽ 0 and 1 + t ≥ 0. The scalar block leaves
        // feasibility at t ≤ 0 unchanged and makes the shift direction independent.
        constant.push(1.0);
        let cone = Cone {
            dimensions: dimensions.iter().copied().chain([1]).collect(),
        };
        directions.push(cone.identity());
        Some(Self {
            cone,
            constant,
            directions,
            constant_scale,
            direction_scales,
        })
    }

    fn initial_iterate(&self) -> Iterate {
        let mut parameters = vec![0.0; self.directions.len()];
        // Strict diagonal dominance gives a positive definite primal slack.
        *parameters.last_mut().unwrap() = self.cone.max_row_sum(&self.constant) + 1.0;
        let primal = self.affine(&parameters);
        let rank = self.cone.rank();
        let dual = self.cone.identity().into_iter().map(|v| v / rank).collect();
        Iterate {
            parameters,
            primal,
            dual,
        }
    }

    fn near_feasible(&self, iterate: &Iterate, tolerance: f64) -> Result<bool> {
        let (shift, parameters) = iterate.parameters.split_last().unwrap();
        Ok(*shift <= tolerance || self.cone.cholesky(self.affine(parameters))?.is_some())
    }

    // A positive optimal phase-I shift is a numerical miss, not an exact
    // refutation. Check stationarity as the initial dual need not be feasible.
    fn positive_optimum(&self, iterate: &Iterate, tolerance: f64) -> bool {
        let shift = *iterate.parameters.last().expect("phase-I shift");
        let gap = dot(&iterate.primal, &iterate.dual);
        if gap.abs() > tolerance * (1.0 + shift.abs()) {
            return false;
        }
        let (identity, directions) = self.directions.split_last().expect("phase-I shift");
        (dot(identity, &iterate.dual) - 1.0).abs() <= tolerance
            && directions
                .iter()
                .all(|d| dot(d, &iterate.dual).abs() <= tolerance)
    }

    fn advance(&self, iterate: &Iterate) -> Result<Option<Iterate>> {
        let cone = &self.cone;
        let system = NewtonSystem::new(self, iterate)?;
        let gap = dot(&iterate.primal, &iterate.dual);
        if !gap.is_finite() || gap <= 0.0 {
            return Ok(None);
        }

        let affine = system.direction(vec![0.0; self.constant.len()])?;
        let affine_primal = cone.interior_step(&iterate.primal, &affine.primal)?;
        let affine_dual = cone.interior_step(&iterate.dual, &affine.dual)?;
        let affine_gap = dot(
            &add_scaled(&iterate.primal, &affine.primal, affine_primal),
            &add_scaled(&iterate.dual, &affine.dual, affine_dual),
        );
        let mu = (affine_gap / gap).clamp(0.0, 1.0).powi(3) * gap / cone.rank();

        // Mehrotra correction: include the neglected affine quadratic term.
        let quadratic = cone.multiply(&affine.primal, &affine.dual)?;
        let correction = cone.multiply(&system.primal_inverse, &quadratic)?;
        let target = system
            .primal_inverse
            .iter()
            .zip(cone.symmetric_part(correction)?)
            .map(|(inv, corr)| mu * inv - corr)
            .collect();
        let direction = system.direction(target)?;

        let step = 0.99
            * cone
                .interior_step(&iterate.primal, &direction.primal)?
                .min(cone.interior_step(&iterate.dual, &direction.dual)?);
        if step <= 0.0 {
            return Ok(None);
        }
        let parameters = add_scaled(&iterate.parameters, &direction.parameters, step);
        let primal = self.affine(&parameters);
        let dual = add_scaled(&iterate.dual, &direction.dual, step);
        // Re-evaluate the affine slack instead of accumulating an equality residual.
        if cone.cholesky(primal.clone())?.is_none() {
            return Ok(None);
        }
        Ok(Some(Iterate {
            parameters,
            primal,
            dual,
        }))
    }

    fn affine(&self, parameters: &[f64]) -> Vec<f64> {
        self.map(self.constant.clone(), parameters)
    }

    fn map(&self, mut offset: Vec<f64>, parameters: &[f64]) -> Vec<f64> {
        for (a, &y) in self.directions.iter().zip(parameters) {
            axpy(&mut offset, y, a);
        }
        offset
    }
}

struct NewtonSystem<'a> {
    phase: &'a PhaseOne,
    iterate: &'a Iterate,
    primal_inverse: Vec<f64>,
    schur: HouseholderQr<f64>,
}

impl<'a> NewtonSystem<'a> {
    fn new(phase: &'a PhaseOne, iterate: &'a Iterate) -> Result<Self> {
        let cone = &phase.cone;
        let lx = cone
            .cholesky(iterate.primal.clone())?
            .ok_or(NumericError::NotPositiveDefinite)?;
        let lz = cone
            .cholesky(iterate.dual.clone())?
            .ok_or(NumericError::NotPositiveDefinite)?;
        let primal_inverse = cone.inverse_from_cholesky(&lx)?;

        // Primal HKM scaling gives the Schur matrix as the Gram matrix of
        // W_i = L_X^{-1} A_i L_Z, where X = L_X L_X^T and Z = L_Z L_Z^T.
        let width = lx.len();
        let mut columns = DenseMatrix::from_fn(phase.directions.len(), width, |_, _| 0.0)?;
        for (a, column) in phase
            .directions
            .iter()
            .zip(columns.view_mut().as_mut_slice().chunks_exact_mut(width))
        {
            symrs_core::check_cancelled()?;
            let weight = cone.solve_lower(&lx, a.clone())?;
            cone.multiply_into(&weight, &lz, column)?;
        }
        let schur = HouseholderQr::from_columns(columns)?;
        Ok(Self {
            phase,
            iterate,
            primal_inverse,
            schur,
        })
    }

    fn direction(&self, mut target: Vec<f64>) -> Result<Iterate> {
        // ΔZ = target - Z - sym(X^{-1} ΔX Z), with A*ΔZ = c - A*Z.
        let mut rhs: Vec<_> = self
            .phase
            .directions
            .iter()
            .map(|a| dot(a, &target))
            .collect();
        *rhs.last_mut().expect("shift direction") -= 1.0;
        let (parameters, _) = self.schur.solve_gram(&rhs)?;
        let primal = self.phase.map(vec![0.0; target.len()], &parameters);
        let cone = &self.phase.cone;
        let product = cone.multiply(&primal, &self.iterate.dual)?;
        let product = cone.symmetric_part(cone.multiply(&self.primal_inverse, &product)?)?;
        for ((entry, &dual), term) in target.iter_mut().zip(&self.iterate.dual).zip(product) {
            *entry -= dual + term;
        }
        Ok(Iterate {
            parameters,
            primal,
            dual: target,
        })
    }
}

struct Cone {
    dimensions: Vec<usize>,
}

impl Cone {
    fn blocks(&self) -> impl Iterator<Item = (usize, std::ops::Range<usize>)> + '_ {
        self.dimensions.iter().scan(0, |offset, &n| {
            let start = *offset;
            *offset += n * n;
            Some((n, start..*offset))
        })
    }

    fn rank(&self) -> f64 {
        self.dimensions.iter().sum::<usize>() as f64
    }

    fn identity(&self) -> Vec<f64> {
        let entries = self.dimensions.iter().map(|&n| n * n).sum();
        let mut identity = vec![0.0; entries];
        for (n, range) in self.blocks() {
            for value in identity[range].iter_mut().step_by(n + 1) {
                *value = 1.0;
            }
        }
        identity
    }

    fn max_row_sum(&self, matrix: &[f64]) -> f64 {
        self.blocks()
            .flat_map(|(n, range)| matrix[range].chunks_exact(n))
            .map(|row| row.iter().map(|v| v.abs()).sum())
            .fold(0.0, f64::max)
    }

    fn cholesky(&self, mut matrix: Vec<f64>) -> Result<Option<Vec<f64>>> {
        for (n, range) in self.blocks() {
            match cholesky_in_place(MatrixViewMut::new(n, n, &mut matrix[range])?) {
                Ok(()) => {}
                Err(NumericError::NotPositiveDefinite) => return Ok(None),
                Err(error) => return Err(error),
            }
        }
        Ok(Some(matrix))
    }

    fn interior_step(&self, matrix: &[f64], direction: &[f64]) -> Result<f64> {
        positive_definite_step(&self.dimensions, matrix, direction, 1.0, 2.0_f64.powi(-24))
    }

    fn inverse_from_cholesky(&self, lower: &[f64]) -> Result<Vec<f64>> {
        let mut inverse = vec![0.0; lower.len()];
        for (n, range) in self.blocks() {
            let adjoint = inverse_lower_adjoint(MatrixView::new(n, n, &lower[range.clone()])?)?;
            multiply_into(
                adjoint.view(),
                adjoint.transpose().view(),
                MatrixViewMut::new(n, n, &mut inverse[range])?,
            )?;
        }
        Ok(inverse)
    }

    fn multiply(&self, a: &[f64], b: &[f64]) -> Result<Vec<f64>> {
        let mut output = vec![0.0; a.len()];
        self.multiply_into(a, b, &mut output)?;
        Ok(output)
    }

    fn multiply_into(&self, a: &[f64], b: &[f64], output: &mut [f64]) -> Result<()> {
        for (n, range) in self.blocks() {
            multiply_into(
                MatrixView::new(n, n, &a[range.clone()])?,
                MatrixView::new(n, n, &b[range.clone()])?,
                MatrixViewMut::new(n, n, &mut output[range])?,
            )?;
        }
        Ok(())
    }

    fn solve_lower(&self, lower: &[f64], mut rhs: Vec<f64>) -> Result<Vec<f64>> {
        for (n, range) in self.blocks() {
            let block = &mut rhs[range.clone()];
            if block.iter().any(|&entry| entry != 0.0) {
                solve_lower_in_place(
                    MatrixView::new(n, n, &lower[range])?,
                    MatrixViewMut::new(n, n, block)?,
                )?;
            }
        }
        Ok(rhs)
    }

    fn symmetric_part(&self, mut matrix: Vec<f64>) -> Result<Vec<f64>> {
        for (n, range) in self.blocks() {
            hermitian_part_in_place(MatrixViewMut::new(n, n, &mut matrix[range])?)?;
        }
        Ok(matrix)
    }
}

fn undo_scale(value: f64, constant_scale: f64, direction_scale: f64) -> f64 {
    let ratio = constant_scale / direction_scale;
    if ratio.is_finite() && ratio > 0.0 {
        value * ratio
    } else if constant_scale < 1.0 {
        (value * constant_scale) / direction_scale
    } else {
        (value / direction_scale) * constant_scale
    }
}

fn max_abs(matrix: &[f64]) -> f64 {
    matrix.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

fn add_scaled(value: &[f64], direction: &[f64], step: f64) -> Vec<f64> {
    let mut result = value.to_vec();
    axpy(&mut result, step, direction);
    result
}

#[cfg(test)]
mod tests {
    use super::solve;

    #[test]
    fn finds_interior_in_coupled_blocks() {
        let x = solve(
            &[1, 2],
            &[-2.0, 4.0, 0.0, 0.0, 1.0],
            &[vec![1.0, -1.0, 0.0, 0.0, 0.0]],
            60,
            1e-10,
        )
        .unwrap()
        .unwrap()[0];
        assert!(2.0 < x && x < 4.0, "x = {x}");
    }

    #[test]
    fn rescales_parameters_for_mismatched_magnitudes() {
        let x = solve(&[1, 1], &[-2e-90, 4e-90], &[vec![1e90, -1e90]], 60, 1e-10)
            .unwrap()
            .unwrap()[0];
        let scaled = x * 1e180;
        assert!(2.0 < scaled && scaled < 4.0, "scaled x = {scaled}");
    }

    #[test]
    fn approaches_a_singular_point_without_strict_feasibility() {
        // Both 2×2 blocks must be singular: their determinants are
        // -(x - 1)^2 and -(y + 3/4)^2. The scalar block couples x and y.
        let x = solve(
            &[2, 2, 1],
            &[0.0, 1.0, 1.0, 2.0, 1.0, 0.75, 0.75, 0.0, 3.0],
            &[
                vec![1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0],
            ],
            60,
            1e-10,
        )
        .unwrap()
        .unwrap();
        assert!(
            (x[0] - 1.0).abs() < 3e-5 && (x[1] + 0.75).abs() < 3e-5,
            "x = {x:?}"
        );
    }

    #[test]
    fn finds_no_candidate_for_inconsistent_determinant() {
        // The determinant is at most 1 - 1.25^2 < 0 for every x.
        assert!(
            solve(
                &[2],
                &[0.0, 1.25, 1.25, 2.0],
                &[vec![1.0, 0.0, 0.0, -1.0]],
                usize::MAX,
                1e-10
            )
            .unwrap()
            .is_none()
        );
    }

    #[test]
    fn handles_a_direction_parallel_to_the_identity_shift() {
        let x = solve(&[1], &[-2.0], &[vec![1.0]], 60, 1e-10)
            .unwrap()
            .unwrap()[0];
        assert!(x > 2.0, "x = {x}");
    }
}
