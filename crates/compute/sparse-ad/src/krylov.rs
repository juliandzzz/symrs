//! Iterative solves of square real CSR systems, starting from the zero vector.
//! Tolerances are absolute Euclidean residual norms. Pass an assembled
//! [`LinearSystem`] directly or construct one with [`LinearSystem::from_csr`].

use symrs_core::{Cancelled, check_cancelled};
use thiserror::Error;

use crate::assembly::LinearSystem;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Preconditioner {
    None,
    /// Divide by the positive diagonal of the system matrix.
    Jacobi,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KrylovStatus {
    Converged,
    /// A required pivot, positive curvature, or finite recurrence was lost.
    Breakdown,
    MaxIterations,
}

#[derive(Clone, Debug, PartialEq)]
pub struct KrylovResult {
    pub solution: Vec<f64>,
    /// Recomputed from the returned solution, not a recurrence estimate.
    pub residual_norm: f64,
    /// Total Krylov steps, including steps across restarts.
    pub iterations: usize,
    pub status: KrylovStatus,
}

#[derive(Debug, Error)]
pub enum KrylovError {
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error("residual tolerance must be finite and nonnegative")]
    InvalidTolerance,
    #[error("GMRES restart length must be positive")]
    ZeroRestart,
}

/// Preconditioned conjugate gradients for symmetric positive definite systems.
/// Symmetry is assumed. Nonpositive curvature or an invalid Jacobi diagonal
/// gives [`KrylovStatus::Breakdown`].
pub fn conjugate_gradient(
    system: &LinearSystem,
    tolerance: f64,
    max_iterations: usize,
    preconditioner: Preconditioner,
) -> Result<KrylovResult, KrylovError> {
    let mut state = Iterate::new(system, tolerance)?;
    if state.done(max_iterations) {
        return Ok(state.finish());
    }
    let diagonal = match preconditioner {
        Preconditioner::None => None,
        Preconditioner::Jacobi => {
            let Some(diagonal) = positive_diagonal(system)? else {
                return Ok(state.breakdown());
            };
            Some(diagonal)
        }
    };
    let mut direction = vec![0.0; system.rhs().len()];
    let mut work = direction.clone();
    let mut previous = None;
    loop {
        check_cancelled()?;
        work.copy_from_slice(&state.residual);
        if let Some(diagonal) = &diagonal {
            for (value, d) in work.iter_mut().zip(diagonal) {
                *value /= d;
            }
        }
        let rho = dot(&state.residual, &work);
        if rho <= 0.0 || !rho.is_finite() {
            state.refresh()?;
            return Ok(state.breakdown());
        }
        if let Some(last) = previous {
            let beta: f64 = rho / last;
            for (p, z) in direction.iter_mut().zip(&work) {
                *p = beta.mul_add(*p, *z);
            }
        } else {
            direction.copy_from_slice(&work);
        }
        work.fill(0.0);
        system.add_product(&direction, &mut work)?;
        let curvature = dot(&direction, &work);
        let alpha = rho / curvature;
        if curvature <= 0.0 || !curvature.is_finite() || !alpha.is_finite() {
            state.refresh()?;
            return Ok(state.breakdown());
        }
        state.cg_step(alpha, &direction, &work);
        if !state.done(max_iterations) {
            previous = Some(rho);
            continue;
        }
        // A small recursive residual can hide roundoff. Restart from b − Ax
        // if the true residual fails the convergence test.
        state.refresh()?;
        if state.done(max_iterations) {
            return Ok(state.finish());
        }
        previous = None;
    }
}

/// Restarted GMRES for general square systems. Each cycle builds up to
/// `restart` Arnoldi vectors using twice-modified Gram–Schmidt, then solves
/// the projected least-squares problem using incremental Givens rotations.
pub fn gmres(
    system: &LinearSystem,
    restart: usize,
    tolerance: f64,
    max_iterations: usize,
) -> Result<KrylovResult, KrylovError> {
    if restart == 0 {
        return Err(KrylovError::ZeroRestart);
    }
    let mut state = Iterate::new(system, tolerance)?;
    while !state.done(max_iterations) {
        let steps = restart
            .min(system.rhs().len())
            .min(max_iterations - state.iterations);
        let mut cycle = Arnoldi::new(&state.residual);
        let breakdown = cycle.build(system, steps, tolerance)?;
        state.apply_cycle(cycle)?;
        if breakdown {
            return Ok(state.breakdown());
        }
    }
    Ok(state.finish())
}

struct Iterate<'a> {
    system: &'a LinearSystem,
    tolerance: f64,
    solution: Vec<f64>,
    residual: Vec<f64>,
    iterations: usize,
}

impl<'a> Iterate<'a> {
    fn new(system: &'a LinearSystem, tolerance: f64) -> Result<Self, KrylovError> {
        check_cancelled()?;
        if !tolerance.is_finite() || tolerance < 0.0 {
            return Err(KrylovError::InvalidTolerance);
        }
        Ok(Self {
            system,
            tolerance,
            solution: vec![0.0; system.rhs().len()],
            residual: system.rhs().to_vec(),
            iterations: 0,
        })
    }

    fn done(&self, max_iterations: usize) -> bool {
        let residual = norm(&self.residual);
        self.iterations == max_iterations || residual <= self.tolerance || !residual.is_finite()
    }

    fn cg_step(&mut self, alpha: f64, direction: &[f64], image: &[f64]) {
        axpy(&mut self.solution, alpha, direction);
        axpy(&mut self.residual, -alpha, image);
        self.iterations += 1;
    }

    fn apply_cycle(&mut self, cycle: Arnoldi) -> Result<(), Cancelled> {
        self.iterations += cycle.correct(&mut self.solution)?;
        self.refresh()
    }

    fn refresh(&mut self) -> Result<(), Cancelled> {
        for (r, b) in self.residual.iter_mut().zip(self.system.rhs()) {
            *r = -b;
        }
        self.system
            .add_product(&self.solution, &mut self.residual)?;
        for value in &mut self.residual {
            *value = -*value;
        }
        Ok(())
    }

    fn finish(self) -> KrylovResult {
        let residual_norm = norm(&self.residual);
        let status = if residual_norm <= self.tolerance {
            KrylovStatus::Converged
        } else if residual_norm.is_finite() {
            KrylovStatus::MaxIterations
        } else {
            KrylovStatus::Breakdown
        };
        KrylovResult {
            solution: self.solution,
            residual_norm,
            iterations: self.iterations,
            status,
        }
    }

    fn breakdown(self) -> KrylovResult {
        let mut result = self.finish();
        if result.status != KrylovStatus::Converged {
            result.status = KrylovStatus::Breakdown;
        }
        result
    }
}

fn positive_diagonal(system: &LinearSystem) -> Result<Option<Vec<f64>>, Cancelled> {
    let (pattern, values) = system.jacobian();
    let mut diagonal = Vec::with_capacity(pattern.rows());
    for row in 0..pattern.rows() {
        check_cancelled()?;
        let Ok(offset) = pattern.row(row).binary_search(&row) else {
            return Ok(None);
        };
        let value = values[pattern.row_offsets()[row] + offset];
        if value <= 0.0 {
            return Ok(None);
        }
        diagonal.push(value);
    }
    Ok(Some(diagonal))
}

struct Arnoldi {
    basis: Vec<Vec<f64>>,
    // The rotated Hessenberg matrix, stored by upper triangular column.
    triangular: Vec<Vec<f64>>,
    rotations: Vec<(f64, f64)>,
    rhs: Vec<f64>,
    tail: f64,
}

impl Arnoldi {
    fn new(residual: &[f64]) -> Self {
        let tail = norm(residual);
        Self {
            basis: vec![residual.iter().map(|r| r / tail).collect()],
            triangular: Vec::new(),
            rotations: Vec::new(),
            rhs: Vec::new(),
            tail,
        }
    }

    fn build(
        &mut self,
        system: &LinearSystem,
        steps: usize,
        tolerance: f64,
    ) -> Result<bool, Cancelled> {
        for step in 1..=steps {
            check_cancelled()?;
            let mut image = vec![0.0; system.rhs().len()];
            system.add_product(&self.basis[step - 1], &mut image)?;
            let mut column = self.orthogonalize(&mut image)?;
            let next_norm = norm(&image);
            if !self.rotate(&mut column, next_norm) {
                return Ok(true);
            }
            self.triangular.push(column);
            if next_norm == 0.0 || self.tail.abs() <= tolerance || step == steps {
                return Ok(next_norm == 0.0);
            }
            for entry in &mut image {
                *entry /= next_norm;
            }
            self.basis.push(image);
        }
        Ok(false)
    }

    fn orthogonalize(&self, image: &mut [f64]) -> Result<Vec<f64>, Cancelled> {
        let mut column = vec![0.0; self.basis.len()];
        for _ in 0..2 {
            for (entry, vector) in column.iter_mut().zip(&self.basis) {
                check_cancelled()?;
                let projection = dot(vector, image);
                *entry += projection;
                axpy(image, -projection, vector);
            }
        }
        Ok(column)
    }

    fn rotate(&mut self, column: &mut [f64], subdiagonal: f64) -> bool {
        for (i, &(cos, sin)) in self.rotations.iter().enumerate() {
            let (a, b) = (column[i], column[i + 1]);
            column[i] = cos.mul_add(a, sin * b);
            column[i + 1] = cos.mul_add(b, -sin * a);
        }
        let diagonal = column.last_mut().unwrap();
        let pivot = diagonal.hypot(subdiagonal);
        if pivot == 0.0 || !pivot.is_finite() {
            return false;
        }
        let (cos, sin) = (*diagonal / pivot, subdiagonal / pivot);
        *diagonal = pivot;
        self.rotations.push((cos, sin));
        self.rhs.push(cos * self.tail);
        self.tail *= -sin;
        true
    }

    fn correct(mut self, solution: &mut [f64]) -> Result<usize, Cancelled> {
        for (i, column) in self.triangular.iter().enumerate().rev() {
            check_cancelled()?;
            let coefficient = self.rhs[i] / column[i];
            axpy(&mut self.rhs[..i], -coefficient, &column[..i]);
            axpy(solution, coefficient, &self.basis[i]);
        }
        // The last attempted column also counts if its rotation broke down.
        Ok(self.basis.len())
    }
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).fold(0.0, |sum, (&a, &b)| a.mul_add(b, sum))
}

fn norm(x: &[f64]) -> f64 {
    x.iter().copied().fold(0.0, f64::hypot)
}

fn axpy(y: &mut [f64], scale: f64, x: &[f64]) {
    for (out, &input) in y.iter_mut().zip(x) {
        *out = scale.mul_add(input, *out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::{CancellationToken, with_cancellation};

    #[test]
    fn conjugate_gradients_solve_spd_and_report_the_true_residual() {
        let system = LinearSystem::from_csr(
            (
                vec![4.0, 1.0, 1.0, 3.0, 1.0, 1.0, 2.0],
                vec![0, 1, 0, 1, 2, 1, 2],
                vec![0, 2, 5, 7],
                (3, 3),
            ),
            vec![6.0, 10.0, 8.0],
        )
        .unwrap();
        for preconditioner in [Preconditioner::None, Preconditioner::Jacobi] {
            let result = conjugate_gradient(&system, 1e-12, 3, preconditioner).unwrap();
            assert_eq!(result.status, KrylovStatus::Converged);
            assert_eq!(result.iterations, 3);
            assert_residual(&system, &result);
            for (x, expected) in result.solution.iter().zip([1.0, 2.0, 3.0]) {
                assert!((x - expected).abs() < 1e-12);
            }
            let partial = conjugate_gradient(&system, 1e-12, 1, preconditioner).unwrap();
            assert_eq!(partial.status, KrylovStatus::MaxIterations);
            assert_residual(&system, &partial);
        }
    }

    #[test]
    fn jacobi_resolves_a_large_sparse_diagonal_in_one_step() {
        let n = 16_384;
        let data: Vec<_> = (0..n).map(|i| (i + 1) as f64).collect();
        let system = LinearSystem::from_csr(
            (data.clone(), (0..n).collect(), (0..=n).collect(), (n, n)),
            data,
        )
        .unwrap();
        let plain = conjugate_gradient(&system, 1e-12, 1, Preconditioner::None).unwrap();
        assert_eq!(plain.status, KrylovStatus::MaxIterations);
        let result = conjugate_gradient(&system, 1e-12, 1, Preconditioner::Jacobi).unwrap();
        assert_eq!(result.status, KrylovStatus::Converged);
        assert_eq!(result.iterations, 1);
        assert!(result.solution.iter().all(|x| *x == 1.0));
        assert_residual(&system, &result);
    }

    #[test]
    fn gmres_restarts_and_applies_the_last_partial_cycle() {
        let system = LinearSystem::from_csr(
            (
                vec![4.0, 1.0, 3.0, -1.0, 2.0, 5.0],
                vec![0, 1, 1, 2, 0, 2],
                vec![0, 2, 4, 6],
                (3, 3),
            ),
            vec![6.0, 3.0, 17.0],
        )
        .unwrap();
        for restart in [2, usize::MAX] {
            let result = gmres(&system, restart, 1e-12, 80).unwrap();
            assert_eq!(result.status, KrylovStatus::Converged);
            assert_eq!(result.iterations > 3, restart == 2);
            assert_residual(&system, &result);
            for (x, expected) in result.solution.iter().zip([1.0, 2.0, 3.0]) {
                assert!((x - expected).abs() < 1e-12);
            }
        }
        let cycle = gmres(&system, 2, 1e-12, 2).unwrap();
        let partial = gmres(&system, 2, 1e-12, 3).unwrap();
        assert_eq!(partial.status, KrylovStatus::MaxIterations);
        assert_eq!(partial.iterations, 3);
        assert!(partial.residual_norm < cycle.residual_norm);
        assert_residual(&system, &partial);
    }

    #[test]
    fn singular_and_indefinite_breakdown_are_distinct_from_exact_convergence() {
        let zero = LinearSystem::from_csr((vec![], vec![], vec![0, 0], (1, 1)), vec![1.0]).unwrap();
        let negative = scalar(-1.0, 1.0);
        for result in [
            conjugate_gradient(&zero, 0.0, 2, Preconditioner::Jacobi).unwrap(),
            conjugate_gradient(&negative, 0.0, 2, Preconditioner::None).unwrap(),
            gmres(&zero, 1, 0.0, 2).unwrap(),
        ] {
            assert_eq!(result.status, KrylovStatus::Breakdown);
            assert_eq!(result.residual_norm, 1.0);
            assert_eq!(result.solution, [0.0]);
        }
        let exact = gmres(&negative, 1, 0.0, 2).unwrap();
        assert_eq!(exact.status, KrylovStatus::Converged);
        assert_eq!(exact.solution, [-1.0]);
        let homogeneous = scalar(0.0, 0.0);
        for result in [
            conjugate_gradient(&homogeneous, 0.0, 0, Preconditioner::Jacobi).unwrap(),
            gmres(&homogeneous, 1, 0.0, 0).unwrap(),
        ] {
            assert_eq!(result.status, KrylovStatus::Converged);
            assert_eq!(result.iterations, 0);
        }
    }

    #[test]
    fn validation_and_cancellation_are_errors_not_numerical_breakdown() {
        let system = scalar(2.0, 1.0);
        assert!(matches!(
            gmres(&system, 0, 0.0, 1),
            Err(KrylovError::ZeroRestart)
        ));
        assert!(matches!(
            conjugate_gradient(&system, f64::NAN, 1, Preconditioner::None),
            Err(KrylovError::InvalidTolerance)
        ));
        assert!(LinearSystem::from_csr((vec![], vec![0], vec![0, 1], (1, 1)), vec![0.0]).is_err());
        assert!(LinearSystem::from_csr((vec![], vec![], vec![0, 0], (1, 2)), vec![0.0]).is_err());
        let token = CancellationToken::new();
        token.cancel();
        with_cancellation(&token, || {
            assert!(matches!(
                gmres(&system, 1, 0.0, 1),
                Err(KrylovError::Cancelled(_))
            ));
            assert!(matches!(
                conjugate_gradient(&system, 0.0, 1, Preconditioner::None),
                Err(KrylovError::Cancelled(_))
            ));
        });
    }

    fn scalar(value: f64, rhs: f64) -> LinearSystem {
        LinearSystem::from_csr((vec![value], vec![0], vec![0, 1], (1, 1)), vec![rhs]).unwrap()
    }

    fn assert_residual(system: &LinearSystem, result: &KrylovResult) {
        let residual = system.residual(&result.solution).unwrap();
        let expected = residual.iter().map(|r| r * r).sum::<f64>().sqrt();
        assert!((result.residual_norm - expected).abs() <= 1e-14 * expected);
    }
}
