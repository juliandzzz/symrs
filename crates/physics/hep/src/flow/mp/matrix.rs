//! Certified transport of a square frame, including matching at an ordinary point.

use num_traits::{Signed, Zero};
use symrs_algebra::GaussianRational;
use symrs_algebra::ball::ComplexBall;

use super::{
    Ball, Complex, FlowError, Grid, LogBranch, MpIntegralEvaluator, Real, SingularStart, State,
    exact_point,
};
use crate::flow::frobenius::Lu;

/// Matrix coefficients indexed by `[epsilon power][row][column]`, beginning at ε⁰.
pub type MpMatrixJet = Vec<Vec<Vec<ComplexBall>>>;

impl MpIntegralEvaluator {
    /// Fundamental solution `U(destination, start)` normalized to the identity
    /// at an ordinary point. The path uses the configured threshold prescription.
    pub fn fundamental_matrix(
        &self,
        start: &Complex,
        destination: &Complex,
    ) -> Result<MpMatrixJet, FlowError> {
        let initial = self.identity_state()?;
        let result = self.transport_matrix(initial, start, destination)?;
        self.rectangles(result)
    }

    /// Continue an entire ε-jet of square matrices, preserving each entry’s
    /// uncertainty. Provide orders zero through `options.epsilon_order` inclusive.
    pub fn evaluate_matrix(
        &self,
        initial_matrix: &[Vec<Vec<ComplexBall>>],
        start: &Complex,
        destination: &Complex,
    ) -> Result<MpMatrixJet, FlowError> {
        let size = self.dimension;
        if initial_matrix.len() != self.matrix_powers()?
            || initial_matrix
                .iter()
                .any(|matrix| matrix.len() != size || matrix.iter().any(|row| row.len() != size))
        {
            return Err(FlowError::InvalidInput(
                "expected square boundary matrices for epsilon orders 0 through epsilon_order"
                    .into(),
            ));
        }
        let mut values = Vec::with_capacity(initial_matrix.len());
        for matrix in initial_matrix {
            symrs_core::check_cancelled()?;
            values.push(
                matrix
                    .iter()
                    .flatten()
                    .map(|z| self.grid.enclose(z))
                    .collect(),
            );
        }
        let initial = State {
            values,
            min_power: 0,
        };
        let result = self.transport_matrix(initial, start, destination)?;
        self.rectangles(result)
    }

    /// Unit-normalized Frobenius frame `H(z) exp(R log z)` at `destination`,
    /// where `z = x - singular_point`, `H(0) = I` and R is the matrix residue.
    /// The stored dyadic origin must be an exact fixed simple pole. For each
    /// resonant shift, H is polynomial in log z with zero free constant on
    /// the generalized kernel of `n - ad(R₀)`.
    pub fn evaluate_frobenius_matrix(
        &self,
        singular_point: &Complex,
        destination: &Complex,
        branch: LogBranch,
    ) -> Result<MpMatrixJet, FlowError> {
        self.check_precision(&[singular_point, destination])?;
        self.evaluate_frobenius_matrix_exact(
            &exact_point(singular_point),
            &exact_point(destination),
            branch,
        )
    }

    /// Evaluate a normalized Frobenius frame at exact Gaussian-rational coordinates.
    /// The pole is tested algebraically, never inferred from numerical proximity.
    pub fn evaluate_frobenius_matrix_exact(
        &self,
        singular_point: &GaussianRational,
        destination: &GaussianRational,
        branch: LogBranch,
    ) -> Result<MpMatrixJet, FlowError> {
        let result = self.frame(singular_point, destination, branch)?;
        self.rectangles(result)
    }

    /// Compute `Phi_end(match_point)^(-1) Phi_start(match_point)` using two
    /// principal-branch normalized frames. Solve inside the enclosure grid,
    /// before rounding the connection coefficients to the requested precision.
    pub fn connection_matrix(
        &self,
        start: &Complex,
        end: &Complex,
        match_point: &Complex,
    ) -> Result<MpMatrixJet, FlowError> {
        self.check_precision(&[start, end, match_point])?;
        self.connection_matrix_exact(
            &exact_point(start),
            &exact_point(end),
            &exact_point(match_point),
        )
    }

    /// Match two principal-branch frames at the same exact Gaussian-rational point.
    pub fn connection_matrix_exact(
        &self,
        start: &GaussianRational,
        end: &GaussianRational,
        match_point: &GaussianRational,
    ) -> Result<MpMatrixJet, FlowError> {
        let mut right = self.frame(start, match_point, LogBranch::default())?;
        let left = self.frame(end, match_point, LogBranch::default())?;
        solve_jet(&self.grid, self.dimension, &left.values, &mut right.values)?;
        self.rectangles(right)
    }

    fn frame(
        &self,
        singular_point: &GaussianRational,
        destination: &GaussianRational,
        branch: LogBranch,
    ) -> Result<State, FlowError> {
        let precision = self.arithmetic.working();
        let proxy = |z: &GaussianRational| -> Result<Complex, FlowError> {
            Ok(Complex::new(
                Real::from_rational(z.real_part(), precision)?,
                Real::from_rational(z.imaginary_part(), precision)?,
            )?)
        };
        let start = proxy(singular_point)?;
        let displacement = destination.clone() - singular_point.clone();
        let step = proxy(&displacement)?;
        if step.imaginary().is_zero() && !displacement.imaginary_part().is_zero() {
            return Err(FlowError::Numerical(
                "cannot resolve Frobenius ray at working precision".into(),
            ));
        }
        let mut state = self.continue_state(
            self.identity_state()?,
            &start,
            &start.checked_add(&step)?,
            Some(SingularStart::Frame {
                pole: singular_point,
                branch,
                below: displacement.imaginary_part().is_negative(),
            }),
        )?;
        // Both charts must end at the same exact match point. Enclose the
        // sub-grid remainder by a certified Taylor leg, not a rounded subtraction.
        let residual = displacement - exact_point(&step);
        if !residual.is_zero() {
            let at = self
                .grid
                .gaussian(&(destination.clone() - residual.clone()));
            if !self.regular_step(&mut state, &at, &self.grid.gaussian(&residual))? {
                return Err(FlowError::Numerical(
                    "cannot certify exact endpoint correction".into(),
                ));
            }
        }
        Ok(state)
    }

    fn matrix_powers(&self) -> Result<usize, FlowError> {
        symrs_core::check_cancelled()?;
        let order = usize::try_from(self.options.epsilon_order).map_err(|_| {
            FlowError::InvalidInput("matrix transport requires nonnegative epsilon_order".into())
        })?;
        let powers = order + 1;
        check_storage(&[powers, self.dimension, self.dimension])?;
        Ok(powers)
    }

    fn identity_state(&self) -> Result<State, FlowError> {
        let powers = self.matrix_powers()?;
        let values = identity(&self.grid, self.dimension, powers);
        Ok(State {
            values,
            min_power: 0,
        })
    }

    fn transport_matrix(
        &self,
        state: State,
        start: &Complex,
        destination: &Complex,
    ) -> Result<State, FlowError> {
        self.check_precision(&[start, destination])?;
        self.continue_state(state, start, destination, None)
    }

    fn check_precision(&self, points: &[&Complex]) -> Result<(), FlowError> {
        if points
            .iter()
            .any(|point| point.precision() != self.precision())
        {
            return Err(FlowError::InvalidInput(
                "matrix endpoints must match evaluator precision".into(),
            ));
        }
        Ok(())
    }

    fn rectangles(&self, state: State) -> Result<MpMatrixJet, FlowError> {
        state
            .values
            .iter()
            .map(|matrix| {
                symrs_core::check_cancelled()?;
                matrix
                    .chunks_exact(self.dimension)
                    .map(|row| {
                        row.iter()
                            .map(|entry| self.grid.rectangle(entry, self.precision()))
                            .collect()
                    })
                    .collect()
            })
            .collect()
    }
}

pub(super) fn check_storage(dimensions: &[usize]) -> Result<(), FlowError> {
    dimensions
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .and_then(|count| std::alloc::Layout::array::<Ball>(count).ok())
        .map(|_| ())
        .ok_or_else(|| FlowError::InvalidInput("matrix coefficient storage overflow".into()))
}

pub(super) fn identity(grid: &Grid, size: usize, powers: usize) -> Vec<Vec<Ball>> {
    let mut result = vec![vec![Ball::default(); size * size]; powers];
    for i in 0..size {
        result[0][i * size + i] = grid.identity();
    }
    result
}

/// Multiply truncated matrix series, rounding once per output entry.
pub(super) fn multiply(
    grid: &Grid,
    size: usize,
    left: &[Vec<Ball>],
    right: &[Vec<Ball>],
) -> Result<Vec<Vec<Ball>>, FlowError> {
    let mut output = vec![vec![Ball::default(); size * size]; left.len()];
    for (p, matrix) in left.iter().enumerate() {
        for (result, other) in output[p..].iter_mut().zip(right) {
            symrs_core::check_cancelled()?;
            for (row, entries) in result.chunks_exact_mut(size).zip(matrix.chunks_exact(size)) {
                for (factor, input) in entries.iter().zip(other.chunks_exact(size)) {
                    if !factor.is_zero() {
                        for (dst, src) in row.iter_mut().zip(input) {
                            dst.add_product(factor, src);
                        }
                    }
                }
            }
        }
    }
    for entry in output.iter_mut().flatten() {
        *entry = grid.finish_product(std::mem::take(entry));
    }
    Ok(output)
}

// Solve L₀ Xₚ = Rₚ - sum_{s>0} Lₛ Xₚ₋ₛ with a single verified factorization.
fn solve_jet(
    grid: &Grid,
    size: usize,
    left: &[Vec<Ball>],
    right: &mut [Vec<Ball>],
) -> Result<(), FlowError> {
    let lu = Lu::factor(grid, left[0].clone(), size, &grid.identity())?.ok_or_else(|| {
        FlowError::Numerical("cannot certify invertibility of the matching frame".into())
    })?;
    for p in 0..right.len() {
        for j in 0..size {
            symrs_core::check_cancelled()?;
            let mut column = Vec::with_capacity(size);
            for i in 0..size {
                let mut sum = Ball::default();
                for s in 1..=p {
                    for k in 0..size {
                        sum.add_product(&left[s][i * size + k], &right[p - s][k * size + j]);
                    }
                }
                sum.negate();
                let mut entry = grid.finish_product(sum);
                entry.add(&right[p][i * size + j]);
                column.push(entry);
            }
            let column = solve_column(grid, &lu, &left[0], column)?;
            for (i, entry) in column.into_iter().enumerate() {
                right[p][i * size + j] = entry;
            }
        }
    }
    Ok(())
}

// For a frozen midpoint q, solve A(X-q)=B-Aq with the original interval
// factors. This avoids applying the LU uncertainty to the full solution
// twice when a matching frame is ill-conditioned. Both enclosures are valid.
fn solve_column(
    grid: &Grid,
    lu: &Lu<Ball>,
    left: &[Ball],
    mut residual: Vec<Ball>,
) -> Result<Vec<Ball>, FlowError> {
    let mut solution = residual.clone();
    lu.solve(grid, &mut solution)?;
    let midpoint: Vec<_> = solution.iter().map(Ball::midpoint).collect();
    for (row, rhs) in left.chunks_exact(midpoint.len()).zip(&mut residual) {
        let mut product = Ball::default();
        for (a, q) in row.iter().zip(&midpoint) {
            product.add_product(a, q);
        }
        product.negate();
        rhs.add(&grid.finish_product(product));
    }
    lu.solve(grid, &mut residual)?;
    for ((entry, q), mut correction) in solution.iter_mut().zip(midpoint).zip(residual) {
        if correction.is_narrower_than(entry) {
            correction.add(&q);
            *entry = correction;
        }
    }
    Ok(solution)
}
