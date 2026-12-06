use std::f64::consts::TAU;

use super::discrete_matrix::{Complex64, Matrix};
use super::discrete_spectral::{JACOBI_TOLERANCE, MAX_SWEEPS, Rotation, hermitian_eigen};

pub(super) const MIN_LINK_SINGULAR_VALUE: f64 = 1e-8;
const PHASE_RESIDUAL: f64 = 1e-8;
const COSINE_CLUSTER_GAP: f64 = 1e-7;

/// Unitary polar factor by one-sided Jacobi SVD. Operating on the overlap itself avoids
/// squaring its condition number before testing the smallest singular value.
pub(super) fn polar_link(mut overlap: Matrix) -> Option<Matrix> {
    let (size, _) = overlap.shape();
    let mut right = Matrix::identity(size);
    for _ in 0..MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..size {
            for q in p + 1..size {
                let z = overlap.gram_entry(&overlap, p, q);
                let a = overlap.column_norm_squared(p);
                let d = overlap.column_norm_squared(q);
                let tolerance = JACOBI_TOLERANCE * size as f64 * a.sqrt() * d.sqrt();
                if z.abs() <= tolerance {
                    continue;
                }
                let rotation = Rotation::new(a, d, z);
                rotation.apply(&mut overlap, p, q);
                rotation.apply(&mut right, p, q);
                rotated = true;
            }
        }
        if !rotated {
            let singular_values: Vec<_> = (0..size)
                .map(|column| overlap.column_norm_squared(column).sqrt())
                .collect();
            if singular_values
                .iter()
                .any(|&value| !value.is_finite() || value <= MIN_LINK_SINGULAR_VALUE)
            {
                return None;
            }
            let left = Matrix::from_fn(size, size, |i, j| overlap[(i, j)] / singular_values[j]);
            return Some(left.mul_adjoint(&right));
        }
    }
    None
}

/// Determinant phase in turns, by pivoted elimination without a determinant magnitude product.
pub(super) fn determinant_turns(mut unitary: Matrix) -> Option<f64> {
    let (size, _) = unitary.shape();
    let mut phase = Complex64::from(1.0);
    for k in 0..size {
        let mut pivot = k;
        for i in k + 1..size {
            if unitary[(i, k)].abs_squared() > unitary[(pivot, k)].abs_squared() {
                pivot = i;
            }
        }
        if pivot != k {
            for j in k..size {
                (unitary[(k, j)], unitary[(pivot, j)]) = (unitary[(pivot, j)], unitary[(k, j)]);
            }
            phase = phase * -1.0;
        }
        let diagonal = unitary[(k, k)];
        let magnitude_squared = diagonal.abs_squared();
        if !magnitude_squared.is_finite() || magnitude_squared <= f64::MIN_POSITIVE {
            return None;
        }
        phase = phase * (diagonal / magnitude_squared.sqrt());
        let reciprocal = diagonal.conj() / magnitude_squared;
        for i in k + 1..size {
            let factor = unitary[(i, k)] * reciprocal;
            for j in k + 1..size {
                unitary[(i, j)] = unitary[(i, j)] - factor * unitary[(k, j)];
            }
        }
    }
    Some(phase.phase() / TAU)
}

/// Joint spectrum of the commuting Hermitian parts of the Wilson unitary.
pub(super) fn wannier_centers(unitary: &Matrix) -> Option<Vec<f64>> {
    let (size, _) = unitary.shape();
    let real = Matrix::from_fn(size, size, |i, j| {
        (unitary[(i, j)] + unitary[(j, i)].conj()) * 0.5
    });
    let imaginary = Matrix::from_fn(size, size, |i, j| {
        (unitary[(i, j)] - unitary[(j, i)].conj()) * Complex64::new(0.0, -0.5)
    });
    let (cosines, basis) = hermitian_eigen(real)?;
    let mut phases = Vec::with_capacity(size);
    let mut start = 0;
    while start < size {
        let mut end = start + 1;
        while end < size && cosines[end] - cosines[end - 1] <= COSINE_CLUSTER_GAP {
            end += 1;
        }
        let subspace = basis.select_columns(&(start..end).collect::<Vec<_>>());
        let reduced = subspace.adjoint_mul(&imaginary.mul(&subspace));
        let hermitian = Matrix::from_fn(end - start, end - start, |i, j| {
            (reduced[(i, j)] + reduced[(j, i)].conj()) * 0.5
        });
        let (_, directions) = hermitian_eigen(hermitian)?;
        let resolved = subspace.mul(&directions);
        extend_unitary_phases(&mut phases, unitary, &resolved)?;
        start = end;
    }
    phases.sort_by(f64::total_cmp);
    Some(phases)
}

fn extend_unitary_phases(phases: &mut Vec<f64>, unitary: &Matrix, basis: &Matrix) -> Option<()> {
    let (rows, cols) = basis.shape();
    let applied = unitary.mul(basis);
    for col in 0..cols {
        let eigenvalue = basis.gram_entry(&applied, col, col);
        let residual: f64 = (0..rows)
            .map(|row| (applied[(row, col)] - basis[(row, col)] * eigenvalue).abs_squared())
            .sum();
        if (eigenvalue.abs() - 1.0).abs() > PHASE_RESIDUAL || residual.sqrt() > PHASE_RESIDUAL {
            return None;
        }
        let turns = eigenvalue.phase() / TAU;
        phases.push(if turns >= 0.5 { turns - 1.0 } else { turns });
    }
    Some(())
}
