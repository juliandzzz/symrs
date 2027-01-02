use std::f64::consts::TAU;

use symrs_algebra::linear::numeric::{
    HermitianEigen, Lu, NumericDecompositionError as Error, hermitian_part_in_place, polar_factor,
};

use super::{Complex64, DiscreteTopologyError, Matrix};

pub(super) const MIN_LINK_SINGULAR_VALUE: f64 = 1e-8;
const PHASE_RESIDUAL: f64 = 1e-8;
const COSINE_CLUSTER_GAP: f64 = 1e-7;

pub(super) fn polar_link(mut overlap: Matrix) -> Result<Matrix, Error> {
    polar_factor(overlap.view_mut(), MIN_LINK_SINGULAR_VALUE).map(Matrix::from)
}

/// Determinant phase in turns of a unitary polar link.
pub(super) fn determinant_turns(mut unitary: Matrix) -> Result<f64, Error> {
    let determinant = Lu::factor(unitary.view_mut())?.determinant()?;
    Ok(determinant.phase() / TAU)
}

/// Joint spectrum of the commuting Hermitian parts of the Wilson unitary.
pub(super) fn wannier_centers(
    unitary: &Matrix,
    y: usize,
) -> Result<Vec<f64>, DiscreteTopologyError> {
    let failure = |error| DiscreteTopologyError::WilsonSpectrum(y).numerical(error);
    let (size, _) = unitary.shape();
    let mut real = Matrix::from_fn(size, size, |i, j| unitary[(i, j)]);
    hermitian_part_in_place(real.view_mut()).map_err(failure)?;
    let imaginary = Matrix::from_fn(size, size, |i, j| {
        (unitary[(i, j)] - unitary[(j, i)].conj()) * Complex64::new(0.0, -0.5)
    });
    let HermitianEigen {
        values: cosines,
        vectors: basis,
    } = HermitianEigen::factor(real.view_mut()).map_err(failure)?;
    let mut phases = Vec::with_capacity(size);
    let mut start = 0;
    while start < size {
        let mut end = start + 1;
        while end < size && cosines[end] - cosines[end - 1] <= COSINE_CLUSTER_GAP {
            end += 1;
        }
        let subspace = Matrix::from_fn(size, end - start, |i, j| basis[(i, start + j)]);
        let mut reduced = subspace.adjoint_mul(&imaginary.mul(&subspace).map_err(failure)?);
        hermitian_part_in_place(reduced.view_mut()).map_err(failure)?;
        let directions = HermitianEigen::factor(reduced.view_mut())
            .map_err(failure)?
            .vectors;
        let resolved = subspace.mul(&Matrix::from(directions)).map_err(failure)?;
        let applied = unitary.mul(&resolved).map_err(failure)?;
        extend_unitary_phases(&mut phases, &applied, &resolved)
            .ok_or(DiscreteTopologyError::WilsonSpectrum(y))?;
        start = end;
    }
    phases.sort_by(f64::total_cmp);
    Ok(phases)
}

fn extend_unitary_phases(phases: &mut Vec<f64>, applied: &Matrix, basis: &Matrix) -> Option<()> {
    let (rows, cols) = basis.shape();
    for col in 0..cols {
        let eigenvalue = basis.gram_entry(applied, col, col);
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
