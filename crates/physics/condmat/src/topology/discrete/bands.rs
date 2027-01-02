use symrs_algebra::linear::{
    DenseMatrix,
    numeric::{HermitianEigen, hermitian_part_in_place},
};

use super::{Complex64, DiscreteTopologyError, Matrix};

/// A finite Hermitian Bloch Hamiltonian at one momentum, in a fixed orbital basis.
#[derive(Debug)]
pub struct BlochHamiltonian {
    matrix: Matrix,
    reference: EnergyReference,
}

/// Ascending energies and corresponding orthonormal eigenvectors, including degeneracies.
#[derive(Debug)]
pub struct BandEigensystem {
    energies: Vec<f64>,
    centered_energies: Vec<f64>,
    vectors_by_band: DenseMatrix<Complex64>,
    reference: EnergyReference,
}

#[derive(Clone, Copy, Debug)]
struct EnergyReference {
    origin: f64,
    scale: f64,
}

pub(super) const INPUT_TOLERANCE: f64 = 64.0 * f64::EPSILON;

impl BlochHamiltonian {
    /// Constructs a Hamiltonian from zero-based `(row, column)` entries.
    ///
    /// # Errors
    /// Invalid or unallocatable dimensions, nonfinite entries, and violations of Hermiticity
    /// to within `64 * f64::EPSILON` times the largest absolute real or imaginary component
    /// after removing a common real diagonal offset.
    pub fn from_fn<T: Into<Complex64>>(
        dimension: usize,
        mut entry: impl FnMut(usize, usize) -> T,
    ) -> Result<Self, DiscreteTopologyError> {
        let matrix = Matrix::try_square(dimension, |i, j| entry(i, j).into())?;
        let hamiltonian = Self::from_matrix(matrix);
        hamiltonian.check_hermitian()?;
        Ok(hamiltonian)
    }

    /// Computes the full numerical Hermitian eigensystem (no restriction to two bands).
    /// Eigenvector bases within exact degeneracies are not unique.
    /// Absolute energies are rounded to `f64`; gaps and eigenvectors are resolved
    /// relative to the centered Hamiltonian, not to the absolute energy origin.
    ///
    /// # Errors
    /// Returns an error on cancellation, numerical failure, or an out-of-range energy.
    pub fn eigensystem(&self) -> Result<BandEigensystem, DiscreteTopologyError> {
        let size = self.dimension();
        let reference = self.reference;
        let mut normalized = Matrix::from_fn(size, size, |i, j| {
            if i == j {
                ((self.matrix[(i, i)].parts().0 - reference.origin) / reference.scale).into()
            } else {
                self.matrix[(i, j)] / reference.scale
            }
        });
        let HermitianEigen {
            values: centered_energies,
            vectors,
        } = hermitian_part_in_place(normalized.view_mut())
            .and_then(|()| HermitianEigen::factor(normalized.view_mut()))
            .map_err(|error| DiscreteTopologyError::EigenNoConvergence.numerical(error))?;
        let energies: Vec<_> = centered_energies
            .iter()
            .map(|&energy| energy.mul_add(reference.scale, reference.origin))
            .collect();
        if energies.iter().any(|e| !e.is_finite()) {
            return Err(DiscreteTopologyError::EnergyOutOfRange);
        }
        Ok(BandEigensystem {
            energies,
            centered_energies,
            vectors_by_band: vectors.transpose(),
            reference,
        })
    }

    pub(super) fn dimension(&self) -> usize {
        self.matrix.shape().0
    }

    pub(super) fn spin_frames(
        &self,
        reversed: &Self,
        rank: usize,
    ) -> Result<(Matrix, Matrix), DiscreteTopologyError> {
        let size = self.dimension();
        if !size.is_multiple_of(2) {
            return Err(DiscreteTopologyError::UnequalSpinBlocks);
        }
        let half = size / 2;
        let scale = self.reference.scale.max(reversed.reference.scale);
        for i in 0..half {
            for j in 0..half {
                if (self.matrix[(i, j + half)] / self.reference.scale).abs() > INPUT_TOLERANCE {
                    return Err(DiscreteTopologyError::SpinMixing);
                }
                let up = self.matrix[(i, j)];
                let down = reversed.matrix[(i + half, j + half)].conj();
                if ((up - down) / scale).abs() > INPUT_TOLERANCE {
                    return Err(DiscreteTopologyError::TimeReversalViolation);
                }
            }
        }
        let solve = |offset| {
            let block = Matrix::from_fn(half, half, |i, j| self.matrix[(i + offset, j + offset)]);
            Self::from_matrix(block).eigensystem()
        };
        let (up, down) = (solve(0)?, solve(half)?);
        up.check_common_gap(&down, rank)?;
        Ok((up.lowest_frame(rank), down.lowest_frame(rank)))
    }

    fn check_hermitian(&self) -> Result<(), DiscreteTopologyError> {
        for column in 0..self.dimension() {
            for row in 0..=column {
                let a = self.matrix[(row, column)];
                let b = self.matrix[(column, row)].conj();
                if ((a - b) / self.reference.scale).abs() > INPUT_TOLERANCE {
                    return Err(DiscreteTopologyError::NotHermitian { row, column });
                }
            }
        }
        Ok(())
    }

    fn from_matrix(matrix: Matrix) -> Self {
        let reference = EnergyReference::of(&matrix);
        Self { matrix, reference }
    }
}

impl BandEigensystem {
    pub fn energies(&self) -> &[f64] {
        &self.energies
    }

    /// Eigenvector in the original orbital basis, or `None` for an out-of-range index.
    pub fn eigenvector(&self, band: usize) -> Option<&[Complex64]> {
        self.vectors_by_band
            .as_slice()
            .chunks_exact(self.energies.len())
            .nth(band)
    }

    pub(super) fn occupied(&self, rank: usize) -> Result<Matrix, DiscreteTopologyError> {
        self.check_common_gap(self, rank)?;
        Ok(self.lowest_frame(rank))
    }

    fn lowest_frame(&self, rank: usize) -> Matrix {
        Matrix::from_fn(self.energies.len(), rank, |i, j| {
            self.vectors_by_band[(j, i)]
        })
    }

    fn check_common_gap(&self, other: &Self, rank: usize) -> Result<(), DiscreteTopologyError> {
        let dimension = self.energies.len();
        if !(1..dimension).contains(&rank) {
            return Err(DiscreteTopologyError::InvalidRank { rank, dimension });
        }
        let scale = self.reference.scale.max(other.reference.scale);
        let threshold = INPUT_TOLERANCE * dimension as f64;
        for upper in [self, other] {
            for lower in [self, other] {
                let hi = upper.centered_energies[rank] * (upper.reference.scale / scale);
                let lo = lower.centered_energies[rank - 1] * (lower.reference.scale / scale);
                let hi_origin = upper.reference.origin;
                let lo_origin = lower.reference.origin;
                let delta = hi_origin - lo_origin;
                let origins = if delta.is_finite() {
                    delta / scale
                } else {
                    // Only opposite-signed finite origins can overflow the subtraction.
                    hi_origin / scale - lo_origin / scale
                };
                if (hi - lo) + origins <= threshold {
                    return Err(DiscreteTopologyError::GapClosed);
                }
            }
        }
        Ok(())
    }
}

impl EnergyReference {
    fn of(matrix: &Matrix) -> Self {
        let (size, _) = matrix.shape();
        let diagonal = (0..size).map(|i| matrix[(i, i)].parts().0);
        let low = diagonal.clone().fold(f64::INFINITY, f64::min);
        let high = diagonal.fold(f64::NEG_INFINITY, f64::max);
        let origin = low.midpoint(high);
        let mut scale: f64 = 0.0;
        for j in 0..size {
            for i in 0..size {
                let component = if i == j {
                    let (real, imaginary) = matrix[(i, j)].parts();
                    (real - origin).abs().max(imaginary.abs())
                } else {
                    matrix[(i, j)].max_component()
                };
                scale = scale.max(component);
            }
        }
        // Zero has no energy scale. Positive subnormal scales are retained.
        let scale = if scale > 0.0 { scale } else { 1.0 };
        Self { origin, scale }
    }
}
