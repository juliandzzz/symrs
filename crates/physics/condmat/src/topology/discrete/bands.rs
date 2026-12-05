use super::discrete_error::DiscreteTopologyError;
use super::discrete_matrix::{Complex64, Matrix};
use super::discrete_spectral::hermitian_eigen;

/// A finite Hermitian Bloch Hamiltonian at one momentum, in a fixed orbital basis.
#[derive(Debug)]
pub struct BlochHamiltonian {
    matrix: Matrix,
    energy_scale: f64,
}

/// Ascending energies and corresponding orthonormal eigenvectors, including degeneracies.
#[derive(Debug)]
pub struct BandEigensystem {
    energies: Vec<f64>,
    vectors: Matrix,
    energy_scale: f64,
}

pub(super) const INPUT_TOLERANCE: f64 = 64.0 * f64::EPSILON;

impl BlochHamiltonian {
    /// Constructs a Hamiltonian from zero-based `(row, column)` entries.
    ///
    /// # Errors
    /// Invalid or unallocatable dimensions, nonfinite entries, and violations of Hermiticity
    /// to within `64 * f64::EPSILON` times the largest absolute real or imaginary component.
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
    ///
    /// # Errors
    /// Returns an error if the bounded Jacobi iteration does not converge or an eigenvalue
    /// cannot be represented as a finite `f64` energy.
    pub fn eigensystem(&self) -> Result<BandEigensystem, DiscreteTopologyError> {
        let size = self.dimension();
        let normalized = Matrix::from_fn(size, size, |i, j| {
            let a = self.matrix[(i, j)] / self.energy_scale;
            let b = self.matrix[(j, i)].conj() / self.energy_scale;
            (a + b) * 0.5
        });
        let (mut energies, vectors) =
            hermitian_eigen(normalized).ok_or(DiscreteTopologyError::EigenNoConvergence)?;
        for energy in &mut energies {
            *energy *= self.energy_scale;
            if !energy.is_finite() {
                return Err(DiscreteTopologyError::EnergyOutOfRange);
            }
        }
        Ok(BandEigensystem {
            energies,
            vectors,
            energy_scale: self.energy_scale,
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
        let scale = self.energy_scale.max(reversed.energy_scale);
        for i in 0..half {
            for j in 0..half {
                if (self.matrix[(i, j + half)] / self.energy_scale).abs() > INPUT_TOLERANCE {
                    return Err(DiscreteTopologyError::SpinMixing);
                }
                let up = self.matrix[(i, j)] / scale;
                let down = reversed.matrix[(i + half, j + half)].conj() / scale;
                if (up - down).abs() > INPUT_TOLERANCE {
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
                let a = self.matrix[(row, column)] / self.energy_scale;
                let b = self.matrix[(column, row)].conj() / self.energy_scale;
                if (a - b).abs() > INPUT_TOLERANCE {
                    return Err(DiscreteTopologyError::NotHermitian { row, column });
                }
            }
        }
        Ok(())
    }

    fn from_matrix(matrix: Matrix) -> Self {
        let scale = matrix.max_component();
        // Zero has no energy scale. Positive subnormal scales are retained.
        let energy_scale = if scale > 0.0 { scale } else { 1.0 };
        Self {
            matrix,
            energy_scale,
        }
    }
}

impl BandEigensystem {
    pub fn energies(&self) -> &[f64] {
        &self.energies
    }

    /// Eigenvector in the original orbital basis, or `None` for an out-of-range index.
    pub fn eigenvector(&self, band: usize) -> Option<&[Complex64]> {
        self.vectors.column(band)
    }

    pub(super) fn occupied(&self, rank: usize) -> Result<Matrix, DiscreteTopologyError> {
        self.check_common_gap(self, rank)?;
        Ok(self.lowest_frame(rank))
    }

    fn lowest_frame(&self, rank: usize) -> Matrix {
        self.vectors.select_columns(&(0..rank).collect::<Vec<_>>())
    }

    fn check_common_gap(&self, other: &Self, rank: usize) -> Result<(), DiscreteTopologyError> {
        let dimension = self.energies.len();
        if !(1..dimension).contains(&rank) {
            return Err(DiscreteTopologyError::InvalidRank { rank, dimension });
        }
        let scale = self.energy_scale.max(other.energy_scale);
        let occupied = self.energies[rank - 1].max(other.energies[rank - 1]) / scale;
        let unoccupied = self.energies[rank].min(other.energies[rank]) / scale;
        if unoccupied - occupied <= INPUT_TOLERANCE * dimension as f64 {
            return Err(DiscreteTopologyError::GapClosed);
        }
        Ok(())
    }
}
