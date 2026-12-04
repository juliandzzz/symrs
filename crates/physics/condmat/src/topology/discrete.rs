//! Numerical invariants of occupied Bloch bundles on a periodic, sampled Brillouin torus.
//!
//! The model must use a periodic fixed orbital basis (including the wraparound link).
//! Sampled gaps and plaquette admissibility do not certify a continuum gap or convergence.

use std::f64::consts::TAU;

use super::mesh::ordered_map;

#[path = "bands.rs"]
mod bands;
#[path = "discrete_error.rs"]
mod discrete_error;
#[path = "discrete_matrix.rs"]
mod discrete_matrix;
#[path = "discrete_spectral.rs"]
mod discrete_spectral;
#[path = "wilson.rs"]
mod wilson;

pub use bands::{BandEigensystem, BlochHamiltonian};
pub use discrete_error::DiscreteTopologyError;
pub use discrete_matrix::Complex64;

use discrete_matrix::Matrix;
use wilson::{determinant_turns, polar_link, wannier_centers};

/// Occupied orthonormal frames sampled on a periodic two-dimensional mesh.
#[derive(Debug)]
pub struct OccupiedBands {
    mesh: TorusMesh,
    frames: Vec<Matrix>,
    rank: usize,
}

/// A Z₂ index established on the sampled spin-conserving time-reversal torus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Z2Index {
    Trivial,
    Nontrivial,
}

#[derive(Debug, Clone, Copy)]
struct TorusMesh {
    size: [usize; 2],
    count: usize,
}

const BRANCH_MARGIN_TURNS: f64 = 1e-6;

impl OccupiedBands {
    /// Samples the lowest `rank` bands at `k_i = 2π n_i / size_i`, excluding `2π`.
    /// `size[1] = 1` is allowed for a single Wilson loop at `k_y = 0`.
    ///
    /// # Errors
    /// Invalid mesh or rank, inconsistent model dimensions, model or eigensolver errors,
    /// or no numerically resolved direct gap separating the chosen bands at a mesh point.
    pub fn sample(
        size: [usize; 2],
        rank: usize,
        model: impl FnMut([f64; 2]) -> Result<BlochHamiltonian, DiscreteTopologyError>,
    ) -> Result<Self, DiscreteTopologyError> {
        let mesh = TorusMesh::new(size)?;
        let frames = mesh.sample(model, |h| h.eigensystem()?.occupied(rank))?;
        Ok(Self { mesh, frames, rank })
    }

    /// Number of sampled momenta along each periodic mesh axis.
    #[must_use]
    pub fn mesh_size(&self) -> [usize; 2] {
        self.mesh.size
    }

    /// Number of occupied bands at each momentum.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Returns the FHS lattice Chern number using determinant overlap phases.
    ///
    /// The orientation is `+x,+y,-x,-y` with link matrix `U(k+δ)^† U(k)`, where `U`
    /// is an occupied frame. This implements the convention `A = i⟨u|du⟩`.
    /// The index is accumulated as signed integer branch carries, not by rounding
    /// a sum of numerical curvatures.
    ///
    /// # Errors
    /// Requires at least two samples per direction, link singular values above `1e-8`,
    /// and plaquette phases further than `1e-6` turns from the principal branch cut.
    /// Returns an error if a link cannot be resolved numerically.
    pub fn chern_number(&self) -> Result<i64, DiscreteTopologyError> {
        if self.mesh.size[1] < 2 {
            return Err(DiscreteTopologyError::InvalidMesh(self.mesh.size));
        }
        let links = self.determinant_links()?;
        let mut index = 0;
        for i in 0..self.mesh.count {
            let x = self.mesh.step(i, 0);
            let y = self.mesh.step(i, 1);
            let oriented = links[i][0] + links[x][1] - links[y][0] - links[i][1];
            let carry = (oriented + 0.5).floor();
            if (oriented - carry).abs() >= 0.5 - BRANCH_MARGIN_TURNS {
                return Err(DiscreteTopologyError::PlaquetteBranchCut(
                    self.mesh.point(i),
                ));
            }
            // On a torus the raw oriented link sums cancel. Each edge occurs once with
            // each sign, so only the signed integer contributions of the branch remain.
            index -= carry as i64;
        }
        Ok(index)
    }

    /// Returns the Wilson spectrum for loops along `+k_x`, one row per sampled `k_y`.
    /// Each row contains sorted eigenphases in turns `[-1/2, 1/2)`, not tracked bands.
    ///
    /// # Errors
    /// Returns an error for an unresolved overlap (singular value at or below `1e-8` or
    /// failed polar iteration), or if a Wilson eigenphase cannot be resolved numerically.
    pub fn wilson_x(&self) -> Result<Vec<Vec<f64>>, DiscreteTopologyError> {
        let [nx, ny] = self.mesh.size;
        ordered_map(ny, |y| {
            let mut product = Matrix::identity(self.rank);
            for x in 0..nx {
                let from = y * nx + x;
                product = self.link(from, self.mesh.step(from, 0))?.mul(&product);
            }
            wannier_centers(&product).ok_or(DiscreteTopologyError::WilsonSpectrum(y))
        })
    }

    fn determinant_links(&self) -> Result<Vec<[f64; 2]>, DiscreteTopologyError> {
        ordered_map(self.mesh.count, |i| {
            let phase =
                |to| determinant_turns(self.link(i, to)?).ok_or_else(|| self.link_error(i, to));
            Ok([phase(self.mesh.step(i, 0))?, phase(self.mesh.step(i, 1))?])
        })
    }

    fn link(&self, from: usize, to: usize) -> Result<Matrix, DiscreteTopologyError> {
        polar_link(self.frames[to].adjoint_mul(&self.frames[from]))
            .ok_or_else(|| self.link_error(from, to))
    }

    fn link_error(&self, from: usize, to: usize) -> DiscreteTopologyError {
        DiscreteTopologyError::UnresolvedOverlap {
            from: self.mesh.point(from),
            to: self.mesh.point(to),
        }
    }
}

/// Verifies the spin-conserved Z₂ index as the parity of the positive-spin Chern number.
///
/// The model must supply `(+spin orbitals, -spin orbitals)` in matched order, with time
/// reversal taking each orbital to its partner under complex conjugation and squaring to
/// −1. Checks spin block diagonality, the time-reversal relation at `k` and `−k`, a common
/// direct gap for `rank_per_spin` occupied bands per sector, and opposite sector Chern numbers.
/// Spin and time-reversal comparisons use the same relative tolerance as Hermiticity.
/// This does not apply to spin-mixed AII Hamiltonians or certify symmetry between samples.
///
/// # Errors
/// Rejects invalid dimensions or mesh, missing gaps, symmetry violations, unresolved
/// lattice invariants, or model or eigensolver errors.
pub fn verify_spin_conserved_z2(
    size: [usize; 2],
    rank_per_spin: usize,
    model: impl FnMut([f64; 2]) -> Result<BlochHamiltonian, DiscreteTopologyError>,
) -> Result<Z2Index, DiscreteTopologyError> {
    let mesh = TorusMesh::new(size)?;
    if size[1] < 2 {
        return Err(DiscreteTopologyError::InvalidMesh(size));
    }
    let samples = mesh.sample(model, Ok)?;
    let sectors = ordered_map(mesh.count, |i| {
        samples[i]
            .spin_frames(&samples[mesh.reverse(i)], rank_per_spin)
            .map_err(|error| error.at(mesh.point(i)))
    })?;
    let (ups, downs): (Vec<_>, Vec<_>) = sectors.into_iter().unzip();
    let chern = |frames| {
        OccupiedBands {
            mesh,
            frames,
            rank: rank_per_spin,
        }
        .chern_number()
    };
    let up = chern(ups)?;
    let down = chern(downs)?;
    if up != -down {
        return Err(DiscreteTopologyError::InconsistentSpinChern { up, down });
    }
    Ok(if up % 2 == 0 {
        Z2Index::Trivial
    } else {
        Z2Index::Nontrivial
    })
}

impl TorusMesh {
    fn new(size: [usize; 2]) -> Result<Self, DiscreteTopologyError> {
        let [nx, ny] = size;
        let count = nx
            .checked_mul(ny)
            .filter(|&count| {
                nx >= 2 && ny >= 1 && count <= isize::MAX as usize / size_of::<Matrix>()
            })
            .ok_or(DiscreteTopologyError::InvalidMesh(size))?;
        Ok(Self { size, count })
    }

    fn sample<T>(
        self,
        mut model: impl FnMut([f64; 2]) -> Result<BlochHamiltonian, DiscreteTopologyError>,
        mut value: impl FnMut(BlochHamiltonian) -> Result<T, DiscreteTopologyError>,
    ) -> Result<Vec<T>, DiscreteTopologyError> {
        let mut dimension = None;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(self.count)
            .map_err(|_| DiscreteTopologyError::InvalidMesh(self.size))?;
        for i in 0..self.count {
            let point = self.point(i);
            let k = std::array::from_fn(|axis| TAU * (point[axis] as f64 / self.size[axis] as f64));
            let h = model(k).map_err(|error| error.at(point))?;
            let actual = h.dimension();
            let expected = *dimension.get_or_insert(actual);
            if actual != expected {
                return Err(DiscreteTopologyError::DimensionChanged { expected, actual }.at(point));
            }
            samples.push(value(h).map_err(|error| error.at(point))?);
        }
        Ok(samples)
    }

    fn point(self, i: usize) -> [usize; 2] {
        [i % self.size[0], i / self.size[0]]
    }

    fn step(self, i: usize, axis: usize) -> usize {
        let mut point = self.point(i);
        point[axis] = (point[axis] + 1) % self.size[axis];
        point[1] * self.size[0] + point[0]
    }

    fn reverse(self, i: usize) -> usize {
        let [x, y] = self.point(i);
        let [nx, ny] = self.size;
        ((ny - y) % ny) * nx + (nx - x) % nx
    }
}

#[cfg(test)]
#[path = "discrete_tests.rs"]
mod tests;
