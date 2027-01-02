//! Numerical invariants of occupied Bloch bundles on a periodic, sampled Brillouin torus.
//!
//! The model must use a periodic fixed orbital basis (including the wraparound link).
//! Sampled gaps and plaquette admissibility do not certify a continuum gap or convergence.

use std::f64::consts::TAU;

use super::mesh::ordered_map;

mod bands;
mod discrete_error;
mod discrete_matrix;
mod wilson;

pub use bands::{BandEigensystem, BlochHamiltonian};
pub use discrete_error::DiscreteTopologyError;
pub use symrs_algebra::linear::numeric::Complex64;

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
                product = self
                    .link(from, self.mesh.step(from, 0))?
                    .mul(&product)
                    .map_err(|error| DiscreteTopologyError::WilsonSpectrum(y).numerical(error))?;
            }
            wannier_centers(&product, y)
        })
    }

    fn determinant_links(&self) -> Result<Vec<[f64; 2]>, DiscreteTopologyError> {
        ordered_map(self.mesh.count, |i| {
            let phase = |to| {
                determinant_turns(self.link(i, to)?)
                    .map_err(|error| self.link_error(i, to).numerical(error))
            };
            Ok([phase(self.mesh.step(i, 0))?, phase(self.mesh.step(i, 1))?])
        })
    }

    fn link(&self, from: usize, to: usize) -> Result<Matrix, DiscreteTopologyError> {
        polar_link(self.frames[to].adjoint_mul(&self.frames[from]))
            .map_err(|error| self.link_error(from, to).numerical(error))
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
mod tests {
    use std::f64::consts::FRAC_PI_2;

    use super::*;

    #[test]
    fn dense_complex_eigensystem_handles_degenerate_bands_and_energy_scales()
    -> Result<(), DiscreteTopologyError> {
        let energies = [-5.0, -2.0, 1.0, 1.0, 4.0];
        let fourier = |i, j| {
            let theta = TAU * (i * j) as f64 / energies.len() as f64;
            Complex64::new(theta.cos(), theta.sin()) / (energies.len() as f64).sqrt()
        };
        let entry = |i, j| {
            energies
                .iter()
                .enumerate()
                .fold(Complex64::default(), |sum, (k, &e)| {
                    sum + fourier(i, k) * fourier(j, k).conj() * e
                })
        };
        for scale in [1e-250, 1.0, 1e250] {
            let eigensystem =
                BlochHamiltonian::from_fn(5, |i, j| entry(i, j) * scale)?.eigensystem()?;
            assert!(eigensystem.eigenvector(5).is_none());
            for (i, (&expected, &actual)) in energies.iter().zip(eigensystem.energies()).enumerate()
            {
                let vector = eigensystem.eigenvector(i).expect("valid band index");
                assert!((actual / scale - expected).abs() < 1e-12);
                for (row, &element) in vector.iter().enumerate() {
                    let hv = vector
                        .iter()
                        .enumerate()
                        .fold(Complex64::default(), |sum, (col, &v)| {
                            sum + entry(row, col) * v
                        });
                    assert!((hv - element * (actual / scale)).abs() < 1e-12);
                }
                for j in 0..5 {
                    let other = eigensystem.eigenvector(j).expect("valid band index");
                    let inner = vector
                        .iter()
                        .zip(other)
                        .fold(Complex64::default(), |sum, (&u, &v)| sum + u.conj() * v);
                    assert!((inner - f64::from(i == j).into()).abs() < 1e-12);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn common_energy_shift_preserves_eigenvectors_and_occupied_frames()
    -> Result<(), DiscreteTopologyError> {
        for offset in [0.0, 1e16, -1e16] {
            let real = BlochHamiltonian::from_fn(2, |i, j| if i == j { offset } else { 16.0 })?
                .eigensystem()?;
            assert_eq!(real.energies(), &[offset - 16.0, offset + 16.0]);
            let ground = real.eigenvector(0).expect("first eigenvector");
            assert!((ground[0] * ground[1].conj() + 0.5.into()).abs() < 1e-14);
            let model = |i, j| {
                if i == j {
                    offset.into()
                } else {
                    Complex64::new(0.0, if i < j { 16.0 } else { -16.0 })
                }
            };
            let bands = BlochHamiltonian::from_fn(2, model)?.eigensystem()?;
            assert_eq!(bands.energies(), &[offset - 16.0, offset + 16.0]);
            let ground = bands.eigenvector(0).expect("first eigenvector");
            assert!((ground[0].abs_squared() - 0.5).abs() < 1e-14);
            let off_diagonal_projector = ground[0] * ground[1].conj();
            assert!((off_diagonal_projector - Complex64::new(0.0, -0.5)).abs() < 1e-14);
            let sampled =
                OccupiedBands::sample([2, 2], 1, |_| BlochHamiltonian::from_fn(2, model))?;
            assert_eq!(sampled.chern_number()?, 0);
        }
        // The published energies can round together without closing the internal gap.
        let flat = OccupiedBands::sample([2, 2], 1, |_| {
            BlochHamiltonian::from_fn(2, |i, j| if i == j { 1e16 } else { 0.25 })
        })?;
        assert_eq!(flat.chern_number()?, 0);
        Ok(())
    }

    #[test]
    fn energy_origin_preserves_extreme_spectra_and_gap_validation()
    -> Result<(), DiscreteTopologyError> {
        let span = BlochHamiltonian::from_fn(2, |i, j| match (i, j) {
            (0, 0) => -f64::MAX,
            (1, 1) => f64::MAX,
            _ => 0.0,
        })?
        .eigensystem()?;
        assert_eq!(span.energies(), &[-f64::MAX, f64::MAX]);
        let scale = f64::from_bits(1);
        let tiny =
            BlochHamiltonian::from_fn(2, |i, j| if i == j { 0.0 } else { scale })?.eigensystem()?;
        assert_eq!(tiny.energies(), &[-scale, scale]);

        let block = |split: f64, relative_offset: f64, mixing: f64| {
            BlochHamiltonian::from_fn(4, |i, j| match (i == j, i / 2 == j / 2) {
                (true, _) => 1e16 + relative_offset * (i / 2) as f64,
                (false, true) => split,
                (false, false) => mixing,
            })
        };
        let gapped = block(16.0, 0.0, 0.0)?;
        gapped.spin_frames(&gapped, 1)?;
        let touching = block(16.0, 32.0, 0.0)?;
        let reverse = block(16.0, 0.0, 0.0)?;
        assert!(matches!(
            touching.spin_frames(&reverse, 1),
            Err(DiscreteTopologyError::GapClosed)
        ));
        let mixed = block(16.0, 0.0, 0.25)?;
        assert!(matches!(
            mixed.spin_frames(&mixed, 1),
            Err(DiscreteTopologyError::SpinMixing)
        ));

        // Each block has a gap containing -0.47 * MAX although their origins
        // differ by more than MAX. The Walsh basis makes the diagonals uniform.
        let positive = [-0.5, 0.625, 0.96875, 0.96875];
        let negative = [-0.96875, -0.4375, -0.34375, -0.3125];
        let broad = |spectra: [[f64; 4]; 2]| {
            BlochHamiltonian::from_fn(8, |i, j| {
                if i / 4 != j / 4 {
                    return 0.0;
                }
                let coefficients = spectra[i / 4];
                let value: f64 = coefficients
                    .iter()
                    .enumerate()
                    .map(|(k, &e)| {
                        if (((i ^ j) & k).count_ones()).is_multiple_of(2) {
                            e
                        } else {
                            -e
                        }
                    })
                    .sum();
                (value * 0.25) * f64::MAX
            })
        };
        broad([positive, negative])?.spin_frames(&broad([negative, positive])?, 1)?;
        Ok(())
    }

    #[test]
    fn qwz_phases_have_expected_oriented_chern_index() -> Result<(), DiscreteTopologyError> {
        for (mass, expected) in [(-3.0, 0), (-1.0, 1), (1.0, -1), (3.0, 0)] {
            let bands = OccupiedBands::sample([16, 19], 1, |k| pauli_model(qwz(k, mass)))?;
            assert_eq!(bands.chern_number()?, expected, "mass = {mass}");
        }
        Ok(())
    }

    #[test]
    fn haldane_chern_changes_across_the_valley_mass_transition() -> Result<(), DiscreteTopologyError>
    {
        for (mass, circulation, expected) in [(0.0, 0.3, -1), (0.0, -0.3, 1), (1.0, 0.3, 0)] {
            let bands = OccupiedBands::sample([21, 21], 1, |[x, y]| {
                pauli_model([
                    1.0 + x.cos() + y.cos(),
                    x.sin() + y.sin(),
                    mass - circulation * (x.sin() - y.sin() + (y - x).sin()),
                ])
            })?;
            assert_eq!(
                bands.chern_number()?,
                expected,
                "mass = {mass}, circulation = {circulation}"
            );
        }
        Ok(())
    }

    #[test]
    fn rank_two_chern_and_wilson_spectra_are_invariant_under_local_unitary_gauge()
    -> Result<(), DiscreteTopologyError> {
        let mut bands = OccupiedBands::sample([15, 17], 2, |k| {
            let d = qwz(k, -1.0);
            BlochHamiltonian::from_fn(4, |i, j| {
                if i / 2 == j / 2 {
                    pauli_entry(d, i % 2, j % 2)
                } else {
                    Complex64::default()
                }
            })
        })?;
        assert_eq!(bands.chern_number()?, 2);
        let initial_wilson = bands.wilson_x()?;
        for (index, frame) in bands.frames.iter_mut().enumerate() {
            let [x, y] = bands.mesh.point(index);
            let (s, c) = (0.13 * (x + 2 * y) as f64).sin_cos();
            let (i, r) = (0.19 * (2 * x + y) as f64).sin_cos();
            let phase = Complex64::new(r, i);
            let (gauge_im, gauge_re) = (0.43 * (3 * x + 5 * y) as f64).sin_cos();
            let global_phase = Complex64::new(gauge_re, gauge_im);
            let gauge = Matrix::from_fn(2, 2, |r, col| match (r, col) {
                (0, 0) => phase * c,
                (1, 0) => phase.conj() * s,
                (0, 1) => phase * -s,
                (1, 1) => phase.conj() * c,
                _ => unreachable!(),
            });
            *frame = frame
                .mul(&Matrix::from_fn(2, 2, |i, j| global_phase * gauge[(i, j)]))
                .unwrap();
        }
        assert_eq!(bands.chern_number()?, 2);
        for (before, after) in initial_wilson
            .iter()
            .flatten()
            .zip(bands.wilson_x()?.iter().flatten())
        {
            let delta = after - before;
            assert!((delta - delta.round()).abs() < 1e-10);
        }
        Ok(())
    }

    #[test]
    fn ssh_wilson_center_is_half_or_zero_under_dimerization() -> Result<(), DiscreteTopologyError> {
        for (hopping, expected) in [(0.25, 0.5), (1.75, 0.0)] {
            let bands = OccupiedBands::sample([32, 1], 1, |[x, _]| {
                pauli_model([hopping + x.cos(), x.sin(), 0.0])
            })?;
            let rows = bands.wilson_x()?;
            assert_eq!(rows.len(), 1);
            assert!((rows[0][0].abs() - expected).abs() < 1e-12);
            assert!(matches!(
                bands.chern_number(),
                Err(DiscreteTopologyError::InvalidMesh([32, 1]))
            ));
        }
        Ok(())
    }

    #[test]
    fn wilson_winding_agrees_with_oriented_fhs() -> Result<(), DiscreteTopologyError> {
        let bands = OccupiedBands::sample([16, 24], 1, |k| pauli_model(qwz(k, -1.0)))?;
        let rows = bands.wilson_x()?;
        let winding: f64 = (0..rows.len())
            .map(|y| {
                let change = rows[(y + 1) % rows.len()][0] - rows[y][0];
                change - change.round()
            })
            .sum();
        assert!((winding + bands.chern_number()? as f64).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn determinant_phase_includes_pivot_parity_and_eigensystem_reports_cancellation() {
        let unitary = Matrix::from_fn(2, 2, |i, j| match (i, j) {
            (0, 1) => Complex64::new(0.0, 1.0),
            (1, 0) => 1.0.into(),
            _ => Complex64::default(),
        });
        assert!((determinant_turns(unitary).unwrap() + 0.25).abs() < 1e-14);
        let model = BlochHamiltonian::from_fn(2, |i, j| f64::from(i != j)).unwrap();
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let result = symrs_core::with_cancellation(&token, || model.eigensystem());
        assert!(matches!(result, Err(DiscreteTopologyError::Cancelled(_))));
    }

    #[test]
    fn polar_link_recovers_unitary_factor_of_nondiagonal_overlap() {
        let (sine, cosine) = (TAU * 0.19).sin_cos();
        let unitary = Matrix::from_fn(2, 2, |i, j| {
            if i == j {
                cosine
            } else if i > j {
                sine
            } else {
                -sine
            }
            .into()
        });
        let positive = Matrix::from_fn(2, 2, |i, j| match (i, j) {
            (0, 0) => 0.65.into(),
            (1, 1) => 0.35.into(),
            (0, 1) => Complex64::new(0.1, 0.2),
            (1, 0) => Complex64::new(0.1, -0.2),
            _ => unreachable!(),
        });
        let factor = polar_link(unitary.mul(&positive).unwrap()).expect("nonsingular polar link");
        for i in 0..2 {
            for j in 0..2 {
                assert!((factor[(i, j)] - unitary[(i, j)]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn wilson_spectrum_resolves_distinct_phases_with_the_same_cosine() {
        let (sine, cosine) = (TAU * 0.19).sin_cos();
        let unitary = Matrix::from_fn(3, 3, |i, j| {
            match (i, j) {
                (0, 0) | (1, 1) => cosine,
                (0, 1) => -sine,
                (1, 0) => sine,
                (2, 2) => -1.0,
                _ => 0.0,
            }
            .into()
        });
        let phases = wannier_centers(&unitary, 0).expect("unitary with admissible eigenphases");
        for (actual, expected) in phases.into_iter().zip([-0.5, -0.19, 0.19]) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn bhz_z2_detects_band_inversion_and_rejects_broken_symmetries()
    -> Result<(), DiscreteTopologyError> {
        let mesh = [17, 18];
        assert_eq!(
            verify_spin_conserved_z2(mesh, 1, |k| bhz(k, 2.0, 0.0, 0.0))?,
            Z2Index::Nontrivial
        );
        assert_eq!(
            verify_spin_conserved_z2(mesh, 1, |k| bhz(k, -2.0, 0.0, 0.0))?,
            Z2Index::Trivial
        );
        assert_momentum_failure(
            verify_spin_conserved_z2(mesh, 1, |k| bhz(k, 2.0, 0.1, 0.0)),
            |err| matches!(err, DiscreteTopologyError::SpinMixing),
        );
        assert_momentum_failure(
            verify_spin_conserved_z2(mesh, 1, |k| bhz(k, 2.0, 0.0, 0.1)),
            |err| matches!(err, DiscreteTopologyError::TimeReversalViolation),
        );
        Ok(())
    }

    #[test]
    fn unresolved_gap_overlap_and_plaquette_cut_are_rejected() -> Result<(), DiscreteTopologyError>
    {
        assert_momentum_failure(
            OccupiedBands::sample([16, 16], 1, |k| pauli_model(qwz(k, -2.0))),
            |err| matches!(err, DiscreteTopologyError::GapClosed),
        );
        let singular =
            OccupiedBands::sample([2, 1], 1, |[x, _]| pauli_model([x.cos(), x.sin(), 0.0]))?;
        assert!(matches!(
            singular.wilson_x(),
            Err(DiscreteTopologyError::UnresolvedOverlap {
                from: [0, 0],
                to: [1, 0]
            })
        ));
        let branch = OccupiedBands::sample([2, 2], 1, |[x, y]| {
            let phase = if y > FRAC_PI_2 {
                3.0 * FRAC_PI_2 - x / 2.0
            } else {
                x / 2.0
            };
            pauli_model([phase.cos(), phase.sin(), 0.0])
        })?;
        assert!(matches!(
            branch.chern_number(),
            Err(DiscreteTopologyError::PlaquetteBranchCut([0, 0]))
        ));
        Ok(())
    }

    #[test]
    fn hamiltonian_rejects_nonfinite_and_nonhermitian_entries() {
        assert!(matches!(
            BlochHamiltonian::from_fn(1, |_, _| f64::NAN),
            Err(DiscreteTopologyError::NonFiniteEntry { .. })
        ));
        assert!(matches!(
            BlochHamiltonian::from_fn(2, |i, j| f64::from(i < j)),
            Err(DiscreteTopologyError::NotHermitian { .. })
        ));
    }

    fn assert_momentum_failure<T: std::fmt::Debug>(
        result: Result<T, DiscreteTopologyError>,
        check: impl FnOnce(DiscreteTopologyError) -> bool,
    ) {
        match result {
            Err(DiscreteTopologyError::AtMomentum {
                point: [0, 0],
                source,
            }) => assert!(check(*source)),
            other => panic!("expected rejection at k = 0, got {other:?}"),
        }
    }

    fn qwz([x, y]: [f64; 2], mass: f64) -> [f64; 3] {
        [x.sin(), y.sin(), mass + x.cos() + y.cos()]
    }

    fn bhz(
        [x, y]: [f64; 2],
        mass: f64,
        mixing: f64,
        broken_tr: f64,
    ) -> Result<BlochHamiltonian, DiscreteTopologyError> {
        let dz = mass - 2.0 * (2.0 - x.cos() - y.cos());
        let up = [x.sin(), y.sin(), dz];
        let reversed = [(-x).sin(), (-y).sin(), dz + broken_tr];
        BlochHamiltonian::from_fn(4, |i, j| match (i / 2, j / 2) {
            (0, 0) => pauli_entry(up, i % 2, j % 2),
            (1, 1) => pauli_entry(reversed, i % 2, j % 2).conj(),
            _ if i % 2 == j % 2 => mixing.into(),
            _ => Complex64::default(),
        })
    }

    fn pauli_model(d: [f64; 3]) -> Result<BlochHamiltonian, DiscreteTopologyError> {
        BlochHamiltonian::from_fn(2, |i, j| pauli_entry(d, i, j))
    }

    fn pauli_entry([x, y, z]: [f64; 3], i: usize, j: usize) -> Complex64 {
        match (i, j) {
            (0, 0) => z.into(),
            (1, 1) => (-z).into(),
            (0, 1) => Complex64::new(x, -y),
            (1, 0) => Complex64::new(x, y),
            _ => unreachable!(),
        }
    }
}
