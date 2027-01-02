//! Symbolic band geometry, exact lattice invariants, and sampled numerical topology.

use num_bigint::BigInt;
use num_complex::Complex64;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs::{Expr, SymbolicExprMatrix};
use symrs_algebra::complex_exact::GaussianRational;
use symrs_condmat::topology::discrete::{
    self, BandEigensystem as NativeBandEigensystem, BlochHamiltonian as NativeBlochHamiltonian,
    Complex64 as NativeComplex64, OccupiedBands as NativeOccupiedBands, Z2Index as NativeZ2Index,
};
use symrs_condmat::topology::exact_links;
use symrs_condmat::topology::geometry::{
    Band as NativeBand, QuantumGeometry as NativeQuantumGeometry, TwoBand as NativeTwoBand,
};
use symrs_condmat::topology::symbolic_bloch::{self, Hopping as NativeHopping};
use symrs_condmat::topology::winding;

use super::{ComplexInput, Exact, exact_input_rows};
use crate::coerce::{Rows, Scalar, Variable, guarded_matrix_rows, scalars};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::display::html::{card, table};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Band>()?;
    module.add_class::<Z2Index>()?;
    module.add_class::<TwoBand>()?;
    module.add_class::<QuantumGeometry>()?;
    module.add_class::<Hopping>()?;
    module.add_class::<BlochHamiltonian>()?;
    module.add_class::<BandEigensystem>()?;
    module.add_class::<OccupiedBands>()?;
    module.add_function(wrap_pyfunction!(exact_chern_number, module)?)?;
    module.add_function(wrap_pyfunction!(exact_fu_kane_mele, module)?)?;
    module.add_function(wrap_pyfunction!(ssh_winding, module)?)?;
    module.add_function(wrap_pyfunction!(polygon_winding, module)?)?;
    module.add_function(wrap_pyfunction!(fourier_hamiltonian, module)?)?;
    module.add_function(wrap_pyfunction!(verify_spin_conserved_z2, module)?)
}

/// The lower (`Minus`) and upper (`Plus`) branches of `d0 I + d.sigma`.
#[pyclass(eq, eq_int, from_py_object, frozen, module = "symrs.condmat.topology")]
#[derive(Clone, Copy, PartialEq)]
enum Band {
    Plus,
    Minus,
}

impl From<Band> for NativeBand {
    fn from(band: Band) -> Self {
        match band {
            Band::Plus => Self::Plus,
            Band::Minus => Self::Minus,
        }
    }
}

/// A sampled spin-conserved Z2 index.
#[pyclass(eq, eq_int, from_py_object, frozen, module = "symrs.condmat.topology")]
#[derive(Clone, Copy, PartialEq)]
enum Z2Index {
    Trivial,
    Nontrivial,
}

#[pymethods]
impl Z2Index {
    fn _repr_html_(&self) -> String {
        let (index, phase) = match self {
            Self::Trivial => ("0", "Trivial"),
            Self::Nontrivial => ("1", "Nontrivial"),
        };
        card(
            "Z₂ topological index",
            "Spin-conserving time-reversal sample",
            &[("Index", index.to_owned()), ("Phase", phase.to_owned())],
        )
    }
}

impl From<NativeZ2Index> for Z2Index {
    fn from(index: NativeZ2Index) -> Self {
        match index {
            NativeZ2Index::Trivial => Self::Trivial,
            NativeZ2Index::Nontrivial => Self::Nontrivial,
        }
    }
}

/// A Hermitian two-band Bloch Hamiltonian `d0(k) I + d(k).sigma`.
#[pyclass(frozen, module = "symrs.condmat.topology")]
struct TwoBand(NativeTwoBand);

#[pymethods]
impl TwoBand {
    #[new]
    fn new(scalar: Scalar, pauli_x: Scalar, pauli_y: Scalar, pauli_z: Scalar) -> Self {
        Self(NativeTwoBand {
            scalar: scalar.0,
            pauli: [pauli_x.0, pauli_y.0, pauli_z.0],
        })
    }

    /// The lower and upper eigenbranches, in that order.
    fn energies(&self, py: Python<'_>) -> PyResult<(PyExpr, PyExpr)> {
        let [minus, plus] = py.detach(|| self.0.energies()).map_err(symrs_error)?;
        Ok((PyExpr::from_expr(minus), PyExpr::from_expr(plus)))
    }

    /// The quantum geometric tensor of one band in coordinates `mu` and `nu`.
    fn geometry(
        &self,
        py: Python<'_>,
        band: Band,
        mu: Variable,
        nu: Variable,
    ) -> PyResult<QuantumGeometry> {
        py.detach(|| self.0.geometry(band.into(), &mu.0, &nu.0))
            .map(QuantumGeometry)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        let [x, y, z] = &self.0.pauli;
        inline_math(&format!(
            r"H = \left({}\right) I + \left({}\right)\sigma_x + \left({}\right)\sigma_y + \left({}\right)\sigma_z",
            latex(&self.0.scalar),
            latex(x),
            latex(y),
            latex(z)
        ))
    }

    fn __repr__(&self) -> &'static str {
        "<symrs.condmat.topology.TwoBand>"
    }
}

/// The pullback of the quantum geometric tensor to two momentum directions.
#[pyclass(frozen, module = "symrs.condmat.topology")]
struct QuantumGeometry(NativeQuantumGeometry);

#[pymethods]
impl QuantumGeometry {
    /// `(g_mumu, g_munu, g_nunu)`.
    #[getter]
    fn metric(&self) -> (PyExpr, PyExpr, PyExpr) {
        let [mumu, munu, nunu] = &self.0.metric;
        (
            PyExpr::from_expr(mumu.clone()),
            PyExpr::from_expr(munu.clone()),
            PyExpr::from_expr(nunu.clone()),
        )
    }

    /// The Berry curvature `Omega_munu` for `A = i<u|du>`.
    #[getter]
    fn curvature(&self) -> PyExpr {
        PyExpr::from_expr(self.0.curvature.clone())
    }

    /// `Q_munu = g_munu - i Omega_munu / 2`.
    fn off_diagonal(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.off_diagonal())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// The sum-of-squares witness for `(tr g)^2 - Omega^2`.
    fn trace_bound_squares(&self) -> (PyExpr, PyExpr) {
        let [difference, off_diagonal] = self.0.trace_bound_squares();
        (
            PyExpr::from_expr(difference),
            PyExpr::from_expr(off_diagonal),
        )
    }

    fn _repr_latex_(&self) -> String {
        let [mumu, munu, nunu] = &self.0.metric;
        inline_math(&format!(
            r"\begin{{aligned}}g &= {}\\ \Omega_{{\mu\nu}} &= {}\end{{aligned}}",
            bmatrix([[latex(mumu), latex(munu)], [latex(munu), latex(nunu)]]),
            latex(&self.0.curvature)
        ))
    }

    fn __repr__(&self) -> &'static str {
        "<symrs.condmat.topology.QuantumGeometry>"
    }
}

/// One directed hopping `t exp(i k.R)` before adding its Hermitian conjugate.
#[pyclass(frozen, module = "symrs.condmat.topology")]
struct Hopping {
    orbitals: (usize, usize),
    cell: Vec<i64>,
    amplitude: (Scalar, Scalar),
}

#[pymethods]
impl Hopping {
    #[new]
    fn new(orbitals: (usize, usize), cell: Vec<i64>, amplitude: (Scalar, Scalar)) -> Self {
        Self {
            orbitals,
            cell,
            amplitude,
        }
    }

    #[getter]
    fn orbitals(&self) -> (usize, usize) {
        self.orbitals
    }

    #[getter]
    fn cell(&self) -> Vec<i64> {
        self.cell.clone()
    }

    /// The `(real, imaginary)` amplitude pair.
    #[getter]
    fn amplitude(&self) -> (PyExpr, PyExpr) {
        (
            PyExpr::from_expr(self.amplitude.0.0.clone()),
            PyExpr::from_expr(self.amplitude.1.0.clone()),
        )
    }

    fn _repr_latex_(&self) -> String {
        let cell = self
            .cell
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        inline_math(&format!(
            r"t_{{{}, {}}}\!\left({}\right) = \left({}\right)+\mathrm{{i}}\left({}\right)",
            self.orbitals.0,
            self.orbitals.1,
            cell,
            latex(&self.amplitude.0.0),
            latex(&self.amplitude.1.0)
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "Hopping(orbitals={:?}, cell={:?})",
            self.orbitals, self.cell
        )
    }
}

/// A finite numerical Hermitian Bloch Hamiltonian in a fixed orbital basis.
#[pyclass(frozen, module = "symrs.condmat.topology")]
struct BlochHamiltonian {
    entries: Vec<Vec<Complex64>>,
}

#[pymethods]
impl BlochHamiltonian {
    #[new]
    fn new(entries: Vec<Vec<Complex64>>) -> PyResult<Self> {
        numeric_hamiltonian(&entries)?;
        Ok(Self { entries })
    }

    /// Ascending energies and corresponding orthonormal eigenvectors.
    fn eigensystem(&self, py: Python<'_>) -> PyResult<BandEigensystem> {
        let hamiltonian = numeric_hamiltonian(&self.entries)?;
        py.detach(move || hamiltonian.eigensystem())
            .map(BandEigensystem)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        card(
            "Bloch Hamiltonian",
            "Numerical Hermitian matrix at one momentum",
            &[
                ("Dimension", self.entries.len().to_string()),
                (
                    "Trace",
                    self.entries
                        .iter()
                        .enumerate()
                        .map(|(i, row)| row[i].re)
                        .sum::<f64>()
                        .to_string(),
                ),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!("BlochHamiltonian(dimension={})", self.entries.len())
    }
}

/// Ascending eigenvalues and corresponding orthonormal eigenvectors.
#[pyclass(frozen, module = "symrs.condmat.topology")]
struct BandEigensystem(NativeBandEigensystem);

#[pymethods]
impl BandEigensystem {
    /// Ascending eigenvalues, including degeneracies.
    #[getter]
    fn energies(&self) -> Vec<f64> {
        self.0.energies().to_vec()
    }

    /// The eigenvector in the original orbital basis, or None for an invalid band.
    fn eigenvector(&self, band: usize) -> Option<Vec<Complex64>> {
        self.0.eigenvector(band).map(|vector| {
            vector
                .iter()
                .map(|value| {
                    let (real, imaginary) = value.parts();
                    Complex64::new(real, imaginary)
                })
                .collect()
        })
    }

    fn _repr_html_(&self) -> String {
        let rows: Vec<_> = self
            .0
            .energies()
            .iter()
            .enumerate()
            .map(|(band, energy)| vec![band.to_string(), energy.to_string()])
            .collect();
        table(&["Band", "Energy"], &rows)
    }

    fn __repr__(&self) -> String {
        format!("BandEigensystem(bands={})", self.0.energies().len())
    }
}

/// Occupied orthonormal frames sampled on a periodic two-dimensional mesh.
#[pyclass(frozen, module = "symrs.condmat.topology")]
struct OccupiedBands(NativeOccupiedBands);

#[pymethods]
impl OccupiedBands {
    /// Samples the lowest `rank` bands from Hamiltonians ordered x-fastest.
    ///
    /// `hamiltonians[x + nx * y]` is the matrix at `(2 pi x / nx, 2 pi y / ny)`.
    #[staticmethod]
    fn sample(
        py: Python<'_>,
        size: [usize; 2],
        rank: usize,
        hamiltonians: Vec<PyRef<'_, BlochHamiltonian>>,
    ) -> PyResult<Self> {
        validate_sample_count(size, hamiltonians.len())?;
        let hamiltonians = native_hamiltonians(&hamiltonians)?;
        let mut samples = hamiltonians.into_iter();
        py.detach(|| {
            NativeOccupiedBands::sample(size, rank, |_| {
                Ok(samples.next().expect("validated Hamiltonian count"))
            })
        })
        .map(Self)
        .map_err(symrs_error)
    }

    /// The integer Fukui-Hatsugai-Suzuki lattice Chern number.
    fn chern_number(&self, py: Python<'_>) -> PyResult<i64> {
        py.detach(|| self.0.chern_number()).map_err(symrs_error)
    }

    /// Wilson eigenphases in turns for loops along +kx, one row per ky.
    fn wilson_x(&self, py: Python<'_>) -> PyResult<Vec<Vec<f64>>> {
        py.detach(|| self.0.wilson_x()).map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let [nx, ny] = self.0.mesh_size();
        card(
            "Occupied bands",
            "Periodic momentum mesh",
            &[
                ("Mesh", format!("{nx} × {ny}")),
                ("Occupied rank", self.0.rank().to_string()),
            ],
        )
    }

    fn __repr__(&self) -> &'static str {
        "<symrs.condmat.topology.OccupiedBands>"
    }
}

/// The exact FHS Chern number of Gaussian-rational occupied frames.
#[pyfunction]
fn exact_chern_number(
    py: Python<'_>,
    size: [usize; 2],
    frames: Vec<Vec<Vec<Exact>>>,
) -> PyResult<BigInt> {
    let frames = exact_frames(frames);
    py.detach(move || exact_links::exact_chern_number(size, &frames))
        .map_err(symrs_error)
}

/// The exact Fu-Kane-Mele index of a Kramers-sewn half-zone cylinder.
#[pyfunction]
fn exact_fu_kane_mele(
    py: Python<'_>,
    size: [usize; 2],
    frames: Vec<Vec<Vec<Exact>>>,
    sewing: Vec<Vec<Exact>>,
) -> PyResult<u8> {
    let frames = exact_frames(frames);
    let sewing = exact_input_rows(sewing);
    py.detach(move || exact_links::exact_fu_kane_mele(size, &frames, &sewing))
        .map_err(symrs_error)
}

/// The exact continuum SSH winding for `q(k) = intracell + intercell exp(ik)`.
/// The hopping amplitudes may be closed complex algebraic expressions.
#[pyfunction]
fn ssh_winding(py: Python<'_>, intracell: ComplexInput, intercell: ComplexInput) -> PyResult<u8> {
    let (intracell, intercell) = (intracell.into_expr(), intercell.into_expr());
    py.detach(move || winding::ssh_winding_algebraic(&intracell, &intercell))
        .map_err(symrs_error)
}

/// The signed winding of the polygon through the supplied exact vertices.
#[pyfunction]
fn polygon_winding(py: Python<'_>, vertices: Vec<Exact>) -> PyResult<BigInt> {
    let vertices: Vec<_> = vertices.into_iter().map(|value| value.0).collect();
    py.detach(move || winding::polygon_winding(&vertices))
        .map_err(symrs_error)
}

/// Builds `H(k)` from onsite energies and `t exp(i k.R) + h.c.` hoppings.
#[pyfunction]
fn fourier_hamiltonian(
    py: Python<'_>,
    onsite: Vec<Scalar>,
    hoppings: Vec<PyRef<'_, Hopping>>,
    momentum: Vec<Scalar>,
) -> PyResult<Rows> {
    let onsite: Vec<_> = onsite.into_iter().map(|value| value.0).collect();
    let hoppings: Vec<_> = hoppings
        .iter()
        .map(|value| OwnedHopping::from(&**value))
        .collect();
    let momentum = scalars(momentum);
    let matrix = py.detach(|| build_fourier(&onsite, &hoppings, &momentum))?;
    guarded_matrix_rows(&matrix)
}

/// Verifies the spin-conserved Z2 index from Hamiltonians ordered x-fastest.
#[pyfunction]
fn verify_spin_conserved_z2(
    py: Python<'_>,
    size: [usize; 2],
    rank_per_spin: usize,
    hamiltonians: Vec<PyRef<'_, BlochHamiltonian>>,
) -> PyResult<Z2Index> {
    validate_sample_count(size, hamiltonians.len())?;
    let hamiltonians = native_hamiltonians(&hamiltonians)?;
    let mut samples = hamiltonians.into_iter();
    py.detach(|| {
        discrete::verify_spin_conserved_z2(size, rank_per_spin, |_| {
            Ok(samples.next().expect("validated Hamiltonian count"))
        })
    })
    .map(Z2Index::from)
    .map_err(symrs_error)
}

struct OwnedHopping {
    orbitals: (usize, usize),
    cell: Vec<i64>,
    amplitude: [Expr; 2],
}

impl From<&Hopping> for OwnedHopping {
    fn from(hopping: &Hopping) -> Self {
        Self {
            orbitals: hopping.orbitals,
            cell: hopping.cell.clone(),
            amplitude: [hopping.amplitude.0.0.clone(), hopping.amplitude.1.0.clone()],
        }
    }
}

impl OwnedHopping {
    fn native<const D: usize>(&self) -> PyResult<NativeHopping<D>> {
        if self.cell.len() != D {
            return Err(PyValueError::new_err(format!(
                "expected a {D}-dimensional hopping cell, got {} entries",
                self.cell.len()
            )));
        }
        let mut cell = [0_i32; D];
        for (slot, offset) in cell.iter_mut().zip(&self.cell) {
            *slot = i32::try_from(*offset).map_err(|_| {
                PyValueError::new_err(format!("hopping cell offset {offset} is outside i32 range"))
            })?;
        }
        let [real, imaginary] = &self.amplitude;
        Ok(NativeHopping {
            orbitals: self.orbitals,
            cell,
            amplitude: [real.clone(), imaginary.clone()],
        })
    }
}

fn build_fourier(
    onsite: &[Expr],
    hoppings: &[OwnedHopping],
    momentum: &[Expr],
) -> PyResult<SymbolicExprMatrix> {
    match momentum {
        [kx] => build_fourier_dim::<1>(onsite, hoppings, std::array::from_ref(kx)),
        [kx, ky] => build_fourier_dim::<2>(onsite, hoppings, &[kx.clone(), ky.clone()]),
        [kx, ky, kz] => {
            build_fourier_dim::<3>(onsite, hoppings, &[kx.clone(), ky.clone(), kz.clone()])
        }
        _ => Err(PyValueError::new_err(
            "momentum must contain 1, 2, or 3 axes",
        )),
    }
}

fn build_fourier_dim<const D: usize>(
    onsite: &[Expr],
    hoppings: &[OwnedHopping],
    momentum: &[Expr; D],
) -> PyResult<SymbolicExprMatrix> {
    let hoppings: Vec<_> = hoppings
        .iter()
        .map(OwnedHopping::native::<D>)
        .collect::<PyResult<_>>()?;
    symbolic_bloch::fourier_hamiltonian(onsite, &hoppings, momentum).map_err(symrs_error)
}

fn exact_frames(frames: Vec<Vec<Vec<Exact>>>) -> Vec<Vec<Vec<GaussianRational>>> {
    frames.into_iter().map(exact_input_rows).collect()
}

fn numeric_hamiltonian(entries: &[Vec<Complex64>]) -> PyResult<NativeBlochHamiltonian> {
    let dimension = entries.len();
    if dimension == 0 || entries.iter().any(|row| row.len() != dimension) {
        return Err(PyValueError::new_err(
            "Hamiltonian entries must form a nonempty square matrix",
        ));
    }
    NativeBlochHamiltonian::from_fn(dimension, |row, column| {
        let value = entries[row][column];
        NativeComplex64::new(value.re, value.im)
    })
    .map_err(symrs_error)
}

fn native_hamiltonians(
    hamiltonians: &[PyRef<'_, BlochHamiltonian>],
) -> PyResult<Vec<NativeBlochHamiltonian>> {
    hamiltonians
        .iter()
        .map(|value| numeric_hamiltonian(&value.entries))
        .collect()
}

fn validate_sample_count(size: [usize; 2], count: usize) -> PyResult<()> {
    let expected = size
        .iter()
        .try_fold(1_usize, |product, &dimension| {
            product.checked_mul(dimension)
        })
        .ok_or_else(|| PyValueError::new_err("mesh dimensions overflow usize"))?;
    if expected != count {
        return Err(PyValueError::new_err(format!(
            "expected {expected} Hamiltonians for a {} x {} mesh, got {count}",
            size[0], size[1]
        )));
    }
    Ok(())
}
