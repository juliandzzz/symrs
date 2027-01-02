//! Exact stress–strain relations and elastic wave equations.

use pyo3::prelude::*;
use symrs::Expr;
use symrs_continuum::elasticity as e;

use crate::coerce::{Scalar, Variable, expressions};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::support::symrs_error;

mod materials;

type Matrix<const N: usize> = [[Scalar; N]; N];
type Tensor4 = [[Matrix<3>; 3]; 3];
type Tensor4Rows = Vec<Vec<Vec<Vec<PyExpr>>>>;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(beltrami_michell_residual, module)?)?;
    module.add_class::<Stiffness>()?;
    module.add_class::<Compliance>()?;
    materials::register(module)
}

/// Compute the Beltrami–Michell stress-compatibility residual for a
/// homogeneous isotropic solid with zero body force.
///
/// Entry `(i, j)` is `Δσ_ij + ∂_i∂_j tr σ / (1 + ν)`. A zero tensor certifies
/// compatibility on the source domain.
#[pyfunction]
fn beltrami_michell_residual(
    stress: Matrix<3>,
    coordinates: [Variable; 3],
    poisson_ratio: Scalar,
) -> PyResult<Vec<Vec<PyExpr>>> {
    e::beltrami_michell_residual(
        &unpack_matrix(stress),
        &coordinates.map(|coordinate| coordinate.0),
        &poisson_ratio.0,
    )
    .map(matrix_rows::<3>)
    .map_err(symrs_error)
}

/// A symmetric Cartesian stiffness with Voigt pair order (xx, yy, zz, yz, xz, xy).
#[pyclass(frozen, eq, module = "symrs.continuum.elasticity")]
#[derive(Clone, PartialEq)]
struct Stiffness(e::Stiffness);

#[pymethods]
impl Stiffness {
    /// Compress a fourth-order Cartesian tensor after checking elastic symmetry.
    #[staticmethod]
    fn from_tensor(tensor: Tensor4) -> PyResult<Self> {
        let tensor = tensor.map(|a| a.map(unpack_matrix));
        e::Stiffness::from_tensor(&tensor)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn from_voigt(voigt: Matrix<6>) -> PyResult<Self> {
        e::Stiffness::from_voigt(unpack_matrix(voigt))
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn from_kelvin_mandel(kelvin: Matrix<6>) -> PyResult<Self> {
        e::Stiffness::from_kelvin_mandel(unpack_matrix(kelvin))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn voigt(&self) -> Vec<Vec<PyExpr>> {
        matrix_rows(self.0.voigt().clone())
    }

    #[getter]
    fn kelvin_mandel(&self) -> Vec<Vec<PyExpr>> {
        matrix_rows(self.0.kelvin_mandel())
    }

    #[getter]
    fn tensor(&self) -> Tensor4Rows {
        tensor_rows(self.0.tensor())
    }

    fn stress(&self, strain: Matrix<3>) -> Vec<Vec<PyExpr>> {
        matrix_rows(self.0.stress(&unpack_matrix(strain)))
    }

    fn compliance(&self) -> PyResult<Compliance> {
        self.0.compliance().map(Compliance).map_err(symrs_error)
    }

    /// Evaluate C : S minus the identity on symmetric strains.
    fn compliance_residual(&self, compliance: &Compliance) -> PyResult<Tensor4Rows> {
        self.0
            .compliance_residual(&compliance.0)
            .map(tensor_rows)
            .map_err(symrs_error)
    }

    /// Compute the Christoffel tensor; use a unit direction for physical eigenvalues.
    fn christoffel(&self, direction: [Scalar; 3]) -> Vec<Vec<PyExpr>> {
        matrix_rows(self.0.christoffel(&direction.map(|x| x.0)))
    }

    /// Return density times acceleration minus stress divergence and body force.
    fn navier_cauchy_residual(
        &self,
        displacement: [Scalar; 3],
        coordinates: [Variable; 3],
        time: Variable,
        density: Scalar,
        body_force: [Scalar; 3],
    ) -> PyResult<Vec<PyExpr>> {
        self.0
            .navier_cauchy_residual(
                &displacement.map(|x| x.0),
                &coordinates.map(|x| x.0),
                &time.0,
                &density.0,
                &body_force.map(|x| x.0),
            )
            .map(expressions)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"C_{{\mathrm{{Voigt}}}} = {}",
            bmatrix(self.0.voigt().iter().map(|row| row.iter().map(latex)))
        ))
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// The inverse stress-to-strain relation in engineering coordinates.
#[pyclass(frozen, eq, module = "symrs.continuum.elasticity")]
#[derive(Clone, PartialEq)]
struct Compliance(e::Compliance);

#[pymethods]
impl Compliance {
    #[staticmethod]
    fn from_voigt(voigt: Matrix<6>) -> PyResult<Self> {
        e::Compliance::from_voigt(unpack_matrix(voigt))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn voigt(&self) -> Vec<Vec<PyExpr>> {
        matrix_rows(self.0.voigt())
    }

    #[getter]
    fn kelvin_mandel(&self) -> Vec<Vec<PyExpr>> {
        matrix_rows(self.0.kelvin_mandel())
    }

    #[getter]
    fn tensor(&self) -> Tensor4Rows {
        tensor_rows(self.0.tensor())
    }

    fn strain(&self, stress: Matrix<3>) -> Vec<Vec<PyExpr>> {
        matrix_rows(self.0.strain(&unpack_matrix(stress)))
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"S_{{\mathrm{{Voigt}}}} = {}",
            bmatrix(self.0.voigt().iter().map(|row| row.iter().map(latex)))
        ))
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

fn unpack_matrix<const N: usize>(matrix: Matrix<N>) -> [[Expr; N]; N] {
    matrix.map(|row| row.map(|x| x.0))
}

fn matrix_rows<const N: usize>(matrix: [[Expr; N]; N]) -> Vec<Vec<PyExpr>> {
    matrix.into_iter().map(expressions).collect()
}

fn tensor_rows(tensor: e::Tensor4) -> Tensor4Rows {
    tensor
        .into_iter()
        .map(|a| a.into_iter().map(matrix_rows).collect())
        .collect()
}
