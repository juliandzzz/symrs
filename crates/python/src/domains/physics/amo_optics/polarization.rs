//! Jones fields, Mueller matrices, and exact Stokes certificates.

use pyo3::prelude::*;
use symrs_amo_optics::optics::polarization as pol;

use crate::coerce::{Rows, Scalar, wrap_exprs};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::display::html::card;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ComplexExpr>()?;
    module.add_class::<JonesMatrix>()?;
    module.add_class::<MuellerMatrix>()?;
    module.add_class::<StokesVector>()?;
    module.add_class::<PurePolarizationCertificate>()?;
    Ok(())
}

/// Exact symbolic complex number with separately represented real and imaginary parts.
#[pyclass(frozen, from_py_object, module = "symrs.amo_optics.optics")]
#[derive(Clone)]
struct ComplexExpr(pol::ComplexExpr);

#[pymethods]
impl ComplexExpr {
    #[new]
    fn new(real: Scalar, imaginary: Scalar) -> Self {
        Self(pol::ComplexExpr::new(real.0, imaginary.0))
    }

    #[staticmethod]
    fn from_real(real: Scalar) -> Self {
        Self(pol::ComplexExpr::from_real(real.0))
    }

    #[getter]
    fn real(&self) -> PyExpr {
        PyExpr::from_expr(self.0.parts().0.clone())
    }

    #[getter]
    fn imaginary(&self) -> PyExpr {
        PyExpr::from_expr(self.0.parts().1.clone())
    }

    fn _repr_latex_(&self) -> String {
        let (real, imaginary) = self.0.parts();
        inline_math(&super::complex_latex(real, imaginary))
    }

    fn __repr__(&self) -> String {
        let (real, imaginary) = self.0.parts();
        format!("ComplexExpr(real={real}, imaginary={imaginary})")
    }
}

/// Row-major Jones matrix acting on transverse electric-field components.
#[pyclass(frozen, module = "symrs.amo_optics.optics")]
struct JonesMatrix(pol::JonesMatrix);

#[pymethods]
impl JonesMatrix {
    #[new]
    fn new(entries: [[ComplexExpr; 2]; 2]) -> Self {
        Self(pol::JonesMatrix::new(entries.map(native_field)))
    }

    #[staticmethod]
    fn waveplate(angle: Scalar, retardance: Scalar) -> Self {
        Self(pol::JonesMatrix::waveplate(&angle.0, &retardance.0))
    }

    #[staticmethod]
    fn linear_polarizer(angle: Scalar) -> Self {
        Self(pol::JonesMatrix::linear_polarizer(&angle.0))
    }

    #[staticmethod]
    fn rotator(angle: Scalar) -> Self {
        Self(pol::JonesMatrix::rotator(&angle.0))
    }

    #[getter]
    fn entries(&self) -> Vec<Vec<ComplexExpr>> {
        self.0
            .entries()
            .iter()
            .map(|row| row.iter().cloned().map(ComplexExpr).collect())
            .collect()
    }

    /// Compose two elements: apply this matrix first, then next.
    fn then(&self, next: &Self) -> Self {
        Self(self.0.then(&next.0))
    }

    fn apply(&self, field: [ComplexExpr; 2]) -> (ComplexExpr, ComplexExpr) {
        python_field(self.0.apply(&native_field(field)))
    }

    fn to_mueller(&self) -> MuellerMatrix {
        MuellerMatrix(self.0.to_mueller())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"J = {}",
            bmatrix(self.0.entries().iter().map(|row| row.iter().map(|cell| {
                let (real, imag) = cell.parts();
                super::complex_latex(real, imag)
            })))
        ))
    }

    fn __repr__(&self) -> &'static str {
        "JonesMatrix()"
    }
}

/// A row-major Mueller matrix acting on Stokes vectors (I, Q, U, V).
#[pyclass(frozen, module = "symrs.amo_optics.optics")]
struct MuellerMatrix(pol::MuellerMatrix);

#[pymethods]
impl MuellerMatrix {
    #[getter]
    fn entries(&self) -> Rows {
        self.0
            .entries()
            .iter()
            .map(|row| wrap_exprs(row.iter().cloned()))
            .collect()
    }

    fn apply(&self, stokes: &StokesVector) -> StokesVector {
        StokesVector(self.0.apply(&stokes.0))
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"M = {}",
            bmatrix(self.0.entries().iter().map(|row| row.iter().map(latex)))
        ))
    }

    fn __repr__(&self) -> &'static str {
        "MuellerMatrix()"
    }
}

/// Stokes vector (I, Q, U, V), with V = 2 Im(conj(E_x) E_y).
#[pyclass(frozen, module = "symrs.amo_optics.optics")]
struct StokesVector(pol::StokesVector);

#[pymethods]
impl StokesVector {
    #[new]
    fn new(components: [Scalar; 4]) -> Self {
        Self(pol::StokesVector::new(components.map(|value| value.0)))
    }

    #[getter]
    fn components(&self) -> (PyExpr, PyExpr, PyExpr, PyExpr) {
        let [i, q, u, v] = self.0.components();
        (
            PyExpr::from_expr(i.clone()),
            PyExpr::from_expr(q.clone()),
            PyExpr::from_expr(u.clone()),
            PyExpr::from_expr(v.clone()),
        )
    }

    fn _repr_latex_(&self) -> String {
        let [i, q, u, v] = self.0.components();
        inline_math(&format!(
            r"(I, Q, U, V) = \left({}, {}, {}, {}\right)",
            latex(i),
            latex(q),
            latex(u),
            latex(v)
        ))
    }

    fn __repr__(&self) -> String {
        let [i, q, u, v] = self.0.components();
        format!("StokesVector(({i}, {q}, {u}, {v}))")
    }
}

/// A Jones field witnessing a pure Stokes vector.
#[pyclass(frozen, module = "symrs.amo_optics.optics")]
struct PurePolarizationCertificate(pol::PurePolarizationCertificate);

#[pymethods]
impl PurePolarizationCertificate {
    #[new]
    fn new(field: [ComplexExpr; 2]) -> Self {
        Self(pol::PurePolarizationCertificate::new(native_field(field)))
    }

    #[getter]
    fn field(&self) -> (ComplexExpr, ComplexExpr) {
        python_field(self.0.field().clone())
    }

    fn stokes(&self) -> StokesVector {
        StokesVector(self.0.stokes())
    }

    fn verify_stokes(&self, py: Python<'_>, candidate: &StokesVector) -> PyResult<bool> {
        py.detach(|| self.0.verify_stokes(&candidate.0))
            .map_err(symrs_error)
    }

    fn degree_of_polarization(&self) -> PyResult<PyExpr> {
        self.0
            .degree_of_polarization()
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let stokes = self.0.stokes();
        let [i, q, u, v] = stokes.components();
        card(
            "Pure polarization certificate",
            "Rank-one coherency wherever the intensity is nonzero",
            &[
                ("Intensity", i.to_string()),
                ("Q", q.to_string()),
                ("U", u.to_string()),
                ("V", v.to_string()),
            ],
        )
    }

    fn __repr__(&self) -> &'static str {
        "PurePolarizationCertificate()"
    }
}

fn native_field(field: [ComplexExpr; 2]) -> [pol::ComplexExpr; 2] {
    field.map(|value| value.0)
}

fn python_field([x, y]: [pol::ComplexExpr; 2]) -> (ComplexExpr, ComplexExpr) {
    (ComplexExpr(x), ComplexExpr(y))
}
