//! Gaussian covariance matrices and symplectic gates.

use pyo3::prelude::*;
use symrs::math::PredicateDecision;
use symrs_amo_optics::qoptics::gaussian::{
    self, Covariance as NativeCovariance, SymplecticTransform as NativeGate,
    WilliamsonSpectrum as NativeSpectrum,
};

use crate::coerce::{Rows, Scalar, guarded_matrix_rows, matrix, wrap_exprs};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, matrix_latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Covariance>()?;
    module.add_class::<SymplecticTransform>()?;
    module.add_class::<WilliamsonSpectrum>()?;
    module.add_function(wrap_pyfunction!(symplectic_form, module)?)?;
    module.add_function(wrap_pyfunction!(phase_shift, module)?)?;
    module.add_function(wrap_pyfunction!(beam_splitter, module)?)?;
    module.add_function(wrap_pyfunction!(single_mode_squeezing, module)?)?;
    module.add_function(wrap_pyfunction!(two_mode_squeezing, module)?)?;
    module.add_function(wrap_pyfunction!(tmsv_log_negativity, module)?)?;
    Ok(())
}

/// A symmetric covariance in the interleaved order (q₀, p₀, q₁, p₁, …).
#[pyclass(frozen, module = "symrs.amo_optics.qoptics")]
struct Covariance(NativeCovariance);

#[pymethods]
impl Covariance {
    #[new]
    fn new(rows: Vec<Vec<Scalar>>) -> PyResult<Self> {
        NativeCovariance::new(matrix(rows)?)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn vacuum(modes: usize) -> PyResult<Self> {
        NativeCovariance::vacuum(modes)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn matrix(&self) -> PyResult<Rows> {
        guarded_matrix_rows(self.0.matrix())
    }

    #[getter]
    fn modes(&self) -> usize {
        self.0.modes()
    }

    fn transformed(&self, py: Python<'_>, gate: &SymplecticTransform) -> PyResult<Self> {
        py.detach(|| self.0.transformed(&gate.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn williamson_spectrum(&self, py: Python<'_>) -> PyResult<WilliamsonSpectrum> {
        py.detach(|| self.0.williamson_spectrum())
            .map(WilliamsonSpectrum)
            .map_err(symrs_error)
    }

    /// True or False if decidable, or None for an undecided symbolic covariance.
    fn uncertainty(&self, py: Python<'_>) -> PyResult<Option<bool>> {
        let result = py.detach(|| self.0.uncertainty()).map_err(symrs_error)?;
        Ok(match result {
            PredicateDecision::True => Some(true),
            PredicateDecision::False => Some(false),
            PredicateDecision::Unknown => None,
        })
    }

    fn purity(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.purity())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(r"V = {}", matrix_latex(self.0.matrix())))
    }

    fn __repr__(&self) -> String {
        format!("Covariance(modes={})", self.0.modes())
    }
}

/// A real symplectic gate represented in interleaved quadrature order.
#[pyclass(frozen, module = "symrs.amo_optics.qoptics")]
struct SymplecticTransform(NativeGate);

#[pymethods]
impl SymplecticTransform {
    #[getter]
    fn modes(&self) -> usize {
        self.0.modes()
    }

    #[getter]
    fn matrix(&self) -> PyResult<Rows> {
        guarded_matrix_rows(self.0.matrix())
    }

    fn embed(&self, py: Python<'_>, modes: usize, targets: Vec<usize>) -> PyResult<Self> {
        py.detach(|| self.0.embed(modes, &targets))
            .map(Self)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(r"S = {}", matrix_latex(self.0.matrix())))
    }

    fn __repr__(&self) -> String {
        format!("SymplecticTransform(modes={})", self.0.modes())
    }
}

/// Exact positive symplectic eigenvalues or a polynomial in their squares.
#[pyclass(frozen, module = "symrs.amo_optics.qoptics")]
struct WilliamsonSpectrum(NativeSpectrum);

#[pymethods]
impl WilliamsonSpectrum {
    #[getter]
    fn eigenvalues(&self) -> Option<Vec<PyExpr>> {
        match &self.0 {
            NativeSpectrum::Explicit(values) => Some(wrap_exprs(values.iter().cloned())),
            NativeSpectrum::SquaredPolynomial(_) => None,
        }
    }

    /// Descending coefficients of the monic polynomial in the squared eigenvalues.
    #[getter]
    fn squared_polynomial(&self) -> Option<Vec<PyExpr>> {
        match &self.0 {
            NativeSpectrum::Explicit(_) => None,
            NativeSpectrum::SquaredPolynomial(values) => Some(wrap_exprs(values.iter().cloned())),
        }
    }

    fn _repr_latex_(&self) -> String {
        let body = match &self.0 {
            NativeSpectrum::Explicit(values) => format!(
                r"\left(\nu_j\right)_j=\left({}\right)",
                values.iter().map(latex).collect::<Vec<_>>().join(", ")
            ),
            NativeSpectrum::SquaredPolynomial(coefficients) => format!(
                r"(c_{{{}}},\ldots,c_0)=\left({}\right),\quad P(\nu^2)=0",
                coefficients.len() - 1,
                coefficients
                    .iter()
                    .map(latex)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        };
        inline_math(&body)
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            NativeSpectrum::Explicit(values) => {
                format!("WilliamsonSpectrum(eigenvalues={})", values.len())
            }
            NativeSpectrum::SquaredPolynomial(values) => {
                format!("WilliamsonSpectrum(polynomial_degree={})", values.len() - 1)
            }
        }
    }
}

/// Canonical alternating form in interleaved quadrature order.
#[pyfunction]
fn symplectic_form(modes: usize) -> PyResult<Rows> {
    guarded_matrix_rows(&gaussian::symplectic_form(modes).map_err(symrs_error)?)
}

#[pyfunction]
fn phase_shift(angle: Scalar) -> PyResult<SymplecticTransform> {
    gaussian::phase_shift(&angle.0)
        .map(SymplecticTransform)
        .map_err(symrs_error)
}

#[pyfunction]
fn beam_splitter(angle: Scalar) -> PyResult<SymplecticTransform> {
    gaussian::beam_splitter(&angle.0)
        .map(SymplecticTransform)
        .map_err(symrs_error)
}

#[pyfunction]
fn single_mode_squeezing(r: Scalar) -> PyResult<SymplecticTransform> {
    gaussian::single_mode_squeezing(&r.0)
        .map(SymplecticTransform)
        .map_err(symrs_error)
}

#[pyfunction]
fn two_mode_squeezing(r: Scalar) -> PyResult<SymplecticTransform> {
    gaussian::two_mode_squeezing(&r.0)
        .map(SymplecticTransform)
        .map_err(symrs_error)
}

/// Natural-log negativity of a two-mode squeezed vacuum.
#[pyfunction]
fn tmsv_log_negativity(r: Scalar) -> PyResult<PyExpr> {
    gaussian::tmsv_log_negativity(&r.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}
