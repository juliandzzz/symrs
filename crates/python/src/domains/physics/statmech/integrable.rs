//! Rational vertex operators and exact Ising thermodynamics.

use pyo3::prelude::*;
use symrs_algebra::RationalFunctionMatrix;
use symrs_statmech::integrable::{ising, vertex, yang_baxter};

use super::{bethe, field_rows, fractions, from_field, to_field};
use crate::coerce::{Rows, Scalar, fraction, rational};
use crate::core::PyExpr;
use crate::display::html::card;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<VertexModel>()?;
    module.add_class::<YangBaxterDefect>()?;
    module.add_function(wrap_pyfunction!(verify_yang_baxter, module)?)?;
    module.add_function(wrap_pyfunction!(high_temperature_series, module)?)?;
    module.add_function(wrap_pyfunction!(low_temperature_series, module)?)?;
    module.add_function(wrap_pyfunction!(kramers_wannier_dual_weight, module)?)?;
    module.add_function(wrap_pyfunction!(critical_coupling, module)?)?;
    module.add_function(wrap_pyfunction!(spontaneous_magnetization, module)?)?;
    bethe::register(module)
}

/// Homogeneous six-vertex families (isotropic and anisotropic).
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    module = "symrs.statmech.integrable"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum VertexModel {
    Xxx,
    Xxz,
}

#[pymethods]
impl VertexModel {
    /// Two-spin R matrix in lexicographic spin order.
    fn r_matrix(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| field_rows(&self.native().r_matrix().map_err(symrs_error)?))
    }

    fn verify_yang_baxter(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.native().verify_yang_baxter().map_err(symrs_error))
    }

    /// Periodic transfer matrix from tracing over the auxiliary spin.
    fn transfer_matrix(&self, py: Python<'_>, sites: usize) -> PyResult<Rows> {
        py.detach(|| field_rows(&self.native().transfer_matrix(sites).map_err(symrs_error)?))
    }

    fn verify_transfer_commutation(&self, py: Python<'_>, sites: usize) -> PyResult<bool> {
        py.detach(|| {
            self.native()
                .verify_transfer_commutation(sites)
                .map_err(symrs_error)
        })
    }

    fn logarithmic_derivative(&self, py: Python<'_>, sites: usize) -> PyResult<Rows> {
        py.detach(|| {
            field_rows(
                &self
                    .native()
                    .logarithmic_derivative(sites)
                    .map_err(symrs_error)?,
            )
        })
    }

    /// Unit-exchange periodic Hamiltonian with zero all-up energy.
    fn hamiltonian(&self, py: Python<'_>, sites: usize) -> PyResult<Rows> {
        py.detach(|| field_rows(&self.native().hamiltonian(sites).map_err(symrs_error)?))
    }

    fn _repr_html_(&self) -> String {
        let (family, symmetry) = match self {
            Self::Xxx => ("XXX", "Isotropic"),
            Self::Xxz => ("XXZ", "Anisotropic"),
        };
        card(
            "Homogeneous six-vertex model",
            "Two-spin transfer model",
            &[
                ("Family", family.to_owned()),
                ("Exchange", symmetry.to_owned()),
            ],
        )
    }
}

/// First failing input/output basis pair in the rational Yang–Baxter equation.
#[pyclass(frozen, module = "symrs.statmech.integrable")]
struct YangBaxterDefect(yang_baxter::YangBaxterDefect);

#[pymethods]
impl YangBaxterDefect {
    #[getter]
    fn input(&self) -> (usize, usize, usize) {
        let [a, b, c] = self.0.input;
        (a, b, c)
    }

    #[getter]
    fn output(&self) -> (usize, usize, usize) {
        let [a, b, c] = self.0.output;
        (a, b, c)
    }

    #[getter]
    fn residual(&self) -> PyResult<PyExpr> {
        from_field(&self.0.residual)
    }

    fn _repr_html_(&self) -> String {
        card(
            "Yang–Baxter defect",
            "Nonvanishing component",
            &[
                (
                    "Input",
                    format!(
                        "({a}, {b}, {c})",
                        a = self.0.input[0],
                        b = self.0.input[1],
                        c = self.0.input[2]
                    ),
                ),
                (
                    "Output",
                    format!(
                        "({a}, {b}, {c})",
                        a = self.0.output[0],
                        b = self.0.output[1],
                        c = self.0.output[2]
                    ),
                ),
                ("Residual", self.0.residual.to_string()),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "YangBaxterDefect(input={:?}, output={:?})",
            self.input(),
            self.output()
        )
    }
}

/// Compare three two-site rational operators at their supplied spectral arguments.
/// Returns None on equality in the rational-function field (away from poles).
/// The operators need not preserve magnetization and may have eight-vertex weights.
#[pyfunction]
fn verify_yang_baxter(
    py: Python<'_>,
    difference: Vec<Vec<Scalar>>,
    first: Vec<Vec<Scalar>>,
    second: Vec<Vec<Scalar>>,
) -> PyResult<Option<YangBaxterDefect>> {
    py.detach(|| {
        yang_baxter::verify_yang_baxter(
            &rational_matrix(difference)?,
            &rational_matrix(first)?,
            &rational_matrix(second)?,
        )
        .map(|defect| defect.map(YangBaxterDefect))
        .map_err(symrs_error)
    })
}

/// Coefficients through order of -βf - log(2), in tanh(βJ).
#[pyfunction]
fn high_temperature_series(py: Python<'_>, order: usize) -> PyResult<Vec<Py<PyAny>>> {
    let coefficients = py
        .detach(|| ising::high_temperature_series(order))
        .map_err(symrs_error)?;
    fractions(py, &coefficients)
}

/// Coefficients through order of -βf - 2βJ, in exp(-2βJ).
#[pyfunction]
fn low_temperature_series(py: Python<'_>, order: usize) -> PyResult<Vec<Py<PyAny>>> {
    let coefficients = py
        .detach(|| ising::low_temperature_series(order))
        .map_err(symrs_error)?;
    fractions(py, &coefficients)
}

#[pyfunction]
fn kramers_wannier_dual_weight(py: Python<'_>, weight: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    fraction(
        py,
        &ising::kramers_wannier_dual_weight(&rational(weight)?).map_err(symrs_error)?,
    )
}

#[pyfunction]
fn critical_coupling() -> PyExpr {
    PyExpr::from_expr(ising::critical_coupling())
}

/// Yang magnetization for a nonnegative exact real coupling s = sinh(2K).
/// Returns zero for s <= 1 and the positive eighth root of 1 - s**(-4) otherwise.
#[pyfunction]
fn spontaneous_magnetization(py: Python<'_>, sinh_2k: Scalar) -> PyResult<PyExpr> {
    py.detach(|| {
        ising::spontaneous_magnetization_exact(&sinh_2k.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    })
}

impl VertexModel {
    fn native(self) -> vertex::VertexModel {
        match self {
            Self::Xxx => vertex::VertexModel::Xxx,
            Self::Xxz => vertex::VertexModel::Xxz,
        }
    }
}

fn rational_matrix(rows: Vec<Vec<Scalar>>) -> PyResult<RationalFunctionMatrix> {
    let rows = rows
        .into_iter()
        .map(|row| row.into_iter().map(|value| to_field(&value.0)).collect())
        .collect::<PyResult<_>>()?;
    RationalFunctionMatrix::from_rows(rows).map_err(symrs_error)
}
