//! Modular form spaces and exact truncated q-expansions.

use pyo3::prelude::*;
use symrs_ant::modular::{
    Gamma0, ModularLimits, QExpansion, delta as delta_series, eisenstein_series as eisenstein,
};

use super::polynomial_latex;
use crate::coerce::{StrictRational, fraction, fractions};
use crate::display::html;
use crate::support::PyErrorMapping;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyModularFormSpace>()?;
    module.add_class::<PyQExpansion>()?;
    module.add_function(wrap_pyfunction!(eisenstein_series, module)?)?;
    module.add_function(wrap_pyfunction!(delta, module)?)
}

/// The normalized level-one Eisenstein series E_k.
#[pyfunction]
fn eisenstein_series(py: Python<'_>, weight: u32, precision: usize) -> PyResult<PyQExpansion> {
    py.detach(|| eisenstein(weight, precision, ModularLimits::default()).map(PyQExpansion))
        .map_err(PyErrorMapping::into_py_err)
}

/// The weight-12 modular discriminant Δ.
#[pyfunction]
fn delta(py: Python<'_>, precision: usize) -> PyResult<PyQExpansion> {
    py.detach(|| delta_series(precision, ModularLimits::default()).map(PyQExpansion))
        .map_err(PyErrorMapping::into_py_err)
}

/// Space of modular or cusp forms for Γ₀(N) with trivial character.
#[pyclass(name = "ModularFormSpace", module = "symrs.ant", frozen)]
struct PyModularFormSpace {
    group: Gamma0,
    #[pyo3(get)]
    weight: u32,
    #[pyo3(get)]
    cusp: bool,
    #[pyo3(get)]
    dimension: usize,
}

#[pymethods]
impl PyModularFormSpace {
    #[new]
    #[pyo3(signature = (weight, level = 1, *, cusp = false))]
    fn new(py: Python<'_>, weight: u32, level: u64, cusp: bool) -> PyResult<Self> {
        let limits = ModularLimits::default();
        py.detach(|| {
            let group = Gamma0::new(level, limits)?;
            let dimension = if cusp {
                group.cusp_dimension(weight, limits)?
            } else {
                group.modular_dimension(weight, limits)?
            };
            Ok::<_, symrs_ant::AntError>(Self {
                group,
                weight,
                cusp,
                dimension,
            })
        })
        .map_err(PyErrorMapping::into_py_err)
    }

    #[getter]
    fn level(&self) -> u64 {
        self.group.level()
    }

    fn sturm_bound(&self) -> PyResult<usize> {
        self.group
            .sturm_bound(self.weight, ModularLimits::default())
            .map_err(PyErrorMapping::into_py_err)
    }

    fn cusp_basis(&self, py: Python<'_>, precision: usize) -> PyResult<Vec<PyQExpansion>> {
        let basis = py
            .detach(|| {
                self.group
                    .cusp_basis(self.weight, precision, ModularLimits::default())
            })
            .map_err(PyErrorMapping::into_py_err)?;
        Ok(basis.into_iter().map(PyQExpansion).collect())
    }

    fn hecke(&self, py: Python<'_>, index: u64, form: &PyQExpansion) -> PyResult<PyQExpansion> {
        py.detach(|| {
            self.group
                .hecke(self.weight, index, &form.0, ModularLimits::default())
                .map(PyQExpansion)
        })
        .map_err(PyErrorMapping::into_py_err)
    }

    fn _repr_html_(&self) -> String {
        let title = if self.cusp {
            "Cusp forms"
        } else {
            "Modular forms"
        };
        html::card(
            title,
            &format!("Γ₀({})", self.level()),
            &[
                ("Weight", self.weight.to_string()),
                ("Dimension", self.dimension.to_string()),
            ],
        )
    }
}

/// A power series known through the coefficient of q^(precision-1).
#[derive(PartialEq)]
#[pyclass(name = "QExpansion", module = "symrs.ant", frozen, eq)]
struct PyQExpansion(QExpansion);

#[pymethods]
impl PyQExpansion {
    #[new]
    fn new(coefficients: Vec<StrictRational>) -> PyResult<Self> {
        QExpansion::from_coefficients(
            coefficients.into_iter().map(|v| v.0).collect(),
            ModularLimits::default(),
        )
        .map(Self)
        .map_err(PyErrorMapping::into_py_err)
    }

    #[getter]
    fn precision(&self) -> usize {
        self.0.precision()
    }

    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.coefficients().iter())
    }

    fn coefficient(&self, py: Python<'_>, degree: usize) -> PyResult<Option<Py<PyAny>>> {
        self.0
            .coefficient(degree)
            .map(|v| fraction(py, v))
            .transpose()
    }

    fn truncate(&self, precision: usize) -> PyResult<Self> {
        self.0
            .truncate(precision)
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    fn __add__(&self, py: Python<'_>, other: &Self) -> Self {
        py.detach(|| Self(self.0.add(&other.0)))
    }

    fn __mul__(&self, py: Python<'_>, other: &Self) -> Self {
        py.detach(|| Self(self.0.mul(&other.0)))
    }

    fn scale(&self, py: Python<'_>, scalar: StrictRational) -> Self {
        py.detach(|| Self(self.0.scale(&scalar.0)))
    }

    fn _repr_latex_(&self) -> String {
        let shown = self.precision().min(12);
        format!(
            "${}+O(q^{{{shown}}})$",
            polynomial_latex(&self.0.coefficients()[..shown], "q")
        )
    }
}
