//! Exact truncated generating series, cycle indices, and coefficient transfer.
use super::groups::PyFiniteGroup;
use crate::coerce::{Scalar, Variable, expr_rational, fraction, variables};
use crate::core::{PyExpr, latex::inline_math};
use crate::display::html;
use crate::support::symrs_error;
use num_bigint::BigUint;
use num_rational::BigRational;
use pyo3::{exceptions::PyValueError, prelude::*};
use symrs::math::combinatorics::{
    Egf, OrdinaryGeneratingFunction,
    asymptotics::{self, SingularityTransfer},
    polya::{CycleIndex, PolyaLimits},
    species::{Species, SpeciesCycleIndex},
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyEgf>()?;
    module.add_class::<PyOgf>()?;
    module.add_class::<PyCycleIndex>()?;
    module.add_class::<PySpeciesCycleIndex>()?;
    module.add_class::<PySingularityTransfer>()?;
    module.add_function(wrap_pyfunction!(singularity_transfer, module)?)?;
    Ok(())
}

#[pyclass(frozen, name = "Egf", module = "symrs.algebra")]
struct PyEgf(Egf);

#[pymethods]
impl PyEgf {
    #[new]
    fn new(coefficients: Vec<Scalar>) -> PyResult<Self> {
        Egf::from_coefficients(
            coefficients
                .into_iter()
                .map(|v| expr_rational(&v.0))
                .collect::<PyResult<Vec<_>>>()?,
        )
        .map(Self)
        .map_err(symrs_error)
    }
    #[getter]
    fn order(&self) -> usize {
        self.0.order()
    }
    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.coefficients())
    }
    fn multiply(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.multiply(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }
    fn compose(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.compose(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }
    fn exp(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.exp()).map(Self).map_err(symrs_error)
    }
    fn log(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.log()).map(Self).map_err(symrs_error)
    }
    fn revert(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.revert()).map(Self).map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\sum_j a_j z^j/j!+O(z^{{{}}})",
            self.0.order() + 1
        ))
    }
}

#[pyclass(frozen, name = "Ogf", module = "symrs.algebra")]
struct PyOgf(OrdinaryGeneratingFunction);

#[pymethods]
impl PyOgf {
    #[new]
    fn new(coefficients: Vec<Scalar>) -> PyResult<Self> {
        OrdinaryGeneratingFunction::from_coefficients(
            coefficients
                .into_iter()
                .map(|v| expr_rational(&v.0))
                .collect::<PyResult<Vec<_>>>()?,
        )
        .map(Self)
        .map_err(symrs_error)
    }
    #[getter]
    fn order(&self) -> usize {
        self.0.order()
    }
    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.coefficients())
    }
    fn add(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.add(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }
    fn multiply(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.multiply(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }
    fn inverse(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.inverse())
            .map(Self)
            .map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(r"\sum_j a_j z^j+O(z^{{{}}})", self.0.order() + 1))
    }
}

#[pyclass(frozen, name = "CycleIndex", module = "symrs.algebra")]
struct PyCycleIndex(CycleIndex);

#[pymethods]
impl PyCycleIndex {
    #[staticmethod]
    fn from_group(py: Python<'_>, group: &PyFiniteGroup) -> PyResult<Self> {
        py.detach(|| group.cycle_index()).map(Self)
    }
    fn count_colorings(&self, py: Python<'_>, colors: usize) -> BigUint {
        py.detach(|| self.0.count_colorings(colors))
    }
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<CycleTerm>> {
        self.0
            .terms()
            .map(|(cycles, coefficient)| Ok((cycles.to_vec(), fraction(py, &coefficient)?)))
            .collect()
    }
    fn inventory(&self, py: Python<'_>, colors: Vec<Variable>) -> PyResult<PyExpr> {
        py.detach(|| self.0.inventory(&variables(colors), PolyaLimits::default()))
            .map(|p| PyExpr::from_expr(p.to_expr()))
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Pólya cycle index",
            "Cycle types of a permutation action",
            &[
                ("Degree", self.0.degree().to_string()),
                ("Cycle types", self.0.terms().len().to_string()),
            ],
        )
    }
}

#[pyclass(frozen, name = "SpeciesCycleIndex", module = "symrs.algebra")]
struct PySpeciesCycleIndex(SpeciesCycleIndex);

#[pymethods]
impl PySpeciesCycleIndex {
    #[staticmethod]
    fn primitive(py: Python<'_>, name: &str, order: usize) -> PyResult<Self> {
        let species = match name {
            "zero" => Species::Zero,
            "one" => Species::One,
            "atom" => Species::X,
            "set" => Species::E,
            "nonempty_set" => Species::EPlus,
            "cycle" => Species::Cyc,
            "list" => Species::L,
            _ => return Err(PyValueError::new_err("unknown primitive species")),
        };
        py.detach(|| species.cycle_index(order))
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn sets_of_size(py: Python<'_>, size: usize, order: usize) -> PyResult<Self> {
        py.detach(|| Species::Ek(size).cycle_index(order))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn order(&self) -> usize {
        self.0.order()
    }
    fn plus(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.plus(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }
    fn times(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.times(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }
    fn compose(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.compose(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }
    fn cartesian(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.cartesian(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }
    fn point(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.point()).map(Self).map_err(symrs_error)
    }
    fn derivative(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.derivative())
            .map(Self)
            .map_err(symrs_error)
    }
    fn egf(&self, py: Python<'_>) -> PyResult<PyEgf> {
        py.detach(|| self.0.egf()).map(PyEgf).map_err(symrs_error)
    }
    fn ogf(&self, py: Python<'_>) -> PyResult<PyOgf> {
        py.detach(|| self.0.ogf()).map(PyOgf).map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Species cycle index",
            "Truncated labeled and unlabeled counting",
            &[("Order", self.0.order().to_string())],
        )
    }
}

#[pyclass(frozen, name = "SingularityTransfer", module = "symrs.algebra")]
struct PySingularityTransfer(SingularityTransfer);

#[pymethods]
impl PySingularityTransfer {
    fn coefficient_weights(
        &self,
        py: Python<'_>,
        power: usize,
        logarithm: usize,
        alpha: Scalar,
        beta: Scalar,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let (alpha, beta) = (expr_rational(&alpha.0)?, expr_rational(&beta.0)?);
        let values = py
            .detach(|| self.0.coefficient_weights(power, logarithm, &alpha, &beta))
            .map_err(symrs_error)?;
        fractions(py, &values)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Singularity transfer",
            "Power–logarithm coefficient asymptotics",
            &[
                ("Power terms", self.0.power_polynomials().len().to_string()),
                (
                    "Logarithmic terms",
                    self.0.logarithmic_polynomials().len().to_string(),
                ),
            ],
        )
    }
}

#[pyfunction]
fn singularity_transfer(
    py: Python<'_>,
    power_order: usize,
    logarithmic_order: usize,
) -> PyResult<PySingularityTransfer> {
    py.detach(|| asymptotics::singularity_transfer(power_order, logarithmic_order))
        .map(PySingularityTransfer)
        .map_err(symrs_error)
}

type CycleTerm = (Vec<usize>, Py<PyAny>);

fn fractions(py: Python<'_>, values: &[BigRational]) -> PyResult<Vec<Py<PyAny>>> {
    values.iter().map(|q| fraction(py, q)).collect()
}
