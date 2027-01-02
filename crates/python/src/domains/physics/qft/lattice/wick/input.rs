//! Exact scalar coefficients and typed field/tensor inputs.

use pyo3::{
    IntoPyObjectExt,
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyInt, PyString},
};
use symrs_qft::lattice::wick::{
    IndexSpace, WickField, WickIndex, WickMonomial, WickOperator, WickTensor,
};

use crate::support::symrs_error;
use crate::{core::expr::PyExpr, display::html};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyWickIndex>()?;
    module.add_class::<PyWickField>()?;
    module.add_class::<PyWickTensor>()?;
    module.add_class::<PyWickOperator>()
}

/// A fixed, free, or summed spin/color index; use the corresponding static constructor.
#[pyclass(frozen, name = "WickIndex", module = "symrs.qft.lattice", eq)]
#[derive(PartialEq)]
struct PyWickIndex(WickIndex);

#[pymethods]
impl PyWickIndex {
    /// Return a WickIndex for a zero-based component.
    #[staticmethod]
    fn fixed(value: u32) -> Self {
        Self(WickIndex::Fixed(value))
    }

    /// Return a WickIndex for an external index, which is not summed.
    #[staticmethod]
    fn free(name: &str) -> PyResult<Self> {
        checked_index(WickIndex::free(name))
    }

    /// Return a WickIndex summed locally by spin/color space and monomial side.
    #[staticmethod]
    fn dummy(name: &str) -> PyResult<Self> {
        checked_index(WickIndex::dummy(name))
    }

    /// Return the string "fixed", "free", or "dummy".
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0 {
            WickIndex::Fixed(_) => "fixed",
            WickIndex::Free(_) => "free",
            WickIndex::Dummy(_) => "dummy",
        }
    }

    /// Return the component as an int or the index label as a str.
    #[getter]
    fn value(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.0 {
            WickIndex::Fixed(n) => n.into_py_any(py),
            WickIndex::Free(name) | WickIndex::Dummy(name) => name.as_ref().into_py_any(py),
        }
    }

    fn _repr_html_(&self) -> String {
        html::card("Wick index", self.kind(), &[("Value", index_text(&self.0))])
    }
}

/// One quark or antiquark with flavor, site, spin/color indices, and a hadron vertex label.
#[pyclass(frozen, name = "WickField", module = "symrs.qft.lattice", eq)]
#[derive(PartialEq)]
pub(in super::super) struct PyWickField(pub(in super::super) WickField);

#[pymethods]
impl PyWickField {
    #[new]
    #[pyo3(signature = (flavor, site, spin, color, *, barred=false, vertex="0"))]
    fn new(
        flavor: &str,
        site: &str,
        spin: &Bound<'_, PyAny>,
        color: &Bound<'_, PyAny>,
        barred: bool,
        vertex: &str,
    ) -> PyResult<Self> {
        WickField::new(flavor, site, index(spin)?, index(color)?, barred, vertex)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return the exact flavor label (str).
    #[getter]
    fn flavor(&self) -> &str {
        self.0.flavor()
    }
    /// Return the symbolic space-time site label (str).
    #[getter]
    fn site(&self) -> &str {
        self.0.site()
    }
    /// Return the spin WickIndex.
    #[getter]
    fn spin(&self) -> PyWickIndex {
        PyWickIndex(self.0.spin().clone())
    }
    /// Return the color WickIndex.
    #[getter]
    fn color(&self) -> PyWickIndex {
        PyWickIndex(self.0.color().clone())
    }
    /// Return True for a barred (antiquark) field.
    #[getter]
    fn barred(&self) -> bool {
        self.0.barred()
    }
    /// Return the hadron vertex label (str).
    #[getter]
    fn vertex(&self) -> &str {
        self.0.vertex()
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Wick field",
            if self.barred() { "Antiquark" } else { "Quark" },
            &[
                ("Flavor", self.flavor().into()),
                ("Site", self.site().into()),
                ("Vertex", self.vertex().into()),
                ("Spin", index_text(self.0.spin())),
                ("Color", index_text(self.0.color())),
            ],
        )
    }
}

/// A commuting spin/color Kronecker delta, color epsilon, or symbolic spin matrix.
#[pyclass(frozen, name = "WickTensor", module = "symrs.qft.lattice", eq)]
#[derive(PartialEq)]
struct PyWickTensor(WickTensor);

#[pymethods]
impl PyWickTensor {
    /// Return a WickTensor for a Kronecker delta in the requested index space.
    #[staticmethod]
    #[pyo3(signature = (left, right, *, space="color"))]
    fn delta(left: &Bound<'_, PyAny>, right: &Bound<'_, PyAny>, space: &str) -> PyResult<Self> {
        let space = match space {
            "spin" => IndexSpace::Spin,
            "color" => IndexSpace::Color,
            _ => return Err(PyValueError::new_err("space must be 'spin' or 'color'")),
        };
        Ok(Self(WickTensor::Delta(
            space,
            [index(left)?, index(right)?],
        )))
    }

    /// Return a WickTensor for color epsilon, with epsilon(0, 1, 2) = +1.
    #[staticmethod]
    fn epsilon(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>, c: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::checked(WickTensor::Epsilon([index(a)?, index(b)?, index(c)?]))
    }

    /// Return a WickTensor for an unevaluated spin matrix entry (ordered row, column).
    #[staticmethod]
    fn spin_matrix(name: &str, row: &Bound<'_, PyAny>, col: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::checked(WickTensor::SpinMatrix(
            name.into(),
            [index(row)?, index(col)?],
        ))
    }

    /// Return the string "delta", "epsilon", or "spin_matrix".
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0 {
            WickTensor::Delta(..) => "delta",
            WickTensor::Epsilon(_) => "epsilon",
            WickTensor::SpinMatrix(..) => "spin_matrix",
        }
    }

    /// Return the string "spin" or "color".
    #[getter]
    fn space(&self) -> &'static str {
        match self.0 {
            WickTensor::Delta(IndexSpace::Spin, _) | WickTensor::SpinMatrix(..) => "spin",
            _ => "color",
        }
    }

    /// Return the symbolic spin matrix label, or None for delta/epsilon.
    #[getter]
    fn name(&self) -> Option<&str> {
        match &self.0 {
            WickTensor::SpinMatrix(name, _) => Some(name),
            _ => None,
        }
    }

    /// Return the ordered list of WickIndex slots.
    #[getter]
    fn indices(&self) -> Vec<PyWickIndex> {
        self.index_slice()
            .iter()
            .cloned()
            .map(PyWickIndex)
            .collect()
    }

    fn _repr_html_(&self) -> String {
        let indices = self
            .index_slice()
            .iter()
            .map(index_text)
            .collect::<Vec<_>>()
            .join(", ");
        html::card(
            "Wick tensor",
            self.kind(),
            &[("Space", self.space().into()), ("Indices", indices)],
        )
    }
}

impl PyWickTensor {
    fn checked(tensor: WickTensor) -> PyResult<Self> {
        tensor.validate().map_err(symrs_error)?;
        Ok(Self(tensor))
    }

    fn index_slice(&self) -> &[WickIndex] {
        match &self.0 {
            WickTensor::Delta(_, indices) | WickTensor::SpinMatrix(_, indices) => indices,
            WickTensor::Epsilon(indices) => indices,
        }
    }
}

/// A sum of (exact scalar coefficient, ordered fields, commuting tensors) triples.
/// Use Expr, int, or fractions.Fraction weights; int/str indices are fixed/free.
#[pyclass(frozen, name = "WickOperator", module = "symrs.qft.lattice")]
pub(in super::super) struct PyWickOperator(pub(in super::super) WickOperator);

type WordInput<'py> = (
    Bound<'py, PyAny>,
    Vec<PyRef<'py, PyWickField>>,
    Vec<PyRef<'py, PyWickTensor>>,
);
type WordOutput = (PyExpr, Vec<PyWickField>, Vec<PyWickTensor>);

#[pymethods]
impl PyWickOperator {
    #[new]
    fn new(terms: Vec<WordInput<'_>>) -> PyResult<Self> {
        let terms = terms
            .into_iter()
            .map(|(coefficient, fields, tensors)| {
                WickMonomial::new(
                    PyExpr::coerce_expr(&coefficient)?,
                    fields.iter().map(|field| field.0.clone()).collect(),
                    tensors.iter().map(|tensor| tensor.0.clone()).collect(),
                )
                .map_err(symrs_error)
            })
            .collect::<PyResult<Vec<_>>>()?;
        WickOperator::new(terms).map(Self).map_err(symrs_error)
    }

    /// Return triples (Expr, list[WickField], list[WickTensor]) in input order.
    #[getter]
    fn terms(&self) -> Vec<WordOutput> {
        self.0
            .terms()
            .iter()
            .map(|term| {
                (
                    PyExpr::from_expr(term.coefficient().clone()),
                    term.fields().iter().cloned().map(PyWickField).collect(),
                    term.tensors().iter().cloned().map(PyWickTensor).collect(),
                )
            })
            .collect()
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Wick operator",
            "Weighted ordered words",
            &[("Monomials", self.0.terms().len().to_string())],
        )
    }
}

fn index(value: &Bound<'_, PyAny>) -> PyResult<WickIndex> {
    if let Ok(index) = value.extract::<PyRef<'_, PyWickIndex>>() {
        return Ok(index.0.clone());
    }
    if value.is_instance_of::<PyInt>() && !value.is_instance_of::<PyBool>() {
        return value.extract().map(WickIndex::Fixed);
    }
    if value.is_instance_of::<PyString>() {
        let name = value.extract::<String>()?;
        return PyWickIndex::free(&name).map(|name| name.0);
    }
    Err(PyTypeError::new_err(
        "index must be an int, str, or WickIndex",
    ))
}

fn checked_index(index: WickIndex) -> PyResult<PyWickIndex> {
    index.validate().map_err(symrs_error)?;
    Ok(PyWickIndex(index))
}

fn index_text(index: &WickIndex) -> String {
    match index {
        WickIndex::Fixed(n) => n.to_string(),
        WickIndex::Free(name) => name.to_string(),
        WickIndex::Dummy(name) => format!("{name} (summed)"),
    }
}
