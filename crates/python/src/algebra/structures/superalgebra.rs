//! Grassmann coefficients, supermatrices, and PBW enveloping algebras.
use crate::coerce::{Scalar, fraction, scalars};
use crate::core::{
    PyExpr,
    latex::{inline_math, latex},
};
use crate::display::html;
use crate::support::symrs_error;
use pyo3::prelude::*;
use std::collections::BTreeMap;
use symrs::math::superalgebra::{
    EnvelopingAlgebra, Grassmann, LieSuperalgebra, PbwPolynomial, SuperMatrix,
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyGrassmann>()?;
    module.add_class::<PySuperMatrix>()?;
    module.add_class::<PyLieSuperalgebra>()?;
    module.add_class::<PyEnvelopingAlgebra>()?;
    Ok(())
}

#[pyclass(frozen, name = "Grassmann", module = "symrs.algebra")]
struct PyGrassmann(Grassmann);

#[pymethods]
impl PyGrassmann {
    #[new]
    fn new(value: Scalar) -> PyResult<Self> {
        Grassmann::from_expr(&value.0)
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn generator(index: u32) -> PyResult<Self> {
        Grassmann::generator(index).map(Self).map_err(symrs_error)
    }
    fn __add__(&self, other: &Self) -> PyResult<Self> {
        self.0.add(&other.0).map(Self).map_err(symrs_error)
    }
    fn __mul__(&self, other: &Self) -> PyResult<Self> {
        self.0.mul(&other.0).map(Self).map_err(symrs_error)
    }
    #[getter]
    fn body(&self) -> PyResult<PyExpr> {
        self.0
            .body()
            .to_expr()
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn terms(&self) -> PyResult<BTreeMap<u128, PyExpr>> {
        self.0
            .terms()
            .map(|(mask, value)| {
                value
                    .to_expr()
                    .map(|v| (mask, PyExpr::from_expr(v)))
                    .map_err(symrs_error)
            })
            .collect()
    }
    fn _repr_latex_(&self) -> PyResult<String> {
        let terms = self.terms()?;
        if terms.is_empty() {
            return Ok(inline_math("0"));
        }
        let rendered: Vec<_> = terms
            .into_iter()
            .map(|(mask, coefficient)| {
                let generators = (0..128)
                    .filter(|i| mask & (1_u128 << i) != 0)
                    .map(|i| format!(r"\theta_{{{i}}}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                format!(r"\left({}\right){generators}", latex(&coefficient.inner))
            })
            .collect();
        Ok(inline_math(&rendered.join(" + ")))
    }
}

#[pyclass(frozen, name = "SuperMatrix", module = "symrs.algebra")]
struct PySuperMatrix(SuperMatrix);

#[pymethods]
impl PySuperMatrix {
    #[new]
    fn new(py: Python<'_>, even: usize, entries: Vec<Vec<Scalar>>) -> PyResult<Self> {
        py.detach(|| SuperMatrix::from_expr_rows(even, entries.into_iter().map(scalars).collect()))
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn from_grassmann(even: usize, entries: Vec<Vec<PyRef<'_, PyGrassmann>>>) -> PyResult<Self> {
        SuperMatrix::from_rows(
            even,
            entries
                .into_iter()
                .map(|row| row.into_iter().map(|value| value.0.clone()).collect())
                .collect(),
        )
        .map(Self)
        .map_err(symrs_error)
    }
    #[getter]
    fn dimensions(&self) -> (usize, usize) {
        self.0.dimensions()
    }
    fn entry(&self, row: usize, column: usize) -> Option<PyGrassmann> {
        self.0.entry(row, column).cloned().map(PyGrassmann)
    }
    fn supertrace(&self, py: Python<'_>) -> PyResult<PyGrassmann> {
        py.detach(|| self.0.supertrace())
            .map(PyGrassmann)
            .map_err(symrs_error)
    }
    fn berezinian(&self, py: Python<'_>) -> PyResult<PyGrassmann> {
        py.detach(|| self.0.berezinian())
            .map(PyGrassmann)
            .map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> String {
        let (p, q) = self.0.dimensions();
        inline_math(&format!(r"A\in\operatorname{{Mat}}({p}|{q})"))
    }
}

#[pyclass(frozen, name = "LieSuperalgebra", module = "symrs.algebra")]
struct PyLieSuperalgebra(LieSuperalgebra);

#[pymethods]
impl PyLieSuperalgebra {
    #[staticmethod]
    fn gl(py: Python<'_>, even: usize, odd: usize) -> PyResult<Self> {
        py.detach(|| LieSuperalgebra::gl(even, odd))
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn osp(py: Python<'_>, m: usize, n: usize) -> PyResult<Self> {
        py.detach(|| LieSuperalgebra::osp(m, n))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }
    fn super_bracket(&self, a: usize, b: usize) -> Option<BTreeMap<usize, i64>> {
        self.0.super_bracket(a, b)
    }
    fn generator_matrix(&self, i: usize) -> PyResult<PySuperMatrix> {
        self.0
            .generator_matrix(i)
            .map(PySuperMatrix)
            .map_err(symrs_error)
    }
    fn enveloping(&self, py: Python<'_>) -> PyResult<PyEnvelopingAlgebra> {
        py.detach(|| EnvelopingAlgebra::from_lie_superalgebra(&self.0))
            .map(PyEnvelopingAlgebra)
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Lie superalgebra",
            "Homogeneous matrix generators",
            &[("Dimension", self.0.dimension().to_string())],
        )
    }
}

#[pyclass(frozen, name = "EnvelopingAlgebra", module = "symrs.algebra")]
struct PyEnvelopingAlgebra(EnvelopingAlgebra);

#[pymethods]
impl PyEnvelopingAlgebra {
    #[staticmethod]
    fn sl2() -> Self {
        Self(EnvelopingAlgebra::sl2())
    }
    #[staticmethod]
    fn sl3() -> Self {
        Self(EnvelopingAlgebra::sl3())
    }
    #[staticmethod]
    fn so3() -> Self {
        Self(EnvelopingAlgebra::so3())
    }
    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }
    fn pbw_reduce(&self, py: Python<'_>, word: Vec<usize>) -> PyResult<Vec<PbwTerm>> {
        pbw_terms(
            py,
            py.detach(|| self.0.pbw_reduce(&word))
                .map_err(symrs_error)?,
        )
    }
    fn canonical_quadratic_casimir(&self, py: Python<'_>) -> PyResult<Vec<PbwTerm>> {
        pbw_terms(
            py,
            py.detach(|| self.0.canonical_quadratic_casimir())
                .map_err(symrs_error)?,
        )
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Enveloping algebra",
            "Poincaré–Birkhoff–Witt normal ordering",
            &[("Generators", self.0.dimension().to_string())],
        )
    }
}

type PbwTerm = (Vec<usize>, Py<PyAny>);

fn pbw_terms(py: Python<'_>, polynomial: PbwPolynomial) -> PyResult<Vec<PbwTerm>> {
    polynomial
        .into_iter()
        .map(|(word, c)| Ok((word, fraction(py, &c)?)))
        .collect()
}
