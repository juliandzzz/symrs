//! Matroid presentations, minors, polynomials, and intersection certificates.

use pyo3::prelude::*;
use symrs::Symbol;
use symrs_tcs::{TcsLimits, matroid};

use super::graph::UndirectedGraph;
use crate::algebra::poly::PyPolynomial;
use crate::coerce::{items, rational};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Matroid>()?;
    module.add_class::<MatroidIntersectionCertificate>()?;
    module.add_function(wrap_pyfunction!(matroid_intersection, module)?)?;
    Ok(())
}

#[pyclass(frozen, module = "symrs.tcs.matroid")]
struct Matroid(matroid::Matroid);

#[pymethods]
impl Matroid {
    #[staticmethod]
    fn from_bases(py: Python<'_>, ground: Vec<usize>, bases: Vec<Vec<usize>>) -> PyResult<Self> {
        py.detach(|| matroid::Matroid::from_bases(&ground, &bases, TcsLimits::default()))
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn from_circuits(
        py: Python<'_>,
        ground: Vec<usize>,
        circuits: Vec<Vec<usize>>,
    ) -> PyResult<Self> {
        py.detach(|| matroid::Matroid::from_circuits(&ground, &circuits, TcsLimits::default()))
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn from_independent_sets(
        py: Python<'_>,
        ground: Vec<usize>,
        independent_sets: Vec<Vec<usize>>,
    ) -> PyResult<Self> {
        py.detach(|| {
            matroid::Matroid::from_independent_sets(
                &ground,
                &independent_sets,
                TcsLimits::default(),
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }
    #[staticmethod]
    fn from_graph(py: Python<'_>, graph: &UndirectedGraph) -> PyResult<Self> {
        py.detach(|| matroid::Matroid::from_graph(&graph.0, TcsLimits::default()))
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn from_rational_matrix(
        py: Python<'_>,
        ground: Vec<usize>,
        rows: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let rows = items(rows)?
            .map(|row| {
                items(&row?)?
                    .map(|entry| rational(&entry?))
                    .collect::<PyResult<Vec<_>>>()
            })
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| matroid::Matroid::from_rational_matrix(&ground, &rows, TcsLimits::default()))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn ground_set(&self) -> Vec<usize> {
        self.0.ground_set().to_vec()
    }
    #[getter]
    fn full_rank(&self) -> usize {
        self.0.full_rank()
    }
    fn rank(&self, py: Python<'_>, subset: Vec<usize>) -> PyResult<usize> {
        py.detach(|| self.0.rank(&subset)).map_err(symrs_error)
    }
    fn is_independent(&self, py: Python<'_>, subset: Vec<usize>) -> PyResult<bool> {
        py.detach(|| self.0.is_independent(&subset))
            .map_err(symrs_error)
    }
    fn closure(&self, py: Python<'_>, subset: Vec<usize>) -> PyResult<Vec<usize>> {
        py.detach(|| self.0.closure(&subset)).map_err(symrs_error)
    }
    fn connectivity(&self, py: Python<'_>, subset: Vec<usize>) -> PyResult<usize> {
        py.detach(|| self.0.connectivity(&subset))
            .map_err(symrs_error)
    }
    fn bases(&self, py: Python<'_>) -> PyResult<Vec<Vec<usize>>> {
        py.detach(|| self.0.bases(TcsLimits::default()))
            .map_err(symrs_error)
    }
    fn circuits(&self, py: Python<'_>) -> PyResult<Vec<Vec<usize>>> {
        py.detach(|| self.0.circuits(TcsLimits::default()))
            .map_err(symrs_error)
    }
    fn flats(&self, py: Python<'_>) -> PyResult<Vec<Vec<usize>>> {
        py.detach(|| self.0.flats(TcsLimits::default()))
            .map_err(symrs_error)
    }
    fn components(&self, py: Python<'_>) -> PyResult<Vec<Vec<usize>>> {
        py.detach(|| self.0.components(TcsLimits::default()))
            .map_err(symrs_error)
    }
    fn delete(&self, py: Python<'_>, subset: Vec<usize>) -> PyResult<Self> {
        py.detach(|| self.0.delete(&subset, TcsLimits::default()))
            .map(Self)
            .map_err(symrs_error)
    }
    fn contract(&self, py: Python<'_>, subset: Vec<usize>) -> PyResult<Self> {
        py.detach(|| self.0.contract(&subset, TcsLimits::default()))
            .map(Self)
            .map_err(symrs_error)
    }
    fn dual(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.dual(TcsLimits::default()))
            .map(Self)
            .map_err(symrs_error)
    }
    fn tutte_polynomial(&self, py: Python<'_>) -> PyResult<PyPolynomial> {
        let polynomial = py
            .detach(|| self.0.tutte_polynomial(TcsLimits::default()))
            .map_err(symrs_error)?;
        PyPolynomial::from_polynomial(polynomial, vec![Symbol::new("x"), Symbol::new("y")])
    }
    fn characteristic_polynomial(&self, py: Python<'_>) -> PyResult<PyPolynomial> {
        let value = py
            .detach(|| self.0.characteristic_polynomial(TcsLimits::default()))
            .map_err(symrs_error)?;
        let variable = Symbol::new("t");
        PyPolynomial::from_polynomial(value.to_polynomial(&variable), vec![variable])
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Matroid",
            "Finite independence structure",
            &[
                ("Ground set", format!("{:?}", self.0.ground_set())),
                ("Rank", self.0.full_rank().to_string()),
            ],
        )
    }
}

#[pyclass(frozen, module = "symrs.tcs.matroid")]
struct MatroidIntersectionCertificate(matroid::MatroidIntersectionCertificate);

#[pymethods]
impl MatroidIntersectionCertificate {
    #[getter]
    fn common_independent_set(&self) -> Vec<usize> {
        self.0.common_independent_set.clone()
    }
    #[getter]
    fn rank_partition(&self) -> Vec<usize> {
        self.0.rank_partition.clone()
    }
    fn verify(&self, py: Python<'_>, first: &Matroid, second: &Matroid) -> PyResult<bool> {
        py.detach(|| self.0.verify(&first.0, &second.0))
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Matroid intersection",
            "Primal common independent set and dual rank partition",
            &[
                ("Optimum", self.0.common_independent_set.len().to_string()),
                ("Rank partition", format!("{:?}", self.0.rank_partition)),
            ],
        )
    }
}

#[pyfunction]
fn matroid_intersection(
    py: Python<'_>,
    first: &Matroid,
    second: &Matroid,
) -> PyResult<MatroidIntersectionCertificate> {
    py.detach(|| matroid::matroid_intersection(&first.0, &second.0, TcsLimits::default()))
        .map(MatroidIntersectionCertificate)
        .map_err(symrs_error)
}
