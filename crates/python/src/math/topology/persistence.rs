//! Filtered complexes and finite or essential persistence bars.

use num_rational::BigRational;
use pyo3::prelude::*;
use symrs_topology::persistence::{
    FilteredComplex, FiltrationValue, PersistenceAlgorithm, PersistenceDiagram,
    bottleneck_distance, cech, vietoris_rips, vietoris_rips_from_distances, wasserstein_distance,
};

use crate::coerce::{StrictRational, fraction};
use crate::display::{html, svg};
use crate::support::symrs_error;

type Bar = (usize, f64, Option<f64>);
type ExactBar = (usize, Py<PyAny>, Option<Py<PyAny>>);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFiltration>()?;
    module.add_class::<PyPersistentHomology>()?;
    module.add_class::<PyExactFiltration>()?;
    module.add_class::<PyExactPersistentHomology>()?;
    module.add_function(wrap_pyfunction!(persistent_homology, module)?)
}

/// Reduces a face-closed filtration over F_p.
#[pyfunction]
#[pyo3(signature = (filtration, prime = 2, *, clearing = true))]
fn persistent_homology(
    py: Python<'_>,
    filtration: &PyFiltration,
    prime: u64,
    clearing: bool,
) -> PyResult<PyPersistentHomology> {
    let algorithm = reduction_algorithm(clearing);
    py.detach(|| {
        filtration
            .0
            .persistent_homology(prime, algorithm)
            .map(PyPersistentHomology)
    })
    .map_err(symrs_error)
}

/// A finite simplicial filtration with real birth times.
#[pyclass(name = "Filtration", module = "symrs.topology", frozen)]
struct PyFiltration(FilteredComplex<f64>);

#[pymethods]
impl PyFiltration {
    #[new]
    fn new(py: Python<'_>, simplices: Vec<(Vec<usize>, f64)>) -> PyResult<Self> {
        py.detach(|| FilteredComplex::new(simplices).map(Self))
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn vietoris_rips(
        py: Python<'_>,
        points: Vec<Vec<f64>>,
        max_dimension: usize,
        max_diameter: f64,
    ) -> PyResult<Self> {
        py.detach(|| vietoris_rips(&points, max_dimension, max_diameter).map(Self))
            .map_err(symrs_error)
    }

    /// Constructs a Rips filtration from a symmetric matrix in the supplied distance units.
    #[staticmethod]
    fn vietoris_rips_from_distances(
        py: Python<'_>,
        distances: Vec<Vec<f64>>,
        max_dimension: usize,
        max_scale: f64,
    ) -> PyResult<Self> {
        py.detach(|| vietoris_rips_from_distances(&distances, max_dimension, max_scale).map(Self))
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn cech(
        py: Python<'_>,
        points: Vec<Vec<f64>>,
        max_dimension: usize,
        max_radius: f64,
    ) -> PyResult<Self> {
        py.detach(|| cech(&points, max_dimension, max_radius).map(Self))
            .map_err(symrs_error)
    }

    #[getter]
    fn simplices(&self) -> Vec<(Vec<usize>, f64)> {
        self.0
            .simplices()
            .iter()
            .map(|simplex| (simplex.vertices().to_vec(), *simplex.birth()))
            .collect()
    }

    fn _repr_html_(&self) -> String {
        filtration_html(&self.0)
    }
}

/// A persistence diagram; a missing death indicates an essential class.
#[derive(PartialEq)]
#[pyclass(name = "PersistentHomology", module = "symrs.topology", frozen, eq)]
struct PyPersistentHomology(PersistenceDiagram<f64>);

#[pymethods]
impl PyPersistentHomology {
    #[new]
    fn new(py: Python<'_>, intervals: Vec<Bar>) -> PyResult<Self> {
        py.detach(|| PersistenceDiagram::new(intervals).map(Self))
            .map_err(symrs_error)
    }

    #[pyo3(signature = (degree = None))]
    fn barcode(&self, degree: Option<usize>) -> Vec<Bar> {
        let intervals = degree.map_or_else(|| self.0.intervals(), |d| self.0.in_degree(d));
        intervals
            .iter()
            .map(|bar| (bar.degree(), *bar.birth(), bar.death().copied()))
            .collect()
    }

    fn bottleneck_distance(&self, py: Python<'_>, other: &Self) -> PyResult<f64> {
        py.detach(|| bottleneck_distance(&self.0, &other.0))
            .map_err(symrs_error)
    }

    #[pyo3(signature = (other, order = 2.0))]
    fn wasserstein_distance(&self, py: Python<'_>, other: &Self, order: f64) -> PyResult<f64> {
        py.detach(|| wasserstein_distance(&self.0, &other.0, order))
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        barcode_html(&self.0)
    }

    fn _repr_svg_(&self, py: Python<'_>) -> String {
        py.detach(|| svg::barcode_svg("Persistence barcode", &self.barcode(None)))
    }
}

/// A finite simplicial filtration with exact rational birth times.
#[pyclass(name = "ExactFiltration", module = "symrs.topology", frozen)]
struct PyExactFiltration(FilteredComplex<BigRational>);

#[pymethods]
impl PyExactFiltration {
    #[new]
    fn new(py: Python<'_>, simplices: Vec<(Vec<usize>, StrictRational)>) -> PyResult<Self> {
        py.detach(|| {
            FilteredComplex::new(simplices.into_iter().map(|(vertices, t)| (vertices, t.0)))
                .map(Self)
        })
        .map_err(symrs_error)
    }

    #[getter]
    fn simplices(&self, py: Python<'_>) -> PyResult<Vec<(Vec<usize>, Py<PyAny>)>> {
        self.0
            .simplices()
            .iter()
            .map(|s| Ok((s.vertices().to_vec(), fraction(py, s.birth())?)))
            .collect()
    }

    #[pyo3(signature = (prime = 2, *, clearing = true))]
    fn persistent_homology(
        &self,
        py: Python<'_>,
        prime: u64,
        clearing: bool,
    ) -> PyResult<PyExactPersistentHomology> {
        py.detach(|| {
            self.0
                .persistent_homology(prime, reduction_algorithm(clearing))
                .map(PyExactPersistentHomology)
        })
        .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        filtration_html(&self.0)
    }
}

/// A persistence diagram whose endpoints are retained exactly.
#[derive(PartialEq)]
#[pyclass(
    name = "ExactPersistentHomology",
    module = "symrs.topology",
    frozen,
    eq
)]
struct PyExactPersistentHomology(PersistenceDiagram<BigRational>);

#[pymethods]
impl PyExactPersistentHomology {
    #[pyo3(signature = (degree = None))]
    fn barcode(&self, py: Python<'_>, degree: Option<usize>) -> PyResult<Vec<ExactBar>> {
        let intervals = degree.map_or_else(|| self.0.intervals(), |d| self.0.in_degree(d));
        intervals
            .iter()
            .map(|bar| {
                Ok((
                    bar.degree(),
                    fraction(py, bar.birth())?,
                    bar.death().map(|death| fraction(py, death)).transpose()?,
                ))
            })
            .collect()
    }

    fn _repr_html_(&self) -> String {
        barcode_html(&self.0)
    }
}

fn reduction_algorithm(clearing: bool) -> PersistenceAlgorithm {
    if clearing {
        PersistenceAlgorithm::Clearing
    } else {
        PersistenceAlgorithm::Standard
    }
}

fn filtration_html<F: std::fmt::Display + FiltrationValue>(
    filtration: &FilteredComplex<F>,
) -> String {
    let simplices = filtration.simplices();
    let mut rows = vec![("Simplices", simplices.len().to_string())];
    if let (Some(first), Some(last)) = (simplices.first(), simplices.last()) {
        rows.push(("First birth", first.birth().to_string()));
        rows.push(("Last birth", last.birth().to_string()));
    }
    html::card("Simplicial filtration", "Finite birth times", &rows)
}

fn barcode_html<F: std::fmt::Display + FiltrationValue>(diagram: &PersistenceDiagram<F>) -> String {
    let intervals = diagram.intervals();
    let rows: Vec<_> = intervals
        .iter()
        .take(32)
        .map(|bar| {
            vec![
                bar.degree().to_string(),
                bar.birth().to_string(),
                bar.death().map_or_else(|| "∞".into(), ToString::to_string),
            ]
        })
        .collect();
    html::details(
        &format!("Persistence barcode ({} intervals)", intervals.len()),
        &html::table(&["Degree", "Birth", "Death"], &rows),
    )
}
