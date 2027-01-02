//! Oriented simplicial and cellular complexes and their chain data.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs_topology::complex::{
    CellularChains, CwComplex, DeltaComplex, OrientedEdge, SimplicialComplex,
};

use super::{Matrix, matrix, matrix_data};
use crate::display::{html, svg};
use crate::support::{symrs_error, type_error};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySimplicialComplex>()?;
    module.add_class::<PyDeltaComplex>()?;
    module.add_class::<PyCellularChains>()?;
    module.add_class::<PyCwComplex>()
}

/// The downward closure of a set of nonempty simplices.
#[derive(PartialEq)]
#[pyclass(name = "SimplicialComplex", module = "symrs.topology", frozen, eq)]
pub(super) struct PySimplicialComplex(pub(super) SimplicialComplex);

#[pymethods]
impl PySimplicialComplex {
    #[new]
    fn new(py: Python<'_>, facets: Vec<Vec<usize>>) -> PyResult<Self> {
        py.detach(|| SimplicialComplex::new(facets).map(Self))
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn sphere(py: Python<'_>, dimension: usize) -> PyResult<Self> {
        py.detach(|| SimplicialComplex::sphere(dimension).map(Self))
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn torus() -> PyResult<Self> {
        SimplicialComplex::torus().map(Self).map_err(symrs_error)
    }

    #[staticmethod]
    fn klein_bottle() -> PyResult<Self> {
        SimplicialComplex::klein_bottle()
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn real_projective_plane() -> PyResult<Self> {
        SimplicialComplex::real_projective_plane()
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn complex_projective_plane() -> PyResult<Self> {
        SimplicialComplex::complex_projective_plane()
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn dunce_hat() -> PyResult<Self> {
        SimplicialComplex::dunce_hat()
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn dimension(&self) -> Option<usize> {
        self.0.dimension()
    }

    #[getter]
    fn f_vector(&self) -> Vec<usize> {
        self.0.f_vector()
    }

    fn simplices(&self, degree: usize) -> Vec<Vec<usize>> {
        self.0.simplices(degree).to_vec()
    }

    fn euler_characteristic(&self) -> i128 {
        self.0.euler_characteristic()
    }

    fn cellular_chains(&self, py: Python<'_>) -> PyResult<PyCellularChains> {
        py.detach(|| self.0.cellular_chains().map(PyCellularChains))
            .map_err(symrs_error)
    }

    fn boundary_matrix(&self, py: Python<'_>, degree: usize) -> PyResult<Option<Matrix<BigInt>>> {
        py.detach(|| {
            self.0
                .cellular_chains()
                .map(|chains| chains.boundary(degree).map(matrix_data))
        })
        .map_err(symrs_error)
    }

    fn link(&self, py: Python<'_>, simplex: Vec<usize>) -> PyResult<Self> {
        py.detach(|| self.0.link(&simplex).map(Self))
            .map_err(symrs_error)
    }

    fn star(&self, py: Python<'_>, simplex: Vec<usize>) -> PyResult<Self> {
        py.detach(|| self.0.star(&simplex).map(Self))
            .map_err(symrs_error)
    }

    fn barycentric_subdivision(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.barycentric_subdivision().map(Self))
            .map_err(symrs_error)
    }

    fn product(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.product(&other.0).map(Self))
            .map_err(symrs_error)
    }

    fn _repr_svg_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let vertices = self.0.simplices(0);
            let positions: BTreeMap<_, _> = vertices
                .iter()
                .enumerate()
                .map(|(index, v)| (v[0], index))
                .collect();
            let labels: Vec<_> = vertices.iter().map(|v| v[0].to_string()).collect();
            let edges: Vec<_> = self
                .0
                .simplices(1)
                .iter()
                .map(|e| {
                    (
                        positions[&e[0]],
                        positions[&e[1]],
                        String::new(),
                        svg::Arrow::Undirected,
                    )
                })
                .collect();
            svg::directed_graph_svg("Simplicial complex: 1-skeleton", &labels, &edges, &[])
        })
    }
}

/// A finite Δ-complex retaining identified faces and separately named cells.
#[pyclass(name = "DeltaComplex", module = "symrs.topology", frozen)]
struct PyDeltaComplex(DeltaComplex);

#[pymethods]
impl PyDeltaComplex {
    #[new]
    fn new(py: Python<'_>, vertex_count: usize, faces: Vec<Vec<Vec<usize>>>) -> PyResult<Self> {
        py.detach(|| DeltaComplex::new(vertex_count, faces).map(Self))
            .map_err(symrs_error)
    }

    fn faces(&self, degree: usize) -> Vec<Vec<usize>> {
        self.0.faces(degree).to_vec()
    }

    fn cellular_chains(&self) -> PyCellularChains {
        PyCellularChains(self.0.cellular_chains().clone())
    }

    fn _repr_latex_(&self) -> String {
        chain_latex(self.0.cellular_chains().cell_counts().iter().copied())
    }
}

/// Integral boundary operators with checked dimensions and composition.
#[pyclass(name = "CellularChains", module = "symrs.topology", frozen)]
pub(super) struct PyCellularChains(pub(super) CellularChains);

#[pymethods]
impl PyCellularChains {
    #[new]
    fn new(
        py: Python<'_>,
        cell_counts: Vec<usize>,
        boundaries: Vec<Matrix<BigInt>>,
    ) -> PyResult<Self> {
        py.detach(|| {
            let boundaries = boundaries
                .into_iter()
                .map(matrix)
                .collect::<symrs_topology::Result<_>>()?;
            CellularChains::new(cell_counts, boundaries).map(Self)
        })
        .map_err(symrs_error)
    }

    #[getter]
    fn cell_counts(&self) -> Vec<usize> {
        self.0.cell_counts().to_vec()
    }

    fn boundary_matrix(&self, degree: usize) -> Option<Matrix<BigInt>> {
        self.0.boundary(degree).map(matrix_data)
    }

    fn _repr_latex_(&self) -> String {
        chain_latex(self.0.cell_counts().iter().copied())
    }
}

/// A finite CW complex specified by its integral chains and optional attaching words.
#[pyclass(name = "CWComplex", module = "symrs.topology", frozen)]
pub(super) struct PyCwComplex(pub(super) CwComplex);

#[pymethods]
impl PyCwComplex {
    #[new]
    fn new(chains: &PyCellularChains) -> Self {
        Self(CwComplex::new(chains.0.clone()))
    }

    #[staticmethod]
    fn with_attaching_words(
        py: Python<'_>,
        chains: &PyCellularChains,
        edges: Vec<[usize; 2]>,
        words: Vec<Vec<(usize, bool)>>,
    ) -> PyResult<Self> {
        py.detach(|| {
            let words = words
                .into_iter()
                .map(|word| {
                    word.into_iter()
                        .map(|(edge, reversed)| OrientedEdge { edge, reversed })
                        .collect()
                })
                .collect();
            CwComplex::with_attaching_words(chains.0.clone(), edges, words).map(Self)
        })
        .map_err(symrs_error)
    }

    fn cellular_chains(&self) -> PyCellularChains {
        PyCellularChains(self.0.cellular_chains().clone())
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "CW complex",
            "Integral cellular data",
            &[
                (
                    "Cell counts",
                    format!("{:?}", self.0.cellular_chains().cell_counts()),
                ),
                (
                    "Attaching words supplied",
                    self.0.attaching_words().is_some().to_string(),
                ),
            ],
        )
    }
}

pub(super) fn with_simplicial_model<T: Send>(
    source: &Bound<'_, PyAny>,
    compute: impl FnOnce(&SimplicialComplex) -> symrs_topology::Result<T> + Send,
) -> PyResult<T> {
    let py = source.py();
    if let Ok(complex) = source.cast::<PySimplicialComplex>() {
        let complex = complex.get();
        return py.detach(|| compute(&complex.0)).map_err(symrs_error);
    }
    if let Ok(complex) = source.cast::<PyCwComplex>() {
        let complex = complex.get();
        return py
            .detach(|| compute(&complex.0.triangulate_two_dimensional()?))
            .map_err(symrs_error);
    }
    Err(type_error(source, "SimplicialComplex or CWComplex"))
}

pub(super) fn with_chains<T: Send>(
    source: &Bound<'_, PyAny>,
    compute: impl FnOnce(&CellularChains) -> symrs_topology::Result<T> + Send,
) -> PyResult<T> {
    let py = source.py();
    if let Ok(complex) = source.cast::<PySimplicialComplex>() {
        let complex = complex.get();
        return py
            .detach(|| compute(&complex.0.cellular_chains()?))
            .map_err(symrs_error);
    }
    if let Ok(complex) = source.cast::<PyCwComplex>() {
        let complex = complex.get();
        return py
            .detach(|| compute(complex.0.cellular_chains()))
            .map_err(symrs_error);
    }
    if let Ok(complex) = source.cast::<PyDeltaComplex>() {
        let complex = complex.get();
        return py
            .detach(|| compute(complex.0.cellular_chains()))
            .map_err(symrs_error);
    }
    if let Ok(chains) = source.cast::<PyCellularChains>() {
        let chains = chains.get();
        return py.detach(|| compute(&chains.0)).map_err(symrs_error);
    }
    Err(type_error(
        source,
        "SimplicialComplex, DeltaComplex, CWComplex, or CellularChains",
    ))
}

pub(super) fn chain_latex(dimensions: impl DoubleEndedIterator<Item = usize>) -> String {
    let terms = dimensions
        .rev()
        .map(|rank| format!(r"\mathbb{{Z}}^{{{rank}}}"))
        .collect::<Vec<_>>();
    if terms.is_empty() {
        "$0$".into()
    } else {
        format!("${}$", terms.join(r"\longrightarrow "))
    }
}
