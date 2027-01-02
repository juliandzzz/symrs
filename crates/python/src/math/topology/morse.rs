//! Verified discrete gradient matchings and their Morse complexes.

use pyo3::prelude::*;
use symrs_topology::complex::SimplicialComplex;
use symrs_topology::homology::integer_homology;
use symrs_topology::morse::{Cell, MorseMatching};

use super::complex::{PyCellularChains, PySimplicialComplex};
use crate::display::html;
use crate::support::symrs_error;

type IndexedCell = (usize, usize);
type Pair = (IndexedCell, IndexedCell);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDiscreteMorseResult>()
}

/// An acyclic discrete gradient field on a simplicial complex.
#[pyclass(name = "DiscreteMorseResult", module = "symrs.topology", frozen)]
struct PyDiscreteMorseResult {
    source: SimplicialComplex,
    matching: MorseMatching,
}

#[pymethods]
impl PyDiscreteMorseResult {
    #[new]
    fn new(py: Python<'_>, complex: &PySimplicialComplex, pairs: Vec<Pair>) -> PyResult<Self> {
        py.detach(|| {
            let matching = MorseMatching::new(
                &complex.0,
                pairs
                    .into_iter()
                    .map(|(lower, upper)| (cell(lower), cell(upper))),
            )?;
            Ok(Self {
                source: complex.0.clone(),
                matching,
            })
        })
        .map_err(|error: symrs_topology::TopologyError| symrs_error(error))
    }

    #[staticmethod]
    fn greedy(py: Python<'_>, complex: &PySimplicialComplex) -> PyResult<Self> {
        py.detach(|| {
            MorseMatching::greedy(&complex.0).map(|matching| Self {
                source: complex.0.clone(),
                matching,
            })
        })
        .map_err(symrs_error)
    }

    #[staticmethod]
    fn coreduction(py: Python<'_>, complex: &PySimplicialComplex) -> PyResult<Self> {
        py.detach(|| {
            MorseMatching::coreduction(&complex.0).map(|matching| Self {
                source: complex.0.clone(),
                matching,
            })
        })
        .map_err(symrs_error)
    }

    #[getter]
    fn pairs(&self) -> Vec<Pair> {
        self.matching
            .pairs()
            .iter()
            .map(|(lower, upper)| (cell_index(lower), cell_index(upper)))
            .collect()
    }

    fn critical_cells(&self, degree: usize) -> Vec<IndexedCell> {
        self.matching
            .critical_cells(degree)
            .iter()
            .map(cell_index)
            .collect()
    }

    fn morse_complex(&self, py: Python<'_>) -> PyResult<PyCellularChains> {
        py.detach(|| self.matching.morse_complex().map(PyCellularChains))
            .map_err(symrs_error)
    }

    fn verifies_homology(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| -> symrs_topology::Result<_> {
            let source = self.source.cellular_chains()?;
            let reduced = self.matching.morse_complex()?;
            for degree in 0..source.cell_counts().len() {
                if integer_homology(&source, degree)? != integer_homology(&reduced, degree)? {
                    return Ok(false);
                }
            }
            Ok(true)
        })
        .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let degrees = self.source.dimension().map_or(0, |d| d + 1);
        let rows: Vec<_> = (0..degrees)
            .map(|d| {
                vec![
                    d.to_string(),
                    self.matching.critical_cells(d).len().to_string(),
                ]
            })
            .collect();
        html::details(
            &format!(
                "Discrete Morse matching ({} matched pairs)",
                self.matching.pairs().len()
            ),
            &html::table(&["Degree", "Critical cells"], &rows),
        )
    }
}

fn cell((degree, index): IndexedCell) -> Cell {
    Cell { degree, index }
}

fn cell_index(cell: &Cell) -> IndexedCell {
    (cell.degree, cell.index)
}
