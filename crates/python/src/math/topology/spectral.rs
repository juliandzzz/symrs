//! Bounded double complexes and exact spectral sequences over Q.

use num_rational::BigRational;
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use symrs_algebra::linear::normal_forms::DenseMatrix;
use symrs_topology::Result;
use symrs_topology::field::RationalField;
use symrs_topology::homological::spectral::{DoubleCell, DoubleComplex, SpectralPage};

use super::{Matrix, Rational, matrix};
use crate::coerce::fraction;
use crate::display::html;
use crate::support::symrs_error;

type DoubleColumns = Vec<Vec<(Matrix<Rational>, Matrix<Rational>)>>;
type Bidegree = (usize, usize);
type PageTerm = (Matrix<Py<PyAny>>, Matrix<Py<PyAny>>, Option<Bidegree>);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDoubleComplex>()?;
    module.add_class::<PySpectralSequence>()
}

/// A first-quadrant double complex with commuting horizontal and vertical boundaries.
#[pyclass(name = "DoubleComplex", module = "symrs.topology", frozen)]
struct PyDoubleComplex {
    complex: DoubleComplex<RationalField>,
    support: Vec<Bidegree>,
}

#[pymethods]
impl PyDoubleComplex {
    #[new]
    fn new(py: Python<'_>, columns: DoubleColumns) -> PyResult<Self> {
        py.detach(|| -> Result<_> {
            let columns = columns
                .into_iter()
                .map(|column| {
                    column
                        .into_iter()
                        .map(|(horizontal, vertical)| {
                            Ok(DoubleCell {
                                horizontal: rational_matrix(horizontal)?,
                                vertical: rational_matrix(vertical)?,
                            })
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?;
            let support = columns
                .iter()
                .enumerate()
                .flat_map(|(p, column)| {
                    column
                        .iter()
                        .enumerate()
                        .filter(|(_, c)| c.horizontal.cols() != 0)
                        .map(move |(q, _)| (p, q))
                })
                .collect();
            Ok(Self {
                complex: DoubleComplex::new(RationalField, columns)?,
                support,
            })
        })
        .map_err(symrs_error)
    }

    fn dimension(&self, p: usize, q: usize) -> usize {
        self.complex.dimension(p, q)
    }

    fn total_betti(&self, py: Python<'_>, degree: usize) -> PyResult<usize> {
        py.detach(|| {
            self.complex
                .total_complex()
                .homology(degree)
                .map(|h| h.module().free_rank())
        })
        .map_err(symrs_error)
    }

    fn spectral_sequence(&self, py: Python<'_>) -> PyResult<PySpectralSequence> {
        py.detach(|| {
            self.complex
                .spectral_sequence()
                .map(|pages| PySpectralSequence {
                    pages,
                    support: self.support.clone(),
                })
        })
        .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let rows: Vec<_> = self
            .support
            .iter()
            .map(|&(p, q)| {
                vec![
                    p.to_string(),
                    q.to_string(),
                    self.dimension(p, q).to_string(),
                ]
            })
            .collect();
        html::details(
            "Rational double complex",
            &html::table(&["p", "q", "Dimension"], &rows),
        )
    }
}

/// The spectral sequence of a rational double complex, through a stable page.
#[pyclass(name = "SpectralSequence", module = "symrs.topology", frozen)]
struct PySpectralSequence {
    pages: Vec<SpectralPage<BigRational>>,
    support: Vec<Bidegree>,
}

#[pymethods]
impl PySpectralSequence {
    #[getter]
    fn stable_page(&self) -> usize {
        self.pages
            .last()
            .expect("native sequence includes E_0")
            .number()
    }

    fn dimension(&self, r: usize, p: usize, q: usize) -> PyResult<usize> {
        Ok(self.page(r)?.dimension(p, q))
    }

    fn term(&self, py: Python<'_>, r: usize, p: usize, q: usize) -> PyResult<Option<PageTerm>> {
        self.page(r)?
            .term(p, q)
            .map(|term| {
                Ok((
                    fraction_matrix(py, &term.representatives)?,
                    fraction_matrix(py, &term.differential)?,
                    term.target,
                ))
            })
            .transpose()
    }

    fn _repr_html_(&self) -> String {
        let rows: Vec<_> = self
            .pages
            .iter()
            .map(|page| {
                let entries = self
                    .support
                    .iter()
                    .filter_map(|&(p, q)| {
                        let dimension = page.dimension(p, q);
                        (dimension != 0).then(|| format!("({p}, {q}): {dimension}"))
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                vec![format!("E_{}", page.number()), entries]
            })
            .collect();
        html::details(
            "Spectral sequence through stabilization",
            &html::table(&["Page", "Nonzero bidegree dimensions"], &rows),
        )
    }
}

impl PySpectralSequence {
    fn page(&self, r: usize) -> PyResult<&SpectralPage<BigRational>> {
        self.pages
            .get(r)
            .ok_or_else(|| PyIndexError::new_err("page lies beyond the computed stable page"))
    }
}

fn rational_matrix((rows, cols, values): Matrix<Rational>) -> Result<DenseMatrix<BigRational>> {
    matrix((rows, cols, values.into_iter().map(|v| v.0).collect()))
}

fn fraction_matrix(
    py: Python<'_>,
    matrix: &DenseMatrix<BigRational>,
) -> PyResult<Matrix<Py<PyAny>>> {
    let values = matrix
        .as_slice()
        .iter()
        .map(|v| fraction(py, v))
        .collect::<PyResult<_>>()?;
    Ok((matrix.rows(), matrix.cols(), values))
}
