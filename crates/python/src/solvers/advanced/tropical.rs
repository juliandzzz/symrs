//! Exact tropical matrices and Laurent polynomial bend loci.

use crate::coerce::{Scalar, expr_rational, expr_rationals, fraction, fraction_rows};
use crate::display::html;
use crate::support::symrs_error;
use num_bigint::BigInt;
use pyo3::{exceptions::PyValueError, prelude::*};
use symrs::math::solving::{
    polyhedra::PolyhedronLimits,
    tropical::{
        Tropical, TropicalBendCell, TropicalMatrix, TropicalMatrixLimits, TropicalPolynomial,
        TropicalPolynomialLimits, TropicalTerm,
    },
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyTropicalMatrix>()?;
    module.add_class::<PyTropicalPolynomial>()?;
    Ok(())
}

enum MatrixConvention {
    Min(TropicalMatrix<false>),
    Max(TropicalMatrix<true>),
}
enum PolynomialConvention {
    Min(TropicalPolynomial<false>),
    Max(TropicalPolynomial<true>),
}

#[pyclass(frozen, name = "TropicalMatrix", module = "symrs.solvers")]
struct PyTropicalMatrix(MatrixConvention);

#[pymethods]
impl PyTropicalMatrix {
    #[new]
    #[pyo3(signature = (entries, *, max_plus=false))]
    fn new(py: Python<'_>, entries: Vec<Vec<Option<Scalar>>>, max_plus: bool) -> PyResult<Self> {
        py.detach(|| {
            if max_plus {
                matrix_from_rows(entries).map(MatrixConvention::Max)
            } else {
                matrix_from_rows(entries).map(MatrixConvention::Min)
            }
        })
        .map(Self)
    }
    #[getter]
    fn entries(&self, py: Python<'_>) -> PyResult<Vec<Vec<Option<Py<PyAny>>>>> {
        match &self.0 {
            MatrixConvention::Min(m) => matrix_entries(py, m),
            MatrixConvention::Max(m) => matrix_entries(py, m),
        }
    }
    fn multiply(&self, py: Python<'_>, right: &Self) -> PyResult<Self> {
        match (&self.0, &right.0) {
            (MatrixConvention::Min(a), MatrixConvention::Min(b)) => {
                py.detach(|| a.multiply(b)).map(MatrixConvention::Min)
            }
            (MatrixConvention::Max(a), MatrixConvention::Max(b)) => {
                py.detach(|| a.multiply(b)).map(MatrixConvention::Max)
            }
            _ => {
                return Err(PyValueError::new_err(
                    "tropical semiring conventions must match",
                ));
            }
        }
        .map(Self)
        .map_err(symrs_error)
    }
    fn cycle_mean(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let value = py
            .detach(|| match &self.0 {
                MatrixConvention::Min(m) => m.cycle_mean(),
                MatrixConvention::Max(m) => m.cycle_mean(),
            })
            .map_err(symrs_error)?;
        value.as_ref().map(|v| fraction(py, v)).transpose()
    }
    fn eigenspaces(&self, py: Python<'_>) -> PyResult<Vec<EigenspaceRows>> {
        match &self.0 {
            MatrixConvention::Min(m) => eigenspaces(py, m),
            MatrixConvention::Max(m) => eigenspaces(py, m),
        }
    }

    fn kleene_star(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| match &self.0 {
            MatrixConvention::Min(m) => m.kleene_star().map(MatrixConvention::Min),
            MatrixConvention::Max(m) => m.kleene_star().map(MatrixConvention::Max),
        })
        .map(Self)
        .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Tropical matrix",
            "Exact weighted adjacency matrix",
            &[(
                "Semiring",
                match self.0 {
                    MatrixConvention::Min(_) => "Min-plus",
                    MatrixConvention::Max(_) => "Max-plus",
                }
                .to_owned(),
            )],
        )
    }
}

#[pyclass(frozen, name = "TropicalPolynomial", module = "symrs.solvers")]
struct PyTropicalPolynomial(PolynomialConvention);

#[pymethods]
impl PyTropicalPolynomial {
    #[new]
    #[pyo3(signature = (dimension, terms, *, max_plus=false))]
    fn new(
        py: Python<'_>,
        dimension: usize,
        terms: Vec<(Vec<BigInt>, Scalar)>,
        max_plus: bool,
    ) -> PyResult<Self> {
        let terms = terms
            .into_iter()
            .map(|(exponents, c)| {
                Ok(TropicalTerm {
                    exponents,
                    coefficient: expr_rational(&c.0)?,
                })
            })
            .collect::<PyResult<_>>()?;
        let limits = TropicalPolynomialLimits::default();
        let result = py.detach(|| {
            if max_plus {
                TropicalPolynomial::new(dimension, terms, limits).map(PolynomialConvention::Max)
            } else {
                TropicalPolynomial::new(dimension, terms, limits).map(PolynomialConvention::Min)
            }
        });
        result.map(Self).map_err(symrs_error)
    }
    fn evaluate(
        &self,
        py: Python<'_>,
        point: Vec<Scalar>,
    ) -> PyResult<(Option<Py<PyAny>>, Vec<usize>)> {
        let point = expr_rationals(point)?;
        let (value, terms) = py
            .detach(|| match &self.0 {
                PolynomialConvention::Min(p) => p
                    .evaluate(&point)
                    .map(|(value, terms)| (value.as_finite().cloned(), terms)),
                PolynomialConvention::Max(p) => p
                    .evaluate(&point)
                    .map(|(value, terms)| (value.as_finite().cloned(), terms)),
            })
            .map_err(symrs_error)?;
        Ok((value.as_ref().map(|v| fraction(py, v)).transpose()?, terms))
    }
    fn bend_locus(&self, py: Python<'_>) -> PyResult<Vec<BendCell>> {
        let limits = PolyhedronLimits::default();
        let cells = py
            .detach(|| match &self.0 {
                PolynomialConvention::Min(p) => p.bend_locus(limits),
                PolynomialConvention::Max(p) => p.bend_locus(limits),
            })
            .map_err(symrs_error)?;
        cells
            .iter()
            .map(
                |TropicalBendCell {
                     term_pair: [a, b],
                     points,
                     rays,
                     lineality,
                 }| {
                    Ok((
                        (*a, *b),
                        fraction_rows(py, points)?,
                        fraction_rows(py, rays)?,
                        fraction_rows(py, lineality)?,
                    ))
                },
            )
            .collect()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Tropical Laurent polynomial",
            "Envelope of affine monomials",
            &[(
                "Terms",
                match &self.0 {
                    PolynomialConvention::Min(p) => p.terms().len(),
                    PolynomialConvention::Max(p) => p.terms().len(),
                }
                .to_string(),
            )],
        )
    }
}

type EigenspaceRows = (Py<PyAny>, Vec<Vec<Option<Py<PyAny>>>>);

fn eigenspaces<const MAX: bool>(
    py: Python<'_>,
    m: &TropicalMatrix<MAX>,
) -> PyResult<Vec<EigenspaceRows>> {
    let spaces = py.detach(|| m.eigenspaces()).map_err(symrs_error)?;
    spaces
        .iter()
        .map(|space| {
            let generators = space
                .generators
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|v| v.as_finite().map(|q| fraction(py, q)).transpose())
                        .collect()
                })
                .collect::<PyResult<_>>()?;
            Ok((fraction(py, &space.eigenvalue)?, generators))
        })
        .collect()
}

type FractionRows = Vec<Vec<Py<PyAny>>>;
type BendCell = ((usize, usize), FractionRows, FractionRows, FractionRows);

fn matrix_from_rows<const MAX: bool>(
    entries: Vec<Vec<Option<Scalar>>>,
) -> PyResult<TropicalMatrix<MAX>> {
    let rows = entries.len();
    let cols = entries.first().map_or(0, Vec::len);
    if entries.iter().any(|row| row.len() != cols) {
        return Err(PyValueError::new_err(
            "tropical matrix rows must have the same length",
        ));
    }
    let values = entries
        .into_iter()
        .flatten()
        .map(|value| match value {
            Some(scalar) => expr_rational(&scalar.0).map(Tropical::Finite),
            None => Ok(Tropical::Infinity),
        })
        .collect::<PyResult<_>>()?;
    TropicalMatrix::new(rows, cols, values, TropicalMatrixLimits::default()).map_err(symrs_error)
}

fn matrix_entries<const MAX: bool>(
    py: Python<'_>,
    m: &TropicalMatrix<MAX>,
) -> PyResult<Vec<Vec<Option<Py<PyAny>>>>> {
    let m = m.as_dense();
    (0..m.rows())
        .map(|i| {
            (0..m.cols())
                .map(|j| m[(i, j)].as_finite().map(|v| fraction(py, v)).transpose())
                .collect()
        })
        .collect()
}
