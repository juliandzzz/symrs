//! Exact symbols and formal coproducts of hyperlogarithms.

use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs_hep::hyperlog::coproduct::{GoncharovCoproduct, IteratedIntegral};
use symrs_hep::hyperlog::symbol::{
    SymbolCoproduct, SymbolExpr, SymbolWord,
    classical_polylog_symbol as rust_classical_polylog_symbol,
};

use crate::core::{Expr, PyExpr};
use crate::support::symrs_error;

use super::super::rational_object;
use super::{PyHyperlogExpr, PyHyperlogWord};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySymbolWord>()?;
    m.add_class::<PySymbolExpr>()?;
    m.add_class::<PySymbolCoproduct>()?;
    m.add_class::<PyGoncharovCoproduct>()?;
    m.add_function(wrap_pyfunction!(classical_polylog_symbol, m)?)?;
    Ok(())
}

/// An ordered tensor of monic irreducible polynomial factors over the rationals.
#[pyclass(frozen, eq, hash, name = "SymbolWord", module = "symrs.hep")]
#[derive(Eq, Hash, PartialEq)]
struct PySymbolWord(SymbolWord);

#[pymethods]
impl PySymbolWord {
    /// Constructs a word from irreducible factors, up to rational units.
    #[new]
    fn new(py: Python<'_>, factors: &Bound<'_, PyAny>) -> PyResult<Self> {
        let factors = read_entries(factors)?;
        py.detach(|| SymbolWord::new(factors))
            .map(Self)
            .map_err(symrs_error)
    }

    /// The canonical polynomial factors as expressions in tensor order.
    #[getter]
    fn factors(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| {
            self.0
                .factors()
                .map(|factor| PyExpr::from_expr(factor.to_expr()))
                .collect()
        })
    }

    /// The number of tensor slots.
    #[getter]
    fn weight(&self) -> usize {
        self.0.weight()
    }
}

/// An exact rational linear combination of tensor words.
#[pyclass(frozen, eq, name = "SymbolExpr", module = "symrs.hep")]
#[derive(Eq, PartialEq)]
struct PySymbolExpr(SymbolExpr);

#[pymethods]
impl PySymbolExpr {
    /// Builds the zero symbol or combines `(SymbolWord, rational)` terms.
    #[new]
    #[pyo3(signature = (terms = None))]
    fn new(py: Python<'_>, terms: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let Some(terms) = terms else {
            return Ok(Self(SymbolExpr::new()));
        };
        let terms = terms
            .try_iter()?
            .map(|term| {
                let (word, coeff) =
                    term?.extract::<(PyRef<'_, PySymbolWord>, Bound<'_, PyAny>)>()?;
                Ok((word.0.clone(), PyExpr::coerce_rational(&coeff)?))
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(py.detach(|| {
            let mut symbol = SymbolExpr::new();
            for (word, coefficient) in terms {
                symbol.add_term(word, coefficient);
            }
            Self(symbol)
        }))
    }

    /// Expands a tensor of nonzero rational functions into canonical words.
    #[staticmethod]
    fn from_tensor(py: Python<'_>, letters: &Bound<'_, PyAny>) -> PyResult<Self> {
        let letters = read_entries(letters)?;
        py.detach(|| SymbolExpr::from_tensor(letters))
            .map(Self)
            .map_err(symrs_error)
    }

    /// The `(word, Fraction)` terms in canonical word order.
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<(PySymbolWord, Py<PyAny>)>> {
        self.0
            .terms()
            .map(|(word, coefficient)| {
                Ok((
                    PySymbolWord(word.clone()),
                    rational_object(py, coefficient)?,
                ))
            })
            .collect()
    }

    /// Whether this symbol has no nonzero terms.
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    /// Multiplies symbols by shuffling their words with multiplicities.
    fn shuffle(&self, py: Python<'_>, other: &Self) -> Self {
        Self(py.detach(|| self.0.shuffle(&other.0)))
    }

    /// Adds two symbols term by term.
    fn __add__(&self, py: Python<'_>, other: &Self) -> Self {
        py.detach(|| {
            let mut symbol = self.0.clone();
            for (word, coefficient) in other.0.terms() {
                symbol.add_term(word.clone(), coefficient.clone());
            }
            Self(symbol)
        })
    }

    /// Multiplies two symbols by shuffle.
    fn __mul__(&self, py: Python<'_>, other: &Self) -> Self {
        self.shuffle(py, other)
    }

    /// Checks the adjacent dlog-wedge equations; unlisted variables are held constant.
    fn is_integrable(&self, py: Python<'_>, variables: &Bound<'_, PyAny>) -> PyResult<bool> {
        let variables = PyExpr::coerce_symbols(variables)?;
        py.detach(|| self.0.is_integrable(&variables))
            .map_err(symrs_error)
    }

    /// Whether the first slots are canonical factors of the allowed rational entries.
    fn first_entries_allowed(&self, py: Python<'_>, allowed: &Bound<'_, PyAny>) -> PyResult<bool> {
        let allowed = read_entries(allowed)?;
        py.detach(|| self.0.first_entries_allowed(&allowed))
            .map_err(symrs_error)
    }

    /// Splits the tensor words at every boundary, including the unit splits.
    fn deconcatenate(&self, py: Python<'_>) -> PySymbolCoproduct {
        PySymbolCoproduct(py.detach(|| self.0.deconcatenate()))
    }
}

/// The deconcatenation coproduct of a symbol, not that of the underlying integral.
#[pyclass(frozen, eq, name = "SymbolCoproduct", module = "symrs.hep")]
#[derive(Eq, PartialEq)]
struct PySymbolCoproduct(SymbolCoproduct);

#[pymethods]
impl PySymbolCoproduct {
    /// The `(left_word, right_word, Fraction)` terms in canonical order.
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<PySymbolCoproductTerm>> {
        self.0
            .terms()
            .map(|((left, right), coefficient)| {
                Ok((
                    PySymbolWord(left.clone()),
                    PySymbolWord(right.clone()),
                    rational_object(py, coefficient)?,
                ))
            })
            .collect()
    }

    /// Keeps only terms with the requested weights.
    fn project(&self, py: Python<'_>, left_weight: usize, right_weight: usize) -> Self {
        Self(py.detach(|| self.0.project(left_weight, right_weight)))
    }
}

/// A formal rational linear combination of pairs of iterated-integral factors.
#[pyclass(frozen, eq, name = "GoncharovCoproduct", module = "symrs.hep")]
#[derive(Eq, PartialEq)]
struct PyGoncharovCoproduct(GoncharovCoproduct);

#[pymethods]
impl PyGoncharovCoproduct {
    /// The `(left, right, Fraction)` terms. Each integral is `(start, letters, end)`
    /// in Chen order, nearest the start first. The left unit is `None`; the right
    /// factor is a list of integrals in product order, with `[]` for the unit.
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<PyGoncharovCoproductTerm>> {
        self.0
            .terms()
            .map(|(term, coefficient)| {
                Ok((
                    term.left().map(python_integral),
                    term.right().iter().map(python_integral).collect(),
                    rational_object(py, coefficient)?,
                ))
            })
            .collect()
    }

    /// Keeps only terms with the requested left-integral and right-product weights.
    fn project(&self, py: Python<'_>, left_weight: usize, right_weight: usize) -> Self {
        Self(py.detach(|| self.0.project(left_weight, right_weight)))
    }
}

/// Computes the exact symbol of `Li_weight(argument)` for positive `weight`.
#[pyfunction]
fn classical_polylog_symbol(
    py: Python<'_>,
    weight: usize,
    argument: &Bound<'_, PyAny>,
) -> PyResult<PySymbolExpr> {
    let argument = PyExpr::coerce_expr(argument)?;
    py.detach(|| rust_classical_polylog_symbol(weight, &argument))
        .map(PySymbolExpr)
        .map_err(symrs_error)
}

#[pymethods]
impl PyHyperlogWord {
    /// Extracts the exact tensor symbol at `argument`.
    fn symbol(&self, py: Python<'_>, argument: &Bound<'_, PyAny>) -> PyResult<PySymbolExpr> {
        let argument = PyExpr::coerce_expr(argument)?;
        py.detach(|| self.inner.symbol(&argument))
            .map(PySymbolExpr)
            .map_err(symrs_error)
    }

    /// Enumerates the formal subsequence coproduct at `argument`, including unit splits.
    /// This enumerates `2**weight` subsets before combining equal terms.
    fn coproduct(
        &self,
        py: Python<'_>,
        argument: &Bound<'_, PyAny>,
    ) -> PyResult<PyGoncharovCoproduct> {
        let argument = PyExpr::coerce_expr(argument)?;
        Ok(PyGoncharovCoproduct(
            py.detach(|| self.inner.coproduct(&argument)),
        ))
    }
}

#[pymethods]
impl PyHyperlogExpr {
    /// Extracts the exact tensor symbol by rational linearity at `argument`.
    fn symbol(&self, py: Python<'_>, argument: &Bound<'_, PyAny>) -> PyResult<PySymbolExpr> {
        let argument = PyExpr::coerce_expr(argument)?;
        py.detach(|| self.inner.symbol(&argument))
            .map(PySymbolExpr)
            .map_err(symrs_error)
    }

    /// Computes the formal coproduct by rational linearity at `argument`.
    /// Each word of weight `w` contributes `2**w` subsets before collection.
    fn coproduct(
        &self,
        py: Python<'_>,
        argument: &Bound<'_, PyAny>,
    ) -> PyResult<PyGoncharovCoproduct> {
        let argument = PyExpr::coerce_expr(argument)?;
        py.detach(|| self.inner.coproduct(&argument))
            .map(PyGoncharovCoproduct)
            .map_err(symrs_error)
    }
}

type PySymbolCoproductTerm = (PySymbolWord, PySymbolWord, Py<PyAny>);
type PyIteratedIntegral = (PyExpr, Vec<PyExpr>, PyExpr);
type PyGoncharovCoproductTerm = (
    Option<PyIteratedIntegral>,
    Vec<PyIteratedIntegral>,
    Py<PyAny>,
);

fn read_entries(entries: &Bound<'_, PyAny>) -> PyResult<Vec<Expr>> {
    entries
        .try_iter()?
        .map(|entry| PyExpr::coerce_expr(&entry?))
        .collect()
}

fn python_integral(integral: &IteratedIntegral) -> PyIteratedIntegral {
    (
        PyExpr::from_expr(integral.start().clone()),
        integral
            .letters()
            .iter()
            .cloned()
            .map(PyExpr::from_expr)
            .collect(),
        PyExpr::from_expr(integral.end().clone()),
    )
}
