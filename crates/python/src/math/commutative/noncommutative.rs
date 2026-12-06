//! Ordered words and certified two-sided Groebner bases over the rationals.

use num_traits::{One, Signed};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyString, PyTuple};
use symrs_algebra::noncommutative_groebner::{
    NcGroebnerBasis, NcGroebnerLimits, NcMonomialOrder, NcPolynomial, NcWord,
};

use crate::coerce as exact;
use crate::core::latex::{inline_math, rational_latex, symbol_latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyNcPolynomial>()?;
    module.add_class::<PyNcGroebnerLimits>()?;
    module.add_class::<PyNcGroebnerBasis>()?;
    module.add_function(wrap_pyfunction!(nc_groebner_basis, module)?)
}

type Term = (Py<PyTuple>, Py<PyAny>);

fn nc_polynomial_latex(polynomial: &NcPolynomial) -> String {
    let mut body = String::new();
    for (word, coefficient) in polynomial.terms().rev() {
        if coefficient.is_negative() {
            body.push_str(if body.is_empty() { "-" } else { " - " });
        } else if !body.is_empty() {
            body.push_str(" + ");
        }
        let magnitude = coefficient.abs();
        if word.letters().is_empty() || !magnitude.is_one() {
            body.push_str(&rational_latex(&magnitude));
            if !word.letters().is_empty() {
                body.push_str(r"\,");
            }
        }
        body.push_str(
            &word
                .letters()
                .iter()
                .map(|letter| symbol_latex(letter.name()))
                .collect::<Vec<_>>()
                .join(r"\,"),
        );
    }
    if body.is_empty() {
        "0".to_owned()
    } else {
        body
    }
}

/// Sparse free-associative polynomial over Q, from (word, coefficient) pairs.
/// A word is an iterable of letters in multiplication order; () is the unit word.
#[pyclass(frozen, eq, name = "NcPolynomial", module = "symrs.commutative")]
#[derive(PartialEq)]
struct PyNcPolynomial(NcPolynomial);

#[pymethods]
impl PyNcPolynomial {
    fn _repr_latex_(&self) -> String {
        inline_math(&nc_polynomial_latex(&self.0))
    }

    #[new]
    #[pyo3(signature = (terms=None))]
    fn new(py: Python<'_>, terms: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let Some(terms) = terms else {
            return Ok(Self(NcPolynomial::zero()));
        };
        let terms = terms
            .try_iter()?
            .map(|term| {
                let (word, coefficient): (Bound<'_, PyAny>, Bound<'_, PyAny>) = term?.extract()?;
                if word.is_instance_of::<PyString>() {
                    return Err(PyTypeError::new_err(
                        "a word must be an iterable of letters, not a string",
                    ));
                }
                Ok((
                    NcWord::new(exact::symbols(&word)?),
                    exact::rational(&coefficient)?,
                ))
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self(py.detach(move || NcPolynomial::from_terms(terms))))
    }

    /// Nonzero (word, Fraction) terms in ascending degree-lexicographic order.
    #[getter]
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<Term>> {
        self.0
            .terms()
            .map(|(word, coefficient)| {
                let word = PyTuple::new(py, word.letters().iter().map(|letter| letter.name()))?;
                Ok((word.unbind(), exact::fraction(py, coefficient)?))
            })
            .collect()
    }

    /// Multiply every coefficient by an exact rational scalar.
    fn scale(&self, py: Python<'_>, coefficient: &Bound<'_, PyAny>) -> PyResult<Self> {
        let coefficient = exact::rational(coefficient)?;
        Ok(Self(py.detach(|| self.0.scale(&coefficient))))
    }

    fn __bool__(&self) -> bool {
        !self.0.is_zero()
    }

    fn __add__(&self, py: Python<'_>, other: &Self) -> Self {
        Self(py.detach(|| &self.0 + &other.0))
    }

    fn __sub__(&self, py: Python<'_>, other: &Self) -> Self {
        Self(py.detach(|| &self.0 - &other.0))
    }

    fn __mul__(&self, py: Python<'_>, other: &Self) -> Self {
        Self(py.detach(|| &self.0 * &other.0))
    }
}

/// Bounds on word degree, rule count, and steps for exact completion and reduction.
#[pyclass(frozen, name = "NcGroebnerLimits", module = "symrs.commutative")]
struct PyNcGroebnerLimits(NcGroebnerLimits);

#[pymethods]
impl PyNcGroebnerLimits {
    #[new]
    fn new(max_degree: usize, max_basis_size: usize, max_steps: usize) -> Self {
        Self(NcGroebnerLimits::new(max_degree, max_basis_size, max_steps))
    }
}

/// A certified two-sided Groebner basis in the chosen word order.
#[pyclass(frozen, name = "NcGroebnerBasis", module = "symrs.commutative")]
struct PyNcGroebnerBasis(NcGroebnerBasis);

#[pymethods]
impl PyNcGroebnerBasis {
    fn _repr_latex_(&self) -> String {
        let polynomials = self.0.polynomials();
        let count = polynomials.len();
        let entries = polynomials
            .take(16)
            .map(nc_polynomial_latex)
            .collect::<Vec<_>>()
            .join(r",\quad ");
        let suffix = if count > 16 { r",\quad \ldots" } else { "" };
        inline_math(&format!(r"\left\{{{entries}{suffix}\right\}}"))
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Noncommutative Gröbner basis",
            "Complete two-sided basis over the rationals",
            &[("Polynomials", self.0.polynomials().len().to_string())],
        )
    }

    /// Monic polynomials of the completed basis.
    #[getter]
    fn polynomials(&self) -> Vec<PyNcPolynomial> {
        self.0.polynomials().cloned().map(PyNcPolynomial).collect()
    }

    /// Return the unique normal form modulo the two-sided ideal.
    fn normal_form(&self, py: Python<'_>, polynomial: &PyNcPolynomial) -> PyResult<PyNcPolynomial> {
        py.detach(|| self.0.normal_form(&polynomial.0))
            .map(PyNcPolynomial)
            .map_err(symrs_error)
    }

    /// Test membership in the two-sided ideal.
    fn contains(&self, py: Python<'_>, polynomial: &PyNcPolynomial) -> PyResult<bool> {
        py.detach(|| self.0.contains(&polynomial.0))
            .map_err(symrs_error)
    }
}

/// Complete the two-sided basis, or raise ValueError if a work limit is exceeded.
#[pyfunction]
#[pyo3(signature = (generators, *, order="degree_lex", limits=None))]
fn nc_groebner_basis(
    py: Python<'_>,
    generators: &Bound<'_, PyAny>,
    order: &str,
    limits: Option<&PyNcGroebnerLimits>,
) -> PyResult<PyNcGroebnerBasis> {
    let order = match order {
        "degree_lex" => NcMonomialOrder::DegreeLex,
        "degree_right_lex" => NcMonomialOrder::DegreeRightLex,
        _ => {
            return Err(PyValueError::new_err(
                "order must be degree_lex or degree_right_lex",
            ));
        }
    };
    let generators = generators
        .try_iter()?
        .map(|item| Ok(item?.cast::<PyNcPolynomial>()?.get().0.clone()))
        .collect::<PyResult<Vec<_>>>()?;
    let limits = limits.map_or_else(NcGroebnerLimits::default, |limits| limits.0);
    py.detach(move || NcGroebnerBasis::compute_with_limits(generators, order, limits))
        .map(PyNcGroebnerBasis)
        .map_err(symrs_error)
}
