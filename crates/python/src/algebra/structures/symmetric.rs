//! Stable symmetric functions and exact Macdonald/Hall–Littlewood coefficients.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use pyo3::{exceptions::PyValueError, prelude::*};
use symrs::math::combinatorics::symmetric::qsym::{self, Composition, Fundamental, NSym, QSym};
use symrs::math::combinatorics::symmetric::{
    SymmetricBasis, SymmetricFunction,
    macdonald::{self, MacdonaldPolynomial},
};
use symrs::math::hopf::{
    HopfLimits,
    core::{GradedConnectedHopf, HopfElement},
};
use symrs_algebra::RationalFunction;

use crate::coerce::{fraction, rational};
use crate::core::{
    PyExpr,
    latex::{inline_math, latex, rational_latex},
};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySymmetricFunction>()?;
    module.add_class::<PyMacdonaldPolynomial>()?;
    module.add_class::<PyQSym>()?;
    module.add_class::<PyNSym>()?;
    module.add_function(wrap_pyfunction!(littlewood_richardson, module)?)?;
    module.add_function(wrap_pyfunction!(skew_schur, module)?)?;
    module.add_function(wrap_pyfunction!(macdonald_p, module)?)?;
    module.add_function(wrap_pyfunction!(hall_littlewood_p, module)?)?;
    Ok(())
}

/// A sparse symmetric function in a classical basis of the stable ring.
#[pyclass(frozen, eq, name = "SymmetricFunction", module = "symrs.algebra")]
#[derive(PartialEq)]
struct PySymmetricFunction(SymmetricFunction);

#[pymethods]
impl PySymmetricFunction {
    /// Construct a basis element. Parts are positive and in nonincreasing order.
    #[new]
    fn new(py: Python<'_>, basis: &str, partition: Vec<usize>) -> PyResult<Self> {
        let basis = parse_basis(basis)?;
        py.detach(|| SymmetricFunction::basis_element(basis, &partition))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Sum indexed terms with exact rational coefficients.
    #[staticmethod]
    fn from_terms(py: Python<'_>, basis: &str, terms: Vec<IndexedTerm>) -> PyResult<Self> {
        let basis = parse_basis(basis)?;
        let terms = rational_terms(py, terms)?;
        py.detach(|| SymmetricFunction::from_terms(basis, terms))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn basis(&self) -> &'static str {
        basis_name(self.0.basis()).0
    }

    #[getter]
    fn degree(&self) -> usize {
        self.0.degree()
    }

    /// The nonzero terms as (partition, Fraction) pairs.
    #[getter]
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<IndexedTerm>> {
        self.0
            .terms()
            .map(|(index, coefficient)| Ok((index.to_vec(), fraction(py, coefficient)?)))
            .collect()
    }

    fn coefficient(&self, py: Python<'_>, partition: Vec<usize>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.coefficient(&partition))
    }

    /// Rewrite in monomial, power_sum, elementary, complete, or schur basis.
    fn convert(&self, py: Python<'_>, basis: &str) -> PyResult<Self> {
        let basis = parse_basis(basis)?;
        py.detach(|| self.0.convert(basis))
            .map(Self)
            .map_err(symrs_error)
    }

    fn multiply(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.multiply(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn hall_pairing(&self, py: Python<'_>, other: &Self) -> PyResult<Py<PyAny>> {
        let value = py
            .detach(|| self.0.hall_pairing(&other.0))
            .map_err(symrs_error)?;
        fraction(py, &value)
    }

    fn omega(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.omega()).map(Self).map_err(symrs_error)
    }

    fn adams(&self, py: Python<'_>, order: usize) -> PyResult<Self> {
        py.detach(|| self.0.adams(order))
            .map(Self)
            .map_err(symrs_error)
    }

    fn plethysm(&self, py: Python<'_>, inner: &Self) -> PyResult<Self> {
        py.detach(|| self.0.plethysm(&inner.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| indexed_latex(self.0.terms(), basis_name(self.0.basis()).1))
    }
}

/// A homogeneous monomial expansion whose coefficients are exact in q and t.
#[pyclass(frozen, eq, name = "MacdonaldPolynomial", module = "symrs.algebra")]
#[derive(PartialEq)]
struct PyMacdonaldPolynomial(MacdonaldPolynomial);

#[pymethods]
impl PyMacdonaldPolynomial {
    #[getter]
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<(Vec<usize>, PyExpr)>> {
        py.detach(|| {
            self.0
                .terms()
                .map(|(index, value)| Ok((index.to_vec(), coefficient_expr(value)?)))
                .collect()
        })
    }

    /// Return the coefficient of a monomial basis index, or None if absent.
    fn coefficient(&self, py: Python<'_>, partition: Vec<usize>) -> PyResult<Option<PyExpr>> {
        py.detach(|| {
            self.0
                .coefficient(&partition)
                .map(coefficient_expr)
                .transpose()
        })
    }

    /// Specialize at exact rational q and t, rejecting poles of the reduced coefficients.
    fn evaluate(
        &self,
        py: Python<'_>,
        q: &Bound<'_, PyAny>,
        t: &Bound<'_, PyAny>,
    ) -> PyResult<PySymmetricFunction> {
        let (q, t) = (rational(q)?, rational(t)?);
        py.detach(|| self.0.evaluate(&q, &t))
            .map(PySymmetricFunction)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let terms = self
                .0
                .terms()
                .map(|(index, value)| {
                    let coefficient = value.to_expr().map_err(symrs_error)?;
                    Ok(format!(
                        r"\left({})\right)\,{}",
                        latex(&coefficient),
                        basis_latex("m", index)
                    ))
                })
                .collect::<PyResult<Vec<_>>>()?;
            Ok(inline_math(&terms.join(" + ")))
        })
    }
}

/// An element of QSym in the monomial basis M.
#[pyclass(frozen, eq, name = "QSym", module = "symrs.algebra")]
#[derive(PartialEq)]
struct PyQSym(CompositionExpansion);

#[pymethods]
impl PyQSym {
    /// Construct M_composition. Parts are positive, and the empty composition gives the unit.
    #[new]
    fn new(composition: Vec<usize>) -> PyResult<Self> {
        Composition::new(composition)
            .map(HopfElement::basis)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Construct an exact expansion from monomial or fundamental terms.
    #[staticmethod]
    #[pyo3(signature = (terms, *, basis="monomial"))]
    fn from_terms(py: Python<'_>, terms: Vec<IndexedTerm>, basis: &str) -> PyResult<Self> {
        let terms = rational_terms(py, terms)?;
        py.detach(|| match basis {
            "monomial" => composition_expansion(terms).map(Self),
            "fundamental" => {
                let fundamentals = composition_expansion::<Fundamental>(terms)?;
                qsym::to_monomial(&fundamentals, HopfLimits::default())
                    .map(Self)
                    .map_err(symrs_error)
            }
            _ => Err(PyValueError::new_err(format!(
                "unknown QSym basis: {basis}"
            ))),
        })
    }

    #[getter]
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<IndexedTerm>> {
        composition_terms(py, &self.0)
    }

    /// Return the expansion in the fundamental basis F.
    fn fundamental_terms(&self, py: Python<'_>) -> PyResult<Vec<IndexedTerm>> {
        let terms = py
            .detach(|| qsym::to_fundamental(&self.0, HopfLimits::default()))
            .map_err(symrs_error)?;
        terms
            .terms()
            .map(|(index, value)| Ok((index.index().parts().to_vec(), fraction(py, value)?)))
            .collect()
    }

    fn multiply(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| QSym.multiply(&self.0, &other.0, HopfLimits::default()))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return the coproduct as (left composition, right composition, Fraction) triples.
    fn coproduct(&self, py: Python<'_>) -> PyResult<Vec<CoproductTerm>> {
        coproduct_terms(py, &QSym, &self.0)
    }

    fn antipode(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| QSym.antipode(&self.0, HopfLimits::default()))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Pair an element of QSym with NSym in the graded dual bases M and H.
    fn pair(&self, py: Python<'_>, other: &PyNSym) -> PyResult<Py<PyAny>> {
        fraction(py, &py.detach(|| qsym::pair(&self.0, &other.0)))
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            indexed_latex(
                self.0.terms().map(|(index, value)| (index.parts(), value)),
                "M",
            )
        })
    }
}

/// An element of NSym in the complete-function basis H.
#[pyclass(frozen, eq, name = "NSym", module = "symrs.algebra")]
#[derive(PartialEq)]
struct PyNSym(CompositionExpansion);

#[pymethods]
impl PyNSym {
    /// Construct H_composition. Parts are positive, and the empty composition gives the unit.
    #[new]
    fn new(composition: Vec<usize>) -> PyResult<Self> {
        Composition::new(composition)
            .map(HopfElement::basis)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn from_terms(py: Python<'_>, terms: Vec<IndexedTerm>) -> PyResult<Self> {
        let terms = rational_terms(py, terms)?;
        py.detach(|| composition_expansion(terms)).map(Self)
    }

    #[getter]
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<IndexedTerm>> {
        composition_terms(py, &self.0)
    }

    fn multiply(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| NSym.multiply(&self.0, &other.0, HopfLimits::default()))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return the coproduct as (left composition, right composition, Fraction) triples.
    fn coproduct(&self, py: Python<'_>) -> PyResult<Vec<CoproductTerm>> {
        coproduct_terms(py, &NSym, &self.0)
    }

    fn antipode(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| NSym.antipode(&self.0, HopfLimits::default()))
            .map(Self)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            indexed_latex(
                self.0.terms().map(|(index, value)| (index.parts(), value)),
                "H",
            )
        })
    }
}

/// Return the coefficient of s_outer in s_left times s_right.
#[pyfunction]
fn littlewood_richardson(
    py: Python<'_>,
    left: Vec<usize>,
    right: Vec<usize>,
    outer: Vec<usize>,
) -> PyResult<BigInt> {
    py.detach(|| {
        symrs::math::combinatorics::symmetric::littlewood_richardson(&left, &right, &outer)
    })
    .map_err(symrs_error)
}

/// Expand the skew Schur function indexed by outer / inner.
#[pyfunction]
fn skew_schur(
    py: Python<'_>,
    outer: Vec<usize>,
    inner: Vec<usize>,
) -> PyResult<PySymmetricFunction> {
    py.detach(|| symrs::math::combinatorics::symmetric::skew_schur(&outer, &inner))
        .map(PySymmetricFunction)
        .map_err(symrs_error)
}

/// Return the monic Macdonald P polynomial as a monomial expansion over Q(q,t).
#[pyfunction]
fn macdonald_p(py: Python<'_>, partition: Vec<usize>) -> PyResult<PyMacdonaldPolynomial> {
    py.detach(|| macdonald::macdonald_p(&partition))
        .map(PyMacdonaldPolynomial)
        .map_err(symrs_error)
}

/// Return the monic Hall–Littlewood P polynomial; its coefficients do not depend on q.
#[pyfunction]
fn hall_littlewood_p(py: Python<'_>, partition: Vec<usize>) -> PyResult<PyMacdonaldPolynomial> {
    py.detach(|| macdonald::hall_littlewood_p(&partition))
        .map(PyMacdonaldPolynomial)
        .map_err(symrs_error)
}

type IndexedTerm = (Vec<usize>, Py<PyAny>);
type RationalTerm = (Vec<usize>, BigRational);
type CoproductTerm = (Vec<usize>, Vec<usize>, Py<PyAny>);
type CompositionExpansion = HopfElement<Composition>;

const BASES: [SymmetricBasis; 5] = [
    SymmetricBasis::Monomial,
    SymmetricBasis::PowerSum,
    SymmetricBasis::Elementary,
    SymmetricBasis::Complete,
    SymmetricBasis::Schur,
];

fn parse_basis(name: &str) -> PyResult<SymmetricBasis> {
    BASES
        .into_iter()
        .find(|&basis| basis_name(basis).0 == name)
        .ok_or_else(|| PyValueError::new_err(format!("unknown symmetric-function basis: {name}")))
}

fn basis_name(basis: SymmetricBasis) -> (&'static str, &'static str) {
    match basis {
        SymmetricBasis::Monomial => ("monomial", "m"),
        SymmetricBasis::PowerSum => ("power_sum", "p"),
        SymmetricBasis::Elementary => ("elementary", "e"),
        SymmetricBasis::Complete => ("complete", "h"),
        SymmetricBasis::Schur => ("schur", "s"),
    }
}

fn coefficient_expr(value: &RationalFunction) -> PyResult<PyExpr> {
    value.to_expr().map(PyExpr::from_expr).map_err(symrs_error)
}

fn rational_terms(py: Python<'_>, terms: Vec<IndexedTerm>) -> PyResult<Vec<RationalTerm>> {
    terms
        .into_iter()
        .map(|(index, coefficient)| Ok((index, rational(coefficient.bind(py))?)))
        .collect()
}

fn composition_expansion<B: From<Composition> + Ord>(
    terms: Vec<RationalTerm>,
) -> PyResult<HopfElement<B>> {
    terms
        .into_iter()
        .map(|(index, coefficient)| {
            Composition::new(index)
                .map(|index| (index.into(), coefficient))
                .map_err(symrs_error)
        })
        .collect()
}

fn composition_terms(
    py: Python<'_>,
    expansion: &CompositionExpansion,
) -> PyResult<Vec<IndexedTerm>> {
    expansion
        .terms()
        .map(|(index, coefficient)| Ok((index.parts().to_vec(), fraction(py, coefficient)?)))
        .collect()
}

fn coproduct_terms(
    py: Python<'_>,
    algebra: &(impl GradedConnectedHopf<Basis = Composition> + Sync),
    value: &CompositionExpansion,
) -> PyResult<Vec<CoproductTerm>> {
    let expansion = py
        .detach(|| algebra.coproduct(value, HopfLimits::default()))
        .map_err(symrs_error)?;
    expansion
        .terms()
        .map(|((left, right), coefficient)| {
            Ok((
                left.parts().to_vec(),
                right.parts().to_vec(),
                fraction(py, coefficient)?,
            ))
        })
        .collect()
}

fn indexed_latex<'a>(
    terms: impl Iterator<Item = (&'a [usize], &'a BigRational)>,
    letter: &str,
) -> String {
    let mut body = String::new();
    for (index, coefficient) in terms {
        if coefficient.is_negative() {
            body.push_str(" - ");
        } else if !body.is_empty() {
            body.push_str(" + ");
        }
        let magnitude = coefficient.abs();
        if index.is_empty() || magnitude.numer() != magnitude.denom() {
            body.push_str(&rational_latex(&magnitude));
        }
        if !index.is_empty() {
            body.push_str(&basis_latex(letter, index));
        }
    }
    if body.is_empty() {
        body.push_str(&rational_latex(&BigRational::zero()));
    }
    inline_math(body.trim())
}

fn basis_latex(letter: &str, partition: &[usize]) -> String {
    if partition.is_empty() {
        return "1".into();
    }
    let index = partition
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    format!("{letter}_{{{index}}}")
}
