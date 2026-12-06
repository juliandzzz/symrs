//! Exact Coxeter word operations and equal-parameter Hecke algebra.

use num_bigint::BigInt;
use pyo3::{exceptions::PyValueError, prelude::*};
use symrs::{
    Expr, Symbol,
    math::combinatorics::coxeter::{
        CoxeterElement, CoxeterGroup, CoxeterLimits, CoxeterMatrix, CoxeterType, HeckeAlgebra,
        HeckeElement, KazhdanLusztig, LaurentPolynomial, RootSign,
    },
};
use symrs_algebra::UniPolynomial;

use crate::core::{
    PyExpr,
    latex::{bmatrix, inline_math, latex},
};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCoxeterGroup>()?;
    module.add_class::<PyCoxeterElement>()?;
    module.add_class::<PyHeckeAlgebra>()?;
    module.add_class::<PyHeckeElement>()?;
    Ok(())
}

/// A Coxeter group with zero-based simple-generator indices.
#[pyclass(frozen, name = "CoxeterGroup", module = "symrs.algebra")]
struct PyCoxeterGroup(CoxeterGroup);

#[pymethods]
impl PyCoxeterGroup {
    /// Construct from a Coxeter matrix; an off-diagonal zero denotes infinity.
    #[new]
    #[pyo3(signature = (matrix, *, max_elements=None))]
    fn new(py: Python<'_>, matrix: Vec<Vec<usize>>, max_elements: Option<usize>) -> PyResult<Self> {
        py.detach(|| CoxeterGroup::new(CoxeterMatrix::new(matrix)?))
            .map(|group| Self(limit_group(group, max_elements)))
            .map_err(symrs_error)
    }

    #[staticmethod]
    #[pyo3(signature = (matrix, *, max_elements=None))]
    fn from_cartan(
        py: Python<'_>,
        matrix: Vec<Vec<i64>>,
        max_elements: Option<usize>,
    ) -> PyResult<Self> {
        py.detach(|| CoxeterGroup::from_cartan(&matrix))
            .map(|group| Self(limit_group(group, max_elements)))
            .map_err(symrs_error)
    }

    /// Construct a named type. Give the rank for A, B, D, AffineA, or the braid order for I2.
    #[staticmethod]
    #[pyo3(signature = (family, rank=None, *, max_elements=None))]
    fn of_type(
        py: Python<'_>,
        family: &str,
        rank: Option<usize>,
        max_elements: Option<usize>,
    ) -> PyResult<Self> {
        let kind = coxeter_type(family, rank)?;
        py.detach(|| CoxeterGroup::of_type(kind))
            .map(|group| Self(limit_group(group, max_elements)))
            .map_err(symrs_error)
    }

    #[getter]
    fn matrix(&self) -> Vec<Vec<usize>> {
        self.0.matrix().rows().to_vec()
    }

    #[getter]
    fn rank(&self) -> usize {
        self.0.rank()
    }

    #[getter]
    fn is_finite(&self) -> bool {
        self.0.is_finite()
    }

    fn identity(&self) -> PyCoxeterElement {
        PyCoxeterElement(self.0.identity())
    }

    fn generator(&self, py: Python<'_>, index: usize) -> PyResult<PyCoxeterElement> {
        py.detach(|| self.0.generator(index))
            .map(PyCoxeterElement)
            .map_err(symrs_error)
    }

    fn element(&self, py: Python<'_>, word: Vec<usize>) -> PyResult<PyCoxeterElement> {
        py.detach(|| self.0.element(&word))
            .map(PyCoxeterElement)
            .map_err(symrs_error)
    }

    fn multiply(
        &self,
        py: Python<'_>,
        left: &PyCoxeterElement,
        right: &PyCoxeterElement,
    ) -> PyResult<PyCoxeterElement> {
        py.detach(|| self.0.multiply(&left.0, &right.0))
            .map(PyCoxeterElement)
            .map_err(symrs_error)
    }

    fn inverse(&self, py: Python<'_>, element: &PyCoxeterElement) -> PyResult<PyCoxeterElement> {
        py.detach(|| self.0.inverse(&element.0))
            .map(PyCoxeterElement)
            .map_err(symrs_error)
    }

    fn right_multiply(
        &self,
        py: Python<'_>,
        element: &PyCoxeterElement,
        index: usize,
    ) -> PyResult<PyCoxeterElement> {
        py.detach(|| self.0.right_multiply(&element.0, index))
            .map(PyCoxeterElement)
            .map_err(symrs_error)
    }

    /// The sign, +1 or -1, of the image of the specified simple root.
    fn root_sign(&self, py: Python<'_>, element: &PyCoxeterElement, index: usize) -> PyResult<i8> {
        py.detach(|| self.0.root_sign(&element.0, index))
            .map(|sign| match sign {
                RootSign::Positive => 1,
                RootSign::Negative => -1,
            })
            .map_err(symrs_error)
    }

    fn left_descents(&self, py: Python<'_>, element: &PyCoxeterElement) -> PyResult<Vec<usize>> {
        py.detach(|| self.0.left_descents(&element.0))
            .map_err(symrs_error)
    }

    fn right_descents(&self, py: Python<'_>, element: &PyCoxeterElement) -> PyResult<Vec<usize>> {
        py.detach(|| self.0.right_descents(&element.0))
            .map_err(symrs_error)
    }

    fn bruhat_leq(
        &self,
        py: Python<'_>,
        lower: &PyCoxeterElement,
        upper: &PyCoxeterElement,
    ) -> PyResult<bool> {
        py.detach(|| self.0.bruhat_leq(&lower.0, &upper.0))
            .map_err(symrs_error)
    }

    fn bruhat_interval(
        &self,
        py: Python<'_>,
        lower: &PyCoxeterElement,
        upper: &PyCoxeterElement,
    ) -> PyResult<Vec<PyCoxeterElement>> {
        py.detach(|| {
            self.0
                .bruhat_interval(&lower.0, &upper.0)
                .map(wrap_elements)
        })
        .map_err(symrs_error)
    }

    fn elements(&self, py: Python<'_>) -> PyResult<Vec<PyCoxeterElement>> {
        py.detach(|| self.0.elements().map(wrap_elements))
            .map_err(symrs_error)
    }

    fn elements_up_to_length(
        &self,
        py: Python<'_>,
        maximum: usize,
    ) -> PyResult<Vec<PyCoxeterElement>> {
        py.detach(|| self.0.elements_up_to_length(maximum).map(wrap_elements))
            .map_err(symrs_error)
    }

    /// The length generating polynomial in q of a finite group.
    fn poincare_polynomial(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.poincare_polynomial().map(q_expression))
            .map_err(symrs_error)
    }

    fn poincare_truncation(&self, py: Python<'_>, maximum: usize) -> PyResult<PyExpr> {
        py.detach(|| self.0.poincare_truncation(maximum).map(q_expression))
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            inline_math(&bmatrix(self.0.matrix().rows().iter().map(|row| {
                row.iter().map(|&order| {
                    if order == 0 {
                        r"\infty".to_owned()
                    } else {
                        order.to_string()
                    }
                })
            })))
        })
    }
}

/// A Coxeter element represented by its canonical reduced word.
#[pyclass(frozen, eq, hash, name = "CoxeterElement", module = "symrs.algebra")]
#[derive(PartialEq, Eq, Hash)]
struct PyCoxeterElement(CoxeterElement);

#[pymethods]
impl PyCoxeterElement {
    #[getter]
    fn reduced_word(&self) -> Vec<usize> {
        self.0.reduced_word().to_vec()
    }

    #[getter]
    fn length(&self) -> usize {
        self.0.length()
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&word_latex(&self.0))
    }
}

/// The equal-parameter Hecke algebra with (T_s - v)(T_s + v⁻¹) = 0.
#[pyclass(frozen, name = "HeckeAlgebra", module = "symrs.algebra")]
struct PyHeckeAlgebra(CoxeterGroup);

#[pymethods]
impl PyHeckeAlgebra {
    #[new]
    fn new(group: &PyCoxeterGroup) -> Self {
        Self(group.0.clone())
    }

    fn zero(&self) -> PyHeckeElement {
        PyHeckeElement(HeckeAlgebra::new(&self.0).zero())
    }

    fn one(&self) -> PyHeckeElement {
        PyHeckeElement(HeckeAlgebra::new(&self.0).one())
    }

    fn basis(&self, element: &PyCoxeterElement) -> PyResult<PyHeckeElement> {
        HeckeAlgebra::new(&self.0)
            .basis(&element.0)
            .map(PyHeckeElement)
            .map_err(symrs_error)
    }

    /// Construct an expansion with (Coxeter element, [(v exponent, integer coefficient)]) terms.
    fn element(&self, py: Python<'_>, terms: Vec<HeckeInputTerm>) -> PyResult<PyHeckeElement> {
        let terms: Vec<_> = terms
            .into_iter()
            .map(|(word, coefficient)| (word.borrow(py).0.clone(), coefficient))
            .collect();
        py.detach(|| {
            let terms = terms
                .into_iter()
                .map(|(word, coefficient)| (word, LaurentPolynomial::from_terms(coefficient)));
            HeckeAlgebra::new(&self.0)
                .element(terms)
                .map(PyHeckeElement)
                .map_err(symrs_error)
        })
    }

    fn multiply(
        &self,
        py: Python<'_>,
        left: &PyHeckeElement,
        right: &PyHeckeElement,
    ) -> PyResult<PyHeckeElement> {
        py.detach(|| HeckeAlgebra::new(&self.0).multiply(&left.0, &right.0))
            .map(PyHeckeElement)
            .map_err(symrs_error)
    }

    fn bar(&self, py: Python<'_>, element: &PyHeckeElement) -> PyResult<PyHeckeElement> {
        py.detach(|| HeckeAlgebra::new(&self.0).bar(&element.0))
            .map(PyHeckeElement)
            .map_err(symrs_error)
    }

    fn r_polynomial(
        &self,
        py: Python<'_>,
        lower: &PyCoxeterElement,
        upper: &PyCoxeterElement,
    ) -> PyResult<PyExpr> {
        py.detach(|| {
            HeckeAlgebra::new(&self.0)
                .r_polynomial(&lower.0, &upper.0)
                .map(q_expression)
        })
        .map_err(symrs_error)
    }

    /// The canonical basis element C' indexed by a Coxeter element.
    fn canonical_basis(
        &self,
        py: Python<'_>,
        element: &PyCoxeterElement,
    ) -> PyResult<PyHeckeElement> {
        py.detach(|| {
            KazhdanLusztig::new(&self.0)
                .canonical_basis(&element.0)
                .cloned()
        })
        .map(PyHeckeElement)
        .map_err(symrs_error)
    }

    /// The Kazhdan–Lusztig polynomial P_(lower, upper) in q.
    fn kazhdan_lusztig_polynomial(
        &self,
        py: Python<'_>,
        lower: &PyCoxeterElement,
        upper: &PyCoxeterElement,
    ) -> PyResult<PyExpr> {
        py.detach(|| {
            KazhdanLusztig::new(&self.0)
                .polynomial(&lower.0, &upper.0)
                .map(q_expression)
        })
        .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(r"(T_s-v)(T_s+v^{-1})=0")
    }
}

/// A sparse Hecke expansion in the standard basis.
#[pyclass(frozen, eq, name = "HeckeElement", module = "symrs.algebra")]
#[derive(PartialEq)]
struct PyHeckeElement(HeckeElement);

#[pymethods]
impl PyHeckeElement {
    #[getter]
    fn terms(&self, py: Python<'_>) -> Vec<(PyCoxeterElement, Vec<LaurentTerm>)> {
        py.detach(|| {
            self.0
                .terms()
                .map(|(word, coefficient)| {
                    (PyCoxeterElement(word.clone()), laurent_terms(coefficient))
                })
                .collect()
        })
    }

    /// The Laurent coefficient as (v exponent, integer coefficient) pairs, empty for zero.
    fn coefficient(&self, py: Python<'_>, element: &PyCoxeterElement) -> Vec<LaurentTerm> {
        py.detach(|| {
            self.0
                .coefficient(&element.0)
                .map(laurent_terms)
                .unwrap_or_default()
        })
    }

    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| hecke_latex(&self.0))
    }
}

type LaurentTerm = (BigInt, BigInt);
type HeckeInputTerm = (Py<PyCoxeterElement>, Vec<LaurentTerm>);

fn coxeter_type(family: &str, rank: Option<usize>) -> PyResult<CoxeterType> {
    let kind = match (family, rank) {
        ("A", Some(r)) => CoxeterType::A(r),
        ("B", Some(r)) => CoxeterType::B(r),
        ("D", Some(r)) => CoxeterType::D(r),
        ("I2", Some(m)) => CoxeterType::I2(m),
        ("AffineA", Some(r)) => CoxeterType::AffineA(r),
        ("E6", None) => CoxeterType::E6,
        ("E7", None) => CoxeterType::E7,
        ("E8", None) => CoxeterType::E8,
        ("F4", None) => CoxeterType::F4,
        ("H3", None) => CoxeterType::H3,
        ("H4", None) => CoxeterType::H4,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unsupported Coxeter type or missing/extra rank: {family}"
            )));
        }
    };
    Ok(kind)
}

fn limit_group(group: CoxeterGroup, max_elements: Option<usize>) -> CoxeterGroup {
    match max_elements {
        Some(maximum) => group.with_limits(CoxeterLimits::default().with_max_elements(maximum)),
        None => group,
    }
}

fn wrap_elements(values: Vec<CoxeterElement>) -> Vec<PyCoxeterElement> {
    values.into_iter().map(PyCoxeterElement).collect()
}

fn q_expression(polynomial: UniPolynomial) -> PyExpr {
    PyExpr::from_expr(polynomial.to_polynomial(&Symbol::new("q")).to_expr())
}

fn laurent_terms(coefficient: &LaurentPolynomial) -> Vec<LaurentTerm> {
    coefficient
        .terms()
        .map(|(power, value)| (power.clone(), value.clone()))
        .collect()
}

fn word_latex(element: &CoxeterElement) -> String {
    if element.length() == 0 {
        return "1".into();
    }
    element
        .reduced_word()
        .iter()
        .map(|index| format!("s_{{{index}}}"))
        .collect()
}

fn hecke_latex(element: &HeckeElement) -> PyResult<String> {
    let v = Expr::symbol("v");
    let mut terms = Vec::new();
    for (word, coefficient) in element.terms() {
        let powers = coefficient
            .terms()
            .map(|(power, value)| {
                Expr::pow(v.clone(), power.clone())
                    .map(|monomial| Expr::mul([Expr::integer(value.clone()), monomial]))
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(symrs_error)?;
        let coefficient = latex(&Expr::add(powers));
        let word = word_latex(word);
        terms.push(format!(r"\left({coefficient}\right)\,T_{{{word}}}"));
    }
    Ok(inline_math(&if terms.is_empty() {
        "0".into()
    } else {
        terms.join(" + ")
    }))
}
