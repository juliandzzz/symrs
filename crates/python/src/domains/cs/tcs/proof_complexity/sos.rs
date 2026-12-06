//! Positivstellensatz identities and exact LDL positivity certificates.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use pyo3::prelude::*;
use symrs::Polynomial;
use symrs_tcs::proof_complexity as native;

use crate::algebra::poly::PyPolynomial;
use crate::coerce::{fraction, items};
use crate::core::latex::{inline_math, latex, rational_latex};
use crate::display::html;
use crate::support::type_error;

use super::super::{PyTcsLimits, limits_or_default, tcs_error};
use super::{
    bounded_table, polynomial_latex, read_polynomial, read_polynomials, read_rational_matrix,
    read_rationals, write_polynomial, write_polynomials, write_rational_matrix, write_rationals,
};

type PyLdlFactors = (Vec<Vec<Py<PyAny>>>, Vec<Py<PyAny>>);

/// Equations `h = 0` and weak inequalities `g >= 0` over the reals.
#[pyclass(
    frozen,
    from_py_object,
    name = "SosConstraints",
    module = "symrs.tcs.proof_complexity"
)]
#[derive(Clone)]
pub(super) struct SosConstraints {
    equalities: Vec<Polynomial>,
    inequalities: Vec<Polynomial>,
}

#[pymethods]
impl SosConstraints {
    #[new]
    #[pyo3(signature = (*, equalities=None, inequalities=None))]
    fn new(
        equalities: Option<&Bound<'_, PyAny>>,
        inequalities: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Ok(Self {
            equalities: read_optional_polynomials(equalities)?,
            inequalities: read_optional_polynomials(inequalities)?,
        })
    }

    /// Equality generators `h = 0`, in verification order.
    #[getter]
    fn equalities(&self) -> PyResult<Vec<PyPolynomial>> {
        write_polynomials(self.equalities.iter().cloned())
    }

    /// Inequality generators `g >= 0`, in verification order.
    #[getter]
    fn inequalities(&self) -> PyResult<Vec<PyPolynomial>> {
        write_polynomials(self.inequalities.iter().cloned())
    }

    /// HTML summary for Jupyter/IPython rich display.
    fn _repr_html_(&self) -> String {
        let rows = vec![
            ("Equalities", self.equalities.len().to_string()),
            ("Inequalities", self.inequalities.len().to_string()),
        ];
        format!(
            "{}{}{}",
            html::card(
                "SosConstraints",
                "Equations h = 0 and inequalities g >= 0",
                &rows,
            ),
            html::details(
                &format!("Equalities ({})", self.equalities.len()),
                &bounded_table(
                    &["#", "Polynomial"],
                    &self.equalities,
                    |index, polynomial| { vec![index.to_string(), polynomial_latex(polynomial)] }
                ),
            ),
            html::details(
                &format!("Inequalities ({})", self.inequalities.len()),
                &bounded_table(
                    &["#", "Polynomial"],
                    &self.inequalities,
                    |index, polynomial| { vec![index.to_string(), polynomial_latex(polynomial)] }
                ),
            ),
        )
    }
}

impl SosConstraints {
    pub(super) fn native(&self) -> native::SosConstraints<'_> {
        native::SosConstraints {
            equalities: &self.equalities,
            inequalities: &self.inequalities,
        }
    }
}

/// One term `weight * polynomial^2` with a nonnegative rational weight.
#[pyclass(
    frozen,
    from_py_object,
    name = "WeightedSquare",
    module = "symrs.tcs.proof_complexity"
)]
#[derive(Clone)]
pub(super) struct WeightedSquare(native::WeightedSquare);

#[pymethods]
impl WeightedSquare {
    #[new]
    fn new(weight: &Bound<'_, PyAny>, polynomial: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(native::WeightedSquare {
            weight: crate::coerce::rational(weight)?,
            polynomial: read_polynomial(polynomial)?,
        }))
    }

    /// Exact nonnegative rational weight.
    #[getter]
    fn weight(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.weight)
    }

    /// Squared polynomial multiplier.
    #[getter]
    fn polynomial(&self) -> PyResult<PyPolynomial> {
        write_polynomial(self.0.polynomial.clone())
    }

    /// HTML summary for Jupyter/IPython rich display.
    fn _repr_html_(&self) -> String {
        let rows = vec![
            ("Weight", inline_math(&rational_latex(&self.0.weight))),
            ("Polynomial", polynomial_latex(&self.0.polynomial)),
        ];
        html::card("WeightedSquare", "Weighted square term", &rows)
    }
}

/// A sum of weighted squares times a product of distinct inequality generators.
#[pyclass(
    frozen,
    from_py_object,
    name = "SosPreorderTerm",
    module = "symrs.tcs.proof_complexity"
)]
#[derive(Clone)]
pub(super) struct SosPreorderTerm(native::SosPreorderTerm);

#[pymethods]
impl SosPreorderTerm {
    /// `inequalities` are increasing zero-based indices; an empty list denotes `1`.
    #[new]
    fn new(inequalities: Vec<usize>, squares: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(native::SosPreorderTerm {
            inequalities,
            squares: read_squares(squares)?,
        }))
    }

    /// Increasing zero-based inequality indices multiplied into the squares.
    #[getter]
    fn inequalities(&self) -> Vec<usize> {
        self.0.inequalities.clone()
    }

    /// Weighted squares in this term.
    #[getter]
    fn squares(&self) -> Vec<WeightedSquare> {
        write_squares(&self.0.squares)
    }

    /// HTML summary for Jupyter/IPython rich display.
    fn _repr_html_(&self) -> String {
        let generators = if self.0.inequalities.is_empty() {
            "none (empty product = 1)".to_owned()
        } else {
            self.0
                .inequalities
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        let rows = vec![
            ("Inequality indices", generators),
            ("Squares", self.0.squares.len().to_string()),
        ];
        format!(
            "{}{}",
            html::card(
                "SosPreorderTerm",
                "Generator product times a sum of weighted squares",
                &rows,
            ),
            html::details(
                &format!("Squares ({})", self.0.squares.len()),
                &bounded_table(
                    &["#", "Weighted square"],
                    &self.0.squares,
                    |index, square| { vec![index.to_string(), square_latex(square)] }
                ),
            ),
        )
    }
}

/// A rational ideal-plus-preorder identity with explicit squares and cofactors.
#[pyclass(
    frozen,
    from_py_object,
    name = "PositivstellensatzCertificate",
    module = "symrs.tcs.proof_complexity"
)]
#[derive(Clone)]
pub(super) struct PositivstellensatzCertificate(native::PositivstellensatzCertificate);

#[pymethods]
impl PositivstellensatzCertificate {
    /// `equality_cofactors` matches the equations; `terms` lists preorder products.
    #[new]
    fn new(equality_cofactors: &Bound<'_, PyAny>, terms: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(native::PositivstellensatzCertificate {
            equality_cofactors: read_polynomials(equality_cofactors)?,
            terms: read_terms(terms)?,
        }))
    }

    /// One cofactor per equation, in the same order as the equations.
    #[getter]
    fn equality_cofactors(&self) -> PyResult<Vec<PyPolynomial>> {
        write_polynomials(self.0.equality_cofactors.iter().cloned())
    }

    /// Preorder terms in the certificate.
    #[getter]
    fn terms(&self) -> Vec<SosPreorderTerm> {
        write_terms(&self.0.terms)
    }

    /// Check that `target` equals the equality combination plus the preorder
    /// terms, proving `target >= 0` on the feasible set. Pass `-1` to verify a
    /// refutation. Each nonzero summand must have total degree at most
    /// `max_degree`.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     Malformed input, invalid indices, or exhausted resources.
    #[pyo3(signature = (target, constraints, max_degree, *, limits=None))]
    fn verify(
        &self,
        py: Python<'_>,
        target: &Bound<'_, PyAny>,
        constraints: &SosConstraints,
        max_degree: u32,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<bool> {
        let target = read_polynomial(target)?;
        let constraints = constraints.native();
        let limits = limits_or_default(limits);
        py.detach(|| self.0.verify(&target, constraints, max_degree, limits))
            .map_err(tcs_error)
    }

    /// Check the Boolean quotient refutation `-1`. Every listed square weight
    /// must be strictly positive, and the degree bound applies before reduction.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     Malformed input, invalid indices, or exhausted resources.
    #[pyo3(signature = (constraints, max_degree, *, limits=None))]
    fn verify_boolean_refutation(
        &self,
        py: Python<'_>,
        constraints: &SosConstraints,
        max_degree: u32,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<bool> {
        let constraints = constraints.native();
        let limits = limits_or_default(limits);
        py.detach(|| {
            self.0
                .verify_boolean_refutation(constraints, max_degree, limits)
        })
        .map_err(tcs_error)
    }

    /// HTML summary for Jupyter/IPython rich display.
    fn _repr_html_(&self) -> String {
        let cofactors = &self.0.equality_cofactors;
        let terms = &self.0.terms;
        let squares = terms.iter().map(|term| term.squares.len()).sum::<usize>();
        let rows = vec![
            ("Equality cofactors", cofactors.len().to_string()),
            ("Preorder terms", terms.len().to_string()),
            ("Weighted squares", squares.to_string()),
        ];
        format!(
            "{}{}{}",
            html::card(
                "PositivstellensatzCertificate",
                "Ideal-plus-preorder identity",
                &rows,
            ),
            html::details(
                &format!("Equality cofactors ({})", cofactors.len()),
                &bounded_table(&["#", "Cofactor"], cofactors, |index, cofactor| {
                    vec![index.to_string(), polynomial_latex(cofactor)]
                }),
            ),
            html::details(
                &format!("Preorder terms ({})", terms.len()),
                &bounded_table(
                    &["#", "Generators", "Weighted squares"],
                    terms,
                    |index, term| {
                        let generators = if term.inequalities.is_empty() {
                            "none (empty product = 1)".to_owned()
                        } else {
                            term.inequalities
                                .iter()
                                .map(usize::to_string)
                                .collect::<Vec<_>>()
                                .join(", ")
                        };
                        let squares = term
                            .squares
                            .iter()
                            .map(square_latex)
                            .collect::<Vec<_>>()
                            .join("; ");
                        vec![index.to_string(), generators, squares]
                    },
                ),
            ),
        )
    }
}

/// An exact factorization `M = L D L^T` with `D >= 0`.
#[pyclass(
    frozen,
    from_py_object,
    name = "LdlCertificate",
    module = "symrs.tcs.proof_complexity"
)]
#[derive(Clone)]
pub(super) struct LdlCertificate(pub(super) native::LdlCertificate);

#[pymethods]
impl LdlCertificate {
    /// Assemble a candidate. Row `i` of `lower` contains its `i` entries strictly
    /// below the unit diagonal of `L`.
    #[staticmethod]
    fn from_factors(lower: &Bound<'_, PyAny>, diagonal: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(native::LdlCertificate::from_factors(
            read_rational_matrix(lower)?,
            read_rationals(diagonal)?,
        )))
    }

    /// The strict lower triangle of `L` and the diagonal of `D`, as Fractions.
    fn factors(&self, py: Python<'_>) -> PyResult<PyLdlFactors> {
        let (lower, diagonal) = self.0.factors();
        Ok((
            write_rational_matrix(py, lower)?,
            write_rationals(py, diagonal)?,
        ))
    }

    /// Verify the exact symmetric reconstruction and nonnegative diagonal.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     A nonsquare matrix, malformed coefficient, or exhausted budget.
    #[pyo3(signature = (matrix, *, limits=None))]
    fn verify(
        &self,
        py: Python<'_>,
        matrix: &Bound<'_, PyAny>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<bool> {
        let matrix = read_rational_matrix(matrix)?;
        let limits = limits_or_default(limits);
        py.detach(|| self.0.verify(&matrix, limits))
            .map_err(tcs_error)
    }

    /// HTML summary for Jupyter/IPython rich display.
    fn _repr_html_(&self) -> String {
        let (lower, diagonal) = self.0.factors();
        let (dimension, zeros, negative) = ldl_statistics(diagonal);
        let rows = vec![
            ("Dimension", dimension.to_string()),
            ("Zero diagonal entries", zeros.to_string()),
            ("Negative diagonal entries", negative.to_string()),
        ];
        format!(
            "{}{}{}",
            html::card("LdlCertificate", "Exact factorization M = L D L^T", &rows),
            html::details(
                &format!("Diagonal D ({dimension})"),
                &bounded_table(&["#", "Entry"], diagonal, |index, value| {
                    vec![index.to_string(), inline_math(&rational_latex(value))]
                }),
            ),
            html::details(
                &format!("Strict lower triangle L ({dimension} rows)"),
                &bounded_table(&["Row", "Entries"], lower, |index, row| {
                    let entries = row
                        .iter()
                        .map(|value| inline_math(&rational_latex(value)))
                        .collect::<Vec<_>>()
                        .join(", ");
                    vec![index.to_string(), entries]
                }),
            ),
        )
    }
}

fn square_latex(square: &native::WeightedSquare) -> String {
    inline_math(&format!(
        "{} \\cdot \\left({}\\right)^2",
        rational_latex(&square.weight),
        latex(&square.polynomial.to_expr()),
    ))
}

pub(super) fn ldl_statistics(diagonal: &[BigRational]) -> (usize, usize, usize) {
    let zeros = diagonal.iter().filter(|value| value.is_zero()).count();
    let negative = diagonal.iter().filter(|value| value.is_negative()).count();
    (diagonal.len(), zeros, negative)
}

/// Find an exact LDL certificate, including singular PSD matrices.
///
/// `None` means the matrix is not symmetric positive semidefinite.
///
/// Raises
/// ------
/// ValueError
///     A nonsquare matrix, malformed coefficient, or exhausted budget.
#[pyfunction]
#[pyo3(signature = (matrix, *, limits=None))]
pub(super) fn certify_psd(
    py: Python<'_>,
    matrix: &Bound<'_, PyAny>,
    limits: Option<&PyTcsLimits>,
) -> PyResult<Option<LdlCertificate>> {
    let matrix = read_rational_matrix(matrix)?;
    let limits = limits_or_default(limits);
    py.detach(|| native::certify_psd(&matrix, limits))
        .map(|certificate| certificate.map(LdlCertificate))
        .map_err(tcs_error)
}

fn read_optional_polynomials(values: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<Polynomial>> {
    match values {
        Some(values) => read_polynomials(values),
        None => Ok(Vec::new()),
    }
}

fn read_squares(values: &Bound<'_, PyAny>) -> PyResult<Vec<native::WeightedSquare>> {
    items(values)?
        .map(|square| {
            let square = square?;
            square
                .cast::<WeightedSquare>()
                .map(|square| square.borrow().0.clone())
                .map_err(|_| type_error(&square, "WeightedSquare"))
        })
        .collect()
}

fn read_terms(values: &Bound<'_, PyAny>) -> PyResult<Vec<native::SosPreorderTerm>> {
    items(values)?
        .map(|term| {
            let term = term?;
            term.cast::<SosPreorderTerm>()
                .map(|term| term.borrow().0.clone())
                .map_err(|_| type_error(&term, "SosPreorderTerm"))
        })
        .collect()
}

fn write_squares(squares: &[native::WeightedSquare]) -> Vec<WeightedSquare> {
    squares
        .iter()
        .map(|square| WeightedSquare(square.clone()))
        .collect()
}

fn write_terms(terms: &[native::SosPreorderTerm]) -> Vec<SosPreorderTerm> {
    terms
        .iter()
        .map(|term| SosPreorderTerm(term.clone()))
        .collect()
}
