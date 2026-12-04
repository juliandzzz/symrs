//! Truncated pseudoexpectations and their exact moment certificates.

use pyo3::prelude::*;
use pyo3::types::PyMapping;
use symrs::{Expr, Symbol};
use symrs_tcs::proof_complexity as native;

use crate::algebra::matrix::PyMatrix;
use crate::coerce::{Scalar, Variable, fraction, items};
use crate::display::html;
use crate::support::type_error;

use super::super::{PyTcsLimits, limits_or_default, tcs_error};
use super::sos::{LdlCertificate, SosConstraints, ldl_statistics};
use super::{
    bounded_matrix_table, bounded_table, declared_variables, read_moments, read_polynomial,
    write_monomials, write_rational_matrix,
};

/// Candidate degree-`d` pseudoexpectation in a rational polynomial ring.
///
/// Unlisted monomial moments are zero. Construction does not certify feasibility.
#[pyclass(
    frozen,
    from_py_object,
    name = "Pseudoexpectation",
    module = "symrs.tcs.proof_complexity"
)]
#[derive(Clone)]
pub(super) struct Pseudoexpectation {
    inner: native::Pseudoexpectation,
    variables: Vec<Symbol>,
    degree_bound: u32,
}

#[pymethods]
impl Pseudoexpectation {
    /// Define a candidate by its moments in the declared variable order.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     An invalid ring, moment, truncation, or resource budget.
    #[new]
    #[pyo3(signature = (variables, degree_bound, moments, *, limits=None))]
    fn new(
        py: Python<'_>,
        variables: Vec<Variable>,
        degree_bound: u32,
        moments: &Bound<'_, PyMapping>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Self> {
        build(false, py, variables, degree_bound, moments, limits)
    }

    /// Define a Boolean quotient candidate with squarefree moment keys.
    ///
    /// Powers are reduced using `x_i^2 = x_i`, including when evaluating
    /// polynomials or forming moment and localizing matrices.
    #[staticmethod]
    #[pyo3(signature = (variables, degree_bound, moments, *, limits=None))]
    fn boolean(
        py: Python<'_>,
        variables: Vec<Variable>,
        degree_bound: u32,
        moments: &Bound<'_, PyMapping>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Self> {
        build(true, py, variables, degree_bound, moments, limits)
    }

    /// Declared variable names in the order supplied at construction.
    #[getter]
    fn variables(&self) -> Vec<String> {
        self.variables
            .iter()
            .map(|symbol| symbol.name().to_owned())
            .collect()
    }

    /// Truncation degree of the moment functional.
    #[getter]
    fn degree_bound(&self) -> u32 {
        self.degree_bound
    }

    /// Apply the candidate functional to a polynomial within its truncation.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     A malformed polynomial, wrong ring, degree above the truncation, or
    ///     exhausted resources.
    #[pyo3(signature = (polynomial, *, limits=None))]
    fn expectation(
        &self,
        py: Python<'_>,
        polynomial: &Bound<'_, PyAny>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Py<PyAny>> {
        let polynomial = read_polynomial(polynomial)?;
        let limits = limits_or_default(limits);
        let value = py
            .detach(|| self.inner.expectation(&polynomial, limits))
            .map_err(tcs_error)?;
        fraction(py, &value)
    }

    /// Construct the exact moment matrix without requiring positivity or normalization.
    ///
    /// The labels are all monomials (squarefree for Boolean candidates) of degree
    /// at most `floor(d/2)`, ordered lexicographically in the canonical ring.
    #[pyo3(signature = (*, limits=None))]
    fn moment_matrix(
        &self,
        py: Python<'_>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<MomentMatrix> {
        let limits = limits_or_default(limits);
        py.detach(|| self.inner.moment_matrix(limits))
            .map(MomentMatrix)
            .map_err(tcs_error)
    }

    /// Check normalization, equality constraints, and PSD of the moment and
    /// inequality-localizing matrices. Returns `None` if any check fails.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     A malformed polynomial, wrong ring, or exhausted resources.
    #[pyo3(signature = (constraints, *, limits=None))]
    fn certify(
        &self,
        py: Python<'_>,
        constraints: &SosConstraints,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Option<PseudoexpectationCertificate>> {
        let constraints = constraints.native();
        let limits = limits_or_default(limits);
        py.detach(|| self.inner.certify(constraints, limits))
            .map(|certificate| certificate.map(PseudoexpectationCertificate))
            .map_err(tcs_error)
    }

    /// HTML summary for Jupyter/IPython rich display.
    fn _repr_html_(&self) -> String {
        let variables = self
            .variables
            .iter()
            .map(|symbol| symbol.name().to_owned())
            .collect::<Vec<_>>()
            .join(", ");
        let rows = vec![
            ("Variables", variables),
            ("Variable count", self.variables.len().to_string()),
            ("Degree bound", self.degree_bound.to_string()),
        ];
        html::card("Pseudoexpectation", "Truncated moment functional", &rows)
    }
}

/// The moment matrix with monomial labels shared by both axes.
#[pyclass(
    frozen,
    from_py_object,
    name = "MomentMatrix",
    module = "symrs.tcs.proof_complexity"
)]
#[derive(Clone)]
pub(super) struct MomentMatrix(native::MomentMatrix);

#[pymethods]
impl MomentMatrix {
    /// Monomials in lexicographic exponent-vector order.
    #[getter]
    fn basis(&self) -> Vec<Vec<u32>> {
        write_monomials(self.0.basis())
    }

    /// Rows of `E[m_i * m_j]`, in the order of `basis`.
    #[getter]
    fn entries(&self, py: Python<'_>) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        write_rational_matrix(py, self.0.entries())
    }

    /// Return the entries as an ordinary exact `symrs.Matrix`.
    fn to_matrix(&self, py: Python<'_>) -> PyResult<PyMatrix> {
        let rows: Vec<Vec<Scalar>> = self
            .0
            .entries()
            .iter()
            .map(|row| {
                row.iter()
                    .map(|value| Scalar(Expr::from_normalized_rational(value.clone())))
                    .collect()
            })
            .collect();
        let matrix = py.detach(|| crate::coerce::matrix(rows))?;
        Ok(matrix.into())
    }

    /// HTML summary for Jupyter/IPython rich display.
    fn _repr_html_(&self) -> String {
        let basis = self.0.basis();
        let entries = self.0.entries();
        let labels = basis
            .iter()
            .map(|monomial| {
                format!(
                    "({})",
                    monomial
                        .0
                        .iter()
                        .map(u32::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
            .collect::<Vec<_>>();
        let rows = vec![
            ("Dimension", basis.len().to_string()),
            ("Entries", (basis.len() * basis.len()).to_string()),
        ];
        format!(
            "{}{}",
            html::card("MomentMatrix", "Exact moment matrix E[m_i * m_j]", &rows),
            html::details(
                "Entries",
                &bounded_matrix_table("Basis", &labels, &labels, entries),
            ),
        )
    }
}

/// Exact PSD witnesses for the moment matrix and every required localizing matrix.
#[pyclass(
    frozen,
    from_py_object,
    name = "PseudoexpectationCertificate",
    module = "symrs.tcs.proof_complexity"
)]
#[derive(Clone)]
pub(super) struct PseudoexpectationCertificate(native::PseudoexpectationCertificate);

#[pymethods]
impl PseudoexpectationCertificate {
    /// Assemble a candidate; `localizing` is in inequality order, with `None`
    /// for constraints that vanish in the candidate ring or exceed its truncation.
    #[staticmethod]
    fn from_factors(moment: &LdlCertificate, localizing: &Bound<'_, PyAny>) -> PyResult<Self> {
        let localizing = items(localizing)?
            .map(|certificate| {
                let certificate = certificate?;
                if certificate.is_none() {
                    return Ok(None);
                }
                let certificate = certificate
                    .cast::<LdlCertificate>()
                    .map_err(|_| type_error(&certificate, "LdlCertificate or None"))?;
                Ok(Some(certificate.borrow().0.clone()))
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self(native::PseudoexpectationCertificate::from_factors(
            moment.0.clone(),
            localizing,
        )))
    }

    /// The moment and inequality-localizing LDL certificates.
    fn factors(&self) -> (LdlCertificate, Vec<Option<LdlCertificate>>) {
        let (moment, localizing) = self.0.factors();
        (
            LdlCertificate(moment.clone()),
            localizing
                .iter()
                .map(|certificate| certificate.clone().map(LdlCertificate))
                .collect(),
        )
    }

    /// Check all constraints and independently reconstruct all indicated PSD factors.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     Malformed polynomial or factor data, a wrong ring, or exhausted resources.
    #[pyo3(signature = (functional, constraints, *, limits=None))]
    fn verify(
        &self,
        py: Python<'_>,
        functional: &Pseudoexpectation,
        constraints: &SosConstraints,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<bool> {
        let constraints = constraints.native();
        let limits = limits_or_default(limits);
        py.detach(|| self.0.verify(&functional.inner, constraints, limits))
            .map_err(tcs_error)
    }

    /// HTML summary for Jupyter/IPython rich display.
    fn _repr_html_(&self) -> String {
        let (moment, localizing) = self.0.factors();
        let present = localizing.iter().filter(|factor| factor.is_some()).count();
        let rows = vec![
            ("Moment factor", "present".to_owned()),
            ("Localizing matrices", localizing.len().to_string()),
            ("Present localizing factors", present.to_string()),
        ];
        let mut factors = Vec::with_capacity(localizing.len() + 1);
        factors.push(Some(moment));
        factors.extend(localizing.iter().map(Option::as_ref));
        format!(
            "{}{}",
            html::card(
                "PseudoexpectationCertificate",
                "Moment and localizing LDL factors",
                &rows,
            ),
            html::details(
                &format!("Factors ({})", factors.len()),
                &bounded_table(
                    &["Matrix", "Dimension", "Zero diagonal", "Negative diagonal"],
                    &factors,
                    |index, factor| match *factor {
                        Some(certificate) => {
                            let label = if index == 0 {
                                "Moment".to_owned()
                            } else {
                                format!("Localizing {}", index - 1)
                            };
                            ldl_row(&label, certificate)
                        }
                        None => vec![
                            format!("Localizing {}", index - 1),
                            "not required".to_owned(),
                            String::new(),
                            String::new(),
                        ],
                    },
                ),
            ),
        )
    }
}

fn ldl_row(label: &str, certificate: &native::LdlCertificate) -> Vec<String> {
    let (_, diagonal) = certificate.factors();
    let (dimension, zeros, negative) = ldl_statistics(diagonal);
    vec![
        label.to_owned(),
        dimension.to_string(),
        zeros.to_string(),
        negative.to_string(),
    ]
}

#[allow(clippy::too_many_arguments)]
fn build(
    boolean: bool,
    py: Python<'_>,
    variables: Vec<Variable>,
    degree_bound: u32,
    moments: &Bound<'_, PyMapping>,
    limits: Option<&PyTcsLimits>,
) -> PyResult<Pseudoexpectation> {
    let (declared, canonical, order) = declared_variables(variables)?;
    let moments = read_moments(moments, &order)?;
    let limits = limits_or_default(limits);
    let inner = py
        .detach(|| {
            if boolean {
                native::Pseudoexpectation::new_boolean(canonical, degree_bound, moments, limits)
            } else {
                native::Pseudoexpectation::new(canonical, degree_bound, moments, limits)
            }
        })
        .map_err(tcs_error)?;
    Ok(Pseudoexpectation {
        inner,
        variables: declared,
        degree_bound,
    })
}
