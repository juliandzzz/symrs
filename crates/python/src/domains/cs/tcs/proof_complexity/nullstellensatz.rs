//! Nullstellensatz cofactors and exact Macaulay search.

use pyo3::prelude::*;
use symrs_tcs::proof_complexity as native;

use crate::algebra::poly::PyPolynomial;
use crate::coerce::Variable;
use crate::display::html;
use crate::support::symrs_error;

use super::super::super::verify::ProofCertificate;
use super::super::{PyTcsLimits, limits_or_default, tcs_error};
use super::{bounded_table, polynomial_latex, read_polynomials, ring_variables, write_polynomials};

/// Rational polynomial cofactors for `sum_i cofactors[i] * axioms[i] = 1`.
#[pyclass(
    frozen,
    from_py_object,
    name = "NullstellensatzCertificate",
    module = "symrs.tcs.proof_complexity"
)]
#[derive(Clone)]
pub(super) struct NullstellensatzCertificate(native::NullstellensatzCertificate);

#[pymethods]
impl NullstellensatzCertificate {
    /// Assemble a candidate; call `verify` to check the identity.
    #[new]
    fn new(cofactors: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(native::NullstellensatzCertificate::new(
            read_polynomials(cofactors)?,
        )))
    }

    /// Cofactors in the same order as the input axioms.
    #[getter]
    fn cofactors(&self) -> PyResult<Vec<PyPolynomial>> {
        write_polynomials(self.0.cofactors().iter().cloned())
    }

    /// Check the identity and the total-degree bound on each nonzero summand.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     An invalid ring, malformed input, or exhausted resource budget.
    #[pyo3(signature = (variables, axioms, max_degree, *, limits=None))]
    fn verify(
        &self,
        py: Python<'_>,
        variables: Vec<Variable>,
        axioms: &Bound<'_, PyAny>,
        max_degree: u32,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<bool> {
        let variables = ring_variables(variables)?;
        let axioms = read_polynomials(axioms)?;
        let limits = limits_or_default(limits);
        py.detach(|| self.0.verify(&variables, &axioms, max_degree, limits))
            .map_err(tcs_error)
    }

    /// Return the self-contained proof, or None for a cofactor-only candidate.
    fn to_proof_certificate(&self, py: Python<'_>) -> Option<ProofCertificate> {
        py.detach(|| self.0.to_proof_certificate().map(ProofCertificate::from))
    }

    /// Independently replay and export a search result to Lean 4 (Mathlib).
    fn export_lean4(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.0.export_lean4()).map_err(symrs_error)
    }

    /// Independently replay and export a search result to Coq.
    fn export_coq(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.0.export_coq()).map_err(symrs_error)
    }

    /// Independently replay and export a search result to Isabelle/HOL.
    fn export_isabelle(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.0.export_isabelle()).map_err(symrs_error)
    }

    /// HTML summary for Jupyter/IPython rich display.
    fn _repr_html_(&self) -> String {
        let cofactors = self.0.cofactors();
        let nonzero = cofactors
            .iter()
            .filter(|cofactor| !cofactor.is_zero())
            .count();
        let rows = vec![
            ("Cofactors", cofactors.len().to_string()),
            ("Nonzero", nonzero.to_string()),
        ];
        format!(
            "{}{}",
            html::card(
                "NullstellensatzCertificate",
                "Rational cofactors for sum_i c_i * a_i = 1",
                &rows,
            ),
            html::details(
                &format!("Cofactors ({})", cofactors.len()),
                &bounded_table(&["#", "Cofactor"], cofactors, |index, cofactor| {
                    vec![index.to_string(), polynomial_latex(cofactor)]
                }),
            ),
        )
    }
}

/// Search for a Nullstellensatz refutation over Q by exact Macaulay elimination.
///
/// `None` means no certificate exists within the bound, not that the equations
/// have a solution. Cofactors of zero or too-high-degree axioms are zero.
/// The matrix budget counts stored nonzero entries, including elimination history.
///
/// Raises
/// ------
/// ValueError
///     An invalid ring, malformed input, or exhausted resource budget.
#[pyfunction]
#[pyo3(signature = (variables, axioms, max_degree, *, limits=None))]
pub(super) fn search_nullstellensatz(
    py: Python<'_>,
    variables: Vec<Variable>,
    axioms: &Bound<'_, PyAny>,
    max_degree: u32,
    limits: Option<&PyTcsLimits>,
) -> PyResult<Option<NullstellensatzCertificate>> {
    let variables = ring_variables(variables)?;
    let axioms = read_polynomials(axioms)?;
    let limits = limits_or_default(limits);
    py.detach(|| native::search_nullstellensatz(&variables, &axioms, max_degree, limits))
        .map(|certificate| certificate.map(NullstellensatzCertificate))
        .map_err(tcs_error)
}
