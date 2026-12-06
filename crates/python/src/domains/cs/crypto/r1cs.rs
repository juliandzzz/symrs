//! Rank-one constraint checks and bounded finite-field witness audits.

use pyo3::prelude::*;
use symrs_algebra::modular::finite_field::PrimeField;
use symrs_crypto::boolean_gb::GroebnerLimits;
use symrs_crypto::zk::{LinearForm, Qap, QapPolynomials, R1csConstraint, R1csSystem, ZkError};

use super::groebner::{DEFAULT_GROEBNER_WORK, groebner_error};
use super::witness_examples;
use crate::display::html;
use crate::support::symrs_error;

/// A sparse rank-one constraint system over F_p. Wire zero is the constant one.
#[pyclass(frozen, name = "R1csSystem", module = "symrs.crypto")]
pub(super) struct PyR1csSystem(R1csSystem);

/// A quadratic arithmetic program over the R1CS field.
/// Polynomials use ascending coefficient lists, with [] for zero.
#[pyclass(frozen, name = "Qap", module = "symrs.crypto")]
pub(super) struct PyQap(Qap);

type CoefficientTriple = (Vec<u64>, Vec<u64>, Vec<u64>);

#[pymethods]
impl PyR1csSystem {
    /// Each constraint is (left, right, output), where each form is a sequence
    /// of (wire, unsigned_coefficient) pairs and left * right = output.
    #[new]
    fn new(
        py: Python<'_>,
        characteristic: u64,
        wire_count: usize,
        constraints: Vec<(LinearForm, LinearForm, LinearForm)>,
    ) -> PyResult<Self> {
        let field = PrimeField::new(characteristic).map_err(symrs_error)?;
        py.detach(move || {
            let constraints = constraints
                .into_iter()
                .map(|(left, right, output)| R1csConstraint::new(left, right, output))
                .collect();
            R1csSystem::new(field, wire_count, constraints)
        })
        .map(Self)
        .map_err(symrs_error)
    }

    #[getter]
    fn wire_count(&self) -> usize {
        self.0.wire_count()
    }

    #[getter]
    fn constraint_count(&self) -> usize {
        self.0.constraint_count()
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "R1csSystem",
            "Rank-one constraints over a prime field",
            &[
                (
                    "Characteristic",
                    self.0.field().characteristic().to_string(),
                ),
                ("Wires", self.0.wire_count().to_string()),
                ("Constraints", self.0.constraint_count().to_string()),
                ("Wire 0", "Fixed to 1".to_owned()),
            ],
        )
    }

    /// Test a full witness including the implicit constant-one wire.
    fn check_witness(&self, py: Python<'_>, witness: Vec<u64>) -> PyResult<bool> {
        py.detach(|| self.0.is_satisfied(&witness))
            .map_err(symrs_error)
    }

    /// Interpolate constraints at the field points 0, ..., constraint_count - 1.
    fn to_qap(&self, py: Python<'_>) -> PyResult<PyQap> {
        py.detach(|| self.0.to_qap().map(PyQap))
            .map_err(symrs_error)
    }

    /// Return zero, one, or two witnesses for no solution, a unique solution, or
    /// underconstraint, respectively. Two witnesses certify nonuniqueness; they
    /// do not enumerate all solutions. Supply fixed (wire, value) pairs, excluding wire 0.
    #[pyo3(signature = (fixed, *, max_work=DEFAULT_GROEBNER_WORK))]
    fn find_underconstrained_witnesses(
        &self,
        py: Python<'_>,
        fixed: Vec<(usize, u64)>,
        max_work: usize,
    ) -> PyResult<Vec<Vec<u64>>> {
        py.detach(|| {
            self.0
                .find_underconstrained_witnesses(&fixed, GroebnerLimits::new(max_work))
                .map(witness_examples)
        })
        .map_err(|error| match error {
            ZkError::Groebner(error) => groebner_error(error),
            _ => symrs_error(error),
        })
    }
}

#[pymethods]
impl PyQap {
    /// Return the monic vanishing polynomial in ascending coefficient order.
    #[getter]
    fn vanishing(&self, py: Python<'_>) -> Vec<u64> {
        py.detach(|| self.0.vanishing().coefficients().to_vec())
    }

    /// Return (left, right, output) coefficient lists for one wire.
    fn wire_polynomials(&self, py: Python<'_>, wire: usize) -> PyResult<CoefficientTriple> {
        py.detach(|| self.0.wire_polynomials(wire).map(coefficient_triple))
            .map_err(symrs_error)
    }

    /// Return (left, right, output) coefficient lists for a full witness.
    fn witness_polynomials(
        &self,
        py: Python<'_>,
        witness: Vec<u64>,
    ) -> PyResult<CoefficientTriple> {
        py.detach(|| self.0.witness_polynomials(&witness).map(coefficient_triple))
            .map_err(symrs_error)
    }

    /// Return (left * right - output) / vanishing as an ascending coefficient
    /// list, or None for a validly shaped witness that fails the constraints.
    fn witness_quotient(&self, py: Python<'_>, witness: Vec<u64>) -> PyResult<Option<Vec<u64>>> {
        py.detach(|| {
            self.0
                .witness_quotient(&witness)
                .map(|quotient| quotient.map(|polynomial| polynomial.coefficients().to_vec()))
        })
        .map_err(symrs_error)
    }
}

fn coefficient_triple(polynomials: QapPolynomials) -> CoefficientTriple {
    (
        polynomials.left().coefficients().to_vec(),
        polynomials.right().coefficients().to_vec(),
        polynomials.output().coefficients().to_vec(),
    )
}
