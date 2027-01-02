//! Exact proof conversion, independent replay, and proof-assistant source export.

use std::collections::BTreeMap;

use pyo3::prelude::*;
use symrs_verify::certificates::{
    self, CertificateAudit as NativeAudit, PositivstellensatzSosCertificate,
    ProofCertificate as NativeProof, WzTelescopingKind,
};

use crate::core::latex::inline_math;
use crate::display::html;
use crate::support::symrs_error;

use super::sos::{PutinarCertificate, SosCertificate, putinar_inputs, sos_target};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ProofCertificate>()?;
    module.add_class::<CertificateAudit>()?;
    module.add_function(wrap_pyfunction!(verify_certificate, module)?)?;
    module.add_function(wrap_pyfunction!(export_lean4, module)?)?;
    module.add_function(wrap_pyfunction!(export_coq, module)?)?;
    module.add_function(wrap_pyfunction!(export_isabelle, module)?)?;
    Ok(())
}

/// An exact mathematical claim together with data sufficient for independent replay.
#[pyclass(frozen, module = "symrs.verify")]
pub(in crate::domains::cs) struct ProofCertificate(NativeProof);

impl From<NativeProof> for ProofCertificate {
    fn from(proof: NativeProof) -> Self {
        Self(proof)
    }
}

#[pymethods]
impl ProofCertificate {
    /// Bind an SOS decomposition to its claimed polynomial and recheck the identity.
    #[staticmethod]
    fn from_sos(
        py: Python<'_>,
        polynomial: &Bound<'_, PyAny>,
        certificate: &SosCertificate,
    ) -> PyResult<Self> {
        let polynomial = sos_target(polynomial, &[], &[])?;
        py.detach(|| PositivstellensatzSosCertificate::from_sos(&polynomial, &certificate.0))
            .map(|proof| Self(NativeProof::PositivstellensatzSos(proof)))
            .map_err(symrs_error)
    }

    /// Bind a Putinar decomposition to its target and ordered constraints, then recheck it.
    #[staticmethod]
    fn from_putinar(
        py: Python<'_>,
        polynomial: &Bound<'_, PyAny>,
        inequalities: &Bound<'_, PyAny>,
        equalities: &Bound<'_, PyAny>,
        certificate: &PutinarCertificate,
    ) -> PyResult<Self> {
        let (polynomial, inequalities, equalities) =
            putinar_inputs(polynomial, inequalities, equalities)?;
        py.detach(|| {
            PositivstellensatzSosCertificate::from_putinar(
                &polynomial,
                &inequalities,
                &equalities,
                &certificate.0,
            )
        })
        .map(|proof| Self(NativeProof::PositivstellensatzSos(proof)))
        .map_err(symrs_error)
    }

    /// The kind of mathematical claim carried by this proof.
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            NativeProof::Nullstellensatz(_) => "nullstellensatz",
            NativeProof::PositivstellensatzSos(_) => "positivstellensatz_sos",
            NativeProof::WzTelescoping(_) => "wz_telescoping",
            NativeProof::RealAlgebraicWitness(_) => "real_algebraic_witness",
        }
    }

    fn __repr__(&self) -> String {
        format!("ProofCertificate(kind={:?})", self.kind())
    }

    fn _repr_html_(&self) -> String {
        html::card("ProofCertificate", self.kind(), &[])
    }

    fn _repr_latex_(&self) -> String {
        let claim = match &self.0 {
            NativeProof::Nullstellensatz(_) => r"\sum_i c_i f_i = 1",
            NativeProof::PositivstellensatzSos(proof) if !proof.products.is_empty() => {
                r"p = \sigma_0 + \sum_i \sigma_i g_i + \sum_S \sigma_S \prod_{i\in S} g_i + \sum_j \lambda_j h_j"
            }
            NativeProof::PositivstellensatzSos(_) => {
                r"p = \sigma_0 + \sum_i \sigma_i g_i + \sum_j \lambda_j h_j"
            }
            NativeProof::WzTelescoping(proof) => match proof.kind {
                WzTelescopingKind::Discrete => r"L(F) = (S_k-1)(RF)",
                WzTelescopingKind::Continuous => r"L(F) = \partial_k(RF)",
            },
            NativeProof::RealAlgebraicWitness(_) => r"\bigwedge_i C_i(\mathbf{x})",
        };
        inline_math(claim)
    }
}

/// The kind and scope of a proof that passed exact independent replay.
#[pyclass(frozen, module = "symrs.verify")]
struct CertificateAudit(NativeAudit);

#[pymethods]
impl CertificateAudit {
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0 {
            NativeAudit::Nullstellensatz { .. } => "nullstellensatz",
            NativeAudit::PositivstellensatzSos { .. } => "positivstellensatz_sos",
            NativeAudit::WzTelescoping { .. } => "wz_telescoping",
            NativeAudit::RealAlgebraicWitness { .. } => "real_algebraic_witness",
        }
    }

    /// Claim-specific counts (or the operator order for WZ telescoping).
    #[getter]
    fn statistics(&self) -> BTreeMap<&'static str, usize> {
        match self.0 {
            NativeAudit::Nullstellensatz { generators } => {
                BTreeMap::from([("generators", generators)])
            }
            NativeAudit::PositivstellensatzSos {
                inequalities,
                equalities,
            } => BTreeMap::from([("inequalities", inequalities), ("equalities", equalities)]),
            NativeAudit::WzTelescoping { order, .. } => BTreeMap::from([("order", order)]),
            NativeAudit::RealAlgebraicWitness {
                assignments,
                constraints,
            } => BTreeMap::from([("assignments", assignments), ("constraints", constraints)]),
        }
    }

    /// Discrete or continuous WZ replay, otherwise None.
    #[getter]
    fn telescoping_kind(&self) -> Option<&'static str> {
        match self.0 {
            NativeAudit::WzTelescoping { kind, .. } => Some(match kind {
                WzTelescopingKind::Discrete => "discrete",
                WzTelescopingKind::Continuous => "continuous",
            }),
            _ => None,
        }
    }

    fn _repr_html_(&self) -> String {
        let rows: Vec<_> = self
            .statistics()
            .into_iter()
            .map(|(name, count)| (name, count.to_string()))
            .collect();
        html::card("Verified certificate", self.kind(), &rows)
    }
}

/// Replay exact proof data without rerunning the solver. Raises ValueError on failure.
#[pyfunction]
fn verify_certificate(
    py: Python<'_>,
    certificate: &ProofCertificate,
) -> PyResult<CertificateAudit> {
    py.detach(|| certificates::verify_certificate(&certificate.0))
        .map(CertificateAudit)
        .map_err(symrs_error)
}

/// Independently replay the claim and emit standalone Lean 4 source importing Mathlib.
#[pyfunction]
fn export_lean4(py: Python<'_>, certificate: &ProofCertificate) -> PyResult<String> {
    py.detach(|| certificates::export_lean4(&certificate.0))
        .map_err(symrs_error)
}

/// Independently replay the claim and emit standalone Coq source.
#[pyfunction]
fn export_coq(py: Python<'_>, certificate: &ProofCertificate) -> PyResult<String> {
    py.detach(|| certificates::export_coq(&certificate.0))
        .map_err(symrs_error)
}

/// Independently replay the claim and emit an Isabelle/HOL theory.
#[pyfunction]
fn export_isabelle(py: Python<'_>, certificate: &ProofCertificate) -> PyResult<String> {
    py.detach(|| certificates::export_isabelle(&certificate.0))
        .map_err(symrs_error)
}
