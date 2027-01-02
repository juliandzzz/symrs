//! Untrusted SMT model discovery with exact SymRS replay.
//!
//! [`SmtSolver::check_external`] preserves the distinction between an oracle
//! claim and a checked witness. [`SmtSolver::solve_with_external`] only returns
//! checked results or solves the original real formula with the native backend.

mod backend;

use std::collections::HashSet;
use std::time::Duration;

use thiserror::Error;

use crate::certificates::{ProofCertificate, verify_certificate};
use crate::polynomial::constant_sign;
use crate::smt::{Model, RelationOp, SmtFormula, SmtLimits, SmtResult, SmtSolver, SmtUnknown};
use crate::smtlib2::{SmtLib2Error, export_smtlib2, parse_model};

pub use backend::{Cvc5Backend, ExternalSmtBackend, ExternalSmtReply, Z3Backend};
pub use symrs::io::interop;
pub use symrs::math::solving::linear_program::solver_process::ProcessError;

#[derive(Debug)]
pub enum ExternalSmtOutcome {
    VerifiedSat(Model),
    UnverifiedSat { solver: String, diagnostics: String },
    VerifiedUnsat(Box<ProofCertificate>),
    UnverifiedUnsat { solver: String, diagnostics: String },
    Unknown { solver: String, diagnostics: String },
}

#[derive(Debug, Error)]
pub enum ExternalSmtError {
    #[error(transparent)]
    Export(#[from] SmtLib2Error),
    #[error(transparent)]
    Process(#[from] ProcessError),
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
}

impl SmtSolver {
    /// Queries `QF_NRA`, `QF_LRA`, or `QF_LIA` (all arithmetic variables integral).
    /// The timeout covers export, solver execution and exact replay. SAT requires
    /// a complete assignment; UNSAT requires an independently checked refutation
    /// whose premises are conjuncts of this very query.
    ///
    /// # Errors
    /// Returns encoding errors, cancellation, timeout, or process I/O errors.
    pub fn check_external(
        &self,
        formula: &SmtFormula,
        logic: &str,
        backend: &dyn ExternalSmtBackend,
        timeout: Duration,
    ) -> Result<ExternalSmtOutcome, ExternalSmtError> {
        let deadline = symrs_core::CancellationToken::with_timeout(timeout);
        let result = symrs_core::with_cancellation(&deadline, || {
            let script = export_smtlib2(std::slice::from_ref(formula), logic, true)?;
            symrs_core::check_cancelled_now()?;
            let reply = backend.query(&script, timeout)?;
            symrs_core::check_cancelled_now()?;
            Ok(replay(formula, logic, self.limits, backend.name(), reply))
        });
        // Never translate cancellation from the surrounding computation into a retry.
        symrs_core::check_cancelled_now()?;
        if deadline.is_cancelled() {
            return Err(ProcessError::Timeout.into());
        }
        result
    }

    /// Tries exact replay first, then native CAD/NLSAT for any unproved answer,
    /// unavailable executable, or oracle timeout. The native fallback is over
    /// the reals; for integer semantics use [`Self::check_external`] with QF_LIA.
    ///
    /// # Errors
    /// Propagates caller cancellation and failures of the native decision procedure.
    pub fn solve_with_external(
        &self,
        formula: &SmtFormula,
        backend: &dyn ExternalSmtBackend,
        timeout: Duration,
    ) -> Result<SmtResult, SmtUnknown> {
        match self.check_external(formula, "QF_NRA", backend, timeout) {
            Ok(ExternalSmtOutcome::VerifiedSat(model)) => Ok(SmtResult::Sat(model)),
            Ok(ExternalSmtOutcome::VerifiedUnsat(_)) => Ok(SmtResult::Unsat),
            Err(
                ExternalSmtError::Cancelled(e)
                | ExternalSmtError::Process(ProcessError::Cancelled(e))
                | ExternalSmtError::Export(SmtLib2Error::Cancelled(e)),
            ) => Err(e.into()),
            _ => self.solve(formula),
        }
    }
}

fn replay(
    formula: &SmtFormula,
    logic: &str,
    limits: SmtLimits,
    name: &str,
    reply: ExternalSmtReply,
) -> ExternalSmtOutcome {
    let text = reply.stdout.trim();
    let (status, body) = text.split_once(char::is_whitespace).unwrap_or((text, ""));
    match status {
        "sat" => {
            let result = parse_model(body, logic == "QF_LIA", limits.model_limits())
                .map_err(|e| e.to_string())
                .and_then(|model| match model.replay_all(formula, limits) {
                    Ok(true) => Ok(model),
                    Ok(false) => Err("model falsifies the query".to_owned()),
                    Err(e) => Err(e.to_string()),
                });
            match result {
                Ok(model) => ExternalSmtOutcome::VerifiedSat(model),
                Err(reason) => ExternalSmtOutcome::UnverifiedSat {
                    solver: name.to_owned(),
                    diagnostics: format!("{reason}; {}", reply.diagnostics),
                },
            }
        }
        "unsat" => {
            if let Some(proof) = reply.proof
                && refutes(formula, &proof)
            {
                return ExternalSmtOutcome::VerifiedUnsat(proof);
            }
            ExternalSmtOutcome::UnverifiedUnsat {
                solver: name.to_owned(),
                diagnostics: format!(
                    "no valid refutation for this query; {} {body}",
                    reply.diagnostics
                ),
            }
        }
        _ => ExternalSmtOutcome::Unknown {
            solver: name.to_owned(),
            diagnostics: format!("{} {text}", reply.diagnostics),
        },
    }
}

fn refutes(formula: &SmtFormula, proof: &ProofCertificate) -> bool {
    if verify_certificate(proof).is_err() {
        return false;
    }
    // A valid identity for a different system is not a refutation. Only descend
    // through conjunctions, never through an implication, disjunction or negation.
    let mut pending = vec![formula];
    let mut premises = HashSet::new();
    while let Some(node) = pending.pop() {
        if symrs_core::check_cancelled().is_err() {
            return false;
        }
        match node {
            SmtFormula::And(children) => pending.extend(children),
            SmtFormula::Atom(p, relation) => {
                premises.insert((p, *relation));
            }
            _ => {}
        }
    }
    let equality = |p| premises.contains(&(p, RelationOp::Eq));
    match proof {
        ProofCertificate::Nullstellensatz(c) => c.terms.iter().all(|(p, _)| equality(p)),
        ProofCertificate::PositivstellensatzSos(c) => {
            constant_sign(&c.target).is_some_and(|s| s.is_lt())
                && c.equalities.iter().all(|(p, _)| equality(p))
                && c.inequalities.iter().all(|(g, _)| {
                    [RelationOp::Ge, RelationOp::Gt]
                        .iter()
                        .any(|&r| premises.contains(&(g, r)))
                        || [RelationOp::Le, RelationOp::Lt]
                            .iter()
                            .any(|&r| premises.contains(&(&-g, r)))
                })
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests;
