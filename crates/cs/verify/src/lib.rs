//! Symbolic program verification, exact nonlinear SMT, and polynomial certificates.

pub mod certificates;
pub mod hoare;
pub mod invariant;
pub mod logic_bridge;
mod nlsat;
pub mod prelude;
pub mod smt;
pub mod smtlib2;
pub mod sos;
pub mod termination;
pub mod transition;
pub mod virtual_sub;

pub use nlsat::{NlsatConflict, NlsatLimits};
pub use smt::{
    NlsatResult, NlsatSolver, SmtBackend, SmtFormula, SmtLimits, SmtResult, SmtSolver, SmtUnknown,
    smt_solve_all, smt_solve_all_with_limits,
};
pub use smtlib2::{SmtLib2Error, SmtLib2Script, SmtLib2Sort, export_smtlib2, parse_smtlib2};

mod polynomial;

#[cfg(test)]
mod test_support;
