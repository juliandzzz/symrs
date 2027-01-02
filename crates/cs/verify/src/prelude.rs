//! Common imports for exact SMT, verification conditions, and certificates.
//!
//! ```
//! use symrs_verify::prelude::*;
//!
//! let limits = SmtLimits::default().with_max_formula_nodes(0);
//! assert!(matches!(
//!     smt_solve_all_with_limits(&[SmtFormula::True], limits),
//!     Err(SmtUnknown::FormulaSize),
//! ));
//! ```

pub use crate::certificates::{
    CertificateAudit, CertificateError, ProofCertificate, ProofWitness, WitnessKind,
    verify_certificate,
};
pub use crate::hoare::{Stmt, VcError, VcLimits, VerificationReport, verify_hoare_triple};
pub use crate::smt::{Model, RelationOp};
pub use crate::sos::rounding::{GramRoundingLimits, round_gram};
pub use crate::sos::{SosCertificate, SosError, SosOptions, decompose_sos};
pub use crate::transition::{Transition, TransitionError};
pub use crate::virtual_sub::{VsLimits, eliminate_exists};
pub use crate::{
    NlsatLimits, NlsatResult, NlsatSolver, SmtBackend, SmtFormula, SmtLib2Error, SmtLib2Script,
    SmtLimits, SmtResult, SmtSolver, SmtUnknown, export_smtlib2, parse_smtlib2, smt_solve_all,
    smt_solve_all_with_limits,
};
