//! Common imports for formulas, decision procedures, and proof checking.

pub use crate::lambda_calc::{HmExpr, infer_hm};
pub use crate::qe::{BoolExpr, LinearTerm, PresburgerAtom, verify_interpolant};
pub use crate::rewriting::{complete, unify};
pub use crate::sequent::{SequentResult, prove};
pub use crate::{
    AcfFormula, Dfa, LambdaTerm, LogicError, LogicLimits, ModalFormula, PresburgerFormula,
    ProofTree, QbfFormula, ReductionOrder, Regex, Result, Rule, Sequent, SequentLogic, Term,
    WeightedAutomaton, craig_interpolant, decide_acf, decide_presburger, decide_qbf, eliminate_acf,
    eliminate_presburger, verify_proof,
};
