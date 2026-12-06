//! Exact logic, rewriting, type inference, and formal-language algorithms.
//!
//! - [`qe`]: quantifier projection over integers and algebraically closed fields,
//!   Boolean games with certificates, and propositional Craig interpolation.
//! - [`sequent`]: classical, intuitionistic, and modal proofs or finite countermodels.
//! - [`rewriting`]: first-order unification, termination orders, and completion.
//! - [`lambda_calc`]: λ/SKI reduction, principal types, and typed proof terms.
//! - [`automata`]: Boolean regular languages and rational weighted series.
//!
//! Search is bounded by [`LogicLimits`]. Exhausting a budget is not a negative
//! answer: in particular, unrestricted normalization and completion need not terminate.
//!
//! # Example
//!
//! A private hypothesis can be forgotten when interpolating an implication.
//!
//! ```
//! use symrs_logic::prelude::*;
//! # fn main() -> Result<()> {
//!
//! let shared = BoolExpr::var("p");
//! let premise = BoolExpr::and([BoolExpr::var("private"), shared.clone()]);
//! let conclusion = BoolExpr::or([shared.clone(), BoolExpr::var("other")]);
//! let limits = LogicLimits::default().with_max_steps(100);
//! let i = craig_interpolant(&premise, &conclusion, &limits)?;
//! assert_eq!(i, shared);
//! assert!(verify_interpolant(&premise, &conclusion, &i, &limits)?);
//! # Ok(())
//! # }
//! ```

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_examples {}

pub mod automata;
pub mod fol;
pub mod lambda_calc;
mod limits;
pub mod prelude;
pub mod qe;
pub mod rewriting;
pub mod sequent;
pub mod temporal;

pub(crate) use limits::Budget;
pub use limits::{LogicError, LogicLimits};

/// The result of a fallible logic operation.
pub type Result<T> = std::result::Result<T, LogicError>;

pub use automata::{Dfa, Regex, WeightedAutomaton};
pub use lambda_calc::{LambdaTerm, SkiTerm};
pub use qe::{
    AcfFormula, PresburgerFormula, QbfFormula, craig_interpolant, decide_acf, decide_presburger,
    decide_qbf, eliminate_acf, eliminate_presburger, existential_witness, existential_witnesses,
};
pub use rewriting::{ReductionOrder, Rule, Term};
pub use sequent::{
    KripkeModel, ModalFormula, ProofTree, Sequent, SequentLogic, evaluate_kripke, verify_proof,
};
