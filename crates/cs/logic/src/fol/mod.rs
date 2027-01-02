//! First-order syntax, exact normal forms, proof search and finite semantics.
mod clauses;
mod ground;
mod herbrand;
mod inference;
mod model;
mod resolution;
mod syntax;
mod tableau;
pub use crate::rewriting::UnificationError;
pub use clauses::{FolAtom, FolClause, FolLiteral, clausal_form};
pub use herbrand::{HerbrandLimits, herbrand_expansion, herbrand_universe};
pub use inference::{factor_clause, paramodulate, resolve_clauses, unify_terms};
pub use model::{FiniteModel, ModelLimits, find_finite_countermodel, find_finite_model};
pub use resolution::{
    ResolutionLimits, ResolutionProof, ResolutionRule, ResolutionStep, prove_by_resolution,
};
pub use syntax::{FolFormula, FolSubstitution, FolTerm};
pub use tableau::{TableauLimits, TableauProof, TableauRule, TableauStep, prove_by_tableau};

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum FolError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("first-order search exhausted its {0} limit")]
    Limit(&'static str),
    #[error("symbol {name:?}/{arity} is absent from the model")]
    UnknownSymbol { name: String, arity: usize },
    #[error(transparent)]
    Logic(#[from] crate::LogicError),
}

fn refutation_target(premises: &[FolFormula], goal: &FolFormula) -> FolFormula {
    premises.iter().fold(
        FolFormula::Not(Box::new(goal.universal_closure())),
        |acc, p| FolFormula::And(Box::new(p.universal_closure()), Box::new(acc)),
    )
}
fn spend(
    budget: &mut symrs_core::WorkGuard,
    amount: usize,
    label: &'static str,
) -> Result<(), FolError> {
    budget.charge(amount).map_err(|error| match error {
        symrs_core::BudgetExceeded::Cancelled(e) => e.into(),
        symrs_core::BudgetExceeded::Exhausted { .. } | symrs_core::BudgetExceeded::Overflow => {
            FolError::Limit(label)
        }
    })
}
