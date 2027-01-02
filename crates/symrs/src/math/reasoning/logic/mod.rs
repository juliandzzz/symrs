//! Propositional formulas, normal forms, Boolean minimization and SAT queries.

mod expr;
mod sat;
mod simplify;

pub use expr::{BoolExpr, TseitinCnf};
pub use sat::{
    IncrementalSat, all_models, entails, is_contradiction, is_equivalent, is_tautology, satisfiable,
};
pub use simplify::{MAX_EXACT_LOGIC_VARIABLES, pos_form, simplify_logic, sop_form};
