//! Quantifier elimination, Boolean games, and propositional interpolation.

pub mod acf;
pub mod boolean;
mod circuit;
pub mod presburger;

pub use acf::{AcfFormula, decide as decide_acf, eliminate_quantifiers as eliminate_acf};
pub use boolean::*;
pub use presburger::{
    LinearTerm, PresburgerAtom, PresburgerFormula, decide as decide_presburger,
    eliminate_quantifiers as eliminate_presburger, existential_witness, existential_witnesses,
};
