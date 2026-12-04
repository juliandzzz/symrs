//! Untyped lambda calculus and its SKI translation.
//!
//! Terms may contain free variables. Reduction and search are exact; a
//! bounded search can return a common reduct but cannot decide nonjoinability.

mod binding;
mod church;
mod join;
mod reduction;
mod ski;
mod syntax;

pub use binding::{alpha_equivalent, substitute};
pub use church::{as_church_bool, as_church_numeral, church_bool, church_numeral};
pub use join::{Joinability, joinability};
pub use reduction::{
    LambdaBranch, LambdaRule, LambdaRules, LambdaStep, LambdaStrategy, normalize, reduce_once,
    reduce_trace,
};
pub use ski::{bracket_abstract, from_ski, normalize_ski, reduce_ski_once, to_ski};
pub use syntax::{LambdaTerm, LambdaView, SkiTerm, SkiView};

#[cfg(test)]
mod tests;
