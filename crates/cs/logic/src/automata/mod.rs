//! Exact regular languages and recognizable rational series.

pub mod cfg;
pub mod regex;
pub mod weighted;

pub use regex::{Dfa, Regex, RegexKind};
pub use weighted::WeightedAutomaton;
