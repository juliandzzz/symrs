//! Offline-compiled and curated core chapter rules from MIT RUBI.

mod algebraic;
mod circular;
pub(super) mod generated;
mod hyperbolic;
mod lowering;
mod support;
mod transcendental;

pub(super) const CURATED: &[&[crate::CompiledRule]] = &[
    algebraic::RULES,
    circular::RULES,
    hyperbolic::RULES,
    transcendental::RULES,
];
