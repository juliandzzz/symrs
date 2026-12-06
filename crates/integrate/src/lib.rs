//! Cleanroom rule-based indefinite integration over real elementary and selected special functions.
//!
//! Integration uses unchecked algebraic semantics: conditions are discarded, and
//! primitives are local to intervals where the integrand and formula are defined.
//! Verification is optional and is not used to select or reorder rules.

mod definite;
mod engine;
mod rule;
mod rule_set;

pub mod rubi_ir;
pub mod rubi_runtime;
mod rules;
mod trace;
mod verification;

pub use definite::definite_integrate;
pub use engine::{
    IntegrateError, IntegrateLimits, IntegrateOptions, IntegrateOutcome, IntegrateResult,
    IntegrateStop, integrate_rubi_ir, integrate_rubi_ir_batch, integrate_with_rules,
    rubi_ir_rule_count,
};
pub use rule::{CompiledRule, RuleInput, RulePlan};
pub use rule_set::RuleSet;
pub use trace::{IntegrationStep, IntegrationTrace};
pub use verification::{NumericVerification, VerificationMode, VerificationReport, verify};

use std::collections::BTreeMap;

use engine::integrate_standard;
use rayon::prelude::*;
use symrs_core::{Expr, Symbol};

/// Integrates using the indexed textbook rules, falling back to static MIT RUBI.
/// A core-rule work-limit stop is returned without trying the second engine.
pub fn integrate(
    expression: &Expr,
    variable: &Symbol,
    options: &IntegrateOptions,
) -> Result<IntegrateResult, IntegrateError> {
    integrate_standard(
        expression,
        variable,
        options,
        &RuleSet::bind_standard(variable),
    )
}

/// Integrates independently over an indexed batch, preserving input order.
pub fn integrate_batch(
    items: &[(&Expr, &Symbol)],
    options: &IntegrateOptions,
) -> Vec<Result<IntegrateResult, IntegrateError>> {
    // Bind each Rust pattern once per distinct symbol, then share immutable
    // matchers across workers. BTreeMap iteration is not used for output order.
    let mut patterns = BTreeMap::new();
    for &(_, variable) in items {
        patterns
            .entry(variable)
            .or_insert_with(|| RuleSet::bind_standard(variable));
    }
    let run = |&(expression, variable): &(&Expr, &Symbol)| {
        integrate_standard(expression, variable, options, &patterns[variable])
    };
    if items.len() >= options.parallel_threshold() {
        items.par_iter().map(run).collect()
    } else {
        items.iter().map(run).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_index_preserves_sorted_rule_decisions_and_traces() {
        let variable = Symbol::new("x");
        let x = Expr::symbol(variable.name());
        let sine = Expr::apply("sin", [x.clone()]);
        let exponential = Expr::apply("exp", [x.clone()]);
        let cosine = Expr::apply("cos", [x.clone()]);
        let affine = Expr::add([Expr::integer(2), x.clone()]);
        let quadratic = Expr::pow(x.clone(), 2).unwrap();
        let inputs = [
            Expr::add([sine.clone(), exponential.clone()]),
            Expr::mul([Expr::pow(x.clone(), -1).unwrap(), sine.clone()]),
            Expr::mul([sine.clone(), cosine]),
            Expr::pow(Expr::add([Expr::integer(2), sine.clone()]), -1).unwrap(),
            Expr::pow(exponential.clone(), 3).unwrap(),
            Expr::mul([Expr::pow(affine, -2).unwrap(), exponential]),
            Expr::apply("sinh", [quadratic.clone()]),
            Expr::apply("log", [Expr::mul([Expr::integer(2), quadratic])]),
            Expr::apply("exp", [sine]),
            Expr::mul([x.clone(), Expr::apply("exp", [Expr::pow(x, 2).unwrap()])]),
        ];
        let options = IntegrateOptions::default().with_trace(true);
        for input in inputs {
            let unindexed =
                integrate_with_rules(&input, &variable, &options, RuleSet::standard()).unwrap();
            let indexed = engine::integrate_bound(
                &input,
                &variable,
                &options,
                &RuleSet::standard().bind_indexed(&variable),
            )
            .unwrap();
            assert_eq!(indexed, unindexed, "index changed the rewrite for {input}");
            if matches!(unindexed.outcome(), IntegrateOutcome::Solved(_)) {
                assert_eq!(integrate(&input, &variable, &options).unwrap(), unindexed);
            }
        }
    }
}
