use super::execute::{ResolverContext, resolve_inner};
use super::*;
use num_traits::One;
use std::collections::HashSet;

#[test]
fn genuine_recursive_reentry_remains_typed_as_cycle() {
    let variable = Symbol::new("x");
    let source = Expr::apply("unhandled", [Expr::symbol("x")]);
    let limits = IntegrationReductionLimits::default();
    let checked = CheckedReduction {
        source: source.clone(),
        explicit_contribution: Expr::integer(0),
        residuals: vec![ResidualIntegral::new(BigRational::one(), source.clone())],
        validity_conditions: Vec::new(),
        evidence: ReductionEvidence {
            normal_form_terms: 0,
            checked_residuals: 1,
            work_used: 0,
        },
    };
    let mut trace = Vec::new();
    let mut context = ResolverContext {
        variable: &variable,
        limits,
        remaining_work: limits.max_work,
        active_integrands: HashSet::from([source]),
        trace: &mut trace,
    };

    assert!(matches!(
        resolve_inner(checked, 1, &mut context),
        Err(NativeIntegrationFailure::CycleDetected)
    ));
}
