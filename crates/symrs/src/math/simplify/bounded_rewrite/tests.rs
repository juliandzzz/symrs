use std::collections::BTreeSet;

use crate::expr::{DomainCondition, Expr, Symbol};
use crate::math::differentiate;

use super::*;

fn pattern(expression: Expr, variables: &[&str]) -> ExprPattern {
    ExprPattern::new(expression, variables.iter().map(Symbol::new))
        .expect("variables occur in pattern value")
}

fn literal_rule(left: &str, right: &str) -> PatternRewriteRule {
    PatternRewriteRule::new(pattern(Expr::symbol(left), &[]), Expr::symbol(right))
}

#[test]
fn ac_matching_is_commutative_and_symbol_bindings_are_consistent() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let sum_pattern = pattern(Expr::add([x.clone(), y.clone()]), &["x", "y"]);
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let matched = match_expr(
        &sum_pattern,
        &Expr::add([b.clone(), a.clone()]),
        ExprMatchLimits::default(),
    )
    .unwrap()
    .expect("AC operands match in either order");
    assert_eq!(
        BTreeSet::from([
            matched.bindings.get(&Symbol::new("x")).unwrap().clone(),
            matched.bindings.get(&Symbol::new("y")).unwrap().clone(),
        ]),
        BTreeSet::from([a, b])
    );

    let repeated = pattern(Expr::apply("f", [x.clone(), x]), &["x"]);
    assert!(
        match_expr(
            &repeated,
            &Expr::apply("f", [Expr::integer(7), Expr::integer(7)]),
            ExprMatchLimits::default(),
        )
        .unwrap()
        .is_some()
    );
    assert!(
        match_expr(
            &repeated,
            &Expr::apply("f", [Expr::integer(7), Expr::integer(8)]),
            ExprMatchLimits::default(),
        )
        .unwrap()
        .is_none()
    );
}

#[test]
fn literal_mismatch_and_guard_obligations_are_explicit() {
    let x = Expr::symbol("x");
    let inverse = Expr::pow(x.clone(), -1).expect("symbolic inverse");
    let inverse_pattern = pattern(inverse, &["x"]);
    let y = Expr::symbol("y");
    let matched = match_expr(
        &inverse_pattern,
        &Expr::pow(y.clone(), -1).unwrap(),
        ExprMatchLimits::default(),
    )
    .unwrap()
    .expect("the substituted nonzero guard is present");
    assert_eq!(matched.bindings.get(&Symbol::new("x")), Some(&y));

    let guarded_pattern =
        Expr::symbol("a").with_domain_condition(DomainCondition::NonZero(Expr::symbol("required")));
    let guarded_pattern = pattern(guarded_pattern, &["a"]);
    assert!(
        match_expr(
            &guarded_pattern,
            &Expr::symbol("value"),
            ExprMatchLimits::default(),
        )
        .unwrap()
        .is_none()
    );

    let guarded_x = x
        .clone()
        .with_domain_condition(DomainCondition::NonZero(x.clone()));
    let nested_guard = pattern(Expr::apply("f", [guarded_x]), &["x"]);
    let subject_with_guard =
        Expr::apply("f", [y.clone()]).with_domain_condition(DomainCondition::NonZero(y.clone()));
    assert!(
        match_expr(
            &nested_guard,
            &subject_with_guard,
            ExprMatchLimits::default(),
        )
        .unwrap()
        .is_some()
    );
    assert!(
        match_expr(
            &nested_guard,
            &Expr::apply("f", [y.clone()]),
            ExprMatchLimits::default(),
        )
        .unwrap()
        .is_none()
    );
    assert!(ExprPattern::new(Expr::symbol("x"), [Symbol::new("missing")]).is_err());
}

#[test]
fn matcher_reports_node_work_and_depth_exhaustion() {
    let x = Expr::symbol("x");
    let simple = pattern(x.clone(), &["x"]);
    assert!(matches!(
        match_expr(
            &simple,
            &Expr::symbol("y"),
            ExprMatchLimits {
                max_nodes: 1,
                ..ExprMatchLimits::default()
            }
        ),
        Err(ExprMatchError::ResourceLimit {
            resource: RewriteResource::Nodes,
            ..
        })
    ));
    assert!(matches!(
        match_expr(
            &simple,
            &Expr::symbol("y"),
            ExprMatchLimits {
                max_work: 2,
                ..ExprMatchLimits::default()
            }
        ),
        Err(ExprMatchError::ResourceLimit {
            resource: RewriteResource::Work,
            ..
        })
    ));
    let nested = pattern(Expr::apply("f", [x]), &["x"]);
    assert!(matches!(
        match_expr(
            &nested,
            &Expr::apply("f", [Expr::symbol("y")]),
            ExprMatchLimits {
                max_depth: 1,
                ..ExprMatchLimits::default()
            }
        ),
        Err(ExprMatchError::ResourceLimit {
            resource: RewriteResource::Depth,
            ..
        })
    ));
}

#[test]
fn one_pass_rewrites_bottom_up_and_preserves_guards() {
    let x = Expr::symbol("x");
    let rule = PatternRewriteRule::new(pattern(Expr::apply("f", [x.clone()]), &["x"]), x);
    let target = Expr::apply("f", [Expr::symbol("y")])
        .with_domain_condition(DomainCondition::NonZero(Expr::symbol("z")));
    let pass = rewrite_once(&target, &[rule], RewriteLimits::default()).unwrap();
    assert_eq!(
        pass.expression,
        Expr::symbol("y").with_domain_condition(DomainCondition::NonZero(Expr::symbol("z")),)
    );
    assert_eq!(pass.rewrites, 1);

    let bottom_up_rules = [
        literal_rule("a", "b"),
        PatternRewriteRule::new(
            pattern(Expr::apply("f", [Expr::symbol("b")]), &[]),
            Expr::symbol("c"),
        ),
    ];
    let bottom_up = rewrite_once(
        &Expr::apply("f", [Expr::symbol("a")]),
        &bottom_up_rules,
        RewriteLimits::default(),
    )
    .unwrap();
    assert_eq!(bottom_up.expression, Expr::symbol("c"));
    assert_eq!(bottom_up.rewrites, 2);
}

#[test]
fn single_pass_uses_first_rule_and_fixed_point_reaches_next_form() {
    let rules = [literal_rule("a", "b"), literal_rule("b", "c")];
    let once = rewrite_once(&Expr::symbol("a"), &rules, RewriteLimits::default()).unwrap();
    assert_eq!(once.expression, Expr::symbol("b"));
    let outcome =
        rewrite_to_fixed_point(&Expr::symbol("a"), &rules, RewriteLimits::default()).unwrap();
    assert_eq!(outcome.expression, Expr::symbol("c"));
    assert_eq!(outcome.termination, RewriteTermination::FixedPoint);
}

#[test]
fn fixed_point_reports_cycles_pass_limits_and_work_limits() {
    let cycle = [literal_rule("x", "y"), literal_rule("y", "x")];
    let outcome =
        rewrite_to_fixed_point(&Expr::symbol("x"), &cycle, RewriteLimits::default()).unwrap();
    assert_eq!(
        outcome.termination,
        RewriteTermination::CycleDetected { first_seen_pass: 0 }
    );

    let x = Expr::symbol("x");
    let growth = [PatternRewriteRule::new(
        pattern(x.clone(), &["x"]),
        Expr::apply("f", [x]),
    )];
    let limited = rewrite_to_fixed_point(
        &Expr::symbol("a"),
        &growth,
        RewriteLimits {
            max_passes: 3,
            ..RewriteLimits::default()
        },
    )
    .unwrap();
    assert_eq!(
        limited.termination,
        RewriteTermination::LimitReached {
            resource: RewriteResource::Passes,
            limit: 3
        }
    );

    let no_work = rewrite_to_fixed_point(
        &Expr::symbol("a"),
        &[],
        RewriteLimits {
            max_work: 0,
            ..RewriteLimits::default()
        },
    )
    .unwrap();
    assert_eq!(
        no_work.termination,
        RewriteTermination::LimitReached {
            resource: RewriteResource::Work,
            limit: 0
        }
    );

    let no_nodes = rewrite_to_fixed_point(
        &Expr::symbol("a"),
        &[],
        RewriteLimits {
            max_nodes: 0,
            ..RewriteLimits::default()
        },
    )
    .unwrap();
    assert_eq!(
        no_nodes.termination,
        RewriteTermination::LimitReached {
            resource: RewriteResource::Nodes,
            limit: 0
        }
    );

    assert!(matches!(
        rewrite_once(
            &Expr::apply("f", [Expr::symbol("a")]),
            &[],
            RewriteLimits {
                max_depth: 1,
                ..RewriteLimits::default()
            }
        ),
        Err(RewriteError::ResourceLimit {
            resource: RewriteResource::Depth,
            limit: 1
        })
    ));
}

#[test]
fn rewritten_expression_is_consumed_by_math_differentiation() {
    let x = Expr::symbol("x");
    let square_pattern = pattern(Expr::apply("Square", [x.clone()]), &["x"]);
    let rule = PatternRewriteRule::new(square_pattern, Expr::pow(x.clone(), 2).unwrap());
    let input = Expr::apply("Square", [x.clone()]);
    let rewritten = rewrite_once(&input, &[rule], RewriteLimits::default())
        .unwrap()
        .expression;
    assert_eq!(rewritten, Expr::pow(x.clone(), 2).unwrap());
    assert_eq!(
        differentiate(&rewritten, &Symbol::new("x")).unwrap(),
        Expr::mul([Expr::integer(2), x])
    );
}
