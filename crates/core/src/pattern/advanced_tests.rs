use std::sync::Arc;

use crate::conditional_matching::{match_assignments, match_conditional, match_modulo};
use crate::{AtomKind, Expr, SymbolRegistry};

use super::*;

fn call(name: &str, args: Vec<Pattern>) -> Pattern {
    Pattern::Node {
        head: ExprHead::Function(name.into()),
        args,
    }
}

fn blank() -> Pattern {
    Pattern::Blank { head: None }
}

fn capture(name: &str) -> Pattern {
    Pattern::Capture {
        name: name.into(),
        pattern: Box::new(blank()),
    }
}

fn lit(n: i32) -> Pattern {
    Pattern::Literal(Expr::integer(n))
}

fn at_root() -> MatchOptions {
    MatchOptions {
        max_level: Some(0),
        ..MatchOptions::default()
    }
}

#[test]
fn sequences_split_ordered_arguments_greedily_or_non_greedily() {
    let registry = SymbolRegistry::default();
    let expr = Expr::apply("f", [1, 2, 3].map(Expr::integer));
    let pattern = call(
        "f",
        vec![Pattern::SeqZero("a".into()), Pattern::SeqOne("b".into())],
    );
    let mut options = at_root();
    let lengths = |opts: &MatchOptions| {
        find_all_matches(&pattern, &expr, &registry, opts, None)
            .unwrap()
            .iter()
            .map(|m| m.sequence("a").unwrap().len())
            .collect::<Vec<_>>()
    };
    assert_eq!(lengths(&options), [2, 1, 0]);
    options.non_greedy.insert("a".into());
    assert_eq!(lengths(&options), [0, 1, 2]);

    let repeat = call("f", vec![Pattern::SeqOne("a".into()); 2]);
    let subject = Expr::apply("f", [1, 2, 1, 2].map(Expr::integer));
    let m = match_at_site(&repeat, &subject, &registry, &options, None)
        .unwrap()
        .unwrap();
    assert_eq!(
        m.sequence("a").unwrap(),
        &[Expr::integer(1), Expr::integer(2)]
    );
    assert!(m.scalar("a").is_none());
    assert!(
        match_at_site(&repeat, &expr, &registry, &options, None)
            .unwrap()
            .is_none()
    );
    assert!(
        match_at_site(
            &call("f", vec![Pattern::SeqOne("a".into())]),
            &Expr::apply("f", []),
            &registry,
            &options,
            None
        )
        .unwrap()
        .is_none()
    );
}

#[test]
fn sequence_patterns_cover_sums_products_and_legacy_entrypoints() {
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let c = Expr::symbol("c");
    let registry = SymbolRegistry::default();
    let options = at_root();
    for (head, expr) in [
        (ExprHead::Add, Expr::add([a.clone(), b.clone(), c.clone()])),
        (ExprHead::Mul, Expr::mul([a.clone(), b.clone(), c.clone()])),
    ] {
        let mut attrs = AttributeMap::new();
        attrs.insert(
            head.clone(),
            HeadAttributes {
                associative: true,
                commutative: true,
                ..HeadAttributes::default()
            },
        );
        let pattern = Pattern::Node {
            head,
            args: vec![Pattern::Literal(b.clone()), Pattern::SeqOne("tail".into())],
        };
        let found = find_all_matches(&pattern, &expr, &registry, &options, None).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].sequence("tail").unwrap(), &[a.clone(), c.clone()]);
        let result = match_pattern(&pattern, &expr, &attrs, options.limits).unwrap();
        assert!(result.matched);
        assert_eq!(result.bindings, found[0].bindings());
        assert_eq!(
            match_assignments(&pattern, &expr, &attrs, options.limits).unwrap(),
            std::slice::from_ref(&result.bindings)
        );
        assert!(
            match_conditional(&pattern, &expr, &attrs, options.limits, &|b| b
                == &result.bindings)
            .unwrap()
            .is_some()
        );
        assert!(
            match_modulo(&pattern, &expr, &attrs, options.limits, &|a, b| a == b)
                .unwrap()
                .is_some()
        );
    }
}

#[test]
fn alternatives_and_conditions_filter_complete_matches_and_deduplicate() {
    let registry = SymbolRegistry::default();
    let leaf = Expr::integer(2);
    let expr = Expr::apply("root", [leaf.clone(), Expr::apply("inner", [leaf.clone()])]);
    let pattern = Pattern::Alt(vec![lit(2), lit(2), lit(3)]);
    let opts = MatchOptions {
        min_level: 1,
        max_level: Some(2),
        ..MatchOptions::default()
    };
    let found = find_all_matches(&pattern, &expr, &registry, &opts, None).unwrap();
    assert_eq!(
        found.iter().map(LocatedMatch::path).collect::<Vec<_>>(),
        [&[0][..], &[1, 0][..]]
    );
    let pat = call(
        "root",
        vec![
            capture("head"),
            Pattern::Alt(vec![lit(0), Pattern::SeqOne("tail".into())]),
        ],
    );
    let cond = PatternCondition::And(vec![
        PatternCondition::AtomKind(AtomKind::Fn),
        PatternCondition::AtomKind(AtomKind::Num).on("head"),
        PatternCondition::Contains(leaf.clone()).on("tail"),
        PatternCondition::Length {
            min: 1,
            max: Some(1),
        }
        .on("tail"),
        PatternCondition::Or(vec![
            PatternCondition::AtomKind(AtomKind::Var),
            PatternCondition::Not(Box::new(PatternCondition::Contains(Expr::integer(3)))),
        ]),
        PatternCondition::Compare {
            left: ConditionValue::Binding("head".into()),
            op: Comparison::Greater,
            right: ConditionValue::Literal(Expr::integer(1)),
        },
        PatternCondition::Custom(Arc::new(move |b| b.get("head") == Some(&leaf))),
    ]);
    let matched = match_at_site(&pat, &expr, &registry, &at_root(), Some(&cond)).unwrap();
    assert!(matched.is_some());
}

#[test]
fn resource_limits_stop_enumeration_with_a_single_error() {
    let registry = SymbolRegistry::default();
    let subject = Expr::apply("f", [1, 2, 3].map(Expr::integer));
    let pattern = call(
        "f",
        vec![Pattern::SeqZero("a".into()), Pattern::SeqZero("b".into())],
    );
    let opts = MatchOptions {
        limits: MatchLimits {
            max_states: 1,
            ..MatchLimits::default()
        },
        ..at_root()
    };
    let mut matches = match_all_iter(&pattern, &subject, &registry, &opts, None);
    assert!(matches!(
        matches.next(),
        Some(Err(MatchError::ResourceLimit {
            resource: "states",
            limit: 1
        }))
    ));
    assert!(matches.next().is_none());
    assert!(matches.next().is_none());
}

#[test]
fn commutative_only_heads_permute_but_never_group_arguments() {
    let attrs = AttributeMap::from([(
        ExprHead::Function("f".into()),
        HeadAttributes {
            commutative: true,
            ..Default::default()
        },
    )]);
    let limits = MatchLimits::default();
    let pattern = call("f", vec![lit(1), capture("x")]);
    let binary = Expr::apply("f", [2, 1].map(Expr::integer));
    let result = match_pattern(&pattern, &binary, &attrs, limits).unwrap();
    assert_eq!(result.bindings["x"], Expr::integer(2));
    assert!(
        !match_pattern(&pattern, &binary, &AttributeMap::new(), limits)
            .unwrap()
            .matched
    );
    let ternary = Expr::apply("f", [2, 3, 1].map(Expr::integer));
    assert!(
        !match_pattern(&pattern, &ternary, &attrs, limits)
            .unwrap()
            .matched
    );
    let permuted = call("f", vec![capture("x"), lit(1), lit(2)]);
    let result = match_pattern(&permuted, &ternary, &attrs, limits).unwrap();
    assert_eq!(result.bindings["x"], Expr::integer(3));
    assert_eq!(
        match_assignments(&permuted, &ternary, &attrs, limits).unwrap(),
        [result.bindings]
    );
    let choices = call("f", vec![capture("x"), capture("y")]);
    let result = match_conditional(&choices, &binary, &attrs, limits, &|b| {
        b["x"] == Expr::integer(1)
    })
    .unwrap()
    .unwrap();
    assert_eq!(result.bindings["y"], Expr::integer(2));
    assert!(matches!(
        match_pattern(
            &permuted,
            &ternary,
            &attrs,
            MatchLimits {
                max_states: 3,
                ..limits
            }
        ),
        Err(MatchError::ResourceLimit {
            resource: "states",
            limit: 3
        })
    ));
}

#[test]
fn flat_search_charges_shared_occurrences_before_materializing_leaves() {
    let mut registry = SymbolRegistry::default();
    registry.register("f", crate::SymbolAttribute::Flat);
    let expr = (0..40).fold(Expr::integer(1), |x, _| Expr::apply("f", [x.clone(), x]));
    let pattern = call("f", vec![Pattern::SeqOne("all".into())]);
    let mut options = at_root();
    options.limits.max_states = 64;
    assert_eq!(
        match_at_site(&pattern, &expr, &registry, &options, None),
        Err(MatchError::ResourceLimit {
            resource: "states",
            limit: 64
        })
    );
    options.limits.max_depth = 8;
    assert_eq!(
        match_at_site(&pattern, &expr, &registry, &options, None),
        Err(MatchError::ResourceLimit {
            resource: "depth",
            limit: 8
        })
    );
}

#[test]
fn sequences_respect_registered_symmetries_flattening_and_aliases() {
    use crate::SymbolAttribute::{Antisymmetric, Cyclesymmetric, Flat, Symmetric};
    let mut registry = SymbolRegistry::default();
    registry
        .set_default_namespace("algebra")
        .register("s", Symmetric)
        .register("a", Antisymmetric)
        .register("c", Cyclesymmetric)
        .register("f", Flat)
        .alias("comm", "s")
        .add_tag("s", "head");
    let opts = at_root();
    let cond = PatternCondition::And(vec![
        PatternCondition::HasAttribute(Symmetric),
        PatternCondition::HasTag("head".into()),
    ]);
    let symmetric = Expr::apply("algebra::comm", [3, 1, 2].map(Expr::integer));
    let m = match_at_site(
        &call("s", vec![lit(1), Pattern::SeqOne("tail".into())]),
        &symmetric,
        &registry,
        &opts,
        Some(&cond),
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        m.sequence("tail").unwrap(),
        &[Expr::integer(3), Expr::integer(2)]
    );
    assert_eq!(m.sign(), 1);

    let antisymmetric = Expr::apply("a", [3, 1, 2].map(Expr::integer));
    let m = match_at_site(
        &call("a", vec![lit(1), Pattern::SeqOne("tail".into())]),
        &antisymmetric,
        &registry,
        &opts,
        None,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        m.sequence("tail").unwrap(),
        &[Expr::integer(3), Expr::integer(2)]
    );
    assert_eq!(m.sign(), -1);

    let cyclic = Expr::apply("c", [2, 1, 3].map(Expr::integer));
    let m = match_at_site(
        &call("c", vec![lit(1), Pattern::SeqOne("tail".into())]),
        &cyclic,
        &registry,
        &opts,
        None,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        m.sequence("tail").unwrap(),
        &[Expr::integer(3), Expr::integer(2)]
    );
    assert_eq!(m.sign(), 1);

    let flat = Expr::apply(
        "f",
        [
            Expr::integer(1),
            Expr::apply("algebra::f", [2, 3].map(Expr::integer)),
        ],
    );
    let m = match_at_site(
        &call("f", vec![lit(1), Pattern::SeqOne("tail".into())]),
        &flat,
        &registry,
        &opts,
        None,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        m.sequence("tail").unwrap(),
        &[Expr::integer(2), Expr::integer(3)]
    );
}

#[test]
fn nested_antisymmetry_only_factors_out_through_linear_heads() {
    use crate::SymbolAttribute::{Antisymmetric, Linear};
    let mut registry = SymbolRegistry::default();
    registry
        .register("a", Antisymmetric)
        .register("linear", Linear);
    let opts = at_root();
    let reverse = Expr::apply("a", [2, 1].map(Expr::integer));
    let oriented = Pattern::Capture {
        name: "oriented".into(),
        pattern: Box::new(call("a", vec![lit(1), lit(2)])),
    };
    let blocked = match_at_site(
        &call("unknown", vec![oriented.clone()]),
        &Expr::apply("unknown", [reverse.clone()]),
        &registry,
        &opts,
        None,
    )
    .unwrap();
    assert!(blocked.is_none());
    let found = match_at_site(
        &call("linear", vec![oriented]),
        &Expr::apply("linear", [reverse.clone()]),
        &registry,
        &opts,
        None,
    )
    .unwrap()
    .unwrap();
    assert_eq!(found.sign(), -1);
    assert_eq!(
        found.scalar("oriented"),
        Some(&Expr::mul([Expr::integer(-1), reverse]))
    );
}

#[test]
fn first_match_short_circuits_before_exhausting_later_alternatives() {
    let registry = SymbolRegistry::default();
    let expression = Expr::integer(7);
    let pattern = Pattern::Alt(vec![lit(7); 4]);
    let options = MatchOptions {
        limits: MatchLimits {
            max_states: 2,
            ..MatchLimits::default()
        },
        ..at_root()
    };
    assert!(has_match(&pattern, &expression, &registry, &options, None).unwrap());
    assert!(find_all_matches(&pattern, &expression, &registry, &options, None).is_err());
}

#[test]
fn trailing_sequence_only_tries_the_one_length_that_can_finish_the_match() {
    let registry = SymbolRegistry::default();
    let subject = Expr::apply("f", (0..256).map(Expr::integer));
    let pattern = call("f", vec![Pattern::SeqZero("all".into())]);
    let options = MatchOptions {
        limits: MatchLimits {
            max_states: 6,
            ..MatchLimits::default()
        },
        ..at_root()
    };
    let matches = find_all_matches(&pattern, &subject, &registry, &options, None).unwrap();
    assert_eq!(matches.len(), 1);
    assert_eq!(matches[0].sequence("all").unwrap().len(), 256);
}
