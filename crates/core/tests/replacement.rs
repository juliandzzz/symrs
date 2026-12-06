use symrs_core::pattern::{ExprHead, MatchOptions, Pattern, PatternCondition};
use symrs_core::replacement::{
    Replacement, RewriteError, RewriteRuleSpec, replace_all, replace_iter, replace_multiple,
    replace_once,
};
use symrs_core::{DomainCondition, Expr, SymbolAttribute, SymbolRegistry};

fn registry() -> SymbolRegistry {
    SymbolRegistry::default()
}

fn capture(name: &str) -> Pattern {
    Pattern::Capture {
        name: name.to_owned(),
        pattern: Box::new(Pattern::Blank { head: None }),
    }
}

fn function(name: &str, args: Vec<Pattern>) -> Pattern {
    Pattern::Node {
        head: ExprHead::Function(name.to_owned()),
        args,
    }
}

fn call(name: &str, args: Vec<Expr>) -> Expr {
    Expr::apply(name, args)
}

fn symbol(name: &str) -> Expr {
    Expr::symbol(name)
}

fn all(expression: &Expr, rule: &RewriteRuleSpec) -> Expr {
    replace_all(expression, rule, &registry(), &MatchOptions::default())
        .expect("replacement should succeed")
}

fn assert_clone_send_sync<T: Clone + Send + Sync>() {}

#[test]
fn public_types_are_clone_send_sync() {
    assert_clone_send_sync::<Replacement>();
    assert_clone_send_sync::<RewriteRuleSpec>();
}

#[test]
fn literal_and_captured_function_rewrites_are_simultaneous() {
    let expression = Expr::add([call("f", vec![symbol("a")]), call("f", vec![symbol("b")])]);
    let rule = RewriteRuleSpec::new(
        function("f", vec![capture("argument")]),
        function("g", vec![capture("argument")]),
    );
    let expected = Expr::add([call("g", vec![symbol("a")]), call("g", vec![symbol("b")])]);
    assert_eq!(all(&expression, &rule), expected);
}

#[test]
fn outermost_match_wins_over_nested_matches() {
    let expression = call("f", vec![call("f", vec![symbol("x")])]);
    let rule = RewriteRuleSpec::new(function("f", vec![capture("inner")]), capture("inner"));
    assert_eq!(all(&expression, &rule), call("f", vec![symbol("x")]));
}

#[test]
fn sequence_placeholders_splice_arguments() {
    let pattern = Pattern::Node {
        head: ExprHead::Function("f".to_owned()),
        args: vec![capture("first"), Pattern::SeqZero("rest".to_owned())],
    };
    let rhs = Pattern::Node {
        head: ExprHead::Function("g".to_owned()),
        args: vec![Pattern::SeqZero("rest".to_owned()), capture("first")],
    };
    let rule = RewriteRuleSpec::new(pattern, rhs);
    let expression = call("f", vec![symbol("a"), symbol("b"), symbol("c")]);
    assert_eq!(
        all(&expression, &rule),
        call("g", vec![symbol("b"), symbol("c"), symbol("a")]),
    );
}

#[test]
fn sequence_one_requires_a_nonempty_splice() {
    let pattern = Pattern::Node {
        head: ExprHead::Function("f".to_owned()),
        args: vec![Pattern::SeqOne("items".to_owned())],
    };
    let rhs = Pattern::Node {
        head: ExprHead::Function("g".to_owned()),
        args: vec![Pattern::SeqOne("items".to_owned())],
    };
    let rule = RewriteRuleSpec::new(pattern, rhs);
    assert_eq!(
        all(&call("f", vec![symbol("a"), symbol("b")]), &rule),
        call("g", vec![symbol("a"), symbol("b")]),
    );
    assert_eq!(all(&call("f", vec![]), &rule), call("f", vec![]));
}

#[test]
fn optional_captures_use_their_match_default_on_the_rhs() {
    let pattern = Pattern::Node {
        head: ExprHead::Function("f".to_owned()),
        args: vec![capture("x"), Pattern::opt_add_term("y")],
    };
    let rhs = Pattern::Node {
        head: ExprHead::Add,
        args: vec![capture("x"), capture("y")],
    };
    let rule = RewriteRuleSpec::new(pattern, rhs);
    assert_eq!(
        all(&call("f", vec![Expr::integer(3)]), &rule),
        Expr::integer(3)
    );
    assert_eq!(
        all(&call("f", vec![Expr::integer(3), Expr::integer(4)]), &rule),
        Expr::integer(7),
    );
}

#[test]
fn binding_transforms_apply_to_scalar_bindings() {
    let rule = RewriteRuleSpec::new(
        function("f", vec![capture("x")]),
        Replacement::binding_transform("x", |value, _registry| {
            Ok(Expr::add([value.clone(), Expr::integer(1)]))
        }),
    );
    assert_eq!(
        all(&call("f", vec![symbol("a")]), &rule),
        Expr::add([symbol("a"), Expr::integer(1)]),
    );
}

#[test]
fn antisymmetric_match_sign_multiplies_the_replacement() {
    let mut registry = SymbolRegistry::default();
    registry.register("f", SymbolAttribute::Antisymmetric);
    let rule = RewriteRuleSpec::new(
        Pattern::Node {
            head: ExprHead::Function("f".to_owned()),
            args: vec![capture("moved"), Pattern::Literal(symbol("x"))],
        },
        capture("moved"),
    );
    let expression = call("f", vec![symbol("x"), symbol("y")]);
    let result = replace_all(&expression, &rule, &registry, &MatchOptions::default())
        .expect("replacement should succeed");
    assert_eq!(result, Expr::mul([Expr::integer(-1), symbol("y")]));
}

#[test]
fn computed_replacements_see_the_whole_match() {
    let rule = RewriteRuleSpec::new(
        function("f", vec![capture("x")]),
        Replacement::from_fn(|matched| {
            let value = matched.scalar("x").expect("x is bound");
            Ok(call("g", vec![value.clone(), matched.expression().clone()]))
        }),
    );
    let expression = call("f", vec![symbol("a")]);
    assert_eq!(
        all(&expression, &rule),
        call("g", vec![symbol("a"), expression.clone()]),
    );
}

#[test]
fn computed_replacements_receive_the_occurrence_path() {
    let expression = call("f", vec![call("h", vec![call("g", vec![symbol("a")])])]);
    let rule = RewriteRuleSpec::new(
        function("g", vec![capture("x")]),
        Replacement::from_fn(|matched| {
            assert_eq!(matched.path(), &[0usize, 0][..]);
            assert_eq!(matched.expression(), &call("g", vec![symbol("a")]));
            Ok(symbol("hit"))
        }),
    );
    assert_eq!(
        all(&expression, &rule),
        call("f", vec![call("h", vec![symbol("hit")])]),
    );
}

#[test]
fn node_replacements_rebuild_heads_and_powers() {
    let power_rule = RewriteRuleSpec::new(
        Pattern::Node {
            head: ExprHead::Power,
            args: vec![capture("base"), capture("exponent")],
        },
        Replacement::node(
            ExprHead::Power,
            vec![
                Replacement::binding_transform("base", |value, _registry| {
                    Ok(call("h", vec![value.clone()]))
                }),
                capture("exponent").into(),
            ],
        ),
    );
    let expression = Expr::pow(symbol("x"), 2).expect("power");
    assert_eq!(
        all(&expression, &power_rule),
        Expr::pow(call("h", vec![symbol("x")]), 2).expect("power"),
    );
}

#[test]
fn power_bases_are_rebuilt_with_their_retained_exponent() {
    let expression = Expr::pow(call("f", vec![symbol("a")]), 2).expect("power");
    let rule = RewriteRuleSpec::new(
        function("f", vec![capture("x")]),
        function("g", vec![capture("x")]),
    );
    assert_eq!(
        all(&expression, &rule),
        Expr::pow(call("g", vec![symbol("a")]), 2).expect("power"),
    );
}

#[test]
fn replace_once_only_rewrites_the_first_site() {
    let expression = call(
        "f",
        vec![call("g", vec![symbol("a")]), call("g", vec![symbol("b")])],
    );
    let rule = RewriteRuleSpec::new(
        function("g", vec![capture("x")]),
        function("h", vec![capture("x")]),
    );
    let result = replace_once(&expression, &rule, &registry(), &MatchOptions::default())
        .expect("replacement should succeed");
    assert_eq!(
        result,
        call(
            "f",
            vec![call("h", vec![symbol("a")]), call("g", vec![symbol("b")])]
        ),
    );
}

#[test]
fn replace_multiple_prefers_earlier_rules_at_the_same_site() {
    let expression = call("f", vec![symbol("a")]);
    let first = RewriteRuleSpec::new(
        function("f", vec![capture("x")]),
        function("g", vec![capture("x")]),
    );
    let second = RewriteRuleSpec::new(
        function("f", vec![capture("x")]),
        function("h", vec![capture("x")]),
    );
    let result = replace_multiple(
        &expression,
        &[first, second],
        &registry(),
        &MatchOptions::default(),
    )
    .expect("replacement should succeed");
    assert_eq!(result, call("g", vec![symbol("a")]));
}

#[test]
fn replace_iter_yields_distinct_single_site_results() {
    let expression = Expr::mul([
        call("f", vec![Expr::integer(1)]),
        call("f", vec![Expr::integer(2)]),
        call("f", vec![Expr::integer(3)]),
    ]);
    let rule = RewriteRuleSpec::new(
        function("f", vec![capture("x")]),
        function("g", vec![capture("x")]),
    );
    let results = replace_iter(&expression, &rule, &registry(), &MatchOptions::default())
        .collect::<Result<Vec<_>, _>>()
        .expect("replacement should succeed");
    assert_eq!(results.len(), 3);
    assert!(results.iter().all(|result| result != &expression));
}

#[test]
fn level_bounds_restrict_the_visited_sites() {
    let expression = call("f", vec![symbol("a")]);
    let rule = RewriteRuleSpec::new(capture("x"), function("g", vec![capture("x")]));
    let options = MatchOptions {
        min_level: 1,
        ..MatchOptions::default()
    };
    assert_eq!(
        replace_all(&expression, &rule, &registry(), &options).expect("replacement"),
        call("f", vec![call("g", vec![symbol("a")])]),
    );
    let options = MatchOptions {
        max_level: Some(0),
        ..MatchOptions::default()
    };
    assert_eq!(
        replace_all(&expression, &rule, &registry(), &options).expect("replacement"),
        call("g", vec![expression.clone()]),
    );
}

#[test]
fn conditions_filter_matches_before_replacement() {
    let rule = RewriteRuleSpec::new(
        function("f", vec![Pattern::SeqOne("items".to_owned())]),
        function("g", vec![Pattern::SeqOne("items".to_owned())]),
    )
    .with_condition(PatternCondition::Length { min: 2, max: None });
    assert_eq!(
        all(&call("f", vec![symbol("a")]), &rule),
        call("f", vec![symbol("a")]),
    );
    assert_eq!(
        all(&call("f", vec![symbol("a"), symbol("b")]), &rule),
        call("g", vec![symbol("a"), symbol("b")]),
    );
}

#[test]
fn guarded_rebuilds_keep_input_restrictions() {
    let guard = DomainCondition::predicate("test::guard", [symbol("a")]);
    let expression =
        Expr::add([call("f", vec![symbol("a")]), symbol("b")]).with_domain_condition(guard.clone());
    let rule = RewriteRuleSpec::new(Pattern::Literal(symbol("a")), symbol("c"));
    let result = all(&expression, &rule);
    let expected =
        Expr::add([call("f", vec![symbol("c")]), symbol("b")]).with_domain_condition(guard.clone());
    assert_eq!(result, expected);
    assert!(result.domain_conditions().contains(&guard));
}

#[test]
fn root_replacement_keeps_the_input_guards() {
    let guard = DomainCondition::predicate("test::guard", [symbol("a")]);
    let expression = call("f", vec![symbol("a")]).with_domain_condition(guard.clone());
    let rule = RewriteRuleSpec::new(
        function("f", vec![capture("x")]),
        function("g", vec![capture("x")]),
    );
    let result = all(&expression, &rule);
    assert!(result.domain_conditions().contains(&guard));
}

#[test]
fn unbound_placeholders_and_unsupported_heads_are_reported() {
    let rule = RewriteRuleSpec::new(capture("x"), capture("missing"));
    let error = replace_all(&symbol("a"), &rule, &registry(), &MatchOptions::default())
        .expect_err("unbound placeholder must fail");
    assert!(matches!(error, RewriteError::UnboundPlaceholder(name) if name == "missing"));

    let rule = RewriteRuleSpec::new(capture("x"), Replacement::node(ExprHead::Symbol, vec![]));
    let error = replace_all(&symbol("a"), &rule, &registry(), &MatchOptions::default())
        .expect_err("unbuildable head must fail");
    assert!(matches!(
        error,
        RewriteError::UnsupportedHead(ExprHead::Symbol)
    ));
}
