use symrs_core::pattern::{
    Comparison, ConditionValue, ExprHead, MatchOptions, Pattern, PatternCondition,
};
use symrs_core::replacement::{Replacement, RewriteRuleSpec};
use symrs_core::transformer::*;
use symrs_core::{DomainCondition, Expr, SymbolRegistry};

fn x() -> Expr {
    Expr::symbol("x")
}

fn symbol(name: &str) -> Expr {
    Expr::symbol(name)
}

fn function(name: &str, args: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::apply(name, args)
}

fn capture(name: &str) -> Pattern {
    Pattern::Capture {
        name: name.to_owned(),
        pattern: Box::new(Pattern::Blank { head: None }),
    }
}

fn seq_zero(name: &str) -> Pattern {
    Pattern::SeqZero(name.to_owned())
}

fn function_pattern(name: &str, args: Vec<Pattern>) -> Pattern {
    Pattern::Node {
        head: ExprHead::Function(name.to_owned()),
        args,
    }
}

fn literal(value: Expr) -> Pattern {
    Pattern::Literal(value)
}

fn replace_x_with_y() -> Transformer {
    Transformer::replace(literal(x()), symbol("y"), None, MatchOptions::default())
}

#[test]
fn expand_distributes_products_and_positive_integer_powers() {
    let expression =
        Expr::pow(Expr::add([x(), Expr::integer(1)]), 2).expect("the square is defined");
    let expanded = Transformer::expand()
        .apply(&expression, &SymbolRegistry::default())
        .expect("expansion succeeds");
    let expected = Expr::add([
        Expr::pow(x(), 2).expect("x squared is defined"),
        Expr::mul([Expr::integer(2), x()]),
        Expr::integer(1),
    ]);
    assert_eq!(expanded, expected);
}

#[test]
fn expand_preserves_domain_conditions() {
    let inverse = Expr::pow(x(), -1).expect("the inverse is guarded");
    let expression =
        Expr::pow(Expr::add([inverse, Expr::integer(1)]), 2).expect("the square is defined");
    let expanded = Transformer::expand()
        .apply(&expression, &SymbolRegistry::default())
        .expect("expansion succeeds");
    assert!(!expanded.domain_conditions().is_empty());
    assert_eq!(expanded.domain_conditions(), expression.domain_conditions());
}

#[test]
fn binomial_expansion_stays_polynomial_sized() {
    let a = symbol("a");
    let b = symbol("b");
    let expression =
        Expr::pow(Expr::add([a.clone(), b.clone()]), 20).expect("the power is defined");
    let expanded = Transformer::expand()
        .apply(&expression, &SymbolRegistry::default())
        .expect("expansion succeeds");
    assert_eq!(expanded.children().len(), 21);
    let central = Expr::mul([
        Expr::integer(184_756),
        Expr::pow(a, 10).expect("a to the tenth is defined"),
        Expr::pow(b, 10).expect("b to the tenth is defined"),
    ]);
    assert!(expanded.children().iter().any(|term| term == &central));
}

#[test]
fn seq_and_then_compose_in_order() {
    let expression = Expr::add([x(), symbol("y")]);
    let transformer = Transformer::seq([
        replace_x_with_y(),
        Transformer::replace(
            literal(symbol("y")),
            symbol("w"),
            None,
            MatchOptions::default(),
        ),
    ])
    .then(Transformer::replace(
        literal(symbol("w")),
        symbol("v"),
        None,
        MatchOptions::default(),
    ));
    let result = transformer
        .apply(&expression, &SymbolRegistry::default())
        .expect("replacement succeeds");
    assert_eq!(result, Expr::mul([Expr::integer(2), symbol("v")]));
}

#[test]
fn fibonacci_via_repeated_replacement() {
    let step = |n: i64| function("g", [Expr::integer(n)]);
    let n_minus = |offset: i64| Pattern::Node {
        head: ExprHead::Add,
        args: vec![capture("n_"), literal(Expr::integer(-offset))],
    };
    let recursive_rule = RewriteRuleSpec::new(
        function_pattern("g", vec![capture("n_")]),
        Pattern::Node {
            head: ExprHead::Add,
            args: vec![
                function_pattern("g", vec![n_minus(1)]),
                function_pattern("g", vec![n_minus(2)]),
            ],
        },
    )
    .with_condition(PatternCondition::Compare {
        left: ConditionValue::Binding("n_".to_owned()),
        op: Comparison::Greater,
        right: ConditionValue::Literal(Expr::integer(1)),
    });
    let zero_rule = RewriteRuleSpec::new(
        function_pattern("g", vec![literal(Expr::integer(0))]),
        Expr::integer(0),
    );
    let one_rule = RewriteRuleSpec::new(
        function_pattern("g", vec![literal(Expr::integer(1))]),
        Expr::integer(1),
    );
    let body = Transformer::seq([
        Transformer::expand(),
        Transformer::replace_multiple(
            vec![zero_rule, one_rule, recursive_rule],
            MatchOptions::default(),
        ),
    ]);
    let result = Transformer::repeat(body, 64)
        .apply(&step(10), &SymbolRegistry::default())
        .expect("Fibonacci reduction succeeds");
    assert_eq!(result, Expr::integer(55));
}

#[test]
fn dirac_gamma_contraction_and_g5_rules_compose() {
    let d = symbol("D");
    let g5 = symbol("g5");
    let gamma = |args: Vec<Pattern>| function_pattern("gamma", args);
    let gamma_expr = |args: Vec<Expr>| function("gamma", args);
    let contraction = RewriteRuleSpec::new(
        gamma(vec![
            seq_zero("prefix___"),
            capture("index_"),
            capture("index_"),
            seq_zero("suffix___"),
        ]),
        Pattern::Node {
            head: ExprHead::Mul,
            args: vec![
                literal(d.clone()),
                gamma(vec![seq_zero("prefix___"), seq_zero("suffix___")]),
            ],
        },
    );
    let move_g5 = RewriteRuleSpec::new(
        gamma(vec![
            seq_zero("prefix___"),
            literal(g5.clone()),
            capture("operand_"),
            seq_zero("suffix___"),
        ]),
        Pattern::Node {
            head: ExprHead::Mul,
            args: vec![
                literal(Expr::integer(-1)),
                gamma(vec![
                    seq_zero("prefix___"),
                    capture("operand_"),
                    literal(g5.clone()),
                    seq_zero("suffix___"),
                ]),
            ],
        },
    );
    let transformer = Transformer::repeat(
        Transformer::replace_multiple(vec![contraction, move_g5], MatchOptions::default()),
        16,
    );
    let registry = SymbolRegistry::default();

    let mu = symbol("mu");
    let nu = symbol("nu");
    let rho = symbol("rho");
    let contracted = transformer
        .apply(
            &gamma_expr(vec![mu.clone(), nu.clone(), nu, rho.clone()]),
            &registry,
        )
        .expect("contraction succeeds");
    assert_eq!(
        contracted,
        Expr::mul([d.clone(), gamma_expr(vec![mu.clone(), rho])])
    );

    let alpha = symbol("alpha");
    let beta = symbol("beta");
    let gamma_symbol = symbol("gamma");
    let chirality = transformer
        .apply(
            &gamma_expr(vec![
                alpha.clone(),
                beta.clone(),
                beta,
                g5.clone(),
                gamma_symbol.clone(),
            ]),
            &registry,
        )
        .expect("gamma-five movement succeeds");
    assert_eq!(
        chirality,
        Expr::mul([
            Expr::integer(-1),
            d,
            gamma_expr(vec![alpha, gamma_symbol, g5]),
        ])
    );
}

#[test]
fn break_chain_stops_the_current_chain() {
    let transformer = Transformer::seq([
        replace_x_with_y(),
        Transformer::break_chain(),
        Transformer::replace(
            literal(symbol("y")),
            symbol("z"),
            None,
            MatchOptions::default(),
        ),
    ]);
    let result = transformer
        .apply(&x(), &SymbolRegistry::default())
        .expect("chain executes");
    assert_eq!(result, symbol("y"));
}

#[test]
fn if_changed_runs_the_follow_up_only_after_a_change() {
    let transformer = Transformer::if_changed(
        replace_x_with_y(),
        Transformer::replace(
            literal(symbol("y")),
            symbol("z"),
            None,
            MatchOptions::default(),
        ),
    );
    assert_eq!(
        transformer
            .apply(&x(), &SymbolRegistry::default())
            .expect("conditional chain executes"),
        symbol("z")
    );

    let unchanged = Transformer::if_changed(
        Transformer::replace(
            literal(symbol("missing")),
            symbol("y"),
            None,
            MatchOptions::default(),
        ),
        replace_x_with_y(),
    );
    assert_eq!(
        unchanged
            .apply(&x(), &SymbolRegistry::default())
            .expect("conditional chain executes"),
        x()
    );
}

#[test]
fn map_terms_maps_each_summand() {
    let expression = Expr::add([x(), symbol("y"), Expr::integer(4)]);
    let result = Transformer::map_terms(replace_x_with_y())
        .apply(&expression, &SymbolRegistry::default())
        .expect("term mapping succeeds");
    assert_eq!(
        result,
        Expr::add([symbol("y"), symbol("y"), Expr::integer(4)])
    );
}

#[test]
fn map_terms_absorbs_breaks_per_term() {
    let expression = Expr::add([x(), symbol("y"), Expr::integer(4)]);
    let transformer = Transformer::map_terms(Transformer::if_then(
        Predicate::contains(x()),
        Transformer::break_chain(),
    ));
    let result = transformer
        .apply(&expression, &SymbolRegistry::default())
        .expect("term mapping succeeds");
    assert_eq!(result, expression);
}

#[test]
fn map_terms_is_deterministic_across_parallel_thresholds() {
    let terms = (0..64)
        .map(|index| Expr::symbol(format!("s{index}")))
        .collect::<Vec<_>>();
    let expression = Expr::add(terms);
    let body = Transformer::replace(
        literal(symbol("s0")),
        symbol("z"),
        None,
        MatchOptions::default(),
    );
    let parallel = Transformer::map_terms_with_threshold(body.clone(), 1)
        .apply(&expression, &SymbolRegistry::default())
        .expect("parallel mapping succeeds");
    let serial = Transformer::map_terms_with_threshold(body, usize::MAX)
        .apply(&expression, &SymbolRegistry::default())
        .expect("serial mapping succeeds");
    let expected = Expr::add((0..64).map(|index| {
        if index == 0 {
            symbol("z")
        } else {
            Expr::symbol(format!("s{index}"))
        }
    }));
    assert_eq!(parallel, expected);
    assert_eq!(serial, expected);
}

#[test]
fn custom_predicate_controls_if_then() {
    let transformer = Transformer::if_then(
        Predicate::custom(|expression| Ok(expression == &x())),
        replace_x_with_y(),
    );
    let registry = SymbolRegistry::default();
    assert_eq!(
        transformer.apply(&x(), &registry).expect("predicate runs"),
        symbol("y")
    );
    assert_eq!(
        transformer
            .apply(&symbol("other"), &registry)
            .expect("predicate runs"),
        symbol("other")
    );
}

#[test]
fn matches_predicate_uses_the_pattern_matcher() {
    let predicate = Predicate::matches(function_pattern("f", vec![capture("arg_")]));
    let transformer = Transformer::if_then(predicate, replace_x_with_y());
    let expression = function("f", [x()]);
    assert_eq!(
        transformer
            .apply(&expression, &SymbolRegistry::default())
            .expect("predicate runs"),
        function("f", [symbol("y")])
    );
}

#[test]
fn hold_expands_a_captured_binding_during_replacement() {
    let square = Expr::pow(Expr::add([x(), Expr::integer(1)]), 2).expect("the square is defined");
    let pattern = function_pattern("f", vec![capture("inner_")]);
    let rhs = Replacement::node(
        ExprHead::Function("f".to_owned()),
        vec![Transformer::hold(Transformer::expand()).on_binding("inner_")],
    );
    let transformer = Transformer::replace(pattern, rhs, None, MatchOptions::default());
    let expanded = Expr::add([
        Expr::pow(x(), 2).expect("x squared is defined"),
        Expr::mul([Expr::integer(2), x()]),
        Expr::integer(1),
    ]);
    assert_eq!(
        transformer
            .apply(&function("f", [square]), &SymbolRegistry::default())
            .expect("held expansion succeeds"),
        function("f", [expanded])
    );
}

#[test]
fn canonicalize_attributes_uses_the_registry_snapshot() {
    use symrs_core::attributes::{SymbolAttribute, SymbolAttributes};

    let mut registry = SymbolRegistry::default();
    registry.register("f", SymbolAttributes::from(SymbolAttribute::Symmetric));
    let transformer = Transformer::canonicalize_attributes(registry);
    let expression = function("f", [symbol("b"), symbol("a")]);
    let result = transformer
        .apply(&expression, &SymbolRegistry::default())
        .expect("canonicalization succeeds");
    assert_eq!(result, function("f", [symbol("a"), symbol("b")]));
}

#[test]
fn map_terms_preserves_sum_guards() {
    let guard = DomainCondition::NonZero(symbol("z"));
    let expression = Expr::add([x(), symbol("y")]).with_domain_condition(guard.clone());
    let result = Transformer::map_terms(replace_x_with_y())
        .apply(&expression, &SymbolRegistry::default())
        .expect("term mapping succeeds");
    let expected = Expr::add([symbol("y"), symbol("y")]).with_domain_condition(guard);
    assert_eq!(result, expected);
}

#[test]
fn hold_runs_registry_dependent_steps_on_the_binding() {
    let expression = function("f", [function("g", [x()])]);
    let inner = Transformer::replace(
        literal(function("g", [x()])),
        symbol("y"),
        None,
        MatchOptions::default(),
    );
    let rhs = Replacement::node(
        ExprHead::Function("f".to_owned()),
        vec![Transformer::hold(inner).on_binding("inner_")],
    );
    let transformer = Transformer::replace(
        function_pattern("f", vec![capture("inner_")]),
        rhs,
        None,
        MatchOptions::default(),
    );
    assert_eq!(
        transformer
            .apply(&expression, &SymbolRegistry::default())
            .expect("held replacement succeeds"),
        function("f", [symbol("y")])
    );
}

#[test]
fn expand_distributes_powers_over_products() {
    let expression =
        Expr::pow(Expr::mul([Expr::integer(2), x()]), 2).expect("the square is defined");
    let expanded = Transformer::expand()
        .apply(&expression, &SymbolRegistry::default())
        .expect("expansion succeeds");
    let expected = Expr::mul([
        Expr::integer(4),
        Expr::pow(x(), 2).expect("x squared is defined"),
    ]);
    assert_eq!(expanded, expected);
}

#[test]
fn replace_accepts_a_direct_pattern_condition() {
    let transformer = Transformer::replace(
        literal(x()),
        symbol("y"),
        PatternCondition::Compare {
            left: ConditionValue::Subject,
            op: Comparison::Equal,
            right: ConditionValue::Literal(x()),
        },
        MatchOptions::default(),
    );
    assert_eq!(
        transformer
            .apply(&x(), &SymbolRegistry::default())
            .expect("conditional replacement succeeds"),
        symbol("y")
    );
}

#[test]
fn transformer_is_clone_send_sync_and_reusable() {
    fn assert_clone_send_sync<T: Clone + Send + Sync>() {}

    assert_clone_send_sync::<Transformer>();
    let transformer = replace_x_with_y();
    let reused = transformer.clone();
    let registry = SymbolRegistry::default();
    assert_eq!(
        transformer.apply(&x(), &registry).expect("first run"),
        symbol("y")
    );
    assert_eq!(
        reused.apply(&x(), &registry).expect("second run"),
        symbol("y")
    );
}

#[test]
fn matches_with_accepts_a_direct_condition() {
    let predicate = Predicate::matches_with(
        function_pattern("f", vec![capture("arg_")]),
        PatternCondition::Compare {
            left: ConditionValue::Binding("arg_".to_owned()),
            op: Comparison::Equal,
            right: ConditionValue::Literal(x()),
        },
        MatchOptions::default(),
    );
    let transformer = Transformer::if_then(predicate, replace_x_with_y());
    assert_eq!(
        transformer
            .apply(&function("f", [x()]), &SymbolRegistry::default())
            .expect("conditional predicate succeeds"),
        function("f", [symbol("y")])
    );
}
