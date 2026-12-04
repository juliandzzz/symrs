use super::{
    AttributeMap, Bindings, ExprHead, HeadAttributes, MatchError, MatchLimits, Pattern,
    match_pattern, match_pattern_with_bindings,
};
use crate::Expr;

fn algebraic_attributes() -> AttributeMap {
    AttributeMap::from([
        (
            ExprHead::Add,
            HeadAttributes {
                associative: true,
                commutative: true,
                implicit_suffix: Vec::new(),
            },
        ),
        (
            ExprHead::Mul,
            HeadAttributes {
                associative: true,
                commutative: true,
                implicit_suffix: Vec::new(),
            },
        ),
        (
            ExprHead::Power,
            HeadAttributes {
                associative: false,
                commutative: false,
                implicit_suffix: vec![Expr::integer(1)],
            },
        ),
    ])
}

fn ac_attributes() -> AttributeMap {
    let mut attributes = AttributeMap::new();
    for head in [ExprHead::Add, ExprHead::Mul] {
        attributes.insert(
            head,
            HeadAttributes {
                associative: true,
                commutative: true,
                implicit_suffix: Vec::new(),
            },
        );
    }
    attributes
}

fn blank() -> Pattern {
    Pattern::Blank { head: None }
}

fn capture(name: &str) -> Pattern {
    Pattern::Capture {
        name: name.to_owned(),
        pattern: Box::new(blank()),
    }
}

#[test]
fn captures_are_consistent_and_typed() {
    let repeated = Pattern::Node {
        head: ExprHead::Function("f".to_owned()),
        args: vec![capture("x"), capture("x")],
    };
    assert!(
        match_pattern(
            &repeated,
            &Expr::apply("f", [Expr::integer(4), Expr::integer(4)]),
            &AttributeMap::new(),
            MatchLimits::default(),
        )
        .expect("valid pattern")
        .matched
    );
    assert!(
        !match_pattern(
            &repeated,
            &Expr::apply("f", [Expr::integer(4), Expr::integer(5)]),
            &AttributeMap::new(),
            MatchLimits::default(),
        )
        .expect("valid pattern")
        .matched
    );

    let symbol = Pattern::Blank {
        head: Some(ExprHead::Symbol),
    };
    assert!(
        !match_pattern(
            &symbol,
            &Expr::integer(4),
            &AttributeMap::new(),
            MatchLimits::default(),
        )
        .unwrap()
        .matched
    );

    let rational = Pattern::Blank {
        head: Some(ExprHead::Rational),
    };
    let integer = Pattern::Blank {
        head: Some(ExprHead::Integer),
    };
    let number = Pattern::Blank {
        head: Some(ExprHead::Number),
    };
    let integer_value = Expr::integer(4);
    let fraction = Expr::rational(3, 2).expect("nonzero denominator");
    assert!(
        match_pattern(
            &rational,
            &integer_value,
            &AttributeMap::new(),
            MatchLimits::default()
        )
        .unwrap()
        .matched
    );
    assert!(
        match_pattern(
            &integer,
            &integer_value,
            &AttributeMap::new(),
            MatchLimits::default()
        )
        .unwrap()
        .matched
    );
    assert!(
        !match_pattern(
            &integer,
            &fraction,
            &AttributeMap::new(),
            MatchLimits::default()
        )
        .unwrap()
        .matched
    );
    assert!(
        match_pattern(
            &number,
            &integer_value,
            &AttributeMap::new(),
            MatchLimits::default()
        )
        .unwrap()
        .matched
    );
    assert!(
        match_pattern(
            &number,
            &fraction,
            &AttributeMap::new(),
            MatchLimits::default()
        )
        .unwrap()
        .matched
    );
}

#[test]
fn rational_power_matches_as_power_with_an_exact_rational_exponent() {
    let base = Expr::symbol("x");
    let exponent = Expr::rational(2, 3).expect("exact rational exponent");
    let powered = Expr::pow_rational(
        base.clone(),
        num_rational::BigRational::new(2.into(), 3.into()),
    )
    .expect("native rational power");
    let pattern = Pattern::Node {
        head: ExprHead::Power,
        args: vec![Pattern::Literal(base), Pattern::Literal(exponent)],
    };

    assert!(
        match_pattern(
            &pattern,
            &powered,
            &AttributeMap::new(),
            MatchLimits::default(),
        )
        .expect("valid power pattern")
        .matched
    );
}

#[test]
fn symbolic_power_function_application_matches_power_pattern() {
    let base = Expr::symbol("x");
    let exponent = Expr::symbol("n");
    let pattern = Pattern::Node {
        head: ExprHead::Power,
        args: vec![capture("base"), capture("exponent")],
    };
    let attributes = AttributeMap::from([(
        ExprHead::Power,
        HeadAttributes {
            implicit_suffix: vec![Expr::integer(1)],
            ..HeadAttributes::default()
        },
    )]);
    let subject = Expr::apply("Power", [base.clone(), exponent.clone()]);

    let matched = match_pattern(&pattern, &subject, &attributes, MatchLimits::default())
        .expect("valid symbolic-power pattern");

    assert!(matched.matched);
    assert_eq!(matched.bindings["base"], base);
    assert_eq!(matched.bindings["exponent"], exponent);
}

#[test]
fn optional_defaults_and_ac_matching_follow_declared_attributes() {
    let optional = Pattern::Node {
        head: ExprHead::Mul,
        args: vec![
            Pattern::Optional {
                pattern: Box::new(capture("coefficient")),
                default: Expr::integer(1),
            },
            capture("x"),
        ],
    };
    let attributes = ac_attributes();
    let matched = match_pattern(
        &optional,
        &Expr::symbol("x"),
        &attributes,
        MatchLimits::default(),
    )
    .unwrap();
    assert!(matched.matched);
    assert_eq!(matched.bindings["coefficient"], Expr::integer(1));
    assert_eq!(matched.bindings["x"], Expr::symbol("x"));

    let sum = Pattern::Node {
        head: ExprHead::Add,
        args: vec![capture("left"), capture("right")],
    };
    assert!(
        match_pattern(
            &sum,
            &Expr::add([Expr::symbol("y"), Expr::symbol("x")]),
            &attributes,
            MatchLimits::default(),
        )
        .unwrap()
        .matched
    );
}

#[test]
fn ac_blank_captures_a_group_of_subject_operands() {
    let factor = Expr::symbol("x");
    let pattern = Pattern::Node {
        head: ExprHead::Mul,
        args: vec![capture("group"), Pattern::Literal(factor.clone())],
    };
    let grouped = Expr::mul([Expr::symbol("a"), Expr::symbol("b")]);
    let subject = Expr::mul([Expr::symbol("a"), Expr::symbol("b"), factor]);
    let matched = match_pattern(&pattern, &subject, &ac_attributes(), MatchLimits::default())
        .expect("valid AC grouped-blank pattern");

    assert!(matched.matched);
    assert_eq!(matched.bindings["group"], grouped);
}

#[test]
fn ac_grouping_requires_both_attributes_and_respects_capture_type() {
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let c = Expr::symbol("c");
    let subject = Expr::mul([a.clone(), b.clone(), c.clone()]);
    let pattern = Pattern::Node {
        head: ExprHead::Mul,
        args: vec![capture("group"), Pattern::Literal(c.clone())],
    };
    let ac_match = match_pattern(&pattern, &subject, &ac_attributes(), MatchLimits::default())
        .expect("valid AC grouped-blank pattern");
    assert!(ac_match.matched);
    assert_eq!(ac_match.bindings["group"], Expr::mul([a, b]));

    for (associative, commutative) in [(true, false), (false, true), (false, false)] {
        let attributes = AttributeMap::from([(
            ExprHead::Mul,
            HeadAttributes {
                associative,
                commutative,
                implicit_suffix: Vec::new(),
            },
        )]);
        let ordered = match_pattern(&pattern, &subject, &attributes, MatchLimits::default())
            .expect("valid non-AC grouped-blank pattern");
        assert!(
            !ordered.matched,
            "grouping occurred with attributes {associative}/{commutative}"
        );
    }

    let typed_pattern = Pattern::Node {
        head: ExprHead::Mul,
        args: vec![
            Pattern::Capture {
                name: "symbol".to_owned(),
                pattern: Box::new(Pattern::Blank {
                    head: Some(ExprHead::Symbol),
                }),
            },
            Pattern::Literal(c),
        ],
    };
    let typed = match_pattern(
        &typed_pattern,
        &subject,
        &ac_attributes(),
        MatchLimits::default(),
    )
    .expect("valid typed AC pattern");
    assert!(!typed.matched, "typed Symbol capture absorbed a Mul group");
}

#[test]
fn prebound_captures_use_repeated_capture_equality_without_mutation() {
    let pattern = capture("x");
    let initial = Bindings::from([("x".to_owned(), Expr::integer(4))]);
    let matched = match_pattern_with_bindings(
        &pattern,
        &Expr::integer(4),
        &initial,
        &AttributeMap::new(),
        MatchLimits::default(),
    )
    .expect("valid prebound capture");
    assert!(matched.matched);
    assert_eq!(matched.bindings, initial);
    assert_eq!(initial["x"], Expr::integer(4));

    let mismatch = match_pattern_with_bindings(
        &pattern,
        &Expr::integer(5),
        &initial,
        &AttributeMap::new(),
        MatchLimits::default(),
    )
    .expect("valid prebound capture with mismatch");
    assert!(!mismatch.matched);
    assert!(mismatch.bindings.is_empty());
    assert_eq!(initial["x"], Expr::integer(4));
}

#[test]
fn matcher_reports_unsupported_patterns_and_exhausted_work() {
    let unsupported = Pattern::Unsupported("BlankSequence".to_owned());
    assert_eq!(
        match_pattern(
            &unsupported,
            &Expr::symbol("x"),
            &AttributeMap::new(),
            MatchLimits::default(),
        ),
        Err(MatchError::UnsupportedPattern("BlankSequence".to_owned()))
    );

    let difficult = Pattern::Node {
        head: ExprHead::Add,
        args: vec![capture("a"), capture("a"), capture("b")],
    };
    assert!(matches!(
        match_pattern(
            &difficult,
            &Expr::add([Expr::symbol("x"), Expr::symbol("y"), Expr::symbol("z")]),
            &ac_attributes(),
            MatchLimits {
                max_states: 2,
                max_depth: 256,
            },
        ),
        Err(MatchError::ResourceLimit {
            resource: "states",
            ..
        })
    ));
}

#[test]
fn ac_search_reserves_subjects_for_required_slots() {
    let factors = (0..12)
        .map(|index| Expr::symbol(format!("x{index}")))
        .collect::<Vec<_>>();
    let subject = Expr::mul(factors);
    let impossible = Pattern::Node {
        head: ExprHead::Mul,
        args: vec![
            Pattern::Literal(subject.clone()),
            blank(),
            blank(),
            blank(),
            blank(),
        ],
    };
    let limits = MatchLimits {
        max_states: 8_000,
        max_depth: 32,
    };
    let rejected = match_pattern(&impossible, &subject, &ac_attributes(), limits)
        .expect("capacity pruning avoids exhausting the matcher budget");
    assert!(!rejected.matched);
    assert!(rejected.states < limits.max_states);

    let (x, y, z) = (Expr::symbol("x"), Expr::symbol("y"), Expr::symbol("z"));
    let positive = Pattern::Node {
        head: ExprHead::Mul,
        args: vec![
            Pattern::Literal(Expr::mul([x.clone(), y.clone()])),
            capture("rest"),
        ],
    };
    let matched = match_pattern(
        &positive,
        &Expr::mul([x, y, z.clone()]),
        &ac_attributes(),
        MatchLimits::default(),
    )
    .expect("feasible grouped match remains available");
    assert!(matched.matched);
    assert_eq!(matched.bindings["rest"], z);

    let optional = Pattern::Node {
        head: ExprHead::Mul,
        args: vec![
            Pattern::Literal(subject.clone()),
            Pattern::Optional {
                pattern: Box::new(blank()),
                default: Expr::integer(1),
            },
        ],
    };
    assert!(
        match_pattern(
            &optional,
            &subject,
            &ac_attributes(),
            MatchLimits::default()
        )
        .expect("optional default is not a mandatory subject slot")
        .matched
    );
}

#[test]
fn optional_constructors_match_existing_optional_semantics() {
    assert_eq!(
        Pattern::opt_add_term("term"),
        Pattern::opt_wildcard("term", Expr::integer(0))
    );
    assert_eq!(
        Pattern::opt_mul_factor("factor"),
        Pattern::opt_wildcard("factor", Expr::integer(1))
    );
    assert_eq!(
        Pattern::opt_pow_exp("exponent"),
        Pattern::opt_wildcard("exponent", Expr::integer(1))
    );
}

#[test]
fn optional_wildcards_use_additive_and_multiplicative_defaults() {
    let a = Expr::symbol("a");
    let x = Expr::symbol("x");
    let pattern = Pattern::Node {
        head: ExprHead::Add,
        args: vec![
            Pattern::Literal(a.clone()),
            Pattern::Node {
                head: ExprHead::Mul,
                args: vec![Pattern::opt_mul_factor("b"), Pattern::Literal(x.clone())],
            },
        ],
    };
    let attributes = algebraic_attributes();

    let omitted = match_pattern(
        &pattern,
        &Expr::add([a.clone(), x.clone()]),
        &attributes,
        MatchLimits::default(),
    )
    .expect("the optional product factor is defined");
    assert!(omitted.matched);
    assert_eq!(omitted.bindings["b"], Expr::integer(1));

    let explicit = match_pattern(
        &pattern,
        &Expr::add([a, Expr::mul([Expr::integer(3), x])]),
        &attributes,
        MatchLimits::default(),
    )
    .expect("the explicit product coefficient is defined");
    assert!(explicit.matched);
    assert_eq!(explicit.bindings["b"], Expr::integer(3));

    let term = Pattern::Node {
        head: ExprHead::Add,
        args: vec![
            Pattern::Literal(Expr::symbol("a")),
            Pattern::opt_add_term("term"),
        ],
    };
    let matched = match_pattern(
        &term,
        &Expr::symbol("a"),
        &attributes,
        MatchLimits::default(),
    )
    .expect("an omitted additive wildcard uses zero");
    assert!(matched.matched);
    assert_eq!(matched.bindings["term"], Expr::integer(0));
}

#[test]
fn optional_power_wildcards_use_canonical_exponent_one() {
    let x = Expr::symbol("x");
    let pattern = Pattern::Node {
        head: ExprHead::Power,
        args: vec![Pattern::Literal(x.clone()), Pattern::opt_pow_exp("n_")],
    };
    let attributes = algebraic_attributes();

    let bare = match_pattern(&pattern, &x, &attributes, MatchLimits::default())
        .expect("the omitted exponent is canonical");
    assert!(bare.matched);
    assert_eq!(bare.bindings["n_"], Expr::integer(1));

    let squared = Expr::pow(x, 2).expect("positive integer power");
    let explicit = match_pattern(&pattern, &squared, &attributes, MatchLimits::default())
        .expect("the explicit exponent is ordered");
    assert!(explicit.matched);
    assert_eq!(explicit.bindings["n_"], Expr::integer(2));
}
