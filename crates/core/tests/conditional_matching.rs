use symrs_core::Expr;
use symrs_core::conditional_matching::*;
use symrs_core::pattern::{AttributeMap, ExprHead, MatchError, MatchLimits, Pattern};
fn attrs() -> AttributeMap {
    [ExprHead::Add, ExprHead::Mul]
        .into_iter()
        .map(|h| {
            (
                h,
                symrs_core::pattern::HeadAttributes {
                    associative: true,
                    commutative: true,
                    implicit_suffix: vec![],
                },
            )
        })
        .collect()
}
fn blank() -> Pattern {
    Pattern::Blank { head: None }
}
fn cap(n: &str) -> Pattern {
    Pattern::Capture {
        name: n.into(),
        pattern: Box::new(blank()),
    }
}
fn sum(args: Vec<Pattern>) -> Pattern {
    Pattern::Node {
        head: ExprHead::Add,
        args,
    }
}
#[test]
fn ac_repeats_all_assignments_conditional_and_determinism() {
    let (x, y, z) = (Expr::symbol("x"), Expr::symbol("y"), Expr::symbol("z"));
    let e = Expr::add([x.clone(), y.clone(), z.clone()]);
    let p = sum(vec![blank(), blank()]);
    let all = match_assignments(&p, &e, &attrs(), MatchLimits::default()).unwrap();
    assert_eq!(all.len(), 3);
    assert_eq!(
        all,
        match_assignments(&p, &e, &attrs(), MatchLimits::default()).unwrap()
    );
    assert_eq!(
        match_assignments(
            &p,
            &Expr::add([x.clone(), y.clone()]),
            &attrs(),
            MatchLimits::default()
        )
        .unwrap()
        .len(),
        2
    );
    let r = Pattern::Node {
        head: ExprHead::Function("f".into()),
        args: vec![cap("a"), cap("a")],
    };
    assert!(
        match_assignments(
            &r,
            &Expr::apply("f", [x.clone(), y.clone()]),
            &attrs(),
            MatchLimits::default()
        )
        .unwrap()
        .is_empty()
    );
    assert!(
        !match_assignments(
            &r,
            &Expr::apply("f", [x.clone(), x.clone()]),
            &attrs(),
            MatchLimits::default()
        )
        .unwrap()
        .is_empty()
    );
    let c = match_conditional(
        &sum(vec![cap("a"), blank()]),
        &Expr::add([x.clone(), y.clone()]),
        &attrs(),
        MatchLimits::default(),
        &|b| b.get("a") == Some(&x),
    )
    .unwrap()
    .unwrap();
    assert_eq!(c.bindings["a"], x);
    assert!(
        match_conditional(&p, &e, &attrs(), MatchLimits::default(), &|_| false)
            .unwrap()
            .is_none()
    );
    let _ = z;
}
#[test]
fn nested_ac_assignments_are_complete_before_condition_check() {
    let (x, y, z) = (Expr::symbol("x"), Expr::symbol("y"), Expr::symbol("z"));
    let pattern = Pattern::Node {
        head: ExprHead::Function("f".into()),
        args: vec![sum(vec![cap("chosen"), blank()]), cap("tail")],
    };
    let expression = Expr::apply("f", [Expr::add([x.clone(), y.clone()]), z.clone()]);
    let assignments =
        match_assignments(&pattern, &expression, &attrs(), MatchLimits::default()).unwrap();
    assert_eq!(assignments.len(), 2);
    assert!(
        assignments
            .iter()
            .all(|bindings| bindings.get("tail") == Some(&z))
    );
    assert!(
        assignments
            .iter()
            .any(|bindings| bindings.get("chosen") == Some(&x))
    );
    assert!(
        assignments
            .iter()
            .any(|bindings| bindings.get("chosen") == Some(&y))
    );

    let accepted = match_conditional(
        &pattern,
        &expression,
        &attrs(),
        MatchLimits::default(),
        &|bindings| {
            assert_eq!(bindings.get("tail"), Some(&z));
            bindings.get("chosen") == Some(&y)
        },
    )
    .unwrap()
    .expect("the complete alternate assignment satisfies the condition");
    assert_eq!(accepted.bindings.get("chosen"), Some(&y));
    assert_eq!(accepted.bindings.get("tail"), Some(&z));
}

#[test]
fn detailed_conditional_match_keeps_first_rejected_and_accepted_bindings() {
    let (x, y, z) = (Expr::symbol("x"), Expr::symbol("y"), Expr::symbol("z"));
    let pattern = Pattern::Node {
        head: ExprHead::Function("f".into()),
        args: vec![sum(vec![cap("chosen"), blank()]), cap("tail")],
    };
    let expression = Expr::apply("f", [Expr::add([x.clone(), y.clone()]), z.clone()]);
    let assignments =
        match_assignments(&pattern, &expression, &attrs(), MatchLimits::default()).unwrap();
    let first = assignments.first().expect("first structural assignment");
    let accepted = assignments
        .iter()
        .find(|bindings| bindings.get("chosen") == Some(&y))
        .expect("later assignment satisfying the condition");

    let outcome = match_conditional_detailed(
        &pattern,
        &expression,
        &attrs(),
        MatchLimits::default(),
        &|bindings| bindings.get("chosen") == Some(&y),
    )
    .expect("bounded conditional search");
    assert_eq!(outcome.first_bindings.as_ref(), Some(first));
    assert_eq!(outcome.accepted_bindings.as_ref(), Some(accepted));
    assert!(
        outcome.first_match_states.unwrap() <= outcome.states,
        "first states={} total states={}",
        outcome.first_match_states.unwrap(),
        outcome.states
    );

    let rejected = match_conditional_detailed(
        &pattern,
        &expression,
        &attrs(),
        MatchLimits::default(),
        &|_| false,
    )
    .expect("bounded all-rejected search");
    assert_eq!(rejected.first_bindings.as_ref(), Some(first));
    assert_eq!(rejected.accepted_bindings, None);
    assert!(rejected.states >= rejected.first_match_states.unwrap());

    assert!(matches!(
        match_conditional_detailed(
            &pattern,
            &expression,
            &attrs(),
            MatchLimits {
                max_states: outcome.first_match_states.unwrap(),
                max_depth: 32,
            },
            &|_| false,
        ),
        Err(MatchError::ResourceLimit {
            resource: "states",
            ..
        })
    ));
}

#[test]
fn conditional_match_uses_standard_power_view_for_exp() {
    let pattern = Pattern::Node {
        head: ExprHead::Power,
        args: vec![blank(), blank()],
    };
    let expression = Expr::apply(
        "exp",
        [Expr::pow(Expr::symbol("x"), 2).expect("squared exponent argument")],
    );
    let attributes = AttributeMap::new();
    let standard = symrs_core::pattern::match_pattern(
        &pattern,
        &expression,
        &attributes,
        MatchLimits::default(),
    )
    .expect("standard matcher accepts exp as an exact power");
    assert!(standard.matched);

    let conditional = match_conditional_detailed(
        &pattern,
        &expression,
        &attributes,
        MatchLimits::default(),
        &|_| true,
    )
    .expect("conditional matcher accepts the same power view");
    assert_eq!(conditional.accepted_bindings, Some(standard.bindings));
}

#[test]
fn conditional_ac_matching_stops_after_the_first_accepted_assignment() {
    let terms = ["a", "b", "c", "d", "e", "f"].map(Expr::symbol).to_vec();
    let pattern = sum(vec![cap("left"), cap("right")]);
    let expression = Expr::add(terms);
    let result = match_conditional(
        &pattern,
        &expression,
        &attrs(),
        MatchLimits {
            max_states: 160,
            max_depth: 32,
        },
        &|_| true,
    )
    .unwrap()
    .expect("accept the first complete assignment without exhausting the tree");
    assert!(result.states < 160, "states={}", result.states);
}

#[test]
fn modulo_suffix_and_budget() {
    let x = Expr::symbol("x");
    let wrapped = Expr::apply("identity", [x.clone()]);
    assert!(
        match_modulo(
            &Pattern::Literal(x.clone()),
            &wrapped,
            &AttributeMap::new(),
            MatchLimits::default(),
            &|a, b| a == b || (*a == x && *b == wrapped)
        )
        .unwrap()
        .is_some()
    );
    assert!(
        match_modulo(
            &Pattern::Literal(x.clone()),
            &Expr::symbol("y"),
            &AttributeMap::new(),
            MatchLimits::default(),
            &|_, _| false
        )
        .unwrap()
        .is_none()
    );
    let p = Pattern::Node {
        head: ExprHead::Power,
        args: vec![
            Pattern::Literal(x.clone()),
            Pattern::Literal(Expr::integer(1)),
        ],
    };
    let a = AttributeMap::from([(
        ExprHead::Power,
        symrs_core::pattern::HeadAttributes {
            associative: false,
            commutative: false,
            implicit_suffix: vec![Expr::integer(1)],
        },
    )]);
    assert_eq!(
        match_assignments(&p, &x, &a, MatchLimits::default())
            .unwrap()
            .len(),
        1
    );
    assert!(matches!(
        match_assignments(
            &sum(vec![blank(), blank()]),
            &Expr::add([x, Expr::symbol("y"), Expr::symbol("z")]),
            &attrs(),
            MatchLimits {
                max_states: 1,
                max_depth: 256
            }
        ),
        Err(MatchError::ResourceLimit {
            resource: "states",
            ..
        })
    ));
}

#[test]
fn all_ac_search_paths_reserve_subjects_for_required_slots() {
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

    assert!(
        match_assignments(&impossible, &subject, &attrs(), limits)
            .expect("enumeration prunes groups that leave too few subjects")
            .is_empty()
    );
    let outcome = match_conditional_detailed(&impossible, &subject, &attrs(), limits, &|_| true)
        .expect("conditional search prunes groups that leave too few subjects");
    assert!(outcome.first_bindings.is_none());
    assert!(outcome.accepted_bindings.is_none());
    assert!(outcome.states < limits.max_states);
    assert!(
        match_modulo(&impossible, &subject, &attrs(), limits, &|left, right| left
            == right)
        .expect("modulo search prunes groups that leave too few subjects")
        .is_none()
    );

    let (x, y, z) = (Expr::symbol("x"), Expr::symbol("y"), Expr::symbol("z"));
    let positive = Pattern::Node {
        head: ExprHead::Mul,
        args: vec![
            Pattern::Literal(Expr::mul([x.clone(), y.clone()])),
            cap("rest"),
        ],
    };
    let positive_subject = Expr::mul([x, y, z.clone()]);
    let assignments = match_assignments(
        &positive,
        &positive_subject,
        &attrs(),
        MatchLimits::default(),
    )
    .expect("feasible AC grouping remains enumerable");
    assert_eq!(assignments.len(), 1);
    assert_eq!(assignments[0].get("rest"), Some(&z));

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
    assert_eq!(
        match_assignments(&optional, &subject, &attrs(), MatchLimits::default())
            .expect("optional defaults remain available")
            .len(),
        1
    );
}
