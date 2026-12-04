use super::*;

#[test]
fn lpo_has_the_subterm_property_without_ordering_distinct_variables() {
    let limits = LogicLimits::default();
    let order = ReductionOrder::lpo(&["g", "f"], &limits).unwrap();
    let x = var("x");
    let y = var("y");
    let gx = app("g", [x.clone()]);
    let fgx = app("f", [gx.clone()]);
    assert!(order.greater(&fgx, &gx, &limits).unwrap());
    assert!(order.greater(&fgx, &x, &limits).unwrap());
    assert!(!order.greater(&fgx, &y, &limits).unwrap());
    assert!(!order.greater(&x, &fgx, &limits).unwrap());
    assert!(!order.greater(&x, &y, &limits).unwrap());
    assert!(!order.greater(&fgx, &fgx.clone(), &limits).unwrap());
}

#[test]
fn lpo_root_precedence_can_outweigh_term_size() {
    let limits = LogicLimits::default();
    let order = ReductionOrder::lpo(&["f", "g", "a"], &limits).unwrap();
    let a = app("a", []);
    let left = app("f", [a.clone()]);
    let right = app("g", [app("g", [app("g", [a])])]);
    assert!(order.greater(&left, &right, &limits).unwrap());
    assert!(!order.greater(&right, &left, &limits).unwrap());
}

#[test]
fn lpo_lexicographic_case_must_dominate_every_right_argument() {
    let limits = LogicLimits::default();
    let order = ReductionOrder::lpo(&["f", "b", "a"], &limits).unwrap();
    let a = app("a", []);
    let b = app("b", []);
    let left = app("f", [b.clone(), a.clone()]);
    let smaller = app("f", [a.clone(), b]);
    let not_smaller = app("f", [a, left.clone()]);
    assert!(order.greater(&left, &smaller, &limits).unwrap());
    assert!(!order.greater(&left, &not_smaller, &limits).unwrap());
    assert!(order.greater(&not_smaller, &left, &limits).unwrap());
}

#[test]
fn kbo_compares_exact_weights_before_root_precedence() {
    let limits = LogicLimits::default();
    let order = ReductionOrder::kbo(
        1,
        &[
            ("g", u64::MAX - 1),
            ("h", u64::MAX),
            ("f", u64::MAX),
            ("a", u64::MAX),
        ],
        &limits,
    )
    .unwrap();
    let a = app("a", []);
    let f = app("f", [a.clone()]);
    let g = app("g", [a.clone()]);
    let h = app("h", [a]);
    assert!(order.greater(&f, &g, &limits).unwrap());
    assert!(!order.greater(&g, &f, &limits).unwrap());
    assert!(order.greater(&h, &f, &limits).unwrap());
}

#[test]
fn kbo_checks_variable_multiplicity_before_comparing_weights() {
    let limits = LogicLimits::default();
    let order = ReductionOrder::kbo(1, &[("f", 10), ("g", 1)], &limits).unwrap();
    let x = var("x");
    let left = app("f", [x.clone()]);
    let right = app("g", [x.clone(), x]);
    assert!(!order.greater(&left, &right, &limits).unwrap());
    assert!(!order.greater(&right, &left, &limits).unwrap());
    assert!(!order.greater(&left, &var("y"), &limits).unwrap());
}

#[test]
fn kbo_same_root_uses_first_unequal_argument_with_its_own_variable_condition() {
    let limits = LogicLimits::default();
    let order = ReductionOrder::kbo(1, &[("f", 1), ("b", 1), ("a", 1)], &limits).unwrap();
    let x = var("x");
    let y = var("y");
    let left = app("f", [x.clone(), y.clone()]);
    let right = app("f", [y, x.clone()]);
    assert!(!order.greater(&left, &right, &limits).unwrap());
    assert!(!order.greater(&right, &left, &limits).unwrap());
    let a = app("a", []);
    let b = app("b", []);
    let left = app("f", [x.clone(), app("f", [b.clone(), a.clone()])]);
    let right = app("f", [x, app("f", [a, b])]);
    assert!(order.greater(&left, &right, &limits).unwrap());
    assert!(!order.greater(&right, &left, &limits).unwrap());
    assert!(!order.greater(&left, &left.clone(), &limits).unwrap());
}

#[test]
fn kbo_accepts_equal_weight_unary_chain_and_nonmaximal_zero_weight_binary() {
    let limits = LogicLimits::default();
    let order = ReductionOrder::kbo(1, &[("f", 0), ("g", 0)], &limits).unwrap();
    let x = var("x");
    let ff = app("f", [app("f", [x.clone()])]);
    let g = app("g", [x.clone(), x.clone()]);
    assert!(order.greater(&ff, &x, &limits).unwrap());
    assert!(!order.greater(&x, &ff, &limits).unwrap());
    assert!(order.greater(&g, &x, &limits).unwrap());
}

#[test]
fn validates_explicit_precedence_and_arity_dependent_weights() {
    let limits = LogicLimits::default();
    let x = var("x");
    let order = ReductionOrder::lpo(&["f"], &limits).unwrap();
    let f0 = app("f", []);
    let f1 = app("f", [x.clone()]);
    let g = app("g", []);
    assert!(matches!(
        order.greater(&f0, &f1, &limits),
        Err(LogicError::InvalidInput(_))
    ));
    assert!(matches!(
        order.greater(&f0, &g, &limits),
        Err(LogicError::InvalidInput(_))
    ));
    assert!(matches!(
        ReductionOrder::lpo(&["f", "f"], &limits),
        Err(LogicError::InvalidInput(_))
    ));
    assert!(matches!(
        ReductionOrder::kbo(0, &[], &limits),
        Err(LogicError::InvalidInput(_))
    ));
    let order = ReductionOrder::kbo(2, &[("g", 1), ("f", 0)], &limits).unwrap();
    assert!(matches!(
        order.greater(&f1, &x, &limits),
        Err(LogicError::InvalidInput(_))
    ));
    assert!(matches!(
        order.greater(&g, &g, &limits),
        Err(LogicError::InvalidInput(_))
    ));
}

#[test]
fn termination_requires_every_rule_to_decrease_in_the_same_order() {
    let limits = LogicLimits::default();
    let a = app("a", []);
    let b = app("b", []);
    let c = app("c", []);
    let ab = Rule::new(&a, &b, &limits).unwrap();
    let bc = Rule::new(&b, &c, &limits).unwrap();
    let b_to_a = Rule::new(&b, &a, &limits).unwrap();
    let lpo = ReductionOrder::lpo(&["a", "b", "c"], &limits).unwrap();
    assert!(lpo.certifies_termination(&[], &limits).unwrap());
    assert!(
        lpo.certifies_termination(&[ab.clone(), bc.clone()], &limits)
            .unwrap()
    );
    assert!(
        !lpo.certifies_termination(&[ab, b_to_a.clone()], &limits)
            .unwrap()
    );
    let kbo = ReductionOrder::kbo(2, &[("a", 2), ("b", 2), ("c", 2)], &limits).unwrap();
    assert!(
        kbo.certifies_termination(std::slice::from_ref(&bc), &limits)
            .unwrap()
    );
    let kbo = ReductionOrder::kbo(2, &[("a", 2), ("b", 2), ("c", 1)], &limits).unwrap();
    assert!(matches!(
        kbo.certifies_termination(&[b_to_a, bc], &limits),
        Err(LogicError::InvalidInput(_))
    ));
}

#[test]
fn lpo_completes_at_the_checked_depth_boundary() {
    let limits = LogicLimits::default();
    let order = ReductionOrder::lpo(&["f", "g"], &limits).unwrap();
    let left = (1..limits.max_depth).fold(var("x"), |term, _| app("f", [term]));
    let right = (1..limits.max_depth).fold(var("y"), |term, _| app("g", [term]));
    assert!(!order.greater(&left, &right, &limits).unwrap());
}

#[test]
fn resource_limits_never_become_negative_ordering_answers() {
    let limits = LogicLimits::default();
    let order = ReductionOrder::lpo(&["f"], &limits).unwrap();
    let tiny = LogicLimits {
        max_steps: 1,
        ..limits
    };
    assert!(matches!(
        ReductionOrder::lpo(&["f"], &tiny),
        Err(LogicError::LimitExceeded(_))
    ));
    let x = var("x");
    let fx = app("f", [x.clone()]);
    assert!(matches!(
        order.greater_with(&fx, &x, &mut Budget::new(&tiny)),
        Err(LogicError::LimitExceeded(_))
    ));
    let shallow = LogicLimits {
        max_depth: usize::MAX,
        ..limits
    };
    let deep = (0..160).fold(x.clone(), |term, _| app("f", [term]));
    assert!(matches!(
        order.greater(&deep, &x, &shallow),
        Err(LogicError::LimitExceeded("depth"))
    ));
}

fn var(name: &str) -> Term {
    Term::Var(name.into())
}

fn app(name: &str, args: impl Into<Vec<Term>>) -> Term {
    Term::App(name.into(), args.into())
}
