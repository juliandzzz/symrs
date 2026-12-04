use super::*;

#[test]
fn collapse_retains_the_original_equation_and_compose_reduces_the_tail() {
    let x = var("x");
    let a = app("a", []);
    let b = app("b", []);
    let gx = app("g", [x.clone()]);
    let fx = app("f", [x.clone()]);
    let rules = converge(
        &[
            (app("f", [a.clone()]), b.clone()),
            (gx.clone(), a.clone()),
            (x.clone(), fx.clone()),
        ],
        &["f", "g", "a", "b"],
    );
    assert_eq!(rules.len(), 3);
    for (left, right) in [(a, b.clone()), (gx, b), (fx, x)] {
        assert!(
            rules
                .iter()
                .any(|rule| rule.lhs() == &left && rule.rhs() == &right)
        );
    }
}

#[test]
fn proper_self_overlap_generates_a_new_rule() {
    let x = var("x");
    let a = app("a", []);
    let rules = converge(&[(app("f", [app("f", [x])]), a.clone())], &["f", "a"]);
    assert_eq!(rules.len(), 2);
    let fa = app("f", [a.clone()]);
    assert!(
        rules
            .iter()
            .any(|rule| rule.lhs() == &fa && rule.rhs() == &a)
    );
}

#[test]
fn selects_the_smallest_normalized_overlap_with_stable_ties() {
    let x = var("x");
    let a = app("a", []);
    let limits = LogicLimits::default();
    let order = ReductionOrder::lpo(&["f", "g", "h", "z", "a"], &limits).unwrap();
    let twice = |name| app(name, [app(name, [x.clone()])]);
    let mut completion = Completion {
        rules: vec![
            Rule {
                lhs: twice("f"),
                rhs: app("g", [x.clone()]),
            },
            Rule {
                lhs: twice("h"),
                rhs: a.clone(),
            },
            Rule {
                lhs: twice("z"),
                rhs: a.clone(),
            },
        ],
        pending: VecDeque::new(),
        order: &order,
        budget: Budget::new(&limits),
    };
    let Simplified::Oriented(rule) = completion.select_overlap().unwrap() else {
        panic!("expected an orientable critical pair");
    };
    assert_eq!(rule.lhs(), &app("h", [a.clone()]));
    assert_eq!(rule.rhs(), &a);
}

#[test]
fn a_later_overlap_resolves_previously_unorientable_obligations() {
    let x = var("x");
    let y = var("y");
    let a = app("a", []);
    let hxy = app("h", [x.clone(), y.clone()]);
    let hyx = app("h", [y.clone(), x.clone()]);
    let rules = converge(
        &[
            (hxy.clone(), hyx.clone()),
            (
                app("p", [a.clone(), var("u"), x.clone(), y.clone()]),
                hxy.clone(),
            ),
            (app("p", [var("v"), a.clone(), x.clone(), y.clone()]), hyx),
            (
                app("r", [a.clone(), var("u"), x.clone(), y.clone()]),
                hxy.clone(),
            ),
            (app("r", [var("v"), a.clone(), x, y]), a.clone()),
        ],
        &["p", "r", "h", "a"],
    );
    let normal = normalize_with(
        &hxy,
        &rules,
        None,
        &mut Budget::new(&LogicLimits::default()),
    );
    assert_eq!(normal.unwrap(), a);
}

#[test]
fn reports_an_unorientable_critical_pair_even_without_pending_input() {
    let x = var("x");
    let y = var("y");
    let a = app("a", []);
    let equations = [
        (
            app("p", [a.clone(), var("u"), x.clone(), y.clone()]),
            app("h", [x.clone(), y.clone()]),
        ),
        (
            app("p", [var("v"), a, x.clone(), y.clone()]),
            app("h", [y, x]),
        ),
    ];
    let limits = LogicLimits::default();
    let order = ReductionOrder::lpo(&["p", "h", "a"], &limits).unwrap();
    let CompletionOutcome::Unorientable { left, right } =
        complete(&equations, &order, &limits).unwrap()
    else {
        panic!("expected a residual critical pair");
    };
    let (Term::App(lf, la), Term::App(rf, ra)) = (left, right) else {
        panic!("expected h applied to two distinct variables on each side");
    };
    assert_eq!((lf.as_str(), rf.as_str()), ("h", "h"));
    assert_eq!(la.len(), 2);
    assert_ne!(la[0], la[1]);
    assert_eq!(ra, [la[1].clone(), la[0].clone()]);
}

#[test]
fn returns_the_stalled_input_equation_in_normal_form() {
    let x = var("x");
    let y = var("y");
    let limits = LogicLimits::default();
    let order = ReductionOrder::lpo(&["f"], &limits).unwrap();
    let equations = [
        (app("f", [x.clone()]), x.clone()),
        (app("f", [x.clone()]), y.clone()),
    ];
    let result = complete(&equations, &order, &limits).unwrap();
    assert!(
        matches!(result, CompletionOutcome::Unorientable { left, right } if left == x && right == y)
    );
}

#[test]
fn validates_the_whole_signature_before_processing_equations() {
    let x = var("x");
    let limits = LogicLimits::default();
    let order = ReductionOrder::lpo(&["f"], &limits).unwrap();
    let malformed = [
        (app("f", [x.clone()]), x.clone()),
        (app("f", []), x.clone()),
    ];
    let unranked = [(app("g", [x.clone()]), x)];
    for equations in [&malformed[..], &unranked[..]] {
        assert!(matches!(
            complete(equations, &order, &limits),
            Err(LogicError::InvalidInput(_))
        ));
    }
}

#[test]
fn resource_exhaustion_is_an_error_not_an_outcome() {
    let limits = LogicLimits::default();
    let limits_used = LogicLimits {
        max_steps: 1,
        ..limits
    };
    let order = ReductionOrder::lpo(&["f"], &limits).unwrap();
    let x = var("x");
    let equations = [(app("f", [x.clone()]), x)];
    assert!(matches!(
        complete(&equations, &order, &limits_used),
        Err(LogicError::LimitExceeded(_))
    ));
}

fn converge(equations: &[(Term, Term)], precedence: &[&str]) -> Vec<Rule> {
    let limits = LogicLimits::default();
    let order = ReductionOrder::lpo(precedence, &limits).unwrap();
    let outcome = complete(equations, &order, &limits).unwrap();
    let CompletionOutcome::Convergent(rules) = outcome else {
        panic!("unexpected outcome: {outcome:?}");
    };
    let mut budget = Budget::new(&limits);
    for (index, rule) in rules.iter().enumerate() {
        assert!(
            order
                .greater_with(rule.lhs(), rule.rhs(), &mut budget)
                .unwrap()
        );
        assert_eq!(
            &normalize_with(rule.lhs(), &rules, Some(index), &mut budget).unwrap(),
            rule.lhs()
        );
        assert_eq!(
            &normalize_with(rule.rhs(), &rules, None, &mut budget).unwrap(),
            rule.rhs()
        );
    }
    for (left, right) in equations {
        assert_eq!(
            normalize_with(left, &rules, None, &mut budget).unwrap(),
            normalize_with(right, &rules, None, &mut budget).unwrap(),
        );
    }
    assert_eq!(
        visit_overlaps(&rules, &mut budget, |pair, budget| {
            assert_eq!(
                normalize_with(&pair.left, &rules, None, budget)?,
                normalize_with(&pair.right, &rules, None, budget)?,
            );
            Ok(ControlFlow::Continue(()))
        })
        .unwrap(),
        ControlFlow::Continue(()),
    );
    rules
}

fn var(name: &str) -> Term {
    Term::Var(name.into())
}

fn app<const N: usize>(name: &str, args: [Term; N]) -> Term {
    Term::App(name.into(), args.into())
}
