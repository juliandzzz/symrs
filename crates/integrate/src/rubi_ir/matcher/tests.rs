use super::*;

const YES: fn(&Bindings) -> bool = |_| true;

struct Probe {
    accept: fn(&Bindings) -> bool,
    test: fn(PredId, &Expr, &Bindings) -> bool,
    guard: fn(ExprId, &Bindings) -> bool,
    default: fn(ExprId, &Bindings) -> Option<Expr>,
    tested: Vec<Expr>,
    checked: usize,
    completed: usize,
}

impl Default for Probe {
    fn default() -> Self {
        Self {
            accept: YES,
            test: |_, _, _| true,
            guard: |_, _| true,
            default: |_, _| None,
            tested: Vec::new(),
            checked: 0,
            completed: 0,
        }
    }
}

impl MatchContext<Bindings> for Probe {
    fn pattern_test(&mut self, pred: PredId, value: &Expr, bindings: &Bindings) -> bool {
        self.tested.push(value.clone());
        (self.test)(pred, value, bindings)
    }

    fn condition(&mut self, guard: ExprId, bindings: &Bindings, _: usize) -> bool {
        self.checked += 1;
        (self.guard)(guard, bindings)
    }

    fn evaluate_expr(&mut self, id: ExprId, bindings: &Bindings, _: usize) -> Option<Expr> {
        (self.default)(id, bindings)
    }

    fn accept(&mut self, bindings: &Bindings, _: usize) -> Option<Bindings> {
        self.completed += 1;
        (self.accept)(bindings).then(|| bindings.clone())
    }
}

fn matches(
    table: &RubiRuleTable,
    root: PatId,
    value: &Expr,
    probe: &mut Probe,
) -> Option<Bindings> {
    MatchBudget::new(MatchLimits::default())
        .search(
            table,
            MatchStart {
                pattern: root,
                depth: 0,
            },
            value,
            &Symbol::new("x"),
            Bindings::default(),
            probe,
        )
        .unwrap()
}

#[test]
fn grouped_terms_backtrack_past_pattern_test_and_accept_rejection() {
    static PATTERNS: &[PatNode] = &[
        PatNode::Var(0),
        PatNode::PatternTest(0, PredId::new("Admit")),
        PatNode::Var(1),
        PatNode::Add(Span::new(0, 2)),
    ];
    let table = RubiRuleTable::new(&[], PATTERNS, &[1, 2], &[], &[]);
    let [a, b, c] = ["a", "b", "c"].map(Expr::symbol);
    let mut probe = Probe {
        accept: |bindings| bindings.get(1) == Some(&Expr::symbol("c")),
        test: |pred, value, bindings| {
            assert_eq!(pred.name(), "Admit");
            assert_eq!(bindings.get(0), Some(value));
            matches!(value.view(), ExprView::Add(_)) || value == &Expr::symbol("b")
        },
        ..Probe::default()
    };
    let sum = Expr::add([a.clone(), b.clone(), c.clone()]);
    let result = matches(&table, 3, &sum, &mut probe).unwrap();
    let group = Expr::add([a.clone(), b.clone()]);
    assert_eq!(result.get(0), Some(&group));
    assert_eq!(result.get(1), Some(&c));
    assert_eq!(probe.tested, [a, b, c, group]);
    assert_eq!(probe.completed, 2);
}

#[test]
fn condition_sees_later_slots_and_losing_alternative_leaves_no_capture() {
    static PATTERNS: &[PatNode] = &[
        PatNode::Var(0),
        PatNode::Condition(0, 7),
        PatNode::Var(1),
        PatNode::Alternatives(Span::new(0, 2)),
        PatNode::Var(2),
        PatNode::Call("pair", Span::new(2, 2)),
    ];
    let table = RubiRuleTable::new(&[], PATTERNS, &[1, 2, 3, 4], &[], &[]);
    let mut probe = Probe {
        guard: |guard, bindings| {
            assert_eq!(guard, 7);
            assert_eq!(bindings.get(0), Some(&Expr::symbol("a")));
            assert_eq!(bindings.get(2), Some(&Expr::symbol("b")));
            false
        },
        ..Probe::default()
    };
    let [a, b] = ["a", "b"].map(Expr::symbol);
    let subject = Expr::apply("pair", [a.clone(), b.clone()]);
    let result = matches(&table, 5, &subject, &mut probe).unwrap();
    assert!(result.get(0).is_none());
    assert_eq!(result.get(1), Some(&a));
    assert_eq!(result.get(2), Some(&b));
    assert_eq!(probe.checked, 1);
    assert_eq!(probe.completed, 1);
}

#[test]
fn ordered_omission_matches_and_captures_the_evaluated_default() {
    static PATTERNS: &[PatNode] = &[
        PatNode::Var(0),
        PatNode::Blank(None, BlankKind::Symbol),
        PatNode::Optional(1, DefaultOp::Explicit(42)),
        PatNode::PatternTest(2, PredId::new("Same")),
        PatNode::Capture(1, 3),
        PatNode::Call("f", Span::new(0, 2)),
    ];
    let table = RubiRuleTable::new(&[], PATTERNS, &[0, 4], &[], &[]);
    let sample = Expr::apply("f", [Expr::symbol("a")]);
    let mut probe = Probe::default();
    assert!(matches(&table, 5, &sample, &mut probe).is_none());
    probe.default = |program, bindings| {
        assert_eq!(program, 42);
        bindings.get(0).cloned()
    };
    probe.test = |_, value, bindings| bindings.get(0) == Some(value);
    let result = matches(&table, 5, &sample, &mut probe).unwrap();
    assert_eq!(result.get(1), result.get(0));
    assert_eq!(probe.tested, [Expr::symbol("a")]);
}

#[test]
fn ac_singletons_use_exact_additive_and_multiplicative_defaults() {
    static PATTERNS: &[PatNode] = &[
        PatNode::IntegrationVar,
        PatNode::OptVar {
            slot: 0,
            default_op: DefaultOp::Mul,
        },
        PatNode::Mul(Span::new(0, 2)),
        PatNode::OptVar {
            slot: 1,
            default_op: DefaultOp::Add,
        },
        PatNode::Add(Span::new(2, 2)),
    ];
    let table = RubiRuleTable::new(&[], PATTERNS, &[1, 0, 3, 2], &[], &[]);
    let x = Expr::symbol("x");
    let mut probe = Probe::default();
    let result = matches(&table, 4, &x, &mut probe).unwrap();
    assert_eq!(result.get(0), Some(&Expr::integer(1)));
    assert_eq!(result.get(1), Some(&Expr::integer(0)));
    let multiple = Expr::mul([Expr::integer(2), x]);
    let result = matches(&table, 4, &multiple, &mut probe).unwrap();
    assert_eq!(result.get(0), Some(&Expr::integer(2)));
    assert_eq!(result.get(1), Some(&Expr::integer(0)));
    assert!(matches(&table, 4, &Expr::symbol("X"), &mut probe).is_none());
}

#[test]
fn repeated_slots_hold_structural_values_and_normalized_function_heads() {
    static PATTERNS: &[PatNode] = &[
        PatNode::Var(0),
        PatNode::CallSlot(1, Span::new(0, 1)),
        PatNode::Call("pair", Span::new(1, 2)),
    ];
    let table = RubiRuleTable::new(&[], PATTERNS, &[0, 1, 1], &[], &[]);
    let pair = |left, right, value| {
        Expr::apply(
            "pair",
            [
                Expr::apply(left, [Expr::integer(7)]),
                Expr::apply(right, [Expr::integer(value)]),
            ],
        )
    };
    let mut probe = Probe::default();
    let result = matches(&table, 2, &pair("Sin", "sin", 7), &mut probe).unwrap();
    assert_eq!(result.get(0), Some(&Expr::integer(7)));
    assert_eq!(result.get(1), Some(&Expr::symbol("sin")));
    assert!(matches(&table, 2, &pair("Sin", "sin", 8), &mut probe).is_none());
    assert!(matches(&table, 2, &pair("Foo", "foo", 7), &mut probe).is_none());
}

#[test]
fn implicit_power_requires_an_omissible_unit_exponent() {
    static PATTERNS: &[PatNode] = &[
        PatNode::IntegrationVar,
        PatNode::OptVar {
            slot: 0,
            default_op: DefaultOp::Pow,
        },
        PatNode::Pow(0, 1),
        PatNode::Var(0),
        PatNode::Optional(3, DefaultOp::Explicit(0)),
        PatNode::Pow(0, 4),
        PatNode::Pow(0, 3),
    ];
    let table = RubiRuleTable::new(&[], PATTERNS, &[], &[], &[]);
    let x = Expr::symbol("x");
    let mut probe = Probe {
        default: |_, _| Some(Expr::integer(2)),
        ..Probe::default()
    };
    let result = matches(&table, 2, &x, &mut probe).unwrap();
    assert_eq!(result.get(0), Some(&Expr::integer(1)));
    assert!(matches(&table, 5, &x, &mut probe).is_none());
    assert!(matches(&table, 6, &x, &mut probe).is_none());
    let half = Expr::rational(1, 2).unwrap();
    let root = Expr::pow_rational(x, half.as_rational().unwrap().clone()).unwrap();
    let result = matches(&table, 5, &root, &mut probe).unwrap();
    assert_eq!(result.get(0), Some(&half));
}

#[test]
fn exponential_aliases_work_in_both_directions_and_as_nested_unit_powers() {
    static PATTERNS: &[PatNode] = &[
        PatNode::Sym("E"),
        PatNode::IntegrationVar,
        PatNode::Pow(0, 1),
        PatNode::OptVar {
            slot: 0,
            default_op: DefaultOp::Pow,
        },
        PatNode::Pow(2, 3),
        PatNode::Call("Exp", Span::new(0, 1)),
        PatNode::Blank(None, BlankKind::Head("Power")),
    ];
    let table = RubiRuleTable::new(&[], PATTERNS, &[1], &[], &[]);
    let x = Expr::symbol("x");
    let e = Expr::exact_constant(ExactConstant::EulerNumber);
    let mut probe = Probe::default();
    for subject in [
        Expr::apply("exp", [x.clone()]),
        Expr::apply("Power", [e.clone(), x.clone()]),
        symrs::math::real_power(e, x),
    ] {
        assert!(matches(&table, 2, &subject, &mut probe).is_some());
        let result = matches(&table, 4, &subject, &mut probe).unwrap();
        assert_eq!(result.get(0), Some(&Expr::integer(1)));
        assert!(matches(&table, 5, &subject, &mut probe).is_some());
        assert!(matches(&table, 6, &subject, &mut probe).is_some());
    }
    let ordinary_e_power = Expr::apply("Power", [Expr::symbol("E"), Expr::symbol("x")]);
    assert!(matches(&table, 2, &ordinary_e_power, &mut probe).is_none());
    assert!(matches(&table, 5, &ordinary_e_power, &mut probe).is_none());
}

#[test]
fn mathematica_blank_heads_distinguish_exact_number_types() {
    static PATTERNS: &[PatNode] = &[
        PatNode::Blank(None, BlankKind::Integer),
        PatNode::Blank(None, BlankKind::Rational),
        PatNode::Blank(None, BlankKind::Real),
        PatNode::Blank(None, BlankKind::Symbol),
        PatNode::Blank(None, BlankKind::Head("Sin")),
        PatNode::Rat(-2, -4),
    ];
    let table = RubiRuleTable::new(&[], PATTERNS, &[], &[], &[]);
    let integer = Expr::integer(1);
    let half = Expr::rational(1, 2).unwrap();
    let x = Expr::symbol("x");
    let sin_x = Expr::apply("sin", [x.clone()]);
    let mut probe = Probe::default();
    for (subject, expected) in [
        (integer, &[0][..]),
        (half, &[1, 5]),
        (x, &[3]),
        (sin_x, &[4]),
    ] {
        for root in 0..6 {
            assert_eq!(
                matches(&table, root, &subject, &mut probe).is_some(),
                expected.contains(&root)
            );
        }
    }
}

#[test]
fn reports_exact_consumption_and_stops_before_over_budget_callback() {
    static PATTERNS: &[PatNode] = &[
        PatNode::Var(0),
        PatNode::Var(1),
        PatNode::Mul(Span::new(0, 2)),
    ];
    let table = RubiRuleTable::new(&[], PATTERNS, &[0, 1], &[], &[]);
    let var = Symbol::new("x");
    let product = Expr::mul((0..80).map(|i| Expr::symbol(format!("s{i}"))));
    let mut probe = Probe::default();
    let budget = MatchBudget::new(MatchLimits::default());
    let result = budget
        .search(
            &table,
            MatchStart {
                pattern: 2,
                depth: 0,
            },
            &product,
            &var,
            Bindings::default(),
            &mut probe,
        )
        .unwrap();
    assert!(result.is_some());
    let spent = budget.used.get();
    assert!(spent > 1);
    let mut run = |limits| {
        let budget = MatchBudget::new(limits);
        budget
            .search(
                &table,
                MatchStart {
                    pattern: 2,
                    depth: 0,
                },
                &product,
                &var,
                Bindings::default(),
                &mut probe,
            )
            .map(|binding| (binding.is_some(), budget.used.get()))
    };
    assert_eq!(
        run(MatchLimits {
            max_states: spent,
            ..MatchLimits::default()
        }),
        Ok((true, spent))
    );
    assert_eq!(
        run(MatchLimits {
            max_states: spent - 1,
            ..MatchLimits::default()
        }),
        Err(MatchError::ResourceLimit {
            resource: "states",
            limit: spent - 1
        })
    );
    assert_eq!(
        run(MatchLimits {
            max_depth: 0,
            ..MatchLimits::default()
        }),
        Err(MatchError::ResourceLimit {
            resource: "depth",
            limit: 0
        })
    );
    assert_eq!(probe.completed, 2);
}

#[test]
fn clamps_caller_depth_to_the_bounded_stack_ceiling() {
    const COUNT: usize = MAX_SEARCH_DEPTH + 2;
    static PATTERNS: [PatNode; COUNT] = {
        let mut out = [PatNode::Var(0); COUNT];
        let mut index = 1;
        while index < COUNT {
            out[index] = PatNode::Capture(0, (index - 1) as PatId);
            index += 1;
        }
        out
    };
    let table = RubiRuleTable::new(&[], &PATTERNS, &[], &[], &[]);
    let mut probe = Probe::default();
    let result = MatchBudget::new(MatchLimits {
        max_depth: usize::MAX,
        max_states: usize::MAX,
    })
    .search(
        &table,
        MatchStart {
            pattern: (COUNT - 1) as PatId,
            depth: 0,
        },
        &Expr::symbol("x"),
        &Symbol::new("x"),
        Bindings::default(),
        &mut probe,
    );
    assert!(matches!(
        result,
        Err(MatchError::ResourceLimit {
            resource: "depth",
            limit: MAX_SEARCH_DEPTH
        })
    ));
    assert_eq!(probe.completed, 0);
    let just_within_cap = MatchBudget::new(MatchLimits::default())
        .search(
            &table,
            MatchStart {
                pattern: (MAX_SEARCH_DEPTH - 1) as PatId,
                depth: 0,
            },
            &Expr::symbol("x"),
            &Symbol::new("x"),
            Bindings::default(),
            &mut probe,
        )
        .unwrap();
    assert!(just_within_cap.is_some());
    assert_eq!(probe.completed, 1);
}

#[test]
fn ac_shape_pruning_preserves_typed_subgroups_and_implicit_unit_powers() {
    static PATTERNS: &[PatNode] = &[
        PatNode::Blank(Some(1), BlankKind::Head("Times")),
        PatNode::Sym("z"),
        PatNode::Mul(Span::new(0, 2)),
        PatNode::Int(2),
        PatNode::IntegrationVar,
        PatNode::Pow(4, 3),
        PatNode::OptVar {
            slot: 0,
            default_op: DefaultOp::Pow,
        },
        PatNode::Pow(5, 6),
        PatNode::Mul(Span::new(2, 2)),
    ];
    let table = RubiRuleTable::new(&[], PATTERNS, &[0, 1, 7, 1], &[], &[]);
    let x = Expr::symbol("x");
    let z = Expr::symbol("z");
    let group = Expr::mul([x.clone(), Expr::symbol("y")]);
    let product = Expr::mul([group.clone(), z.clone()]);
    let mut probe = Probe::default();
    let matched = matches(&table, 2, &product, &mut probe).unwrap();
    assert_eq!(matched.get(1), Some(&group));

    let product = Expr::mul([Expr::pow(x, 2).unwrap(), z]);
    let matched = matches(&table, 8, &product, &mut probe).unwrap();
    assert_eq!(matched.get(0), Some(&Expr::integer(1)));
}
