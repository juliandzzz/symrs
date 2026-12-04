use symrs_core::{Expr, MatchLimits, Symbol};
use symrs_integrate::rubi_ir::{
    RewriteError, RewriteLimits,
    dispatch::RubiDecisionTree,
    ir::{
        BuiltinId, CompiledRubiRule, DefaultOp, DispatchKey, ExponentClass, Op, PatNode, PredId,
        RubiHost, RubiRuleTable, Shape, Span,
    },
    rewrite_first,
};

#[path = "fixtures/rubi_dispatch.rs"]
mod fixture;

use fixture::{Layout, RULE_COUNT, SCALE_RULES, SCALE_TREE, build_layout, probes};

#[test]
fn chapter_fixture_executes_ordered_rules_and_optional_power() {
    let var = Symbol::new("x");
    let x = Expr::symbol(var.name());
    let reciprocal = Expr::pow(x.clone(), -1).unwrap();
    let (rule, result) = rewrite_first(
        &PILOT_TREE,
        &reciprocal,
        &var,
        &mut PilotHost,
        RewriteLimits::default(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(rule.id, "rubi-1.1.1.1-4");
    assert_eq!(result, Expr::apply("log", [x.clone()]));

    for exponent in [1, 2] {
        let integrand = Expr::pow(x.clone(), exponent).unwrap();
        let (rule, result) = rewrite_first(
            &PILOT_TREE,
            &integrand,
            &var,
            &mut PilotHost,
            RewriteLimits::default(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(rule.id, "rubi-1.1.1.1-5");
        assert_eq!(
            result,
            Expr::mul([
                Expr::rational(1, exponent + 1).unwrap(),
                Expr::pow(x.clone(), exponent + 1).unwrap()
            ])
        );
    }
}

#[test]
fn deeply_nested_subject_is_rejected_before_core_comparison() {
    let var = Symbol::new("x");
    let subject = (0..257).fold(Expr::symbol("x"), |inner, _| Expr::apply("id", [inner]));
    assert!(matches!(
        rewrite_first(
            &PILOT_TREE,
            &subject,
            &var,
            &mut PilotHost,
            RewriteLimits::default()
        ),
        Err(RewriteError::SubjectComplexity)
    ));
}

#[test]
fn dispatch_stops_on_budget_instead_of_skipping_a_rule() {
    let var = Symbol::new("x");
    let input = Expr::pow(Expr::symbol("x"), -1).unwrap();
    let limits = RewriteLimits::new(MatchLimits::default(), 1, 32);
    assert!(matches!(
        rewrite_first(&PILOT_TREE, &input, &var, &mut PilotHost, limits),
        Err(RewriteError::Evaluation("operations"))
    ));
    let limits = RewriteLimits::new(
        MatchLimits {
            max_states: 0,
            ..MatchLimits::default()
        },
        100,
        32,
    );
    assert!(matches!(
        rewrite_first(&PILOT_TREE, &input, &var, &mut PilotHost, limits),
        Err(RewriteError::Match(_))
    ));
}

#[test]
fn explicit_terminal_rule_never_falls_through_to_a_later_rewrite() {
    static RULES: [CompiledRubiRule; 2] = [
        CompiledRubiRule {
            rhs: 0,
            ..PILOT_RULES[0]
        },
        CompiledRubiRule {
            guard: None,
            rhs: 1,
            ..PILOT_RULES[1]
        },
    ];
    const PROGRAMS: [Span; 2] = [Span::new(0, 1), Span::new(1, 1)];
    static TERMINAL: RubiRuleTable = RubiRuleTable::new(
        &RULES,
        &PILOT_PATTERNS,
        &[],
        &PROGRAMS,
        &[Op::Unintegrable, Op::PushInt(42)],
    );
    static MISS: RubiRuleTable = RubiRuleTable::new(
        &RULES,
        &PILOT_PATTERNS,
        &[],
        &PROGRAMS,
        &[Op::Reject, Op::PushInt(42)],
    );
    let variable = Symbol::new("x");
    let input = Expr::pow(Expr::symbol("x"), -1).unwrap();
    let tree =
        |table| RubiDecisionTree::new(table, &[], &PILOT_LAYOUT.spans, &PILOT_LAYOUT.postings);
    assert!(
        rewrite_first(
            &tree(&TERMINAL),
            &input,
            &variable,
            &mut PilotHost,
            RewriteLimits::default()
        )
        .unwrap()
        .is_none()
    );
    let (rule, result) = rewrite_first(
        &tree(&MISS),
        &input,
        &variable,
        &mut PilotHost,
        RewriteLimits::default(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(rule.id, RULES[1].id);
    assert_eq!(result, Expr::integer(42));
}

#[test]
fn shape_and_head_index_has_exact_ordered_selectivity() {
    for (expression, shape, exponent, heads) in probes() {
        let actual: Vec<_> = SCALE_TREE
            .candidates(&expression)
            .map(|rule| rule.order)
            .collect();
        let expected: Vec<_> = SCALE_RULES
            .iter()
            .filter(|rule| rule.key.admits(shape, exponent, heads))
            .map(|rule| rule.order)
            .collect();
        assert_eq!(actual, expected, "{expression}");
        assert!(
            actual.len() <= RULE_COUNT / 16,
            "{expression}: {} candidates",
            actual.len()
        );
    }
}
struct PilotHost;

impl RubiHost for PilotHost {
    fn eval_builtin(&self, _: BuiltinId, _: &[Expr], _: &Symbol) -> Option<Expr> {
        None
    }
    fn eval_pred(&self, id: PredId, args: &[Expr], var: &Symbol) -> bool {
        match (id.name(), args) {
            ("FreeQ", [arg, _]) => !arg.contains_symbol(var),
            ("NeQ", [left, right]) => left != right,
            _ => panic!("unexpected predicate {id:?}"),
        }
    }
    fn recurse_integrate(&mut self, _: &Expr, _: &Symbol) -> Option<Expr> {
        None
    }
}

// Offline IR for the first two rules of MIT RUBI section 1.1.1.1.
const PILOT_RULES: [CompiledRubiRule; 2] = [
    CompiledRubiRule {
        id: "rubi-1.1.1.1-4",
        chapter: 1,
        section: "1.1.1.1",
        order: 0,
        key: DispatchKey::new(Shape::Pow, ExponentClass::NegativeInt, 0),
        pat_root: 2,
        guard: None,
        rhs: 0,
    },
    CompiledRubiRule {
        id: "rubi-1.1.1.1-5",
        chapter: 1,
        section: "1.1.1.1",
        order: 1,
        key: DispatchKey::new(Shape::Any, ExponentClass::Any, 0),
        pat_root: 4,
        guard: Some(2),
        rhs: 1,
    },
];
const PILOT_PATTERNS: [PatNode; 5] = [
    PatNode::IntegrationVar,
    PatNode::Int(-1),
    PatNode::Pow(0, 1),
    PatNode::OptVar {
        slot: 0,
        default_op: DefaultOp::Pow,
    },
    PatNode::Pow(0, 3),
];
const PILOT_PROGRAMS: [Span; 5] = [
    Span::new(0, 2),
    Span::new(2, 11),
    Span::new(13, 1),
    Span::new(14, 3),
    Span::new(17, 3),
];
const PILOT_OPS: [Op; 20] = [
    Op::PushVar,
    Op::Call("log", 1),
    Op::PushVar,
    Op::PushSlot(0),
    Op::PushInt(1),
    Op::Add(2),
    Op::Pow,
    Op::PushSlot(0),
    Op::PushInt(1),
    Op::Add(2),
    Op::PushInt(-1),
    Op::Pow,
    Op::Mul(2),
    Op::And(3, 4),
    Op::PushSlot(0),
    Op::PushVar,
    Op::Pred(PredId::new("FreeQ"), 2),
    Op::PushSlot(0),
    Op::PushInt(-1),
    Op::Pred(PredId::new("NeQ"), 2),
];
static PILOT_TABLE: RubiRuleTable = RubiRuleTable::new(
    &PILOT_RULES,
    &PILOT_PATTERNS,
    &[],
    &PILOT_PROGRAMS,
    &PILOT_OPS,
);
const PILOT_LAYOUT: Layout<10> = build_layout(&PILOT_RULES, &[0; 2]);
static PILOT_TREE: RubiDecisionTree = RubiDecisionTree::new(
    &PILOT_TABLE,
    &[],
    &PILOT_LAYOUT.spans,
    &PILOT_LAYOUT.postings,
);
