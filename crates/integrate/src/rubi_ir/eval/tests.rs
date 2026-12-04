use std::cell::Cell;

use symrs::math::{real_power, rubi_function};

use super::*;
use crate::rubi_ir::ir::{BuiltinId, DefaultOp, PatNode, Span};

#[derive(Default)]
struct Host {
    predicates: Cell<usize>,
    recursive_calls: Vec<(Expr, Symbol)>,
}

impl RubiHost for Host {
    fn eval_builtin(&self, id: BuiltinId, args: &[Expr], _: &Symbol) -> Option<Expr> {
        match (id.name(), args) {
            ("Double", [arg]) => Some(Expr::mul([Expr::integer(2), arg.clone()])),
            ("Echo", [arg]) => Some(arg.clone()),
            _ => None,
        }
    }

    fn eval_pred(&self, id: PredId, args: &[Expr], var: &Symbol) -> bool {
        self.try_eval_pred(id, args, var) == Some(true)
    }

    fn try_eval_pred(&self, id: PredId, args: &[Expr], var: &Symbol) -> Option<bool> {
        self.predicates.set(self.predicates.get() + 1);
        match (id.name(), args) {
            ("IsVar", [arg]) => Some(arg.as_symbol() == Some(var)),
            _ => None,
        }
    }

    fn recurse_integrate(&mut self, integrand: &Expr, var: &Symbol) -> Option<Expr> {
        self.recursive_calls.push((integrand.clone(), var.clone()));
        if integrand.as_symbol() != Some(var) {
            return None;
        }
        Some(Expr::mul([
            Expr::rational(1, 2).ok()?,
            Expr::pow(integrand.clone(), 2).ok()?,
        ]))
    }
}

const fn table(programs: &'static [Span], ops: &'static [Op]) -> RubiRuleTable {
    RubiRuleTable::new(&[], &[], &[], programs, ops)
}

fn test_budget(ops: usize, depth: usize) -> EvalBudget {
    EvalBudget::new(ops, depth, MatchLimits::default(), &Expr::symbol("x"))
}

fn run(table: &RubiRuleTable, program_id: ExprId, bindings: &Bindings) -> Option<Expr> {
    evaluate(
        table,
        program_id,
        bindings,
        &Symbol::new("x"),
        &mut Host::default(),
        &test_budget(50, 8),
        0,
    )
}

#[test]
fn reached_unintegrable_is_terminal_but_reject_is_an_ordinary_miss() {
    const TABLE: RubiRuleTable = table(
        &[
            Span::new(0, 2),
            Span::new(2, 2),
            Span::new(4, 2),
            Span::new(6, 1),
            Span::new(7, 2),
            Span::new(9, 1),
            Span::new(10, 2),
        ],
        &[
            Op::Eval(1),
            Op::Pred(PredId::new("AfterTerminal"), 0),
            Op::PushSym("True"),
            Op::IfElse(2, 3),
            Op::Unintegrable,
            Op::Pred(PredId::new("AfterTerminal"), 0),
            Op::Reject,
            Op::PushSym("False"),
            Op::IfElse(2, 5),
            Op::PushInt(7),
            Op::PushSym("False"),
            Op::IfElse(2, 3),
        ],
    );
    let x = Symbol::new("x");
    let bindings = Bindings::default();
    let budget = test_budget(32, 8);
    let mut host = Host::default();
    let mut rhs = |id| evaluate_rhs(&TABLE, id, &bindings, &x, &mut host, &budget, 0);
    assert_eq!(rhs(0), Some(RhsResult::Unintegrable));
    assert_eq!(rhs(6), None);
    assert_eq!(rhs(4), Some(RhsResult::Applied(Expr::integer(7))));
    assert_eq!(
        evaluate(&TABLE, 0, &bindings, &x, &mut host, &budget, 0),
        None
    );
    assert_eq!(
        evaluate_guard(&TABLE, 0, &bindings, &x, &mut host, &budget, 0),
        None
    );
    assert_eq!(host.predicates.get(), 0);
    assert!(budget.check().is_ok());
}

#[test]
fn logic_and_branches_are_lazy_and_require_booleans() {
    const TABLE: RubiRuleTable = table(
        &[
            Span::new(0, 1),
            Span::new(1, 1),
            Span::new(2, 1),
            Span::new(3, 1),
            Span::new(4, 2),
            Span::new(6, 1),
            Span::new(7, 1),
            Span::new(8, 1),
            Span::new(9, 2),
            Span::new(11, 1),
        ],
        &[
            Op::And(2, 3),
            Op::Or(5, 3),
            Op::PushSym("False"),
            Op::Pred(PredId::new("Unknown"), 0),
            Op::PushSym("True"),
            Op::IfElse(6, 3),
            Op::PushSym("True"),
            Op::PushInt(7),
            Op::PushInt(1),
            Op::Pred(PredId::new("Unknown"), 0),
            Op::Not,
            Op::And(5, 7),
        ],
    );
    let x = Symbol::new("x");
    let bindings = Bindings::default();
    let budget = test_budget(32, 8);
    let mut host = Host::default();
    assert_eq!(
        evaluate_guard(&TABLE, 0, &bindings, &x, &mut host, &budget, 0),
        Some(false)
    );
    assert_eq!(
        evaluate_guard(&TABLE, 1, &bindings, &x, &mut host, &budget, 0),
        Some(true)
    );
    assert_eq!(
        evaluate(&TABLE, 4, &bindings, &x, &mut host, &budget, 0),
        Some(Expr::integer(7))
    );
    assert_eq!(host.predicates.get(), 0);
    for program in [7, 8, 9] {
        assert_eq!(
            evaluate_guard(&TABLE, program, &bindings, &x, &mut host, &budget, 0),
            None
        );
    }
    assert_eq!(host.predicates.get(), 1);
    assert_eq!(
        evaluate(&TABLE, 5, &bindings, &x, &mut host, &budget, 0),
        None
    );
}

#[test]
fn local_scope_restores_captures_but_branches_can_update_outer_locals() {
    const TABLE: RubiRuleTable = table(
        &[
            Span::new(0, 7),
            Span::new(7, 4),
            Span::new(11, 3),
            Span::new(14, 1),
            Span::new(15, 1),
        ],
        &[
            Op::PushInt(8),
            Op::BindLocal(4),
            Op::Eval(1),
            Op::Drop,
            Op::PushSlot(4),
            Op::PushSlot(1),
            Op::Add(2),
            Op::PushInt(3),
            Op::BindLocal(1),
            Op::PushSym("True"),
            Op::IfElse(2, 3),
            Op::PushInt(9),
            Op::BindLocal(4),
            Op::PushSlot(1),
            Op::Unintegrable,
            Op::PushSlot(4),
        ],
    );
    let mut bindings = Bindings::default();
    bindings.replace(1, Some(Expr::integer(2)));
    assert_eq!(run(&TABLE, 0, &bindings), Some(Expr::integer(11)));
    assert_eq!(bindings.get(1), Some(&Expr::integer(2)));
    assert_eq!(run(&TABLE, 4, &bindings), None);
}

#[test]
fn frames_cannot_consume_callers_operands_or_leave_multiple_results() {
    const TABLE: RubiRuleTable = table(
        &[
            Span::new(0, 3),
            Span::new(3, 2),
            Span::new(5, 2),
            Span::new(7, 3),
        ],
        &[
            Op::PushInt(6),
            Op::Eval(1),
            Op::Add(2),
            Op::Drop,
            Op::PushInt(2),
            Op::PushInt(1),
            Op::PushInt(2),
            Op::PushSym("True"),
            Op::PushInt(2),
            Op::Mul(2),
        ],
    );
    for id in [0, 2, 3] {
        assert_eq!(run(&TABLE, id, &Bindings::default()), None);
    }
}

#[test]
fn step_and_depth_exhaustion_latch_across_programs() {
    const TABLE: RubiRuleTable = table(
        &[Span::new(0, 1), Span::new(1, 1)],
        &[Op::PushInt(7), Op::Eval(1)],
    );
    let x = Symbol::new("x");
    let bindings = Bindings::default();
    let mut host = Host::default();
    let steps = test_budget(2, 8);
    assert_eq!(
        evaluate(&TABLE, 0, &bindings, &x, &mut host, &steps, 0),
        Some(Expr::integer(7))
    );
    assert_eq!(
        evaluate(&TABLE, 1, &bindings, &x, &mut host, &steps, 0),
        None
    );
    assert!(matches!(
        steps.check(),
        Err(RewriteError::Evaluation("operations"))
    ));
    assert_eq!(
        evaluate(&TABLE, 0, &bindings, &x, &mut host, &steps, 0),
        None
    );
    let depth = test_budget(32, 2);
    assert_eq!(
        evaluate(&TABLE, 1, &bindings, &x, &mut host, &depth, 0),
        None
    );
    assert!(matches!(
        depth.check(),
        Err(RewriteError::Evaluation("depth"))
    ));
    assert_eq!(
        evaluate(&TABLE, 0, &bindings, &x, &mut host, &depth, 0),
        None
    );
}

#[test]
fn recursion_and_helpers_delegate_but_symbolic_calls_do_not() {
    const TABLE: RubiRuleTable = table(
        &[
            Span::new(0, 4),
            Span::new(4, 2),
            Span::new(6, 3),
            Span::new(9, 3),
            Span::new(12, 1),
            Span::new(13, 1),
        ],
        &[
            Op::PushSym("t"),
            Op::PushSym("t"),
            Op::RecurseInt,
            Op::Builtin(BuiltinId::new("Double"), 1),
            Op::PushInt(3),
            Op::Call("Double", 1),
            Op::PushSym("Sin"),
            Op::PushVar,
            Op::CallValue(1),
            Op::PushVar,
            Op::PushInt(3),
            Op::RecurseInt,
            Op::Builtin(BuiltinId::new("Unknown"), 0),
            Op::Unintegrable,
        ],
    );
    let x = Symbol::new("x");
    let t = Expr::symbol("t");
    let bindings = Bindings::default();
    let mut host = Host::default();
    let budget = test_budget(32, 8);
    assert_eq!(
        evaluate(&TABLE, 0, &bindings, &x, &mut host, &budget, 0),
        Some(Expr::pow(t.clone(), 2).unwrap())
    );
    assert_eq!(host.recursive_calls, [(t, Symbol::new("t"))]);
    assert_eq!(
        run(&TABLE, 1, &bindings),
        Some(Expr::apply("Double", [Expr::integer(3)]))
    );
    assert_eq!(
        run(&TABLE, 2, &bindings),
        Some(Expr::apply("sin", [Expr::symbol("x")]))
    );
    for id in [3, 4, 5] {
        assert_eq!(run(&TABLE, id, &bindings), None);
    }
}

#[test]
fn dist_accepts_only_coefficients_free_of_the_effective_variable() {
    const TABLE: RubiRuleTable = table(
        &[Span::new(0, 3), Span::new(3, 4), Span::new(7, 3)],
        &[
            Op::PushVar,
            Op::PushSlot(0),
            Op::Dist(2),
            Op::PushVar,
            Op::PushSlot(0),
            Op::PushSym("t"),
            Op::Dist(3),
            Op::PushSlot(1),
            Op::PushSlot(0),
            Op::Dist(2),
        ],
    );
    let x = Expr::symbol("x");
    let t = Expr::symbol("t");
    let mut bindings = Bindings::default();
    bindings.replace(0, Some(Expr::add([t.clone(), Expr::integer(1)])));
    bindings.replace(
        1,
        Some(Expr::integer(2).with_domain_condition(DomainCondition::NonZero(x.clone()))),
    );
    assert_eq!(run(&TABLE, 0, &bindings), None);
    assert_eq!(
        run(&TABLE, 1, &bindings),
        Some(Expr::add([x.clone(), Expr::mul([x, t])]))
    );
    assert_eq!(run(&TABLE, 2, &bindings), None);
}

#[test]
fn subst_replaces_value_and_guards_and_rejects_oversized_folds() {
    const TABLE: RubiRuleTable = table(
        &[Span::new(0, 4), Span::new(4, 4)],
        &[
            Op::PushSlot(0),
            Op::PushSym("t"),
            Op::PushVar,
            Op::Subst,
            Op::PushSlot(0),
            Op::PushSym("t"),
            Op::PushInt(2),
            Op::Subst,
        ],
    );
    let t = Expr::symbol("t");
    let mut bindings = Bindings::default();
    bindings.replace(0, Some(Expr::pow(t.clone(), -1).unwrap()));
    assert_eq!(
        run(&TABLE, 0, &bindings),
        Some(Expr::pow(Expr::symbol("x"), -1).unwrap())
    );
    assert_eq!(
        run(&TABLE, 1, &bindings),
        Some(
            Expr::rational(1, 2)
                .unwrap()
                .with_domain_condition(DomainCondition::NonZero(Expr::integer(2)))
        )
    );
    bindings.replace(0, Some(Expr::apply("Integrate", [t.clone(), t.clone()])));
    assert_eq!(run(&TABLE, 0, &bindings), None);
    bindings.replace(0, Some(Expr::pow(t, 1_000_000_000).unwrap()));
    assert_eq!(run(&TABLE, 1, &bindings), None);
}

#[test]
fn utility_arguments_and_results_preserve_exact_booleans() {
    const TABLE: RubiRuleTable = table(
        &[Span::new(0, 2)],
        &[Op::PushSym("True"), Op::Builtin(BuiltinId::new("Echo"), 1)],
    );
    assert_eq!(
        evaluate_guard(
            &TABLE,
            0,
            &Bindings::default(),
            &Symbol::new("x"),
            &mut Host::default(),
            &test_budget(2, 1),
            0,
        ),
        Some(true)
    );
}

#[test]
fn call_bytecode_uses_mathematica_elliptic_parameters_and_active_special_heads() {
    let x = Expr::symbol("x");
    let parameter = Expr::rational(1, 4).unwrap();
    for (name, args) in [
        ("EllipticF", vec![x.clone(), parameter.clone()]),
        ("EllipticE", vec![x.clone(), parameter.clone()]),
        ("EllipticPi", vec![parameter.clone(), x.clone(), parameter]),
    ] {
        let value = call(name, args.clone()).unwrap();
        assert_eq!(value, rubi_function(name, args.clone()).unwrap());
        assert_ne!(value, Expr::apply(name, args));
        assert!(symrs::math::differentiate(&value, &Symbol::new("x")).is_ok());
    }
    assert_eq!(
        call("Erf", vec![x.clone()]),
        Some(Expr::apply("erf", [x.clone()]))
    );
    assert_eq!(
        call("ArcCot", vec![x.clone()]),
        rubi_function("ArcCot", vec![x]).ok()
    );
}

#[test]
fn powers_preserve_real_domains_and_reject_undefined_or_oversized_folds() {
    const TABLE: RubiRuleTable = table(
        &[
            Span::new(0, 3),
            Span::new(3, 3),
            Span::new(6, 3),
            Span::new(9, 3),
            Span::new(12, 1),
        ],
        &[
            Op::PushVar,
            Op::PushSym("n"),
            Op::Pow,
            Op::PushInt(2),
            Op::PushInt(4_000_000_000),
            Op::Pow,
            Op::PushInt(-2),
            Op::PushRat(1, 2),
            Op::Pow,
            Op::PushVar,
            Op::PushRat(1, 2),
            Op::Pow,
            Op::PushSym("Pi"),
        ],
    );
    let bindings = Bindings::default();
    let x = Expr::symbol("x");
    assert_eq!(
        run(&TABLE, 0, &bindings),
        Some(real_power(x.clone(), Expr::symbol("n")))
    );
    assert_eq!(run(&TABLE, 1, &bindings), None);
    assert_eq!(run(&TABLE, 2, &bindings), None);
    assert_eq!(
        run(&TABLE, 3, &bindings),
        Some(Expr::pow_rational(x, BigRational::new(1.into(), 2.into())).unwrap())
    );
    assert_eq!(
        run(&TABLE, 4, &bindings),
        Some(Expr::exact_constant(ExactConstant::Pi))
    );
}

#[test]
fn commutative_arithmetic_rejects_excessive_coefficient_growth() {
    const TABLE: RubiRuleTable = table(
        &[Span::new(0, 3), Span::new(3, 3)],
        &[
            Op::PushSlot(0),
            Op::PushSlot(0),
            Op::Mul(2),
            Op::PushSlot(0),
            Op::PushSlot(1),
            Op::Add(2),
        ],
    );
    let mut bindings = Bindings::default();
    bindings.replace(0, Some(Expr::pow(Expr::integer(2), 40_000).unwrap()));
    bindings.replace(1, Some(Expr::pow(Expr::integer(2), -40_000).unwrap()));
    assert_eq!(run(&TABLE, 0, &bindings), None);
    assert_eq!(run(&TABLE, 1, &bindings), None);
}

#[test]
fn match_q_sees_lexical_values_tests_and_defaults_without_exporting_captures() {
    const TABLE: RubiRuleTable = RubiRuleTable::new(
        &[],
        &[
            PatNode::Value(1),
            PatNode::Var(2),
            PatNode::Optional(1, DefaultOp::Explicit(2)),
            PatNode::PatternTest(2, PredId::new("IsVar")),
            PatNode::Call("f", Span::new(0, 2)),
            PatNode::Condition(4, 3),
        ],
        &[0, 3],
        &[
            Span::new(0, 5),
            Span::new(5, 3),
            Span::new(8, 1),
            Span::new(9, 2),
            Span::new(11, 3),
            Span::new(14, 5),
        ],
        &[
            Op::PushInt(3),
            Op::BindLocal(1),
            Op::PushInt(5),
            Op::Call("f", 1),
            Op::MatchQ(5),
            Op::PushSlot(0),
            Op::PushSlot(1),
            Op::Add(2),
            Op::PushSlot(3),
            Op::PushSlot(2),
            Op::Pred(PredId::new("IsVar"), 1),
            Op::Eval(0),
            Op::Drop,
            Op::PushSlot(2),
            Op::PushInt(2),
            Op::BindLocal(1),
            Op::PushInt(5),
            Op::Call("f", 1),
            Op::MatchQ(5),
        ],
    );
    let mut bindings = Bindings::default();
    bindings.replace(0, Some(Expr::integer(2)));
    bindings.replace(3, Some(Expr::symbol("x")));
    let x = Symbol::new("x");
    let budget = test_budget(80, 8);
    let mut host = Host::default();
    assert_eq!(
        evaluate_guard(&TABLE, 0, &bindings, &x, &mut host, &budget, 0),
        Some(true)
    );
    assert_eq!(host.predicates.get(), 2);
    assert_eq!(
        evaluate_guard(&TABLE, 5, &bindings, &x, &mut host, &budget, 0),
        Some(false)
    );
    assert_eq!(run(&TABLE, 4, &bindings), None);
}

#[test]
fn match_q_negation_does_not_turn_unknown_or_exhausted_search_into_success() {
    const TABLE: RubiRuleTable = RubiRuleTable::new(
        &[],
        &[
            PatNode::IntegrationVar,
            PatNode::Condition(0, 1),
            PatNode::Condition(0, 4),
        ],
        &[],
        &[
            Span::new(0, 3),
            Span::new(3, 1),
            Span::new(4, 6),
            Span::new(10, 3),
            Span::new(13, 2),
            Span::new(15, 3),
        ],
        &[
            Op::PushVar,
            Op::MatchQ(1),
            Op::Not,
            Op::Pred(PredId::new("Unknown"), 0),
            Op::PushVar,
            Op::MatchQ(0),
            Op::Drop,
            Op::PushVar,
            Op::MatchQ(0),
            Op::Not,
            Op::PushVar,
            Op::MatchQ(2),
            Op::Not,
            Op::PushVar,
            Op::MatchQ(0),
            Op::PushInt(2),
            Op::MatchQ(0),
            Op::Not,
        ],
    );
    let x = Symbol::new("x");
    let input = Expr::symbol("x");
    let bindings = Bindings::default();
    let mut host = Host::default();
    let budget = test_budget(32, 8);
    assert_eq!(
        evaluate_guard(&TABLE, 0, &bindings, &x, &mut host, &budget, 0),
        None
    );
    assert_eq!(
        evaluate_guard(&TABLE, 5, &bindings, &x, &mut host, &budget, 0),
        Some(true)
    );
    assert!(budget.check().is_ok());

    for (program, depth, states, resource, limit) in
        [(2, 8, 3, "states", 3), (3, 2, 16, "depth", 2)]
    {
        let budget = EvalBudget::new(
            32,
            8,
            MatchLimits {
                max_depth: depth,
                max_states: states,
            },
            &input,
        );
        assert_eq!(
            evaluate_guard(&TABLE, program, &bindings, &x, &mut host, &budget, 0),
            None
        );
        assert!(matches!(
            budget.check(),
            Err(RewriteError::Match(symrs_core::MatchError::ResourceLimit {
                resource: actual_resource,
                limit: actual_limit,
            })) if actual_resource == resource && actual_limit == limit
        ));
    }
    let budget = test_budget(32, 1);
    assert_eq!(
        evaluate_guard(&TABLE, 3, &bindings, &x, &mut host, &budget, 0),
        None
    );
    assert!(matches!(
        budget.check(),
        Err(RewriteError::Evaluation("depth"))
    ));
}

#[test]
fn finite_sum_scopes_indices_and_preserves_exact_bounds() {
    const TABLE: RubiRuleTable = table(
        &[
            Span::new(0, 5),
            Span::new(5, 1),
            Span::new(6, 1),
            Span::new(7, 3),
            Span::new(10, 1),
            Span::new(11, 1),
            Span::new(12, 1),
            Span::new(13, 1),
            Span::new(14, 1),
            Span::new(15, 1),
            Span::new(16, 1),
            Span::new(17, 1),
            Span::new(18, 1),
        ],
        &[
            Op::PushInt(11),
            Op::BindLocal(0),
            Op::FiniteSum {
                var_slot: 0,
                lower: 1,
                upper: 2,
                body: 3,
            },
            Op::PushSlot(0),
            Op::Add(2),
            Op::PushInt(1),
            Op::PushInt(2),
            Op::FiniteSum {
                var_slot: 0,
                lower: 4,
                upper: 4,
                body: 4,
            },
            Op::PushSlot(0),
            Op::Add(2),
            Op::PushSlot(0),
            Op::FiniteSum {
                var_slot: 0,
                lower: 2,
                upper: 1,
                body: 11,
            },
            Op::FiniteSum {
                var_slot: 0,
                lower: 7,
                upper: 7,
                body: 4,
            },
            Op::PushSlot(3),
            Op::FiniteSum {
                var_slot: 0,
                lower: 1,
                upper: 9,
                body: 11,
            },
            Op::PushRat(3, 2),
            Op::FiniteSum {
                var_slot: 0,
                lower: 1,
                upper: 12,
                body: 4,
            },
            Op::Unintegrable,
            Op::PushSym("n"),
        ],
    );
    let mut bindings = Bindings::default();
    let exact = Expr::integer(i128::from(i64::MAX) + 1)
        .with_conditions([DomainCondition::NonZero(Expr::symbol("a"))]);
    bindings.replace(3, Some(exact.clone()));
    assert_eq!(run(&TABLE, 0, &bindings), Some(Expr::integer(17)));
    assert_eq!(run(&TABLE, 5, &bindings), Some(Expr::integer(0)));
    assert_eq!(run(&TABLE, 6, &bindings), Some(exact));
    assert_eq!(run(&TABLE, 8, &bindings), None);
    assert_eq!(run(&TABLE, 10, &bindings), None);
}

#[test]
fn finite_sum_limits_cumulative_terms_and_never_uses_an_over_budget_body() {
    const TABLE: RubiRuleTable = table(
        &[
            Span::new(0, 3),
            Span::new(3, 1),
            Span::new(4, 1),
            Span::new(5, 1),
            Span::new(6, 1),
        ],
        &[
            Op::FiniteSum {
                var_slot: 0,
                lower: 1,
                upper: 2,
                body: 1,
            },
            Op::Drop,
            Op::FiniteSum {
                var_slot: 0,
                lower: 1,
                upper: 3,
                body: 4,
            },
            Op::PushInt(1),
            Op::PushInt(512),
            Op::PushInt(513),
            Op::Unintegrable,
        ],
    );
    let x = Symbol::new("x");
    let bindings = Bindings::default();
    let budget = test_budget(600, 8);
    assert_eq!(
        evaluate_rhs(&TABLE, 0, &bindings, &x, &mut Host::default(), &budget, 0),
        None
    );
    assert!(matches!(
        budget.check(),
        Err(RewriteError::Evaluation("finite sum terms"))
    ));
}

#[test]
fn fresh_symbol_only_binds_and_avoids_input_and_active_binding_names() {
    const TABLE: RubiRuleTable = table(
        &[Span::new(0, 7), Span::new(7, 2), Span::new(9, 1)],
        &[
            Op::PushSym("$Rubi$4"),
            Op::BindLocal(1),
            Op::FreshSymbol(2),
            Op::Eval(1),
            Op::PushSlot(2),
            Op::PushSlot(1),
            Op::Call("pack", 3),
            Op::FreshSymbol(2),
            Op::PushSlot(2),
            Op::FreshSymbol(2),
        ],
    );
    let var = Symbol::new("$Rubi$2");
    let subject = Expr::apply("$Rubi$0", [Expr::symbol("$Rubi$1")]);
    let mut bindings = Bindings::default();
    bindings.replace(0, Some(Expr::symbol("$Rubi$3")));
    let expected = Expr::apply(
        "pack",
        [
            Expr::symbol("$Rubi$6"),
            Expr::symbol("$Rubi$5"),
            Expr::symbol("$Rubi$4"),
        ],
    );
    for _ in 0..2 {
        let budget = EvalBudget::new(32, 8, MatchLimits::default(), &subject);
        assert_eq!(
            evaluate(&TABLE, 0, &bindings, &var, &mut Host::default(), &budget, 0),
            Some(expected.clone())
        );
    }
    assert_eq!(run(&TABLE, 2, &bindings), None);
}

#[test]
fn derivative_call_normalizes_zero_order_to_the_original_function_head() {
    const TABLE: RubiRuleTable = table(
        &[Span::new(0, 4)],
        &[
            Op::PushInt(0),
            Op::PushSym("uNknownF"),
            Op::PushVar,
            Op::Call("Derivative", 3),
        ],
    );
    assert_eq!(
        run(&TABLE, 0, &Bindings::default()),
        Some(Expr::apply("uNknownF", [Expr::symbol("x")]))
    );
}
