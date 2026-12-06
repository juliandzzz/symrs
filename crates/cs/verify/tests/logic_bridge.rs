use symrs::{Expr, Polynomial, Symbol, parse_expr};
use symrs_logic::{
    LogicLimits,
    qe::{self, LinearTerm, PresburgerFormula},
};
use symrs_verify::{SmtFormula as Smt, logic_bridge::*, transition::Transition};

#[test]
fn integer_decision_differs_from_real_sat_and_preserves_prefix_order() {
    let limits = LogicLimits::default();
    let half_integer = Smt::expr_eq(&expr("2*x"), &expr("1")).unwrap();
    assert!(half_integer.solve().unwrap().is_sat());
    assert!(
        !decide_presburger_formula(
            &half_integer,
            &[(QuantifierKind::Exists, sym("x"))],
            &limits
        )
        .unwrap()
    );
    let equation = Smt::expr_eq(&expr("x"), &expr("y")).unwrap();
    let all_then_some = [
        (QuantifierKind::ForAll, sym("x")),
        (QuantifierKind::Exists, sym("y")),
    ];
    let some_then_all = [
        (QuantifierKind::Exists, sym("y")),
        (QuantifierKind::ForAll, sym("x")),
    ];
    assert!(decide_presburger_formula(&equation, &all_then_some, &limits).unwrap());
    assert!(!decide_presburger_formula(&equation, &some_then_all, &limits).unwrap());
}

#[test]
fn elimination_preserves_divisibility_over_all_integers() {
    let limits = LogicLimits::default();
    let equation = Smt::expr_eq(&expr("a"), &expr("2*x")).unwrap();
    let eliminated =
        eliminate_presburger_quantifiers(&equation, &[(QuantifierKind::Exists, sym("x"))], &limits)
            .unwrap();
    let parity = PresburgerFormula::divides(2, LinearTerm::variable(sym("a")));
    let equivalent = PresburgerFormula::And(vec![
        PresburgerFormula::Implies(Box::new(parity.clone()), Box::new(eliminated.clone())),
        PresburgerFormula::Implies(Box::new(eliminated.clone()), Box::new(parity)),
    ]);
    assert_eq!(
        qe::eliminate_presburger(&eliminated, &limits).unwrap(),
        eliminated
    );
    assert!(
        qe::decide_presburger(&PresburgerFormula::forall(sym("a"), equivalent), &limits).unwrap()
    );
}

#[test]
fn integer_induction_reports_both_obligations_and_differs_from_real_verification() {
    let limits = LogicLimits::default();
    let step = Transition::new([sym("x")], [(sym("x"), poly("2*x + 1"))]).unwrap();
    let init = Smt::expr_eq(&expr("x"), &expr("1")).unwrap();
    let invariant = Smt::expr_ne(&expr("x"), &expr("0")).unwrap();
    let after = Smt::expr_ne(&expr("2*x+1"), &expr("0")).unwrap();
    assert!((invariant.clone() & !after).solve().unwrap().is_sat());
    assert!(
        check_integer_transition_inductive(&step, &init, &invariant, &limits)
            .unwrap()
            .is_inductive()
    );
    let report =
        check_integer_transition_inductive(&step, &Smt::True, &invariant, &limits).unwrap();
    assert!(!report.initiation && report.consecution);
    let bad_step = Transition::new([sym("x")], [(sym("x"), poly("x - 1"))]).unwrap();
    let report = check_integer_transition_inductive(&bad_step, &init, &invariant, &limits).unwrap();
    assert!(report.initiation && !report.consecution);
}

#[test]
fn integer_induction_uses_simultaneous_updates_and_validates_the_whole_transition() {
    let limits = LogicLimits::default();
    let invariant = Smt::expr_eq(&expr("x+y"), &expr("z")).unwrap();
    let step = Transition::new(
        [sym("x"), sym("y"), sym("z")],
        [(sym("x"), poly("y")), (sym("y"), poly("x"))],
    )
    .unwrap();
    assert!(
        check_integer_transition_inductive(&step, &invariant, &invariant, &limits)
            .unwrap()
            .is_inductive()
    );
    let invalid = Transition::new([sym("x")], [(sym("x"), poly("x*x"))]).unwrap();
    assert!(matches!(
        check_integer_transition_inductive(&invalid, &Smt::True, &Smt::True, &limits),
        Err(LogicBridgeError::NonlinearPolynomial)
    ));
    let half_x =
        Polynomial::from_expr(&Expr::mul([Expr::rational(1, 2).unwrap(), expr("x")])).unwrap();
    let nonintegral = Transition::new([sym("x")], [(sym("x"), half_x)]).unwrap();
    assert!(matches!(
        check_integer_transition_inductive(&nonintegral, &Smt::True, &Smt::True, &limits),
        Err(LogicBridgeError::NonintegerCoefficient)
    ));
    let outside = Smt::expr_eq(&expr("q"), &expr("0")).unwrap();
    assert!(matches!(
        check_integer_transition_inductive(&step, &outside, &Smt::True, &limits),
        Err(LogicBridgeError::Transition(_))
    ));
}

#[test]
fn bmc_interpolant_proves_the_cut_state_without_local_frames() {
    let limits = LogicLimits::default();
    let [s0, s1, s2] = ["safe@0", "safe@1", "safe@2"].map(|name| Smt::Prop(name.into()));
    let prefix = s0.clone() & s0.implies(s1.clone());
    let suffix = s1.clone().implies(s2.clone()) & !s2;
    let result = craig_interpolant_unsat_conjunction(&prefix, &suffix, &limits).unwrap();
    assert_eq!(result, s1);
    assert!(verify_interpolant_formula(&prefix, &!suffix.clone(), &result, &limits).unwrap());
    assert!((result & suffix).solve().unwrap().is_unsat());
}

fn sym(name: &str) -> Symbol {
    Symbol::new(name)
}
fn expr(source: &str) -> Expr {
    parse_expr(source).unwrap()
}
fn poly(source: &str) -> Polynomial {
    Polynomial::from_expr(&expr(source)).unwrap()
}
