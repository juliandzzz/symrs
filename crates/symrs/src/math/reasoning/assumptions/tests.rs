use crate::expr::{DomainCondition, Expr};
use crate::math::numeric_predicates::PredicateDecision;

use super::*;

#[test]
fn exact_and_unknown_predicates_remain_tristate() {
    let assumptions = Assumptions::new();
    let x = Expr::symbol("x");
    assert_eq!(
        assumptions.decide(&Predicate::positive(Expr::integer(3))),
        PredicateDecision::True
    );
    assert_eq!(
        assumptions.decide(&Predicate::negative(Expr::integer(3))),
        PredicateDecision::False
    );
    assert_eq!(
        assumptions.decide(&Predicate::positive(x.clone())),
        PredicateDecision::Unknown
    );
    assert_eq!(
        assumptions.decide_guard(&Predicate::positive(x)),
        GuardResult::Unknown
    );
}

#[test]
fn facts_propagate_sign_and_equality_without_general_inequality_reasoning() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let zero = Expr::integer(0);
    let mut assumptions = Assumptions::new();
    assumptions
        .assume(Predicate::equal(x.clone(), y.clone()), true)
        .expect("consistent equality");
    assumptions
        .assume(Predicate::positive(x.clone()), true)
        .expect("consistent sign");
    assert_eq!(
        assumptions.decide(&Predicate::positive(y.clone())),
        PredicateDecision::True
    );
    assert_eq!(
        assumptions.decide(&Predicate::not_equal(y.clone(), zero.clone())),
        PredicateDecision::True
    );
    assert_eq!(
        assumptions.decide(&Predicate::equal(x, zero)),
        PredicateDecision::False
    );
    assert_eq!(
        assumptions.decide(&Predicate::positive(Expr::symbol("unrelated"))),
        PredicateDecision::Unknown
    );
}

#[test]
fn algebraic_equalities_use_exact_path_without_collapsing_unknown_signs() {
    let x = Expr::symbol("x");
    let equivalent_left = Expr::add([Expr::mul([Expr::integer(2), x.clone()]), Expr::integer(2)]);
    let equivalent_right = Expr::mul([Expr::integer(2), Expr::add([x, Expr::integer(1)])]);
    let assumptions = Assumptions::new();
    assert_eq!(
        assumptions.decide(&Predicate::equal(
            equivalent_left.clone(),
            equivalent_right.clone(),
        )),
        PredicateDecision::True
    );
    assert_eq!(
        assumptions.decide(&Predicate::not_equal(equivalent_left, equivalent_right)),
        PredicateDecision::False
    );

    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let c = Expr::symbol("c");
    let d = Expr::symbol("d");
    let m = Expr::symbol("m");
    let symbolic_difference = Expr::add([
        Expr::mul([a, d]),
        Expr::mul([Expr::integer(-1), b, c, Expr::add([m, Expr::integer(2)])]),
    ]);
    assert_eq!(
        assumptions.decide(&Predicate::equal(
            symbolic_difference.clone(),
            Expr::integer(0),
        )),
        PredicateDecision::Unknown
    );
    assert_eq!(
        assumptions.decide(&Predicate::not_equal(
            symbolic_difference.clone(),
            Expr::integer(0),
        )),
        PredicateDecision::Unknown
    );
    assert_eq!(
        assumptions.decide(&Predicate::positive(symbolic_difference.clone())),
        PredicateDecision::Unknown
    );
    assert_eq!(
        assumptions.decide(&Predicate::negative(symbolic_difference)),
        PredicateDecision::Unknown
    );
}

#[test]
fn sign_facts_propagate_through_sums_products_and_elementary_functions() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let mut assumptions = Assumptions::new();
    assumptions
        .assume(Predicate::positive(x.clone()), true)
        .expect("positive x");
    assumptions
        .assume(Predicate::nonnegative(y.clone()), true)
        .expect("nonnegative y");

    let sum = Expr::add([x.clone(), y.clone()]);
    assert_eq!(
        assumptions.decide(&Predicate::positive(sum)),
        PredicateDecision::True
    );
    let product = Expr::mul([x.clone(), y]);
    assert_eq!(
        assumptions.decide(&Predicate::nonnegative(product.clone())),
        PredicateDecision::True
    );
    assert_eq!(
        assumptions.decide(&Predicate::positive(product)),
        PredicateDecision::Unknown
    );

    let square = Expr::pow(x.clone(), 2).expect("square");
    assert_eq!(
        assumptions.decide(&Predicate::nonnegative(square.clone())),
        PredicateDecision::True
    );
    assert_eq!(
        assumptions.decide(&Predicate::positive(Expr::apply("exp", [x.clone()]))),
        PredicateDecision::True
    );
    assert_eq!(
        assumptions.decide(&Predicate::positive(Expr::apply("sinh", [x.clone()]))),
        PredicateDecision::True
    );
    assert_eq!(
        assumptions.decide(&Predicate::positive(Expr::apply("cosh", [x.clone()]))),
        PredicateDecision::True
    );
    assert!(matches!(
        Assumptions::new().assume(Predicate::negative(square), true),
        Err(AssumptionError::Contradiction { .. })
    ));
    assert!(matches!(
        Assumptions::new().assume(Predicate::negative(Expr::apply("exp", [x])), true),
        Err(AssumptionError::Contradiction { .. })
    ));
}

#[test]
fn trigonometric_signs_follow_only_proved_pi_intervals() {
    let x = Expr::symbol("x");
    let pi = Expr::apply("Pi", []);
    let half_pi = Expr::mul([
        Expr::rational(1, 2).expect("one half is rational"),
        pi.clone(),
    ]);
    let pi_minus_x = Expr::add([pi.clone(), Expr::mul([Expr::integer(-1), x.clone()])]);
    let half_pi_minus_x = Expr::add([half_pi.clone(), Expr::mul([Expr::integer(-1), x.clone()])]);
    let half_pi_plus_x = Expr::add([half_pi, x.clone()]);
    let sine = Expr::apply("sin", [x.clone()]);
    let cosine = Expr::apply("cos", [x.clone()]);
    let tangent = Expr::apply("tan", [x.clone()]);
    let mut assumptions = Assumptions::new();
    assert_eq!(
        assumptions.decide(&Predicate::positive(sine.clone())),
        PredicateDecision::Unknown
    );
    assumptions
        .assume(Predicate::positive(x), true)
        .expect("positive lower interval bound");
    assumptions
        .assume(Predicate::positive(pi_minus_x), true)
        .expect("positive sine upper interval bound");
    assumptions
        .assume(Predicate::positive(half_pi_minus_x), true)
        .expect("positive cosine and tangent upper bound");
    assumptions
        .assume(Predicate::positive(half_pi_plus_x), true)
        .expect("positive cosine lower bound");

    assert_eq!(
        assumptions.decide(&Predicate::positive(sine.clone())),
        PredicateDecision::True
    );
    assert_eq!(
        assumptions.decide(&Predicate::positive(cosine)),
        PredicateDecision::True
    );
    assert_eq!(
        assumptions.decide(&Predicate::positive(tangent)),
        PredicateDecision::True
    );
    assert!(matches!(
        assumptions.assume(Predicate::negative(sine), true),
        Err(AssumptionError::Contradiction { .. })
    ));
}

#[test]
fn contradictions_and_exactly_impossible_facts_are_rejected_transactionally() {
    let x = Expr::symbol("x");
    let mut assumptions = Assumptions::new();
    assumptions
        .assume(Predicate::positive(x.clone()), true)
        .expect("first fact");
    let before = assumptions.clone();
    assert!(matches!(
        assumptions.assume(Predicate::nonpositive(x), true),
        Err(AssumptionError::Contradiction { .. })
    ));
    assert_eq!(assumptions, before);
    assert!(matches!(
        assumptions.assume(Predicate::negative(Expr::integer(0)), true),
        Err(AssumptionError::Contradiction { .. })
    ));
}

#[test]
fn domain_conditions_consume_facts_and_preserve_unknown_package_guards() {
    let x = Expr::symbol("x");
    let inverse = Expr::pow(x.clone(), -1).expect("symbolic inverse");
    let nonzero = DomainCondition::NonZero(x.clone());
    let opaque = DomainCondition::predicate("package::opaque", [x.clone()]);
    let mut assumptions = Assumptions::new();
    assert_eq!(
        assumptions.decide_domain_condition(&nonzero),
        PredicateDecision::Unknown
    );
    assert_eq!(
        assumptions.decide_domain_condition(&opaque),
        PredicateDecision::Unknown
    );
    assumptions
        .assume(Predicate::not_equal(x, Expr::integer(0)), true)
        .expect("nonzero assumption");
    assert_eq!(
        assumptions.decide_domain_condition(&nonzero),
        PredicateDecision::True
    );
    assert_eq!(
        assumptions.decide_domain_condition(&inverse.domain_conditions()[0]),
        PredicateDecision::True
    );
}

#[test]
fn fact_limit_is_exact_and_failed_insertions_do_not_mutate() {
    let mut assumptions = Assumptions::new();
    for index in 0..MAX_ASSUMPTION_FACTS {
        assumptions
            .assume(Predicate::positive(Expr::symbol(format!("x{index}"))), true)
            .expect("fact remains within the cap");
    }
    let before = assumptions.clone();
    assert!(matches!(
        assumptions.assume(Predicate::positive(Expr::symbol("overflow")), true),
        Err(AssumptionError::ResourceLimit {
            limit: MAX_ASSUMPTION_FACTS
        })
    ));
    assert_eq!(assumptions, before);
}
