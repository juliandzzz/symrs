//! Public-scope reasoning and branch-preserving simplification contracts.

use crate::math::PredicateDecision::{self, False, True, Unknown};
use crate::math::{AssumptionOracle, LocalFacts, refine};
use crate::{Assumptions, DomainCondition, Expr, Predicate, abs, cos, exp, ln, pi, sin, sqrt};
use Predicate::{
    Even, Finite, Hermitian, Integer, NonNegative, Odd, PositiveInteger, Real, Unitary,
};

fn given(facts: impl IntoIterator<Item = Predicate>) -> Assumptions {
    let mut scope = Assumptions::new();
    for fact in facts {
        scope.assume(fact, true).unwrap();
    }
    scope
}

#[test]
fn parity_and_integrality_propagate_without_inventing_oddness() {
    let [a, b, n] = ["a", "b", "n"].map(Expr::symbol);
    let mut scope = given([Even(a.clone()), Odd(b.clone()), PositiveInteger(n.clone())]);
    for query in [
        Integer(&a + &b),
        Odd(&a + &b),
        Even(&a * &n),
        Finite(&a + &n),
        Real(n.clone()),
        Predicate::positive(n.clone()),
        NonNegative(&n * &n),
    ] {
        assert_eq!(scope.decide(&query), True, "{query:?}");
    }
    assert_eq!(scope.decide(&Even(&b * &n)), Unknown);
    assert_eq!(scope.decide(&Odd(&a * &n)), False);
    assert_eq!(scope.decide(&Integer(Expr::rational(1, 2).unwrap())), False);
    assert!(scope.assume(Even(b.clone()), true).is_err());
    assert_eq!(scope.decide(&Odd(b)), True);
    assert!(
        scope
            .assume(Predicate::equal(a, Expr::integer(3)), true)
            .is_err()
    );
}

#[test]
fn operator_closure_distinguishes_products_and_sums() {
    let [a, b, u, v, t] = ["a", "b", "u", "v", "t"].map(Expr::symbol);
    let scope = given([
        Hermitian(a.clone()),
        Hermitian(b.clone()),
        Unitary(u.clone()),
        Unitary(v.clone()),
        Real(t.clone()),
    ]);
    assert_eq!(scope.decide(&Hermitian(&a + &b)), True);
    assert_eq!(scope.decide(&Hermitian(&a * &t)), True);
    assert_eq!(scope.decide(&Hermitian(&a * &b)), Unknown);
    assert_eq!(scope.decide(&Unitary(&u * &v)), True);
    assert_eq!(
        scope.decide(&Unitary(Expr::apply("Adjoint", [u.clone()]))),
        True
    );
    assert_eq!(scope.decide(&Unitary(&u + &v)), Unknown);
}

#[test]
fn principal_branches_require_real_evidence() {
    let x = Expr::symbol("x");
    let radical = sqrt(&x * &x);
    let logarithm = ln(exp(&x));
    let mut scope = Assumptions::new();
    assert_eq!(refine(&radical, &scope), radical);
    assert_eq!(scope.refine(&logarithm), logarithm);
    scope.assume(Real(x.clone()), true).unwrap();
    assert_eq!(scope.refine(&radical), abs(&x));
    assert_eq!(scope.refine(&logarithm), x);
    let nonnegative = scope.with_assumption(NonNegative(x.clone()), true).unwrap();
    assert_eq!(nonnegative.refine(&radical), x);
    let negative = scope
        .with_assumption(NonNegative(x.clone()), false)
        .unwrap();
    assert_eq!(negative.refine(&radical), -&x);
    let guard = DomainCondition::predicate("opaque", [x.clone()]);
    let guarded = radical.with_domain_condition(guard.clone());
    assert_eq!(nonnegative.refine(&guarded), x.with_domain_condition(guard));
}

#[test]
fn symbolic_angles_respect_integer_and_parity_information() {
    let n = Expr::symbol("n");
    let angle = &n * pi();
    let parity = Expr::apply("principal_power", [Expr::integer(-1), n.clone()]);
    assert_eq!(Assumptions::new().refine(&sin(&angle)), sin(&angle));
    let scope = given([Integer(n.clone())]);
    assert_eq!(scope.refine(&sin(&angle)), Expr::integer(0));
    assert_eq!(scope.refine(&cos(&angle)), parity);
    assert_eq!(scope.refine(&cos(&angle * 2)), Expr::integer(1));
    assert_eq!(
        scope.refine(&Expr::apply("principal_power", [Expr::integer(-1), &n * 2])),
        Expr::integer(1)
    );
    let odd = scope.with_assumption(Odd(n), true).unwrap();
    assert_eq!(odd.refine(&parity), Expr::integer(-1));
}

#[test]
fn oracle_is_a_last_resort_and_never_discharges_unknown_domains() {
    #[derive(Debug)]
    struct OnlyX;
    impl AssumptionOracle for OnlyX {
        fn decide(&self, _: &LocalFacts, query: &Predicate) -> PredicateDecision {
            assert_eq!(query, &Real(Expr::symbol("x")));
            True
        }
    }
    let x = Expr::symbol("x");
    let scope = Assumptions::new().with_oracle(OnlyX);
    assert_eq!(scope.decide(&Real(x.clone())), True);
    assert_eq!(scope.decide(&Odd(Expr::integer(4))), False);
    let guard = DomainCondition::predicate("opaque", [x.clone()]);
    assert_eq!(scope.decide(&Real(x.with_domain_condition(guard))), Unknown);
}

#[test]
fn disjunctions_cannot_lose_all_alternatives() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let a = Predicate::Positive(x);
    let b = Predicate::Positive(y);
    let mut scope = given([Predicate::Any(vec![a.clone(), b.clone()])]);
    scope.assume(a, false).unwrap();
    assert!(scope.assume(b.clone(), false).is_err());
    assert_eq!(scope.decide(&b), True);
}

#[test]
fn congruence_only_flows_from_equal_inputs_to_outputs() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let f = |v: &Expr| Expr::apply("f", [sin(v)]);
    let inputs = Predicate::equal(x.clone(), y.clone());
    let outputs = Predicate::equal(f(&x), f(&y));
    assert_eq!(given([inputs.clone()]).decide(&outputs), True);
    assert_eq!(given([outputs]).decide(&inputs), Unknown);
}

#[test]
fn complementary_alternatives_do_not_fix_either_polarity() {
    let sign = Predicate::Positive(Expr::symbol("x"));
    let facts = given([Predicate::Any(vec![sign.clone(), sign.complement()])]);
    assert_eq!(facts.decide(&sign), Unknown);
}

#[test]
fn integer_tightening_and_transactional_rollback() {
    let x = Expr::symbol("x");
    let mut scope = given([
        Integer(x.clone()),
        Predicate::Less(Expr::integer(0), x.clone()),
        Predicate::Less(x.clone(), Expr::integer(2)),
    ]);
    assert_eq!(
        scope.decide(&Predicate::equal(x.clone(), Expr::integer(1))),
        True
    );
    let before = scope.clone();
    assert!(
        scope
            .assume(Predicate::Greater(x.clone(), Expr::integer(1)), true)
            .is_err()
    );
    assert_eq!(before, scope);
    let impossible = Predicate::Any(vec![Integer(Expr::symbol("z")), Integer(x)]);
    assert!(scope.assume(impossible, false).is_err());
    assert_eq!(before, scope);
}

#[test]
fn negative_real_evidence_blocks_ordered_branch_selection() {
    let z = Expr::symbol("z");
    let mut scope = Assumptions::new();
    scope.assume(Real(z.clone()), false).unwrap();
    assert!(scope.assume(Predicate::Positive(z.clone()), true).is_err());
    assert_eq!(scope.decide(&NonNegative(&z * &z)), Unknown);
    assert_eq!(scope.refine(&ln(exp(&z))), ln(exp(&z)));
}
