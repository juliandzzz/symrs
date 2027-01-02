//! End-to-end arithmetic proofs through the public assumption environment.

use super::super::{Assumptions, Predicate};
use crate::Expr;
use crate::math::PredicateDecision::{False, True, Unknown};
use Predicate::{Even, Greater, GreaterOrEqual, Integer, Less, LessOrEqual, Odd, Real};

fn given(facts: impl IntoIterator<Item = Predicate>) -> Assumptions {
    let mut ctx = Assumptions::new();
    for fact in facts {
        ctx.assume(fact, true).unwrap();
    }
    ctx
}

#[test]
fn weak_chains_preserve_equality_until_one_edge_is_strict() {
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    let mut ctx = given([LessOrEqual(x.clone(), y.clone())]);
    ctx.assume(Greater(y.clone(), z.clone()), false).unwrap();
    assert_eq!(ctx.decide(&LessOrEqual(x.clone(), z.clone())), True);
    assert_eq!(ctx.decide(&Less(x.clone(), z.clone())), Unknown);
    ctx.assume(Less(y, z.clone()), true).unwrap();
    assert_eq!(ctx.decide(&GreaterOrEqual(x.clone(), z.clone())), False);
    assert_eq!(
        ctx.decide(&Predicate::not_equal(x.clone(), z.clone())),
        True
    );
    assert!(ctx.assume(LessOrEqual(z, x), true).is_err());
    assert_eq!(ctx.len(), 3);
}

#[test]
fn projection_combines_scaled_rows_without_closing_a_strict_face() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let ctx = given([
        LessOrEqual(&x * 3 + &y * 2, Expr::integer(5)),
        Greater(&y * 2, Expr::integer(1)),
    ]);
    let endpoint = Expr::rational(4, 3).unwrap();
    assert_eq!(ctx.decide(&Less(x.clone(), endpoint.clone())), True);
    assert_eq!(ctx.decide(&GreaterOrEqual(x.clone(), endpoint)), False);
    assert_eq!(ctx.decide(&LessOrEqual(x, Expr::integer(1))), Unknown);
}

#[test]
fn an_excluded_affine_face_turns_a_weak_bound_strict() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let mut ctx = given([
        Predicate::equal(&x * 2 - &y, Expr::integer(3)),
        GreaterOrEqual(y.clone(), Expr::integer(5)),
    ]);
    let strict = Greater(x.clone(), Expr::integer(4));
    assert_eq!(ctx.decide(&strict), Unknown);
    ctx.assume(Predicate::equal(y, Expr::integer(5)), false)
        .unwrap();
    assert_eq!(ctx.decide(&strict), True);
    assert_eq!(ctx.decide(&Predicate::equal(x, Expr::integer(4))), False);
}

#[test]
fn only_integer_bounds_collapse_an_open_interval_to_equality() {
    let n = Expr::symbol("n");
    let mut ctx = given([
        Greater(n.clone(), Expr::integer(-3)),
        Less(n.clone(), Expr::rational(-3, 2).unwrap()),
    ]);
    let exact = Predicate::equal(n.clone(), Expr::integer(-2));
    assert_eq!(ctx.decide(&exact), Unknown);
    ctx.assume(Integer(n.clone()), true).unwrap();
    assert_eq!(ctx.decide(&exact), True);
    assert_eq!(ctx.decide(&Less(n.clone(), Expr::integer(-2))), False);
    assert!(
        ctx.assume(Predicate::not_equal(n, Expr::integer(-2)), true)
            .is_err()
    );
}

#[test]
fn coefficient_lattices_include_denominators_and_parity_residues() {
    let [m, n] = ["m", "n"].map(Expr::symbol);
    let ctx = given([Even(m.clone()), Odd(n.clone())]);
    let half_sum = (&m + &n) * Expr::rational(1, 2).unwrap();
    assert_eq!(
        ctx.decide(&Predicate::equal(half_sum, Expr::integer(2))),
        False
    );
    assert_eq!(ctx.decide(&Predicate::equal(m, n)), False);
}

#[test]
fn growing_order_chains_stay_sparse_and_ignore_unrelated_polynomials() {
    let [a, b] = ["a", "b"].map(Expr::symbol);
    let mut ctx = given([
        Real(a.clone()),
        Real(b.clone()),
        Greater(&a * &a + &b * &b, Expr::integer(1)),
    ]);
    let first = Expr::symbol("x0");
    let mut last = first.clone();
    for i in 1..=1024 {
        let next = Expr::symbol(format!("x{i}"));
        ctx.assume(Less(last, next.clone()), true).unwrap();
        last = next;
        if matches!(i, 32 | 256 | 1024) {
            assert_eq!(ctx.decide(&Less(first.clone(), last.clone())), True);
            assert_eq!(ctx.decide(&Less(last.clone(), first.clone())), False);
        }
    }
}

#[test]
fn continuous_elimination_exposes_an_integer_cut() {
    let [t, n, s] = ["t", "n", "s"].map(Expr::symbol);
    let mut ctx = given([
        Greater(t.clone(), Expr::integer(0)),
        Less(t, n.clone()),
        Less(n.clone(), s.clone()),
    ]);
    let separated = Greater(s, Expr::integer(1));
    assert_eq!(ctx.decide(&separated), Unknown);
    ctx.assume(Integer(n), true).unwrap();
    assert_eq!(ctx.decide(&separated), True);
}

#[test]
fn cancelled_projection_abstains_instead_of_claiming_a_proof() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let ctx = given([
        Less(&x * 2 + &y, Expr::integer(8)),
        Greater(y, Expr::integer(2)),
    ]);
    let query = Less(x, Expr::integer(3));
    let answer = symrs_core::with_timeout(std::time::Duration::ZERO, || ctx.decide(&query));
    assert_eq!(answer, Unknown);
    assert_eq!(ctx.decide(&query), True);
}

#[test]
fn offset_chains_project_without_a_dense_tableau() {
    let mut ctx = Assumptions::new();
    let first = Expr::symbol("u0");
    let mut last = first.clone();
    for i in 1..=512 {
        let next = Expr::symbol(format!("u{i}"));
        ctx.assume(LessOrEqual(last + 1, next.clone()), true)
            .unwrap();
        last = next;
        if matches!(i, 16 | 128 | 512) {
            let endpoint = &first + Expr::integer(i);
            assert_eq!(
                ctx.decide(&LessOrEqual(endpoint.clone(), last.clone())),
                True
            );
            assert_eq!(ctx.decide(&Less(endpoint, last.clone())), Unknown);
        }
    }
}
