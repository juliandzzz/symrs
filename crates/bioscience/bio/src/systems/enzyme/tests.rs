use symrs::{DomainCondition, RationalFunction};

use super::*;

#[test]
fn competitive_inhibition_leaves_the_saturating_rate_unchanged() {
    let [u, b, k, w, c, e] = ["u", "b", "k", "w", "c", "Et"].map(Expr::symbol);
    let model = KingAltman::derive(
        3,
        &[
            Transition::new(0, 1, u.clone()),
            Transition::new(1, 0, b.clone()),
            Transition::new(1, 0, k.clone()),
            Transition::new(0, 2, w.clone()),
            Transition::new(2, 0, c.clone()),
        ],
        1000,
    )
    .unwrap();
    // ES/E = u/(b+k), EI/E = w/c from their individual balances.
    let bound = ratio(u, b + k.clone());
    let expected = ratio(
        e.clone() * k * bound.clone(),
        Expr::integer(1) + bound + ratio(w, c),
    );
    assert_rational_eq(model.rate_law(e, &[0, 0, 1, 0, 0]).unwrap(), expected);
}

#[test]
fn inactive_substrate_bound_state_gives_uncompetitive_and_mixed_laws() {
    let [u, b, k, w, c, x, y, et] = ["u", "b", "k", "w", "c", "x", "y", "Et"].map(Expr::symbol);
    let mut arrows = vec![
        Transition::new(0, 1, u.clone()),
        Transition::new(1, 0, b.clone()),
        Transition::new(1, 0, k.clone()),
        Transition::new(1, 2, x.clone()),
        Transition::new(2, 1, y.clone()),
    ];
    let only_bound = KingAltman::derive(3, &arrows, 1000).unwrap();
    let one = Expr::integer(1);
    // In a steady state the isolated inhibited branches have zero net flux.
    let r = ratio(u, b + k.clone());
    let bound_coefficient = r.clone() * (one.clone() + ratio(x, y));
    let numerator = et.clone() * k * r;
    assert_rational_eq(
        only_bound.rate_law(et.clone(), &[0, 0, 1, 0, 0]).unwrap(),
        ratio(numerator.clone(), one.clone() + bound_coefficient.clone()),
    );
    arrows.extend([
        Transition::new(0, 3, w.clone()),
        Transition::new(3, 0, c.clone()),
    ]);
    let both = KingAltman::derive(4, &arrows, 1000).unwrap();
    assert_rational_eq(
        both.rate_law(et, &[0, 0, 1, 0, 0, 0, 0]).unwrap(),
        ratio(numerator, one + bound_coefficient + ratio(w, c)),
    );
}

#[test]
fn two_state_concerted_binding_has_exact_cubic_hill_saturation() {
    let [a, s, b, k, et] = ["a", "s", "b", "k", "Et"].map(Expr::symbol);
    let occupied = Expr::pow(s, 3).unwrap();
    let model = KingAltman::derive(
        2,
        &[
            Transition::new(0, 1, a.clone() * occupied.clone()),
            Transition::new(1, 0, b.clone()),
            Transition::new(1, 0, k.clone()),
        ],
        100,
    )
    .unwrap();
    let midpoint_cubed = ratio(b + k.clone(), a);
    assert_rational_eq(
        model.rate_law(et.clone(), &[0, 0, 1]).unwrap(),
        ratio(et * k * occupied.clone(), midpoint_cubed + occupied),
    );
}

#[test]
fn allosteric_square_with_self_event_matches_detailed_balance() {
    // Two conformers, each with a distinct ligand affinity. Equilibrium
    // weights from the four reversible pairs are 1, 3, 2s, 12s.
    let s = Expr::symbol("s");
    let k = Expr::symbol("k");
    let i = Expr::integer;
    let model = KingAltman::derive(
        4,
        &[
            Transition::new(0, 1, i(3)),
            Transition::new(1, 0, i(1)),
            Transition::new(0, 2, i(2) * s.clone()),
            Transition::new(2, 0, i(1)),
            Transition::new(1, 3, i(4) * s.clone()),
            Transition::new(3, 1, i(1)),
            Transition::new(2, 3, i(6)),
            Transition::new(3, 2, i(1)),
            Transition::new(3, 3, k.clone()),
        ],
        1000,
    )
    .unwrap();
    let sum = i(4) + i(14) * s.clone();
    for (actual, expected) in
        model
            .fractions()
            .zip([i(1), i(3), i(2) * s.clone(), i(12) * s.clone()])
    {
        assert_rational_eq(actual, ratio(expected, sum.clone()));
    }
    assert_rational_eq(
        model.rate_law(i(1), &[0, 0, 0, 0, 0, 0, 0, 0, 1]).unwrap(),
        ratio(i(12) * s * k, sum),
    );
}

#[test]
fn ordered_sequential_law_matches_eliminating_complex_balances() {
    let [u, b, v, d, k, et] = ["u", "b", "v", "d", "k", "Et"].map(Expr::symbol);
    let model = KingAltman::derive(
        3,
        &[
            Transition::new(0, 1, u.clone()),
            Transition::new(1, 0, b.clone()),
            Transition::new(1, 2, v.clone()),
            Transition::new(2, 1, d.clone()),
            Transition::new(2, 0, k.clone()),
        ],
        1000,
    )
    .unwrap();
    // EAB/EA = v/(d+k); E/EA = (b + k*EAB/EA)/u.
    let ternary = ratio(v, d + k.clone());
    let free = ratio(b + k.clone() * ternary.clone(), u);
    let expected = ratio(
        et.clone() * k * ternary.clone(),
        free + Expr::integer(1) + ternary,
    );
    assert_rational_eq(model.rate_law(et, &[0, 0, 0, 0, 1]).unwrap(), expected);
}

#[test]
fn ping_pong_law_matches_common_product_flux() {
    let [u, b, k, v, d, h, et] = ["u", "b", "k", "v", "d", "h", "Et"].map(Expr::symbol);
    let model = KingAltman::derive(
        4,
        &[
            Transition::new(0, 1, u.clone()),
            Transition::new(1, 0, b.clone()),
            Transition::new(1, 2, k.clone()),
            Transition::new(2, 3, v.clone()),
            Transition::new(3, 2, d.clone()),
            Transition::new(3, 0, h.clone()),
        ],
        1000,
    )
    .unwrap();
    // k[EA] = h[FB] = J, and the sum of all occupancies is Et.
    let one = Expr::integer(1);
    let total_per_flux = ratio(b + k.clone(), u * k.clone())
        + ratio(one.clone(), k)
        + ratio(d + h.clone(), v * h.clone())
        + ratio(one, h);
    let law = model.rate_law(et.clone(), &[0, 0, 1, 0, 0, 0]).unwrap();
    assert_rational_eq(law.clone(), ratio(et.clone(), total_per_flux));
    assert_rational_eq(
        law,
        model.rate_law(et.clone(), &[0, 0, 0, 0, 0, 1]).unwrap(),
    );
    assert!(model.rate_law(et, &[0, 0, 1, 0, 0, -1]).unwrap().is_zero());
}

#[test]
fn reducible_mechanism_retains_the_uniqueness_guard_and_self_edge_guard() {
    let k = Expr::symbol("k");
    let q = Expr::symbol("q");
    let model = KingAltman::derive(
        2,
        &[
            Transition::new(0, 1, k.clone()),
            Transition::new(0, 0, Expr::pow(q.clone(), -1).unwrap()),
        ],
        100,
    )
    .unwrap();
    assert_eq!(model.tree_weights(), &[Expr::integer(0), k.clone()]);
    let fractions = model.fractions().collect::<Vec<_>>();
    assert!(fractions[0].is_zero());
    assert_eq!(fractions[1].as_rational(), Expr::integer(1).as_rational());
    assert_eq!(fractions[1].domain_conditions().len(), 4);
    let nonnegative = symrs::RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE;
    assert!(
        fractions[1]
            .domain_conditions()
            .contains(&DomainCondition::predicate(nonnegative, [k.clone()]))
    );
    let self_rate = Expr::pow(q.clone(), -1).unwrap().without_conditions();
    assert!(
        fractions[1]
            .domain_conditions()
            .contains(&DomainCondition::predicate(nonnegative, [self_rate]))
    );
    assert!(
        fractions[1]
            .domain_conditions()
            .contains(&DomainCondition::NonZero(k))
    );
    assert!(
        fractions[1]
            .domain_conditions()
            .contains(&DomainCondition::NonZero(q))
    );
}

#[test]
fn invalid_inputs_or_exhaustion_cannot_return_a_rate_law() {
    assert!(matches!(
        KingAltman::derive(2, &[], 100),
        Err(KingAltmanError::ZeroNormalizer)
    ));
    assert!(matches!(
        KingAltman::derive(1, &[], 0),
        Err(KingAltmanError::WorkLimit { limit: 0 })
    ));
    let edge = |from, to, k| Transition::new(from, to, Expr::integer(k));
    assert!(matches!(
        KingAltman::derive(1, &[edge(0, 1, 1)], 10),
        Err(KingAltmanError::TransitionEndpoint { index: 0 })
    ));
    assert!(matches!(
        KingAltman::derive(1, &[edge(0, 0, -1)], 10),
        Err(KingAltmanError::InvalidRate { index: 0 })
    ));
    let model = KingAltman::derive(1, &[], 10).unwrap();
    assert!(matches!(
        model.rate_law(Expr::integer(-1), &[]),
        Err(KingAltmanError::InvalidTotalEnzyme)
    ));
    assert!(matches!(
        model.rate_law(Expr::integer(1), &[1]),
        Err(KingAltmanError::YieldCount {
            expected: 0,
            actual: 1
        })
    ));
}

#[test]
fn state_preserving_turnover_contributes_signed_yield_without_a_tree_edge() {
    let i = Expr::integer;
    let model = KingAltman::derive(
        1,
        &[Transition::new(0, 0, i(7)), Transition::new(0, 0, i(3))],
        10,
    )
    .unwrap();
    assert_eq!(model.tree_weights(), [i(1)]);
    assert_eq!(model.rate_law(i(5), &[2, -3]).unwrap(), i(25));
}

fn ratio(numerator: Expr, denominator: Expr) -> Expr {
    numerator * Expr::pow(denominator, -1).unwrap()
}

fn assert_rational_eq(actual: Expr, expected: Expr) {
    let difference =
        RationalFunction::from_expr_algebraic(&(actual.clone() - expected.clone())).unwrap();
    assert!(difference.is_zero(), "{actual} != {expected}");
}
