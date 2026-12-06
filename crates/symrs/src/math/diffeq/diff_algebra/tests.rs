use crate::{Expr, Symbol};

use super::{
    DiffAlgebraError, DiffAlgebraLimits, DifferentialRing, Ranking, characteristic_set, d_prem,
    decompose,
};

fn layout(axes: &[&str], fields: &[&str], ranking: Ranking) -> DifferentialRing {
    let symbols = |names: &[&str]| names.iter().map(Symbol::new).collect();
    DifferentialRing::new(symbols(axes), symbols(fields), ranking).unwrap()
}

fn jet(ring: &DifferentialRing, field: &str, orders: &[usize]) -> Expr {
    ring.coordinate(&Symbol::new(field), orders).unwrap()
}

fn square(expr: &Expr) -> Expr {
    Expr::pow(expr.clone(), 2).unwrap()
}

#[test]
fn rankings_and_mixed_total_derivatives_are_exact() {
    let ring = layout(&["x", "t"], &["u", "v"], Ranking::Orderly);
    let elimination = layout(&["x", "t"], &["u", "v"], Ranking::Elimination);
    let u_x = jet(&ring, "u", &[1, 0]);
    let v = jet(&ring, "v", &[0, 0]);
    let x = Expr::symbol("x");
    let expression = ring.polynomial(&(&x * &v + &u_x)).unwrap();
    let a = ring.leader(&expression).unwrap().unwrap();
    let b = elimination.leader(&expression).unwrap().unwrap();
    assert_eq!((a.field(), a.orders()), (0, &[1, 0][..]));
    assert_eq!((b.field(), b.orders()), (1, &[0, 0][..]));
    assert_eq!(
        elimination.initial(&expression).unwrap().unwrap(),
        ring.polynomial(&x).unwrap()
    );
    let mixed = ring.total_derivative(&expression, &[1, 1]).unwrap();
    let reversed = ring
        .total_derivative(
            &ring.total_derivative(&expression, &[0, 1]).unwrap(),
            &[1, 0],
        )
        .unwrap();
    let expected =
        jet(&ring, "v", &[0, 1]) + x * jet(&ring, "v", &[1, 1]) + jet(&ring, "u", &[2, 1]);
    assert_eq!(mixed, reversed);
    assert_eq!(mixed, ring.polynomial(&expected).unwrap());
    assert!(ring.polynomial(&Expr::symbol("u__jet_01_0")).is_err());
    assert!(ring.polynomial(&Expr::symbol("z")).is_err());
}

#[test]
fn differential_pseudo_remainder_uses_the_prolonged_separant() {
    let ring = layout(&["x"], &["u"], Ranking::Orderly);
    let (u, p, q) = (
        jet(&ring, "u", &[0]),
        jet(&ring, "u", &[1]),
        jet(&ring, "u", &[2]),
    );
    let poly = |expr| ring.polynomial(&expr).unwrap();
    let f = poly(square(&p) - u);
    let two_p = poly(Expr::integer(2) * &p);
    assert_eq!(ring.separant(&f).unwrap().unwrap(), two_p);
    let limits = DiffAlgebraLimits::default();
    assert_eq!(
        d_prem(&ring, &poly(q.clone()), &f, limits).unwrap(),
        poly(p)
    );
    assert!(
        d_prem(
            &ring,
            &poly(Expr::integer(2) * &q - Expr::integer(1)),
            &f,
            limits
        )
        .unwrap()
        .is_zero()
    );
    assert!(matches!(
        d_prem(&ring, &poly(q), &f, limits.with_max_order(1)),
        Err(DiffAlgebraError::OrderLimit { .. })
    ));
    assert_eq!(
        characteristic_set(&ring, &[f], limits.with_max_steps(0)),
        Err(DiffAlgebraError::StepLimit(0))
    );
}

#[test]
fn pseudo_remainder_keeps_the_full_initial_power_when_degrees_jump() {
    let ring = layout(&["x"], &["u"], Ranking::Orderly);
    let poly = |expression| ring.polynomial(&expression).unwrap();
    let p = jet(&ring, "u", &[1]);
    let x = Expr::symbol("x");
    let dividend = poly(Expr::pow(p.clone(), 5).unwrap());
    let divisor = poly(&x * square(&p) + Expr::integer(1));
    let expected = poly(square(&x) * p);
    assert_eq!(
        d_prem(&ring, &dividend, &divisor, DiffAlgebraLimits::default()).unwrap(),
        expected
    );
}

#[test]
fn clairaut_retains_both_the_line_family_and_singular_envelope() {
    let ring = layout(&["x"], &["y"], Ranking::Orderly);
    let poly = |expression| ring.polynomial(&expression).unwrap();
    let (y, p, q) = (
        jet(&ring, "y", &[0]),
        jet(&ring, "y", &[1]),
        jet(&ring, "y", &[2]),
    );
    let x = Expr::symbol("x");
    let clairaut = poly(&y - &x * &p - square(&p));
    let envelope = poly(Expr::integer(4) * y + square(&x));
    let slope = poly(Expr::integer(2) * p + x);
    let q = poly(q);
    let limits = DiffAlgebraLimits::default();
    let components = decompose(&ring, std::slice::from_ref(&clairaut), &[], limits).unwrap();
    assert_eq!(components.len(), 2);
    let regular = components
        .iter()
        .find(|c| !c.inequations().is_empty())
        .unwrap();
    let singular = components
        .iter()
        .find(|c| c.inequations().is_empty())
        .unwrap();
    assert_eq!(
        regular.inequations(),
        regular.chain().non_degeneracy_conditions()
    );
    assert!(regular.chain().reduce(&q, limits).unwrap().is_zero());
    assert!(!regular.chain().reduce(&slope, limits).unwrap().is_zero());
    for p in [&clairaut, &envelope, &slope] {
        assert!(singular.chain().reduce(p, limits).unwrap().is_zero());
    }
    assert_eq!(
        decompose(&ring, &[clairaut], &[q], limits).unwrap(),
        vec![singular.clone()]
    );
}

#[test]
fn initial_split_preserves_equations_lost_by_pseudo_division() {
    let ring = layout(&["x"], &["u", "v"], Ranking::Elimination);
    let poly = |expression| ring.polynomial(&expression).unwrap();
    let u = jet(&ring, "u", &[0]);
    let v = jet(&ring, "v", &[0]);
    let f = poly(&u * jet(&ring, "v", &[1]) - &v);
    let limits = DiffAlgebraLimits::default();
    let components = decompose(&ring, &[f], &[], limits).unwrap();
    assert_eq!(components.len(), 2);
    let singular = components
        .iter()
        .find(|c| c.inequations().is_empty())
        .unwrap();
    for field in [u, v] {
        assert!(
            singular
                .chain()
                .reduce(&poly(field), limits)
                .unwrap()
                .is_zero()
        );
    }
}

#[test]
fn algebraic_consistency_prunes_the_empty_open_separant_locus() {
    let ring = layout(&["x"], &["u"], Ranking::Orderly);
    let p = jet(&ring, "u", &[1]);
    let equation = ring.polynomial(&square(&p)).unwrap();
    let inequation = ring.polynomial(&p).unwrap();
    let limits = DiffAlgebraLimits::default();
    assert!(
        decompose(
            &ring,
            std::slice::from_ref(&equation),
            std::slice::from_ref(&inequation),
            limits
        )
        .unwrap()
        .is_empty()
    );
    let components = decompose(&ring, &[equation], &[], limits).unwrap();
    assert_eq!(components.len(), 1);
    assert!(
        components[0]
            .chain()
            .reduce(&inequation, limits)
            .unwrap()
            .is_zero()
    );
}

#[test]
fn cross_differentiation_distinguishes_compatible_inconsistent_and_singular_pdes() {
    let ring = layout(&["x", "y"], &["u"], Ranking::Orderly);
    let poly = |expression| ring.polynomial(&expression).unwrap();
    let (u, p, q) = (
        jet(&ring, "u", &[0, 0]),
        jet(&ring, "u", &[1, 0]),
        jet(&ring, "u", &[0, 1]),
    );
    let (x, y) = (Expr::symbol("x"), Expr::symbol("y"));
    let limits = DiffAlgebraLimits::default();
    let compatible = [poly(&p - x * &u), poly(&q - &y * &u)];
    let components = decompose(&ring, &compatible, &[], limits).unwrap();
    assert_eq!(components.len(), 1);
    assert_eq!(components[0].chain().equations().count(), 2);
    let incompatible = [poly(&p - y), poly(q.clone())];
    assert!(
        characteristic_set(&ring, &incompatible, limits)
            .unwrap()
            .is_unit()
    );
    assert!(
        decompose(&ring, &incompatible, &[], limits)
            .unwrap()
            .is_empty()
    );
    let incompatible_nonlinear = [poly(square(&p) - &q), poly(&q - Expr::symbol("y"))];
    assert!(
        characteristic_set(&ring, &incompatible_nonlinear, limits)
            .unwrap()
            .is_unit()
    );
    let nonlinear = [poly(p - square(&u)), poly(q - &u)];
    let components = decompose(&ring, &nonlinear, &[], limits).unwrap();
    assert_eq!(components.len(), 1);
    assert!(
        components[0]
            .chain()
            .reduce(&poly(u), limits)
            .unwrap()
            .is_zero()
    );
}
