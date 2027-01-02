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
fn independent_inequations_share_the_guard_expansion_budget() {
    let fields = ["y", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8"];
    let ring = layout(&["x"], &fields, Ranking::Orderly);
    let equations = [ring.polynomial(&jet(&ring, "y", &[0])).unwrap()];
    let guards: Vec<_> = fields[1..]
        .iter()
        .map(|field| {
            let guard = Expr::add([Expr::integer(1), jet(&ring, field, &[0])]);
            ring.polynomial(&guard).unwrap()
        })
        .collect();
    let limits = DiffAlgebraLimits::default().with_max_steps(64);
    let components = decompose(&ring, &equations, &guards[..4], limits).unwrap();
    assert_eq!(components.len(), 1);
    assert_eq!(components[0].inequations().len(), 4);

    // Six factors fit a per-product cap of 64, but cost 2 + 4 + ... + 64 steps.
    for count in [6, 8] {
        assert_eq!(
            decompose(&ring, &equations, &guards[..count], limits).unwrap_err(),
            DiffAlgebraError::StepLimit(64)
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

#[test]
fn janet_fills_nonmultiplicative_gaps_in_four_dimensions() {
    let ring = layout(&["x", "y", "z", "t"], &["u", "v"], Ranking::Orderly);
    let equations = [
        ("u", [3, 0, 0, 0]),
        ("u", [0, 1, 0, 0]),
        ("v", [0, 0, 0, 1]),
    ]
    .map(|(field, orders)| ring.polynomial(&jet(&ring, field, &orders)).unwrap());
    let setup = super::rifsimp(&ring, &equations, &[], DiffAlgebraLimits::unbounded()).unwrap();
    let [component] = setup.components() else {
        panic!("unique branch")
    };
    assert_eq!(component.janet_basis().len(), 5);
    for entry in component.janet_basis() {
        if entry.leader().field() == 0 && entry.leader().orders()[1] == 1 {
            assert_eq!(entry.multiplicative(), &[false, true, true, true]);
        } else {
            assert!(entry.multiplicative().iter().all(|m| *m));
        }
        for axis in entry.non_multiplicative() {
            let mut shift = [0; 4];
            shift[axis] = 1;
            let prolongation = ring.total_derivative(entry.polynomial(), &shift).unwrap();
            let leader = ring.leader(&prolongation).unwrap().unwrap();
            assert_eq!(
                component
                    .janet_basis()
                    .iter()
                    .filter(|e| e.admissible_shift(&leader).is_some())
                    .count(),
                1
            );
            assert!(
                component
                    .chain()
                    .reduce(&prolongation, DiffAlgebraLimits::default())
                    .unwrap()
                    .is_zero()
            );
        }
    }
}

#[test]
fn thomas_separant_split_keeps_the_equilibrium_and_regular_family() {
    let ring = layout(&["x"], &["y"], Ranking::Orderly);
    let y = jet(&ring, "y", &[0]);
    let p = jet(&ring, "y", &[1]);
    let f = ring
        .polynomial(&(square(&p) - Expr::integer(4) * &y))
        .unwrap();
    let limits = DiffAlgebraLimits::default();
    let tree = super::rifsimp(&ring, std::slice::from_ref(&f), &[], limits).unwrap();
    assert_eq!(tree.components().len(), 2);
    let super::ThomasNode::Split { polynomial, .. } = &tree.nodes()[0] else {
        panic!("missing separant split")
    };
    assert_eq!(polynomial.to_expr(), p);
    for component in tree.components() {
        let singular = component
            .chain()
            .reduce(&ring.polynomial(&y).unwrap(), limits)
            .unwrap()
            .is_zero();
        let expected = if singular {
            crate::DomainCondition::predicate(
                crate::math::primitives::domain_predicates::ZERO_VALUE,
                [p.clone()],
            )
        } else {
            crate::DomainCondition::NonZero(p.clone())
        };
        assert!(component.conditions().contains(&expected));
        assert!(component.chain().reduce(&f, limits).unwrap().is_zero());
        assert_eq!(component.inequations().len(), usize::from(!singular));
    }
    let q = ring
        .polynomial(&(jet(&ring, "y", &[2]) - Expr::integer(2)))
        .unwrap();
    let gb = super::rosenfeld_groebner(&ring, &[f], &[], limits).unwrap();
    assert!(!gb.contains(&q, limits).unwrap());
    assert!(gb.contains(&q.mul(polynomial).unwrap(), limits).unwrap());
}

#[test]
fn thomas_removes_forbidden_roots_and_square_frees_open_fibres() {
    let ring = layout(&["x"], &["u", "v"], Ranking::Elimination);
    let (u, v) = (Expr::symbol("u"), Expr::symbol("v"));
    let one = Expr::integer(1);
    let eq = ring.polynomial(&(&v * (&v - &one))).unwrap();
    let guard = ring.polynomial(&v).unwrap();
    let square_guard = ring.polynomial(&square(&u)).unwrap();
    let limits = DiffAlgebraLimits::default();
    let tree = super::rifsimp(
        &ring,
        std::slice::from_ref(&eq),
        &[guard.clone(), square_guard],
        limits,
    )
    .unwrap();
    let [component] = tree.components() else {
        panic!("unique branch")
    };
    let root = ring.polynomial(&(&v - &one)).unwrap();
    assert_eq!(component.inequations(), &[ring.polynomial(&u).unwrap()]);
    assert!(component.chain().reduce(&root, limits).unwrap().is_zero());
    let gb = super::rosenfeld_groebner(&ring, &[eq], &[guard], limits).unwrap();
    assert!(
        !gb.components()[0]
            .chain()
            .reduce(&root, limits)
            .unwrap()
            .is_zero()
    );
    assert!(gb.contains(&root, limits).unwrap());
    assert!(!gb.contains(&ring.polynomial(&u).unwrap(), limits).unwrap());
}

#[test]
fn radical_membership_includes_derivatives_of_repeated_factors() {
    let ring = layout(&["x", "y", "z"], &["u", "v"], Ranking::Elimination);
    let f = ring
        .polynomial(&square(&(jet(&ring, "v", &[0, 0, 1]) - Expr::symbol("u"))))
        .unwrap();
    let consequence = ring
        .polynomial(&(jet(&ring, "v", &[1, 2, 1]) - jet(&ring, "u", &[1, 2, 0])))
        .unwrap();
    assert!(
        super::belongs_to_radical_differential_ideal(
            &ring,
            &[f],
            &consequence,
            DiffAlgebraLimits::default()
        )
        .unwrap()
    );
}

#[test]
fn three_dimensional_killing_tableau_closes_all_eighteen_hessian_slots() {
    use super::eds::{EdsLimits, PdeTableau};
    use num_rational::BigRational;
    let fields = ["u", "v", "w"];
    let ring = layout(&["x", "y", "z"], &fields, Ranking::Orderly);
    let mut equations = Vec::new();
    let first = |i: usize, j: usize| {
        let mut d = [0; 3];
        d[j] = 1;
        jet(&ring, fields[i], &d)
    };
    for i in 0..3 {
        for j in i..3 {
            equations.push(ring.polynomial(&(first(i, j) + first(j, i))).unwrap());
        }
    }
    let pde = PdeTableau::new(ring.clone(), equations).unwrap();
    let point = vec![BigRational::from_integer(0.into()); 6];
    let flag = [0, 1, 2].map(|i| {
        let mut v = point.clone();
        v[i] = BigRational::from_integer(1.into());
        v
    });
    let report = pde
        .cartan_test(&point, &flag, EdsLimits::default())
        .unwrap();
    assert_eq!(report.characters, [2, 1, 0]);
    assert_eq!(report.cartan_bound, 4);
    assert_eq!(report.prolongation_rank, 18);
    assert_eq!(report.prolongation_dimension, 0);
    assert!(!report.is_involutive());
    let limits = DiffAlgebraLimits::unbounded();
    let complete = pde.complete(limits).unwrap();
    let [component] = complete.components() else {
        panic!("one linear branch")
    };
    assert!(!component.chain().integrability_conditions().is_empty());
    for field in fields {
        for i in 0..3 {
            for j in i..3 {
                let mut d = [0; 3];
                d[i] += 1;
                d[j] += 1;
                let hessian = ring.polynomial(&jet(&ring, field, &d)).unwrap();
                assert!(
                    component
                        .chain()
                        .reduce(&hessian, limits)
                        .unwrap()
                        .is_zero()
                );
            }
        }
    }
}

#[test]
fn vanishing_janet_multiplier_does_not_discard_a_singular_pde() {
    let ring = layout(&["x", "y"], &["u"], Ranking::Orderly);
    let uy = jet(&ring, "u", &[0, 1]);
    let equations = [
        ring.polynomial(&square(&uy)).unwrap(),
        ring.polynomial(&jet(&ring, "u", &[3, 0])).unwrap(),
    ];
    let limits = DiffAlgebraLimits::default();
    let tree = super::rifsimp(&ring, &equations, &[], limits).unwrap();
    let [component] = tree.components() else {
        panic!("the singular PDE has solutions")
    };
    assert!(
        component
            .chain()
            .reduce(&ring.polynomial(&uy).unwrap(), limits)
            .unwrap()
            .is_zero()
    );
    assert!(component.inequations().is_empty());
}

#[test]
fn thomas_initial_split_is_disjoint_and_respects_user_limits() {
    let ring = layout(&["x", "y", "z"], &["u", "v"], Ranking::Elimination);
    let u = Expr::symbol("u");
    let v = Expr::symbol("v");
    let equation = ring
        .polynomial(&(&u * jet(&ring, "v", &[1, 0, 0]) - &v))
        .unwrap();
    let limits = DiffAlgebraLimits::unbounded();
    let equations = [equation];
    let tree = super::rifsimp(&ring, &equations, &[], limits).unwrap();
    let super::ThomasNode::Split {
        polynomial,
        zero,
        nonzero,
    } = &tree.nodes()[0]
    else {
        panic!("initial split")
    };
    assert_eq!(polynomial.to_expr(), u);
    let super::ThomasNode::Component(closed) = tree.nodes()[*zero] else {
        panic!("initial vanishes")
    };
    let super::ThomasNode::Component(open) = tree.nodes()[*nonzero] else {
        panic!("regular equation")
    };
    let components = tree.components();
    assert_eq!(components.len(), 2);
    assert_eq!(
        components[open].inequations(),
        std::slice::from_ref(polynomial)
    );
    assert!(
        components[closed]
            .chain()
            .reduce(&ring.polynomial(&v).unwrap(), limits)
            .unwrap()
            .is_zero()
    );
    assert!(matches!(
        super::rifsimp(&ring, &equations, &[], limits.with_max_order(0)),
        Err(DiffAlgebraError::OrderLimit { order: 1, limit: 0 })
    ));
    assert_eq!(
        super::rifsimp(&ring, &equations, &[], limits.with_max_steps(0)),
        Err(DiffAlgebraError::StepLimit(0))
    );
}

#[test]
fn commuting_partials_project_a_constraint_onto_another_field() {
    let ring = layout(&["x", "y", "z"], &["v", "u"], Ranking::Elimination);
    let eqs = [
        jet(&ring, "u", &[1, 0, 0]) - Expr::symbol("v"),
        jet(&ring, "u", &[0, 1, 0]),
        jet(&ring, "v", &[0, 0, 1]) - Expr::symbol("x"),
    ]
    .map(|p| ring.polynomial(&p).unwrap());
    let limits = DiffAlgebraLimits::default();
    let projected = ring.polynomial(&jet(&ring, "v", &[0, 1, 0])).unwrap();
    let tree = super::rifsimp(&ring, &eqs, &[], limits).unwrap();
    let [component] = tree.components() else {
        panic!("one linear branch")
    };
    assert!(
        component
            .chain()
            .integrability_conditions()
            .contains(&projected)
    );
    assert!(component.saturated_basis().contains(&projected));
    assert!(
        component
            .conditions()
            .contains(&crate::DomainCondition::predicate(
                crate::math::primitives::domain_predicates::ZERO_VALUE,
                [projected.to_expr()]
            ))
    );
    let gb = super::rosenfeld_groebner(&ring, &eqs, &[], limits).unwrap();
    assert!(gb.contains(&projected, limits).unwrap());
    assert!(
        !gb.contains(&ring.polynomial(&Expr::symbol("v")).unwrap(), limits)
            .unwrap()
    );
}

#[test]
fn thomas_guard_product_drops_a_degree_on_a_reducible_base() {
    let ring = layout(&["x"], &["u", "v"], Ranking::Orderly);
    let u = Expr::symbol("u");
    let v = Expr::symbol("v");
    let one = Expr::integer(1);
    let base = ring.polynomial(&(square(&u) - &one)).unwrap();
    let guards =
        [(&u - &one) * &v + &one, (&u + &one) * &v + &one].map(|p| ring.polynomial(&p).unwrap());
    let tree = super::rifsimp(&ring, &[base], &guards, DiffAlgebraLimits::default()).unwrap();
    let [component] = tree.components() else {
        panic!("one simple branch")
    };
    let [guard] = component.inequations() else {
        panic!("one open fibre")
    };
    // The nominal leading coefficient u²−1 is zero throughout the lower system.
    let expected = ring.polynomial(&(Expr::integer(2) * u * v + one)).unwrap();
    assert_eq!(super::polynomial::monic(expected), *guard);
}
