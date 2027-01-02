use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::{Expr, Symbol};

use crate::polynomial::Polynomial;

use super::genus::{geometric_genus, projective_singularities, riemann_hurwitz_genus};
use super::projective::projective_intersection;
use super::puiseux::puiseux_branches;
use super::riemann_roch::{Divisor, RiemannRochCurve, RiemannRochLimits};

#[test]
fn curve_kernels_preserve_cancellation_reasons() {
    use super::{
        CurveError,
        periods::{PeriodLimits, hyperelliptic_periods},
    };
    use crate::univariate::UniPolynomial;
    use std::time::Duration;
    use symrs_core::{CancellationToken, Cancelled, with_cancellation, with_timeout};

    let token = CancellationToken::new();
    token.cancel();
    let [x, y] = ["x", "y"].map(Symbol::new);
    let equation = Polynomial::from_expr(&Expr::symbol(&y)).unwrap();
    let zero = BigRational::zero();
    let result = with_cancellation(&token, || {
        puiseux_branches(&equation, &x, &y, [&zero, &zero], 8)
    });
    assert_eq!(
        result.unwrap_err(),
        CurveError::Cancelled(Cancelled::requested())
    );
    let cubic = UniPolynomial::from_coefficients([
        zero.clone(),
        -BigRational::one(),
        zero,
        BigRational::one(),
    ]);
    let timeout = with_timeout(Duration::ZERO, || {
        hyperelliptic_periods(&cubic, PeriodLimits::unbounded())
    });
    assert_eq!(
        timeout.unwrap_err(),
        CurveError::Cancelled(Cancelled::timeout())
    );
}

#[test]
fn normalization_of_a_nodal_cubic_agrees_across_algorithms() {
    let coordinates = ["x", "y", "z"].map(Symbol::new);
    let axes = coordinates.each_ref();
    let [x, y, z] = axes.map(Expr::symbol);
    let quadratic = &y * &y - &x * &x;
    let cubic = &x * &x * &x;
    let affine = Polynomial::from_expr(&(quadratic.clone() - cubic.clone())).unwrap();
    let projective = Polynomial::from_expr(&(quadratic * z - cubic)).unwrap();
    let line = Polynomial::from_expr(&y).unwrap();
    let origin = BigRational::zero();

    let singularities = projective_singularities(&projective, axes).unwrap();
    assert_eq!(singularities.len(), 1);
    let node = &singularities[0];
    assert!(node.is_ordinary());
    assert_eq!(node.delta(), 1);
    let branches = puiseux_branches(&affine, axes[0], axes[1], [&origin, &origin], 8).unwrap();
    assert_eq!(node.geometric_branches(), branches.len());
    assert_eq!(branches.len(), 2);
    assert!(
        branches
            .iter()
            .all(|branch| branch.ramification_index() == 1)
    );
    let mut slopes = branches
        .iter()
        .map(|branch| {
            let (order, coefficient) = branch.y_terms().next().unwrap();
            assert_eq!(order, 1);
            coefficient.as_rational().unwrap()
        })
        .collect::<Vec<_>>();
    slopes.sort();
    assert_eq!(slopes, [-BigRational::one(), BigRational::one()]);

    let intersection = projective_intersection([&projective, &line], &coordinates).unwrap();
    assert_eq!(intersection.bezout_number(), &3.into());
    let mut lengths = intersection
        .points()
        .iter()
        .map(|point| point.multiplicity().clone())
        .collect::<Vec<_>>();
    lengths.sort();
    assert_eq!(lengths, [1.into(), 2.into()]);

    let genus = geometric_genus(&projective, axes).unwrap();
    assert_eq!(genus, 0);
    assert_eq!(
        riemann_hurwitz_genus(&projective, axes).unwrap().genus,
        genus
    );
    let curve =
        RiemannRochCurve::plane(&affine, axes[0], axes[1], RiemannRochLimits::default()).unwrap();
    assert_eq!(curve.genus(), genus);
    let places: Vec<_> = curve
        .finite_places(&origin)
        .unwrap()
        .into_iter()
        .filter(|place| place.node_y().is_some())
        .collect();
    assert_eq!(places.len(), 2);
    assert_ne!(places[0], places[1]);
    let divisor = Divisor::from_terms([(places[0].clone(), 1)]).unwrap();
    let sections = curve.riemann_roch(&divisor).unwrap();
    assert_eq!(sections.len(), 2);
    assert!(
        sections
            .iter()
            .any(|section| { curve.valuation(section, &places[0]).unwrap() == Some(-1) })
    );
    assert!(
        sections
            .iter()
            .all(|section| { curve.valuation(section, &places[1]).unwrap().unwrap() >= 0 })
    );
    assert!(curve.holomorphic_differentials().unwrap().is_empty());
}

#[test]
fn indexed_root_from_a_puiseux_jet_is_a_groebner_coefficient() {
    use super::PlaneCurve;
    use crate::ideal::{groebner_basis_exprs_with_limits, normal_form_expr_with_limits};
    use crate::{GroebnerLimits, MonomialOrder};

    let axes = ["x", "y"].map(Symbol::new);
    let [x, y] = axes.each_ref().map(Expr::symbol);
    let query = &y * &y - 2;
    let curve = PlaneCurve::from_expr(
        &(&query * &query - Expr::integer(3) * &x * &x),
        axes.clone(),
    )
    .unwrap();
    let center = Expr::apply("sqrt", [Expr::integer(2)]);
    let jets = curve
        .puiseux_branches([&Expr::integer(0), &center], 1, Default::default())
        .unwrap();
    let (power, coefficient) = jets[0].y_terms().next().unwrap();
    assert_eq!(power, 0);
    let vars = &axes[1..];
    let order = MonomialOrder::Grevlex;
    let limits = GroebnerLimits::default();
    let basis = groebner_basis_exprs_with_limits(&[y - coefficient.to_expr()], vars, order, limits)
        .unwrap();
    assert_eq!(basis.len(), 1);
    assert!(
        normal_form_expr_with_limits(&basis, vars, &query, order, limits)
            .unwrap()
            .is_zero()
    );
}

#[test]
fn plane_curve_retains_selected_embedding_for_the_center_and_the_singular_locus() {
    use super::{CurveError, PlaneCurve, puiseux::PuiseuxLimits};
    let axes = ["_alpha0", "_alpha1"].map(Symbol::new);
    let [x, y] = axes.each_ref().map(Expr::symbol);
    let a = Expr::apply("sqrt", [Expr::integer(2)]);
    let z = &x - &a;
    let equation = &z * &z - &y * &y;
    let curve = PlaneCurve::from_expr(&equation, axes).unwrap();
    assert_eq!(curve.to_expr(), equation);
    let singularities = curve.singularities().unwrap();
    assert_eq!(singularities.len(), 1);
    let node = &singularities[0];
    assert!(node.is_ordinary());
    assert_eq!(
        (node.multiplicity(), node.delta(), node.geometric_branches()),
        (2, 1, 2)
    );
    assert_eq!(node.point().residue_degree(), 1);
    let t = Symbol::new("t");
    let (modulus, coordinates) = node.point().residue_representation(&t);
    assert_eq!(coordinates, [a.clone(), Expr::integer(0)]);
    assert_eq!(modulus, Expr::symbol(&t) - &a);
    let zero = Expr::integer(0);
    let limits = PuiseuxLimits::default();
    let branches = curve.puiseux_branches([&a, &zero], 3, limits).unwrap();
    assert_eq!(branches.len(), 2);
    let mut slopes = Vec::new();
    for b in branches {
        assert_eq!(b.x_terms().next().unwrap().1.to_expr(), a);
        let [(1, slope)] = b.y_terms().collect::<Vec<_>>()[..] else {
            panic!("expected a straight line")
        };
        slopes.push(slope.as_rational().unwrap());
    }
    slopes.sort();
    assert_eq!(slopes, [-BigRational::one(), BigRational::one()]);
    assert!(matches!(
        curve.puiseux_branches([&(-a), &zero], 3, limits),
        Err(CurveError::InvalidInput(_))
    ));
}

#[test]
fn plane_curve_smooth_algebraic_conic_uses_the_geometric_degree() {
    use super::{CurveError, PlaneCurve, puiseux::PuiseuxLimits};
    let axes = ["x", "y"].map(Symbol::new);
    let [x, y] = axes.each_ref().map(Expr::symbol);
    let a = Expr::apply("sqrt", [Expr::integer(2)]);
    let equation = &y * &y - &x * &x - &a;
    let curve = PlaneCurve::from_expr(&equation, axes).unwrap();
    assert!(curve.singularities().unwrap().is_empty());
    let half = Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()));
    let u = (Expr::integer(1) - &a) * &half;
    let v = (Expr::integer(1) + &a) * &half;
    let limits = PuiseuxLimits::default().with_max_degree(2);
    for order in [2, 8, 16] {
        let branches = curve.puiseux_branches([&u, &v], order, limits).unwrap();
        assert_eq!(branches.len(), 1);
        assert_eq!(branches[0].ramification_index(), 1);
        assert_eq!(branches[0].y_terms().last().unwrap().0, order);
    }
    assert!(matches!(
        curve.puiseux_branches([&u, &v], 3, limits.with_max_degree(1)),
        Err(CurveError::LimitExceeded(_))
    ));
}

#[test]
fn plane_curve_reduces_multiplicities_over_the_coefficient_field() {
    use super::PlaneCurve;
    let axes = ["x", "y"].map(Symbol::new);
    let [x, y] = axes.each_ref().map(Expr::symbol);
    let a = Expr::apply("sqrt", [Expr::integer(2)]);
    let line = &y - &a * &x;
    let repeated = &line * &line * &x * &x;
    let curve = PlaneCurve::from_expr(&repeated, axes).unwrap();
    let zero = Expr::integer(0);
    let branches = curve
        .puiseux_branches([&zero, &zero], 5, Default::default())
        .unwrap();
    assert_eq!(branches.len(), 2);
    let line = branches
        .iter()
        .find(|b| b.ramification_index() == 1)
        .unwrap();
    assert_eq!(line.y_terms().next().unwrap().1.to_expr(), a);
    assert!(branches.iter().any(|b| b.ramification_index() == 0));
}

#[test]
fn plane_curve_keeps_relative_conjugates_and_rejects_nonpolynomial_inputs() {
    use super::{CurveError, PlaneCurve};
    let axes = ["x", "y"].map(Symbol::new);
    let [x, y] = axes.each_ref().map(Expr::symbol);
    let a = Expr::apply("sqrt", [Expr::integer(2)]);
    let q = &x * &x - &a;
    let curve = PlaneCurve::from_expr(&(&y * &y - &q * &q), axes.clone()).unwrap();
    let points = curve.singularities().unwrap();
    assert_eq!(points.len(), 1);
    assert_eq!(points[0].point().residue_degree(), 2);
    let (modulus, coordinates) = points[0].point().residue_representation(&axes[0]);
    assert_eq!(modulus, q);
    assert_eq!(coordinates, [x.clone(), Expr::integer(0)]);
    for input in [
        &x + Expr::symbol("u"),
        Expr::apply("sin", [x.clone()]) + &a,
        Expr::pow(&x + &a, -1).unwrap(),
        a,
    ] {
        assert!(matches!(
            PlaneCurve::from_expr(&input, axes.clone()),
            Err(CurveError::InvalidInput(_))
        ));
    }
}

#[test]
fn plane_curve_characteristic_extension_fixes_the_embedded_radical() {
    use super::PlaneCurve;
    use crate::ideal::commutative::AlgebraicCoefficients;
    let axes = ["x", "y"].map(Symbol::new);
    let [x, y] = axes.each_ref().map(Expr::symbol);
    let a = Expr::apply("sqrt", [Expr::integer(2)]);
    let field = AlgebraicCoefficients::discover([&a], &axes).unwrap();
    let curve = PlaneCurve::from_expr(&(&y * &y - &a * &x * &x), axes).unwrap();
    let zero = Expr::integer(0);
    let branches = curve
        .puiseux_branches([&zero, &zero], 2, Default::default())
        .unwrap();
    assert_eq!(branches.len(), 2);
    let mut slopes = std::collections::BTreeSet::new();
    for branch in branches {
        let [(1, slope)] = branch.y_terms().collect::<Vec<_>>()[..] else {
            panic!("expected a straight line")
        };
        assert_eq!(slope.field().degree(), 4);
        assert!(field.matches_generator(&slope.pow(2).unwrap()).unwrap());
        slopes.insert(slope.to_expr());
    }
    assert_eq!(slopes.len(), 2);
}

#[test]
fn plane_curve_centers_can_extend_the_equation_field() {
    use super::PlaneCurve;
    let axes = ["x", "y"].map(Symbol::new);
    let [x, y] = axes.each_ref().map(Expr::symbol);
    let a = Expr::apply("sqrt", [Expr::integer(2)]);
    let b = Expr::apply("sqrt", [Expr::integer(3)]);
    let equation = &y - &a * &x;
    let curve = PlaneCurve::from_expr(&equation, axes).unwrap();
    let branches = curve
        .puiseux_branches([&b, &(&a * &b)], 3, Default::default())
        .unwrap();
    assert_eq!(branches.len(), 1);
    let branch = &branches[0];
    let x = branch.x_terms().next().unwrap().1;
    let [(0, y), (1, slope)] = branch.y_terms().collect::<Vec<_>>()[..] else {
        panic!("expected an affine line")
    };
    assert_eq!(x.field().degree(), 4);
    assert_eq!(&x.mul(slope).unwrap(), y);
    assert_eq!(x.pow(2).unwrap().to_expr(), Expr::integer(3));
    assert_eq!(slope.pow(2).unwrap().to_expr(), Expr::integer(2));
}
