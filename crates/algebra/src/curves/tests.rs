use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::{Expr, Symbol};

use crate::polynomial::Polynomial;

use super::genus::{geometric_genus, projective_singularities, riemann_hurwitz_genus};
use super::projective::projective_intersection;
use super::puiseux::puiseux_branches;
use super::riemann_roch::{Divisor, RiemannRochCurve, RiemannRochLimits};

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
