use std::collections::BTreeSet;

use super::*;
use crate::polynomial::Monomial;

#[test]
fn polygon_uses_exact_translated_support_and_rational_slopes() {
    // (2y - 3)^2 - (3x + 1)^3
    let f = polynomial(&[
        (0, 2, 4),
        (0, 1, -12),
        (0, 0, 8),
        (1, 0, -9),
        (2, 0, -27),
        (3, 0, -27),
    ]);
    let [x, y] = axes();
    let x0 = BigRational::new((-1).into(), 3.into());
    let y0 = BigRational::new(3.into(), 2.into());
    let polygon = newton_polygon(&f, &x, &y, [&x0, &y0]).unwrap();
    assert_eq!(polygon.vertices(), &[(3, 0), (0, 2)]);
    let edge = polygon.edges().next().unwrap();
    assert_eq!(edge.endpoints(), [(3, 0), (0, 2)]);
    assert_eq!(edge.slope(), BigRational::new((-3).into(), 2.into()));
    let off_curve = newton_polygon(&f, &x, &y, [&q(0), &q(0)]).unwrap();
    assert_eq!(off_curve.vertices(), &[(0, 0)]);
    assert_eq!(off_curve.edges().len(), 0);

    let branches = puiseux_branches(&f, &x, &y, [&x0, &y0], 4).unwrap();
    assert_eq!(branches.len(), 1);
    let branch = &branches[0];
    assert_eq!(rational_terms(branch.x_terms()), [(0, x0), (2, q(1))]);
    assert_eq!(branch.y_terms().next().unwrap().1.as_rational(), Some(y0));
    assert!(substitute(&f, branch).is_zero());
}

#[test]
fn polygon_drops_dominated_and_collinear_support() {
    let f = polynomial(&[
        (6, 0, 1),
        (3, 1, 1),
        (2, 2, 1),
        (3, 3, 1),
        (1, 3, 1),
        (0, 4, 1),
    ]);
    let [x, y] = axes();
    let polygon = newton_polygon(&f, &x, &y, [&q(0), &q(0)]).unwrap();
    assert_eq!(polygon.vertices(), &[(6, 0), (3, 1), (0, 4)]);
    assert_eq!(
        polygon.edges().map(|edge| edge.slope()).collect::<Vec<_>>(),
        [q(-3), q(-1)]
    );
}

#[test]
fn cusp_and_ramphoid_have_one_primitive_branch() {
    let cases = [
        (polynomial(&[(0, 2, 1), (3, 0, -1)]), vec![(3, q(1))]),
        (
            polynomial(&[(0, 2, 1), (2, 1, -2), (4, 0, 1), (5, 0, -1)]),
            vec![(4, q(1)), (5, q(1))],
        ),
    ];
    for (f, y_expected) in cases {
        let branches = at_origin(&f, 6);
        let [branch] = branches.as_slice() else {
            panic!("expected one branch");
        };
        assert_eq!(branch.ramification_index(), 2);
        assert_eq!(branch.order(), 6);
        assert_eq!(rational_terms(branch.x_terms()), [(2, q(1))]);
        assert_eq!(rational_terms(branch.y_terms()), y_expected);
        assert!(substitute(&f, branch).is_zero());
    }
}

#[test]
fn successive_ramification_indices_multiply() {
    // (y² - x³)² - x⁷y; two Newton steps each introduce a square root of the parameter.
    let f = polynomial(&[(0, 4, 1), (3, 2, -2), (6, 0, 1), (7, 1, -1)]);
    let branches = at_origin(&f, 12);
    let [branch] = branches.as_slice() else {
        panic!("expected one branch");
    };
    assert_eq!(branch.ramification_index(), 4);
    assert_eq!(rational_terms(branch.x_terms()), [(4, q(1))]);
    let y = rational_terms(branch.y_terms());
    assert_eq!(y.iter().map(|(n, _)| *n).collect::<Vec<_>>(), [6, 11]);
    assert_eq!(y[0].1.pow(2), q(1));
    assert_eq!(y[1].1.pow(2), q(1) / q(4));
    let residual = substitute(&f, branch);
    assert!((0..=34).all(|n| residual.coefficient(n).is_zero()));
}

#[test]
fn node_lifts_both_nonpolynomial_series_with_exact_residual_order() {
    let f = polynomial(&[(0, 2, 1), (2, 0, -1), (3, 0, -1)]);
    let branches = at_origin(&f, 6);
    assert_eq!(branches.len(), 2);
    let mut leading = BTreeSet::new();
    for branch in &branches {
        assert_eq!(branch.ramification_index(), 1);
        assert_eq!(rational_terms(branch.x_terms()), [(1, q(1))]);
        let y = rational_terms(branch.y_terms());
        leading.insert(y[0].1.clone());
        assert_eq!(y[1], (2, &y[0].1 / q(2)));
        assert_eq!(y[2], (3, -&y[0].1 / q(8)));
        let residual = substitute(&f, branch);
        assert!(!residual.is_zero());
        assert!((0..=7).all(|n| residual.coefficient(n).is_zero()));
        assert!(!residual.coefficient(8).is_zero());
    }
    assert_eq!(leading, [q(-1), q(1)].into());
}

#[test]
fn tacnode_separates_after_its_common_tangent_even_at_order_zero() {
    // (y-x)^2 - x^4
    let f = polynomial(&[(0, 2, 1), (1, 1, -2), (2, 0, 1), (4, 0, -1)]);
    let short = at_origin(&f, 0);
    assert_eq!(short.len(), 2);
    assert!(
        short
            .iter()
            .all(|branch| branch.y_terms().len() == 0 && branch.ramification_index() == 1)
    );
    let long = at_origin(&f, 4);
    let mut second = BTreeSet::new();
    for branch in &long {
        let y = rational_terms(branch.y_terms());
        assert_eq!(y[0], (1, q(1)));
        second.insert(y[1].1.clone());
        assert!(substitute(&f, branch).is_zero());
    }
    assert_eq!(second, [q(-1), q(1)].into());
}

#[test]
fn nonreal_branches_and_monic_projection_over_a_larger_field() {
    let f = polynomial(&[(0, 4, 1), (2, 0, -2)]);
    // Four Puiseux sheets but only two geometric branches.
    let branches = at_origin(&f, 1);
    assert_eq!(branches.len(), 2);
    let mut fields = BTreeSet::new();
    for branch in &branches {
        assert_eq!(branch.ramification_index(), 2);
        // Exact x projection survives even when e exceeds the y precision.
        assert_eq!(rational_terms(branch.x_terms()), [(2, q(1))]);
        let [(n, y)] = branch.y_terms().collect::<Vec<_>>().try_into().unwrap();
        assert_eq!(n, 1);
        assert_eq!(y.pow(4).unwrap().as_rational(), Some(q(2)));
        fields.insert(y.to_expr().to_string());
        assert!(substitute(&f, branch).is_zero());
    }
    assert_eq!(fields.len(), 2);
    assert!(fields.iter().any(|label| label.contains("ComplexRoot")));
}

#[test]
fn successive_irreducible_characteristics_build_a_primitive_residue_field() {
    // (y^2 - 2x^2)^2 - 3x^6
    let f = polynomial(&[(0, 4, 1), (2, 2, -4), (4, 0, 4), (6, 0, -3)]);
    let branches = at_origin(&f, 2);
    assert_eq!(branches.len(), 4);
    let mut embeddings = BTreeSet::new();
    for branch in &branches {
        assert_eq!(branch.ramification_index(), 1);
        assert_eq!(branch.field.degree(), 4);
        let mut y = branch.y_terms();
        let (1, a) = y.next().unwrap() else {
            panic!("expected t term");
        };
        let (2, b) = y.next().unwrap() else {
            panic!("expected t^2 term");
        };
        assert_eq!(a.pow(2).unwrap().as_rational(), Some(q(2)));
        assert_eq!(b.pow(2).unwrap().as_rational(), Some(q(3) / q(8)));
        embeddings.insert(branch.field.generator_expr().to_string());
        let residual = substitute(&f, branch);
        assert!((0..=6).all(|n| residual.coefficient(n).is_zero()));
    }
    assert_eq!(embeddings.len(), 4);
}

#[test]
fn repeated_axes_and_their_intersection_are_reduced_exactly() {
    let x = polynomial(&[(1, 0, 1)]);
    let y = polynomial(&[(0, 1, 1)]);
    let line = &y - &x;
    let square = |f: &Polynomial| f.mul(f).unwrap();
    let f = square(&x)
        .mul(&square(&y))
        .unwrap()
        .mul(&square(&line))
        .unwrap();
    let branches = at_origin(&f, 4);
    assert_eq!(branches.len(), 3);
    let vertical = branches
        .iter()
        .find(|branch| branch.ramification_index() == 0)
        .unwrap();
    assert_eq!(vertical.x_terms().len(), 0);
    assert_eq!(rational_terms(vertical.y_terms()), [(1, q(1))]);
    assert_eq!(
        branches
            .iter()
            .filter(|branch| branch.y_terms().len() == 0)
            .count(),
        1
    );
    assert!(
        branches
            .iter()
            .all(|branch| substitute(&f, branch).is_zero())
    );
}

#[test]
fn invalid_inputs_and_resource_limits_do_not_return_partial_branches() {
    let f = polynomial(&[(0, 2, 1), (3, 0, -1)]);
    let [x, y] = axes();
    let point = [&q(0), &q(0)];
    let limits = PuiseuxLimits::default().with_max_nodes(1);
    assert!(matches!(
        puiseux_branches_with_limits(&f, &x, &y, point, 4, limits),
        Err(CurveError::LimitExceeded(_))
    ));
    assert!(matches!(
        puiseux_branches(&f, &x, &x, point, 4),
        Err(CurveError::InvalidInput(_))
    ));
    assert!(matches!(
        puiseux_branches(&f, &x, &y, [&q(0), &q(1)], 4),
        Err(CurveError::InvalidInput(_))
    ));
}

fn at_origin(f: &Polynomial, order: u32) -> Vec<PuiseuxBranch> {
    let [x, y] = axes();
    puiseux_branches(f, &x, &y, [&q(0), &q(0)], order).unwrap()
}

fn substitute(f: &Polynomial, branch: &PuiseuxBranch) -> ExtPoly {
    let field = &branch.field;
    let series = |terms: Vec<(u32, &AlgExtElem)>| {
        terms.into_iter().fold(ExtPoly::zero(field), |sum, (n, c)| {
            let mut dense = vec![field.zero(); n as usize];
            dense.push(c.clone());
            sum.add(&ExtPoly::new(field, dense).unwrap()).unwrap()
        })
    };
    let x = series(branch.x_terms().collect());
    let y = series(branch.y_terms().collect());
    f.terms().fold(ExtPoly::zero(field), |sum, (powers, c)| {
        let xy = x
            .pow(powers[0])
            .unwrap()
            .mul(&y.pow(powers[1]).unwrap())
            .unwrap();
        sum.add(&xy.scale(&field.from_rational(c.clone())).unwrap())
            .unwrap()
    })
}

fn rational_terms<'a>(
    terms: impl Iterator<Item = (u32, &'a AlgExtElem)>,
) -> Vec<(u32, BigRational)> {
    terms.map(|(n, c)| (n, c.as_rational().unwrap())).collect()
}

fn polynomial(terms: &[(u32, u32, i64)]) -> Polynomial {
    Polynomial {
        variables: axes().into(),
        terms: terms
            .iter()
            .map(|&(i, j, c)| (Monomial(Box::new([i, j])), q(c)))
            .collect(),
    }
}

fn axes() -> [Symbol; 2] {
    [Symbol::new("x"), Symbol::new("y")]
}

fn q(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}
