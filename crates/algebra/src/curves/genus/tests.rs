use super::*;
use crate::Expr;

#[test]
fn arithmetic_genus_depends_only_on_positive_plane_degree() {
    assert_eq!(arithmetic_genus(1).unwrap(), 0);
    assert_eq!(arithmetic_genus(2).unwrap(), 0);
    assert_eq!(arithmetic_genus(4).unwrap(), 3);
    assert!(matches!(
        arithmetic_genus(0),
        Err(CurveError::InvalidInput(_))
    ));
}

#[test]
fn cusp_and_node_have_delta_one_but_different_branch_counts() {
    let [x, y, z] = axes();
    let affine_case = |curve| affine_singularities(&polynomial(curve), [&x, &y]).unwrap();
    let quad = p(&y, 2);
    let cube = p(&x, 3);
    for (curve, ordinary, branches) in [
        (quad.clone() - cube.clone(), false, 1),
        (quad.clone() - cube.clone() - p(&x, 2), true, 2),
    ] {
        let points = affine_case(curve);
        assert_eq!(points.len(), 1);
        assert_eq!(
            points[0].point().coordinates(),
            &[UniPolynomial::zero(), UniPolynomial::zero()]
        );
        assert_eq!(points[0].multiplicity(), 2);
        assert_eq!(points[0].is_ordinary(), ordinary);
        assert_eq!(points[0].geometric_branches(), branches);
        assert_eq!(points[0].delta(), 1);
    }
    let cusp = quad * v(&z) - cube;
    assert_genera(cusp.clone(), [&x, &y, &z], 0);
    assert_genera(cusp - p(&x, 2) * v(&z), [&x, &y, &z], 0);
}

#[test]
fn tacnode_requires_branch_resolution_in_a_quartic() {
    let [x, y, z] = axes();
    let curve = p(&y, 2) * p(&z, 2) - p(&x, 4) - p(&y, 4);
    let points = projective_singularities(&polynomial(curve.clone()), [&x, &y, &z]).unwrap();
    assert_eq!(points.len(), 1);
    assert!(!points[0].is_ordinary());
    assert_eq!(points[0].multiplicity(), 2);
    assert_eq!(points[0].geometric_branches(), 2);
    assert_eq!(points[0].delta(), 2);
    assert_genera(curve, [&x, &y, &z], 1);
}

#[test]
fn resolves_repeated_nonrational_tangents_with_relative_degrees() {
    let [x, y, _] = axes();
    let equation = polynomial(Expr::pow(p(&y, 2) + p(&x, 2), 2).unwrap() - p(&x, 7));
    let points = affine_singularities(&equation, [&x, &y]).unwrap();
    assert_eq!(points.len(), 1);
    assert_eq!(points[0].multiplicity(), 4);
    assert_eq!(points[0].geometric_branches(), 2);
    assert_eq!(points[0].delta(), 8);
    assert!(matches!(
        affine_singularities_with_limits(
            &equation,
            [&x, &y],
            GenusLimits::default().with_max_blowups(0)
        ),
        Err(CurveError::LimitExceeded("local curve blowups"))
    ));
}

#[test]
fn conjugate_nodes_count_twice_in_geometric_genus() {
    let [x, y, z] = axes();
    let curve = p(&y, 2) * p(&z, 2) - Expr::pow(p(&x, 2) + p(&z, 2), 2).unwrap() - p(&y, 4);
    let points = projective_singularities(&polynomial(curve.clone()), [&x, &y, &z]).unwrap();
    assert_eq!(points.len(), 1);
    assert_eq!(points[0].point().residue_degree(), 2);
    assert!(points[0].is_ordinary());
    assert_eq!(points[0].delta(), 1);
    assert_genera(curve, [&x, &y, &z], 1);
}

#[test]
fn smooth_cubic_has_exact_ramification_at_infinity() {
    let [x, y, z] = axes();
    let curve = polynomial(p(&y, 2) * v(&z) - p(&x, 3) - p(&z, 3));
    assert!(
        projective_singularities(&curve, [&x, &y, &z])
            .unwrap()
            .is_empty()
    );
    assert_eq!(geometric_genus(&curve, [&x, &y, &z]).unwrap(), 1);
    let report = riemann_hurwitz_genus(&curve, [&x, &y, &z]).unwrap();
    assert_eq!(
        report.center,
        [
            BigRational::one(),
            BigRational::one(),
            BigRational::from_integer(0.into())
        ]
    );
    assert_eq!(
        (
            report.degree,
            report.finite_ramification,
            report.infinite_ramification,
            report.genus
        ),
        (3, 4, 2, 1)
    );
}

#[test]
fn singularity_at_infinity_is_found_once_in_each_coordinate_order() {
    let [x, y, z] = axes();
    let curve = polynomial(p(&y, 2) * v(&x) - p(&z, 3));
    let points = projective_singularities(&curve, [&x, &y, &z]).unwrap();
    assert_eq!(points.len(), 1);
    assert_eq!(
        points[0].point().coordinates(),
        &[
            UniPolynomial::one(),
            UniPolynomial::zero(),
            UniPolynomial::zero()
        ]
    );
    assert_eq!((points[0].delta(), points[0].geometric_branches()), (1, 1));
    let points = projective_singularities(&curve, [&y, &x, &z]).unwrap();
    assert_eq!(points.len(), 1);
    assert_eq!(
        points[0].point().coordinates(),
        &[
            UniPolynomial::zero(),
            UniPolynomial::one(),
            UniPolynomial::zero()
        ]
    );
    assert_eq!(
        riemann_hurwitz_genus(&curve, [&x, &y, &z]).unwrap().genus,
        0
    );
}

#[test]
fn rejects_nonintegral_genus_inputs_but_classifies_reduced_curves() {
    let [x, y, z] = axes();
    let reducible = polynomial(p(&x, 2) + p(&y, 2));
    let points = projective_singularities(&reducible, [&x, &y, &z]).unwrap();
    assert_eq!(points.len(), 1);
    assert!(points[0].is_ordinary());
    assert!(matches!(
        geometric_genus(&reducible, [&x, &y, &z]),
        Err(CurveError::InvalidInput(_))
    ));
    assert!(matches!(
        riemann_hurwitz_genus(&reducible, [&x, &y, &z]),
        Err(CurveError::InvalidInput(_))
    ));
    let repeated = polynomial(p(&z, 2));
    assert!(projective_singularities(&repeated, [&x, &y, &z]).is_err());
    let line_at_infinity = v(&z);
    assert_genera(line_at_infinity, [&x, &y, &z], 0);
}

#[test]
fn ordinary_node_can_have_one_ramified_and_one_unramified_branch() {
    let [x, y, z] = axes();
    let curve = polynomial(v(&x) * v(&y) * v(&z) + p(&y, 3) - p(&x, 3));
    let report = riemann_hurwitz_genus(&curve, [&x, &y, &z]).unwrap();
    assert_eq!(report.genus, 0);
    let node = report
        .polar_points
        .iter()
        .find(|f| {
            f.point.coordinates()[..2]
                .iter()
                .all(UniPolynomial::is_zero)
        })
        .unwrap();
    assert_eq!(
        node.indices,
        vec![
            BranchRamification {
                index: 1,
                branches: 1
            },
            BranchRamification {
                index: 2,
                branches: 1
            }
        ]
    );
}

fn assert_genera(curve: Expr, axes: [&Symbol; 3], expected: usize) {
    let curve = polynomial(curve);
    assert_eq!(geometric_genus(&curve, axes).unwrap(), expected);
    assert_eq!(riemann_hurwitz_genus(&curve, axes).unwrap().genus, expected);
}

fn axes() -> [Symbol; 3] {
    [Symbol::new("x"), Symbol::new("y"), Symbol::new("z")]
}

fn v(symbol: &Symbol) -> Expr {
    Expr::from(symbol.clone())
}

fn p(symbol: &Symbol, exponent: u32) -> Expr {
    Expr::pow(v(symbol), exponent).unwrap()
}

fn polynomial(expr: Expr) -> Polynomial {
    Polynomial::from_expr(&expr).unwrap()
}
