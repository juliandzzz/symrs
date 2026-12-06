use super::*;
use crate::parse_expr;
use symrs_algebra::ball::RealBall;

#[test]
fn conic_intersection_encloses_all_four_exact_roots() {
    let vars = [Symbol::new("y"), Symbol::new("x")];
    let equations = polys(["x^2+y^2-5", "x^2-y^2-3"]);
    let limits = HomotopyLimits::default();
    let system = OrderedSystem::new(&equations, &vars).unwrap();
    assert_eq!(mixed_volume(&system.supports, limits).unwrap(), 4.into());
    let roots = polyhedral_homotopy(&equations, &vars, limits).unwrap();
    assert_disjoint(&roots, 4);
    for y in [-1, 1] {
        for x in [-2, 2] {
            assert!(roots.iter().any(|root| {
                root.coordinates()[0].contains(&q(y), &q(0))
                    && root.coordinates()[1].contains(&q(x), &q(0))
            }));
        }
    }
}

#[test]
fn cyclic_three_encloses_permutations_of_cube_roots_of_unity() {
    let equations = polys(["x+y+z", "x*y+y*z+z*x", "x*y*z-1"]);
    let variables = ["x", "y", "z"].map(Symbol::new);
    let limits = HomotopyLimits::default();
    let system = OrderedSystem::new(&equations, &variables).unwrap();
    assert_eq!(mixed_volume(&system.supports, limits).unwrap(), 6.into());
    let roots = polyhedral_homotopy(&equations, &variables, limits).unwrap();
    assert_disjoint(&roots, 6);

    let p = BinaryPrecision::new(192).unwrap();
    let two = RealBall::from_rational(&q(2), p);
    let half_sqrt_three = RealBall::from_rational(&q(3), p)
        .sqrt()
        .unwrap()
        .div(&two)
        .unwrap();
    let half = RealBall::from_rational(&BigRational::new((-1).into(), 2.into()), p);
    let omega = ComplexBall::new(half, half_sqrt_three);
    let known = [ComplexBall::one(p), omega.clone(), omega.conjugate()];
    for a in 0..3 {
        for b in (0..3).filter(|&b| b != a) {
            let c = 3 - a - b;
            assert!(roots.iter().any(|root| {
                root.coordinates()
                    .iter()
                    .zip([a, b, c])
                    .all(|(ball, k)| ball.encloses(&known[k]))
            }));
        }
    }
}

#[test]
fn sparse_eighth_degree_equations_have_four_torus_roots() {
    let variables = ["x", "y"].map(Symbol::new);
    let equations = polys(["x^4*y^4-1", "x^4*y^3-1"]);
    let limits = HomotopyLimits::default();
    let system = OrderedSystem::new(&equations, &variables).unwrap();
    assert_eq!(mixed_volume(&system.supports, limits).unwrap(), 4.into());
    let roots = polyhedral_homotopy(&equations, &variables, limits).unwrap();
    assert_disjoint(&roots, 4);
    for (real, imaginary) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
        assert!(roots.iter().any(|root| {
            root.coordinates()[0].contains(&q(real), &q(imaginary))
                && root.coordinates()[1].contains(&q(1), &q(0))
        }));
    }
}

#[test]
fn singular_endpoint_is_not_returned_as_a_certificate() {
    let result = polyhedral_homotopy(
        &polys(["x^2-2*x+1"]),
        &[Symbol::new("x")],
        HomotopyLimits::default().with_max_steps_per_path(48),
    );
    assert!(matches!(result, Err(HomotopyError::PathTracking { .. })));
}

#[test]
fn identical_toric_support_lines_and_path_limit_are_distinguished() {
    let vars = [Symbol::new("x"), Symbol::new("y")];
    let limits = HomotopyLimits::default();
    assert!(
        polyhedral_homotopy(&polys(["x+1", "x+2"]), &vars, limits)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        polyhedral_homotopy(&polys(["x^2-1", "y^2-1"]), &vars, limits.with_max_paths(3)),
        Err(HomotopyError::ResourceLimit("paths")),
    );
}

#[test]
fn katsura_three_has_six_generic_toric_roots_not_affine_bezout_eight() {
    let variables = ["u0", "u1", "u2", "u3"].map(Symbol::new);
    let equations = polys([
        "u0+2*(u1+u2+u3)-1",
        "u0^2+2*(u1^2+u2^2+u3^2)-u0",
        "2*(u0*u1+u1*u2+u2*u3)-u1",
        "2*(u0*u2+u1*u3)+u1^2-u2",
    ]);
    let system = OrderedSystem::new(&equations, &variables).unwrap();
    assert_eq!(
        mixed_volume(&system.supports, HomotopyLimits::default()).unwrap(),
        6.into(),
    );
}

fn q(value: i32) -> BigRational {
    BigRational::from_integer(value.into())
}

fn polys<const N: usize>(source: [&str; N]) -> [Polynomial; N] {
    source.map(|source| Polynomial::from_expr(&parse_expr(source).unwrap()).unwrap())
}

fn assert_disjoint(roots: &[CertifiedRoot], expected: usize) {
    assert_eq!(roots.len(), expected);
    for (i, root) in roots.iter().enumerate() {
        assert!(
            root.coordinates()
                .iter()
                .all(|coordinate| !coordinate.contains_zero())
        );
        for other in &roots[..i] {
            assert!(root.disjoint(other));
        }
    }
}
