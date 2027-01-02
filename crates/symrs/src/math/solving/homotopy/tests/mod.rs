mod coupled;

use super::*;
use crate::parse_expr;
use symrs_algebra::ball::RealBall;

#[test]
fn binomial_starts_respect_custom_and_unbounded_budgets() {
    const UNBOUNDED: HomotopyLimits = HomotopyLimits::unbounded();
    assert_eq!(HomotopyLimits::default().max_paths, usize::MAX);
    let exponents = [vec![4097.into()]];
    let ratios = [q(1)];
    for limits in [HomotopyLimits::default(), UNBOUNDED] {
        assert_eq!(
            binomial_starts(&exponents, &ratios, limits).unwrap().len(),
            4097
        );
    }
    assert!(matches!(
        binomial_starts(&exponents, &ratios, UNBOUNDED.with_max_paths(4096)),
        Err(HomotopyError::ResourceLimit(_))
    ));
    let small =
        UNBOUNDED.with_normal_form_limits(NormalFormLimits::default().with_max_matrix_entries(0));
    assert!(matches!(
        mixed_volume(&[vec![vec![0], vec![1]]], small),
        Err(HomotopyError::NormalForm(_))
    ));
    let huge = [vec![BigInt::from(usize::MAX)]];
    assert!(matches!(
        binomial_starts(&huge, &ratios, UNBOUNDED),
        Err(HomotopyError::ResourceLimit(_))
    ));
}

#[test]
fn cancellation_is_not_a_failed_certificate() {
    let equations = polys(["x^3-1"]);
    let vars = [Symbol::new("x")];
    let limits = HomotopyLimits::unbounded();
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        assert!(matches!(
            polyhedral_homotopy(&equations, &vars, limits),
            Err(HomotopyError::Cancelled(_))
        ));
        assert!(matches!(
            mixed_cells(&[vec![vec![0], vec![3]]], limits),
            Err(HomotopyError::Cancelled(_))
        ));
    });
    assert_disjoint(&polyhedral_homotopy(&equations, &vars, limits).unwrap(), 3);
}

#[test]
fn rayon_paths_inherit_the_callers_token() {
    let limits = HomotopyLimits::unbounded().with_max_steps_per_path(0);
    let precision = limits.precision();
    let system = tracking::LiftedSystem::new(
        &[vec![vec![3], vec![0]]],
        &[vec![q(1), q(-1)]],
        &[vec![0, 0]],
        0.75,
        precision,
    )
    .unwrap();
    let seeds = vec![vec![ComplexBall::one(precision)]; 3];
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        let results = system.track_paths(0, &seeds, limits);
        assert_eq!(results.len(), seeds.len());
        for result in results {
            assert!(matches!(result, Err(HomotopyError::Cancelled(_))));
        }
    });
    assert!(matches!(
        system.track_paths(0, &seeds, limits)[0],
        Err(HomotopyError::PathTracking { .. })
    ));
}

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
        HomotopyLimits::default()
            .with_max_steps_per_path(48)
            .with_max_newton_iterations(32),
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

#[test]
fn coarse_grid_refines_a_coupled_irrational_root() {
    let variables = [Symbol::new("x"), Symbol::new("y")];
    let equations = polys(["x^2 + y - 2", "y - x + 1"]);
    let limits = HomotopyLimits::default().with_precision(BinaryPrecision::new(4).unwrap());
    let roots = polyhedral_homotopy(&equations, &variables, limits).unwrap();
    assert_disjoint(&roots, 2);
    let precision = BinaryPrecision::new(192).unwrap();
    let discriminant = RealBall::from_integer(13, precision).sqrt().unwrap();
    for sign in [-1, 1] {
        let x = discriminant
            .mul_int(sign)
            .sub(&RealBall::one(precision))
            .div_int(2)
            .unwrap();
        let y = x.sub(&RealBall::one(precision));
        assert!(roots.iter().any(|root| {
            root.coordinates()
                .iter()
                .zip([&x, &y])
                .all(|(z, t)| z.real().encloses(t) && z.imaginary().contains_zero())
        }));
    }
}

#[test]
fn certified_affine_root_on_a_coordinate_hyperplane_is_not_toric() {
    let variables = [Symbol::new("x"), Symbol::new("y")];
    let equations = polys(["x + y - 1", "x - y + 1"]);
    assert!(matches!(
        polyhedral_homotopy(&equations, &variables, HomotopyLimits::default()),
        Err(HomotopyError::PathTracking { .. })
    ));
}

#[test]
fn endpoint_rank_hidden_in_binary64_is_resolved_on_a_finer_grid() {
    let vars = [Symbol::new("x"), Symbol::new("y")];
    for bits in [100, 160] {
        // Binary64 sees two identical rows. Over Q the determinant is 2^-bits.
        let denom = BigInt::from(1) << bits;
        let second = format!("x+(1+1/{denom})*y-(2+1/{denom})");
        let roots =
            polyhedral_homotopy(&polys(["x+y-2", &second]), &vars, HomotopyLimits::default())
                .unwrap();
        assert_disjoint(&roots, 1);
        assert!(
            roots[0]
                .coordinates()
                .iter()
                .all(|z| z.contains(&q(1), &q(0)))
        );
    }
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
