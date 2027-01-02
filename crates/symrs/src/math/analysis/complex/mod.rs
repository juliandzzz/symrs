//! Exact conformal maps and winding counts over the Gaussian rationals.

mod conformal;
mod contour;

pub use conformal::{
    ConformalError, FixedPoints, Mobius, MobiusKind, RiemannPoint, cross_ratio,
    schwarz_christoffel_integrand,
};
pub use contour::{Contour, ContourError, WindingError};

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use symrs_algebra::GaussianRational;

    use super::*;
    use crate::math::primitives::complex_branch::{COMPLEX_LOG_BRANCH_PREDICATE, principal_power};
    use crate::{DomainCondition, ExactConstant, Expr, Symbol};

    fn q(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    fn z(real: i64, imaginary: i64) -> GaussianRational {
        GaussianRational::new(q(real, 1), q(imaginary, 1)).unwrap()
    }

    fn point(real: i64, imaginary: i64) -> RiemannPoint {
        RiemannPoint::Finite(z(real, imaginary))
    }

    fn mobius(a: i64, b: i64, c: i64, d: i64) -> Mobius {
        Mobius::new(z(a, 0), z(b, 0), z(c, 0), z(d, 0)).unwrap()
    }

    fn polynomial(roots: &[GaussianRational]) -> Vec<GaussianRational> {
        let mut coefficients = vec![z(1, 0)];
        for root in roots {
            let mut next = vec![z(0, 0); coefficients.len() + 1];
            for (i, coefficient) in coefficients.into_iter().enumerate() {
                next[i] = next[i].clone() - root.clone() * coefficient.clone();
                next[i + 1] = coefficient;
            }
            coefficients = next;
        }
        coefficients
    }

    #[test]
    fn mobius_projective_normalization_composition_and_inverse() {
        let inversion = mobius(0, 1, 1, 0);
        assert_eq!(
            inversion,
            Mobius::new(z(0, 0), z(0, 2), z(0, 2), z(0, 0)).unwrap()
        );
        assert_eq!(inversion.apply(&point(0, 0)), RiemannPoint::Infinity);
        assert_eq!(inversion.apply(&RiemannPoint::Infinity), point(0, 0));
        let translation = mobius(1, 2, 0, 1);
        let map = inversion.compose(&translation);
        let p = point(-2, 1);
        assert_eq!(map.apply(&p), point(0, -1));
        assert_eq!(map.inverse().apply(&map.apply(&p)), p);
        assert_eq!(map.compose(&map.inverse()), mobius(1, 0, 0, 1));
        assert_eq!(
            Mobius::new(z(1, 0), z(2, 0), z(0, 1), z(0, 2)),
            Err(ConformalError::SingularMatrix)
        );
    }

    #[test]
    fn mobius_classification_and_exact_fixed_points() {
        let identity = mobius(1, 0, 0, 1);
        assert_eq!(identity.classify(), MobiusKind::Identity);
        assert_eq!(identity.fixed_points(), FixedPoints::All);
        let translation = mobius(1, 2, 0, 1);
        assert_eq!(translation.classify(), MobiusKind::Parabolic);
        assert_eq!(
            translation.fixed_points(),
            FixedPoints::One(RiemannPoint::Infinity)
        );
        assert_eq!(
            mobius(1, 0, 1, 1).fixed_points(),
            FixedPoints::One(RiemannPoint::Finite(Expr::integer(0)))
        );
        assert_eq!(mobius(0, -1, 1, 0).classify(), MobiusKind::Elliptic);
        assert_eq!(mobius(2, 0, 0, 1).classify(), MobiusKind::Hyperbolic);
        assert_eq!(mobius(-2, 0, 0, 1).classify(), MobiusKind::Loxodromic);
        let spiral = Mobius::new(z(1, 1), z(0, 0), z(0, 0), z(1, 0)).unwrap();
        assert_eq!(spiral.classify(), MobiusKind::Loxodromic);
        assert_eq!(
            spiral.fixed_points(),
            FixedPoints::Two([
                RiemannPoint::Finite(Expr::integer(0)),
                RiemannPoint::Infinity
            ])
        );
        let sqrt_two = Expr::pow_rational(Expr::integer(2), q(1, 2)).unwrap();
        assert_eq!(
            mobius(0, 2, 1, 0).fixed_points(),
            FixedPoints::Two([
                RiemannPoint::Finite(sqrt_two.clone()),
                RiemannPoint::Finite(Expr::mul([Expr::integer(-1), sqrt_two])),
            ])
        );
        let positive = Expr::add([
            Expr::integer(1),
            Expr::exact_constant(ExactConstant::ImaginaryUnit),
        ]);
        let complex_quadratic = Mobius::new(z(0, 0), z(0, 2), z(1, 0), z(0, 0)).unwrap();
        assert_eq!(
            complex_quadratic.fixed_points(),
            FixedPoints::Two([
                RiemannPoint::Finite(positive.clone()),
                RiemannPoint::Finite(Expr::mul([Expr::integer(-1), positive])),
            ])
        );
    }

    #[test]
    fn interpolation_and_cross_ratio_include_infinity() {
        use RiemannPoint::Infinity;
        let [a, b, c, d] = [point(0, 0), point(1, 0), point(2, 0), point(0, 1)];
        let source = [&a, &Infinity, &c];
        let target = [&Infinity, &d, &b];
        let map = Mobius::from_three_points(source, target).unwrap();
        for (from, to) in source.into_iter().zip(target) {
            assert_eq!(&map.apply(from), to);
        }
        assert_eq!(
            Mobius::from_three_points([&a, &a, &c], target),
            Err(ConformalError::RepeatedInterpolationPoint)
        );
        assert_eq!(
            Mobius::from_three_points(source, [&a, &Infinity, &Infinity]),
            Err(ConformalError::RepeatedInterpolationPoint)
        );
        let half = RiemannPoint::Finite(GaussianRational::from_rational(q(1, 2)).unwrap());
        for (args, value) in [
            ([&Infinity, &a, &b, &c], c.clone()),
            ([&a, &Infinity, &b, &c], half.clone()),
            ([&a, &b, &Infinity, &c], half),
            ([&a, &b, &c, &Infinity], c.clone()),
            ([&a, &b, &c, &a], Infinity),
            ([&a, &b, &a, &d], a.clone()),
        ] {
            let [w, x, y, z] = args;
            assert_eq!(cross_ratio(w, x, y, z), Ok(value.clone()));
            let [w, x, y, z] = args.map(|p| map.apply(p));
            assert_eq!(cross_ratio(&w, &x, &y, &z), Ok(value));
        }
        assert_eq!(
            cross_ratio(&a, &b, &a, &a),
            Err(ConformalError::IndeterminateCrossRatio)
        );
    }

    #[test]
    fn schwarz_christoffel_uses_complex_branches_and_checks_angles() {
        use RiemannPoint::{Finite, Infinity};
        let variable = Symbol::new("z");
        let z = Expr::from(&variable);
        let rectangle = [
            (Finite(q(0, 1)), q(1, 2)),
            (Finite(q(1, 1)), q(1, 2)),
            (Finite(q(2, 1)), q(1, 2)),
            (Infinity, q(1, 2)),
        ];
        let exponent = Expr::from_normalized_rational(q(-1, 2));
        let expected = Expr::mul((0..3).map(|p| {
            principal_power(Expr::add([z.clone(), Expr::integer(-p)]), exponent.clone()).unwrap()
        }));
        let integrand = schwarz_christoffel_integrand(&variable, &rectangle).unwrap();
        assert_eq!(integrand, expected);
        assert!(
            integrand
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    COMPLEX_LOG_BRANCH_PREDICATE,
                    [z]
                ))
        );
        let mut invalid = rectangle.clone();
        invalid[3].0 = Finite(BigRational::new_raw(4.into(), 2.into()));
        assert_eq!(
            schwarz_christoffel_integrand(&variable, &invalid),
            Err(ConformalError::RepeatedPrevertex)
        );
        invalid[3].0 = Finite(BigRational::new_raw(1.into(), 0.into()));
        assert_eq!(
            schwarz_christoffel_integrand(&variable, &invalid),
            Err(ConformalError::InvalidRational)
        );
        invalid = rectangle;
        invalid[3].1 = q(0, 1);
        assert_eq!(
            schwarz_christoffel_integrand(&variable, &invalid),
            Err(ConformalError::InvalidInteriorAngle)
        );
        invalid[3].1 = q(3, 2);
        assert_eq!(
            schwarz_christoffel_integrand(&variable, &invalid),
            Err(ConformalError::InvalidAngleSum)
        );
        assert_eq!(
            schwarz_christoffel_integrand(&variable, &invalid[..2]),
            Err(ConformalError::TooFewPrevertices)
        );
    }

    #[test]
    fn polygon_counts_concave_interior_and_rejects_non_simple_boundaries() {
        let vertices = vec![z(-2, -2), z(2, -2), z(2, 2), z(0, 0), z(-2, 2)];
        let roots = polynomial(&[z(0, -1), z(0, -1), z(0, 1), z(5, 5)]);
        for polygon in [vertices.clone(), vertices.into_iter().rev().collect()] {
            assert_eq!(Contour::polygon(polygon).unwrap().zero_count(&roots), Ok(2));
        }
        assert_eq!(
            Contour::polygon(vec![z(0, 0), z(1, 0)]),
            Err(ContourError::TooFewVertices)
        );
        for polygon in [
            vec![z(0, 0), z(2, 2), z(0, 2), z(2, 0)],
            vec![z(0, 0), z(2, 0), z(1, 0), z(1, 2)],
            vec![z(0, 0), z(1, 0), z(1, 1), z(0, 0)],
            vec![z(0, 0), z(4, 0), z(4, 4), z(2, 0), z(0, 4)],
        ] {
            assert_eq!(
                Contour::polygon(polygon),
                Err(ContourError::NonSimplePolygon)
            );
        }
        assert_eq!(
            Contour::rectangle(z(1, 1), z(0, 2)),
            Err(ContourError::InvalidRectangle)
        );
        let straight_side = vec![z(0, 0), z(1, 0), z(2, 0), z(2, 2), z(0, 2)];
        let contour = Contour::polygon(straight_side).unwrap();
        assert_eq!(contour.zero_count(&polynomial(&[z(1, 1)])), Ok(1));
    }

    #[test]
    fn box_counts_repeated_roots_and_detects_edge_and_vertex_zeros() {
        let rectangle = Contour::rectangle(z(-2, -2), z(2, 2)).unwrap();
        let mut coefficients = polynomial(&[z(0, 0), z(0, 0), z(0, 0), z(1, 1), z(4, 1)]);
        coefficients.extend([z(0, 0), z(0, 0)]);
        assert_eq!(rectangle.zero_count(&coefficients), Ok(4));
        assert_eq!(
            rectangle.zero_count(&[z(0, 0)]),
            Err(WindingError::ZeroPolynomial)
        );
        assert_eq!(rectangle.zero_count(&[z(0, 2)]), Ok(0));
        assert_eq!(
            rectangle.zero_count(&polynomial(&[z(1, -2), z(1, -2)])),
            Err(WindingError::BoundaryZero { edge: 0 })
        );
        assert_eq!(
            rectangle.zero_count(&polynomial(&[z(2, 2)])),
            Err(WindingError::BoundaryZero { edge: 1 })
        );
        let real_axis_box = Contour::rectangle(z(0, 0), z(2, 2)).unwrap();
        assert_eq!(
            real_axis_box.zero_count(&[z(-2, 0), z(0, 0), z(1, 0)]),
            Err(WindingError::BoundaryZero { edge: 0 })
        );
    }

    #[test]
    fn quotient_counts_poles_and_cancels_removable_boundary_singularities() {
        let rectangle = Contour::rectangle(z(-2, -2), z(2, 2)).unwrap();
        let numerator = polynomial(&[z(0, 0), z(-2, -2), z(0, -2)]);
        let denominator = polynomial(&[z(0, 1), z(0, 1), z(-2, -2), z(0, -2)]);
        assert_eq!(
            rectangle.argument_principle(&numerator, &denominator),
            Ok(-1)
        );
        assert_eq!(
            rectangle.argument_principle(&denominator, &numerator),
            Ok(1)
        );
        assert_eq!(
            rectangle.argument_principle(&numerator, &[]),
            Err(WindingError::ZeroDenominator)
        );
        let excess = polynomial(&[z(0, -2), z(0, -2)]);
        let simple = polynomial(&[z(0, -2)]);
        assert_eq!(
            rectangle.argument_principle(&excess, &simple),
            Err(WindingError::BoundaryZero { edge: 0 })
        );
        assert_eq!(
            rectangle.argument_principle(&simple, &excess),
            Err(WindingError::BoundaryPole { edge: 0 })
        );
        let later_pole = polynomial(&[z(2, 0)]);
        assert_eq!(
            rectangle.argument_principle(&simple, &later_pole),
            Err(WindingError::BoundaryZero { edge: 0 })
        );
    }

    #[test]
    fn cancelled_winding_is_not_a_boundary_zero() {
        let rectangle = Contour::rectangle(z(-2, -2), z(2, 2)).unwrap();
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let result =
            symrs_core::with_cancellation(&token, || rectangle.zero_count(&[z(0, 0), z(1, 0)]));
        assert_eq!(
            result,
            Err(WindingError::Cancelled(symrs_core::Cancelled::requested()))
        );
    }

    #[test]
    fn half_planes_handle_rotation_translation_and_boundary_roots() {
        assert_eq!(
            Contour::left_half_plane(z(0, 0), z(0, 0)),
            Err(ContourError::ZeroDirection)
        );
        let upper = Contour::left_half_plane(z(0, 0), z(1, 0)).unwrap();
        let lower = Contour::left_half_plane(z(0, 0), z(-1, 0)).unwrap();
        let coefficients = polynomial(&[z(2, 1), z(2, 1), z(8, -9)]);
        assert_eq!(upper.zero_count(&coefficients), Ok(2));
        assert_eq!(lower.zero_count(&coefficients), Ok(1));
        assert_eq!(
            upper.zero_count(&[z(-2, 0), z(0, 0), z(1, 0)]),
            Err(WindingError::BoundaryZero { edge: 0 })
        );
        let rotated = Contour::left_half_plane(z(3, 4), z(2, 2)).unwrap();
        assert_eq!(
            rotated.zero_count(&polynomial(&[z(4, 7), z(4, 7), z(7, 4)])),
            Ok(2)
        );
        assert_eq!(
            rotated.zero_count(&polynomial(&[z(7, 8)])),
            Err(WindingError::BoundaryZero { edge: 0 })
        );
        let tiny = GaussianRational::new(q(0, 1), q(1, 1_i64 << 60)).unwrap();
        assert_eq!(upper.zero_count(&polynomial(&[tiny.clone(), -tiny])), Ok(1));
        let irrational_boundary_factor = [z(-2, 0), z(0, 0), z(1, 0)];
        let with_interior_root = [z(0, 2), z(-2, 0), z(0, -1), z(1, 0)];
        assert_eq!(
            upper.argument_principle(&with_interior_root, &irrational_boundary_factor),
            Ok(1)
        );
    }

    #[test]
    fn rouche_checks_whole_edges_and_controls_degree_at_infinity() {
        let rect = Contour::rectangle(z(-2, -2), z(2, 2)).unwrap();
        let base = polynomial(&[z(0, 0), z(0, 0)]);
        assert_eq!(rect.rouche_count(&base, &[z(1, 0)]), Ok(2));
        assert_eq!(rect.rouche_count(&base, &[]), Ok(2));
        let closed = Contour::rectangle(z(-2, 0), z(0, 2)).unwrap();
        assert_eq!(
            closed.rouche_count(&[z(-1, 0), z(1, 0)], &[z(1, 0)]),
            Err(WindingError::NoStrictDominance { edge: 0 })
        );
        let right = Contour::rectangle(z(0, -1), z(2, 1)).unwrap();
        assert_eq!(
            right.rouche_count(&[z(1, 0), z(1, 0)], &[z(1, 0)]),
            Err(WindingError::NoStrictDominance { edge: 3 })
        );
        let upper = Contour::left_half_plane(z(0, 0), z(1, 0)).unwrap();
        assert_eq!(upper.rouche_count(&[z(0, -2), z(1, 0)], &[z(1, 0)]), Ok(1));
        assert_eq!(
            upper.rouche_count(&[z(0, 1), z(1, 0)], &[z(0, 0), z(1, 0)]),
            Ok(0)
        );
        assert_eq!(
            upper.rouche_count(&[z(0, -1), z(1, 0)], &[z(0, 0), z(-1, 0)]),
            Err(WindingError::DegreeDropAtInfinity)
        );
    }
}
