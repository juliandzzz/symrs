//! Homogeneous resultants over `Q[parameters]`, plane intersections and blowups over Q.

mod blowup;
mod coordinates;
mod fraction_free;
mod intersection;
mod resultant;

pub use blowup::{
    BlowupChart, BlowupLimits, PlaneBlowup, blowup_charts, blowup_charts_with_limits,
};
pub use intersection::{
    IntersectionLimits, ProjectiveIntersection, ProjectiveIntersectionPoint,
    projective_intersection, projective_intersection_with_limits,
};
pub use resultant::{
    MacaulayLimits, macaulay_resultant, macaulay_resultant_exprs,
    macaulay_resultant_exprs_with_limits, macaulay_resultant_with_limits,
    parametric_macaulay_resultant, parametric_macaulay_resultant_exprs,
    parametric_macaulay_resultant_exprs_with_limits, parametric_macaulay_resultant_with_limits,
};

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::Zero;
    use symrs_core::{Expr, Symbol};

    use super::*;
    use crate::curves::CurveError;
    use crate::parametric::elimination::resultant;
    use crate::polynomial::{Monomial, Polynomial};

    #[test]
    fn algebraic_macaulay_resultants_specialize_before_testing_vanishing() {
        let xyz = ["x", "y", "z"].map(Symbol::new);
        let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
        let a = Expr::apply("sqrt", [Expr::integer(2)]);
        let i = Expr::exact_constant(symrs_core::ExactConstant::ImaginaryUnit);
        for (root, square) in [(a, 2), (i, -1)] {
            let f = x.clone() - root.clone() * y.clone();
            let g = Expr::pow(x.clone(), 2).unwrap()
                - Expr::integer(square) * Expr::pow(y.clone(), 2).unwrap();
            assert!(
                macaulay_resultant_exprs(&[f.clone(), g.clone()], &xyz[..2])
                    .unwrap()
                    .is_zero()
            );
            assert!(
                macaulay_resultant_exprs(&[f.clone(), g, z.clone()], &xyz)
                    .unwrap()
                    .is_zero()
            );
            assert_eq!(
                macaulay_resultant_exprs(&[f, x.clone(), z.clone()], &xyz).unwrap(),
                root
            );
        }
    }

    #[test]
    fn algebraic_parameter_resultant_reduces_the_cubic_relation() {
        let xy = ["x", "y"].map(Symbol::new);
        let [x, y, t] = ["x", "y", "t"].map(Expr::symbol);
        let a = Expr::pow_rational(Expr::integer(2), BigRational::new(1.into(), 3.into())).unwrap();
        let forms = [
            x.clone() - a * y.clone(),
            Expr::pow(x, 3).unwrap() + t.clone() * Expr::pow(y, 3).unwrap(),
        ];
        assert_eq!(
            parametric_macaulay_resultant_exprs(&forms, &xy).unwrap(),
            t + Expr::integer(2)
        );
        assert!(macaulay_resultant_exprs(&forms, &xy).is_err());
    }

    #[test]
    fn binary_macaulay_resultant_matches_sylvester_and_order_sign() {
        let [x, z] = ["x", "z"].map(Symbol::new);
        let f = polynomial(&[x.clone(), z.clone()], [([1, 0], 1), ([0, 1], -1)]);
        let g = polynomial(&[x.clone(), z.clone()], [([3, 0], 2), ([0, 3], 3)]);
        let f_affine = polynomial(std::array::from_ref(&x), [([1], 1), ([0], -1)]);
        let g_affine = polynomial(std::array::from_ref(&x), [([3], 2), ([0], 3)]);
        let sylvester = resultant(&f_affine, &g_affine, &x).unwrap();
        let variables = [x, z];

        let value = macaulay_resultant(&[f.clone(), g.clone()], &variables).unwrap();
        assert_eq!(value, integer(5));
        assert_eq!(sylvester.terms().next().unwrap().1, &value);
        assert_eq!(macaulay_resultant(&[g, f], &variables).unwrap(), -value);
    }

    #[test]
    fn ternary_macaulay_resultant_normalizes_pure_powers() {
        let vars = ["x", "y", "z"].map(Symbol::new);
        let forms = [
            polynomial(&vars, [([2, 0, 0], 2)]),
            polynomial(&vars, [([0, 3, 0], -3)]),
            polynomial(&vars, [([0, 0, 1], 5)]),
        ];
        assert_eq!(
            macaulay_resultant(&forms, &vars).unwrap(),
            integer(2i64.pow(3) * 3i64.pow(2) * 5i64.pow(6))
        );
    }

    #[test]
    fn ternary_macaulay_resultant_specializes_a_singular_extraneous_minor() {
        let vars = ["x", "y", "z"].map(Symbol::new);
        let f = polynomial(&vars, [([0, 2, 0], 1)]);
        let g = polynomial(&vars, [([0, 0, 2], 1)]);
        let x_squared = polynomial(&vars, [([2, 0, 0], 1)]);
        let xz = polynomial(&vars, [([1, 0, 1], 1)]);

        // The row for x²y² is replaced by y⁴, so the extraneous minor is singular.
        assert_eq!(
            macaulay_resultant(&[f.clone(), g.clone(), x_squared], &vars).unwrap(),
            integer(1)
        );
        assert!(macaulay_resultant(&[f, g, xz], &vars).unwrap().is_zero());
    }

    #[test]
    fn dense_cubics_obey_linear_change_of_coordinates_on_rational_fibers() {
        let coordinates = ["x", "y", "z"].map(Symbol::new);
        let [x, y, z] = coordinates.each_ref().map(Expr::symbol);
        let forms = |p: Expr| {
            [
                Expr::integer(2) * &x + &y - &z,
                Expr::integer(3) * &y + Expr::integer(2) * &z - &x,
                p * &x - &y + &z,
            ]
            .map(|linear| Polynomial::from_expr(&Expr::pow(linear, 3).unwrap()).unwrap())
        };
        // Res(L_1^3, L_2^3, L_3^3) = det(L)^27, here det(L) = 10 + 5p.
        let p = Expr::symbol(Symbol::new("p"));
        let result = parametric_macaulay_resultant(&forms(p.clone()), &coordinates).unwrap();
        let expected = Expr::pow(Expr::integer(10) + Expr::integer(5) * p, 27).unwrap();
        assert_eq!(result, Polynomial::from_expr(&expected).unwrap());
        for value in [-2, 4] {
            let fiber = macaulay_resultant(&forms(Expr::integer(value)), &coordinates).unwrap();
            assert_eq!(
                fiber,
                BigRational::from_integer(BigInt::from(10 + 5 * value).pow(27))
            );
        }
    }

    #[test]
    fn parameter_degrees_are_excluded_from_the_matrix_order() {
        let [a, b, c, v] = ["a", "b", "c", "v"].map(Symbol::new);
        let forms = [
            polynomial(std::array::from_ref(&a), [([3], 1)]),
            polynomial(std::array::from_ref(&b), [([3], 1)]),
            polynomial(&[c.clone(), v.clone()], [([3, 1], 1)]),
        ];
        let variables = [a, b, c];
        let limits = MacaulayLimits::default().with_max_matrix_order(36);
        assert_eq!(
            parametric_macaulay_resultant_with_limits(&forms, &variables, limits).unwrap(),
            polynomial(&[v], [([9], 1)])
        );
        assert!(matches!(
            parametric_macaulay_resultant_with_limits(
                &forms,
                &variables,
                limits.with_max_matrix_order(35)
            ),
            Err(CurveError::LimitExceeded(_))
        ));
        assert!(matches!(
            macaulay_resultant(&forms, &variables),
            Err(CurveError::InvalidInput(_))
        ));
    }

    #[test]
    fn cyclic_cubics_cancel_a_nonconstant_extraneous_minor() {
        let coordinates = ["x", "y", "z"].map(Symbol::new);
        let [x, y, z] = coordinates
            .each_ref()
            .map(|s| Expr::pow(Expr::symbol(s), 3).unwrap());
        let p = Expr::symbol(Symbol::new("p"));
        let q = Expr::symbol(Symbol::new("q"));
        let half = Expr::from_rational(BigRational::new(1.into(), 2.into())).unwrap();
        let forms = [&p * &x - &y, &q * &y - &z, &z - &half * &x]
            .map(|form| Polynomial::from_expr(&form).unwrap());
        let expected = Expr::pow(p * q - half, 9).unwrap();
        assert_eq!(
            parametric_macaulay_resultant(&forms, &coordinates).unwrap(),
            Polynomial::from_expr(&expected).unwrap()
        );
    }

    #[test]
    fn singular_minor_specialization_does_not_capture_a_parameter() {
        let coordinates = ["x", "y", "z"].map(Symbol::new);
        let [x, y, z] = coordinates.each_ref().map(Expr::symbol);
        let t = Expr::symbol(Symbol::new("symrs::macaulay::t"));
        let p = Expr::symbol(Symbol::new("p"));
        let f = Polynomial::from_expr(&((&t + &p) * &y * &y)).unwrap();
        let g = Polynomial::from_expr(&(&z * &z - &p * &y * &y)).unwrap();
        let h = Polynomial::from_expr(&(&x * &x)).unwrap();
        let expected = Polynomial::from_expr(&Expr::pow(t + p, 4).unwrap()).unwrap();
        assert_eq!(
            parametric_macaulay_resultant(&[f.clone(), g.clone(), h], &coordinates).unwrap(),
            expected
        );
        let singular = Polynomial::from_expr(&(&x * &z)).unwrap();
        assert!(
            parametric_macaulay_resultant(&[f, g, singular], &coordinates)
                .unwrap()
                .is_zero()
        );
    }

    #[test]
    fn multivariate_hesse_quadrics_group_coordinate_coefficients() {
        let coordinates = ["x", "y", "z"].map(Symbol::new);
        let [x, y, z] = coordinates.each_ref().map(Expr::symbol);
        let p = Expr::symbol(Symbol::new("p"));
        let q = Expr::symbol(Symbol::new("q"));
        let u = &p * &p + &q;
        let forms = [
            &x * &x - &u * &y * &z,
            &y * &y - &q * &x * &z,
            &z * &z - &p * &x * &y,
        ]
        .map(|form| Polynomial::from_expr(&form).unwrap());
        let expected = Expr::pow(Expr::integer(1) - u * p * q, 3).unwrap();
        assert_eq!(
            parametric_macaulay_resultant(&forms, &coordinates).unwrap(),
            Polynomial::from_expr(&expected).unwrap()
        );
    }

    #[test]
    fn macaulay_resultant_uses_supplied_coordinate_order_and_matrix_limit() {
        let [x, y, z] = ["x", "y", "z"].map(Symbol::new);
        let xyz = [x.clone(), y.clone(), z.clone()];
        let forms = [
            polynomial(&xyz, [([1, 0, 0], 1)]),
            polynomial(&xyz, [([0, 1, 0], 1)]),
            polynomial(&xyz, [([0, 0, 1], 1)]),
        ];
        let swapped = [y, x, z];
        assert_eq!(macaulay_resultant(&forms, &swapped).unwrap(), integer(-1));
        assert!(matches!(
            macaulay_resultant_with_limits(
                &forms,
                &xyz,
                MacaulayLimits::default().with_max_matrix_order(2)
            ),
            Err(CurveError::LimitExceeded(_))
        ));
    }

    #[test]
    fn projective_intersection_retains_tangency_length_at_infinity() {
        let [x, y, z] = ["x", "y", "z"].map(Symbol::new);
        let xyz = [x.clone(), y.clone(), z.clone()];
        let conic = polynomial(&xyz, [([0, 1, 1], 1), ([2, 0, 0], -1)]);
        let infinity = polynomial(std::array::from_ref(&z), [([1], 1)]);
        let intersection = projective_intersection([&conic, &infinity], &[z, x, y]).unwrap();
        let [point] = intersection.points() else {
            panic!("expected one point at infinity")
        };

        assert_eq!(point.chart(), 2);
        assert_eq!(point.residue_degree(), &BigInt::from(1));
        assert_eq!(point.multiplicity(), &BigInt::from(2));
        assert_eq!(intersection.bezout_number(), &BigInt::from(2));
    }

    #[test]
    fn bezout_weights_nonrational_closed_points_by_residue_degree() {
        let [x, y, z] = ["x", "y", "z"].map(Symbol::new);
        let xyz = [x.clone(), y.clone(), z.clone()];
        let line = polynomial(&xyz, [([0, 1, 0], 1)]);
        let linear = polynomial(&xyz, [([1, 0, 0], 1), ([0, 0, 1], -1)]);
        let quadratic = polynomial(&xyz, [([2, 0, 0], 1), ([0, 0, 2], 1)]);
        let quintic = linear.mul(&quadratic.mul(&quadratic).unwrap()).unwrap();
        let intersection = projective_intersection([&line, &quintic], &[z, x, y]).unwrap();
        let mut local_data: Vec<_> = intersection
            .points()
            .iter()
            .map(|point| {
                assert_eq!(point.chart(), 0);
                (point.residue_degree().clone(), point.multiplicity().clone())
            })
            .collect();
        local_data.sort_unstable();
        assert_eq!(local_data, [(1.into(), 1.into()), (2.into(), 2.into())]);
        assert_eq!(intersection.bezout_number(), &BigInt::from(5));
    }

    #[test]
    fn projective_intersection_counts_a_point_in_multiple_charts_once() {
        let xyz = ["x", "y", "z"].map(Symbol::new);
        let f = polynomial(&xyz, [([1, 0, 0], 1), ([0, 1, 0], -1)]);
        let g = polynomial(&xyz, [([0, 1, 0], 1), ([0, 0, 1], -1)]);
        let intersection = projective_intersection([&f, &g], &xyz).unwrap();
        let [point] = intersection.points() else {
            panic!("expected one transverse point")
        };
        assert_eq!(point.chart(), 0);
        assert_eq!(point.multiplicity(), &BigInt::from(1));
        assert_eq!(intersection.bezout_number(), &BigInt::from(1));
    }

    #[test]
    fn projective_intersection_rejects_a_shared_component() {
        let xyz = ["x", "y", "z"].map(Symbol::new);
        let f = polynomial(&xyz, [([1, 1, 0], 1)]);
        let g = polynomial(&xyz, [([1, 0, 1], 1)]);
        assert!(matches!(
            projective_intersection([&f, &g], &xyz),
            Err(CurveError::InvalidInput(_))
        ));
    }

    #[test]
    fn blowup_translates_a_rational_center_before_resolving_a_cusp() {
        let [x, y] = ["x", "y"].map(Symbol::new);
        let xy = [x.clone(), y.clone()];
        // (2y - 1)^2 - 4(x + 2)^3, with input coordinate order [y, x].
        let curve = polynomial(
            &xy,
            [
                ([0, 2], 4),
                ([0, 1], -4),
                ([3, 0], -4),
                ([2, 0], -24),
                ([1, 0], -48),
                ([0, 0], -31),
            ],
        );
        let blowup = blowup_charts(
            &curve,
            &[y.clone(), x.clone()],
            &[BigRational::new(1.into(), 2.into()), integer(-2)],
        )
        .unwrap();
        let [y_chart, x_chart] = blowup.charts();

        assert_eq!(blowup.multiplicity(), 2);
        assert_eq!(x_chart.exceptional_variable(), &x);
        assert_eq!(x_chart.direction_variable(), &y);
        assert_eq!(y_chart.exceptional_variable(), &y);
        assert_eq!(
            x_chart.strict_transform(),
            &polynomial(&xy, [([0, 2], 4), ([1, 0], -4)])
        );
        assert_eq!(
            y_chart.strict_transform(),
            &polynomial(&xy, [([0, 0], 4), ([3, 1], -4)])
        );
        assert_eq!(x_chart.exceptional_section(), polynomial(&[y], [([2], 4)]));
        assert_eq!(y_chart.exceptional_section(), polynomial(&[x], [([0], 4)]));
    }

    #[test]
    fn blowup_off_curve_has_no_exceptional_factor() {
        let xy = ["x", "y"].map(Symbol::new);
        let line = polynomial(&xy, [([1, 0], 1), ([0, 0], 1)]);
        let origin = [integer(0), integer(0)];
        let blowup = blowup_charts(&line, &xy, &origin).unwrap();
        assert_eq!(blowup.multiplicity(), 0);
        for chart in blowup.charts() {
            assert_eq!(
                chart.exceptional_section(),
                polynomial(&[chart.direction_variable().clone()], [([0], 1)])
            );
        }
        assert!(matches!(
            blowup_charts_with_limits(
                &line,
                &xy,
                &origin,
                BlowupLimits::default().with_max_degree(0)
            ),
            Err(CurveError::LimitExceeded(_))
        ));
    }

    #[test]
    fn blowup_degree_budget_is_explicit_and_unbounded_still_checks_exponents() {
        let axes = ["x", "y"].map(Symbol::new);
        let origin = [integer(0), integer(0)];
        let curve = polynomial(&axes, [([65, 0], 1), ([0, 65], -1)]);
        assert_eq!(
            blowup_charts(&curve, &axes, &origin)
                .unwrap()
                .multiplicity(),
            65
        );
        let high = polynomial(&axes, [([8192, 1], 1)]);
        for limits in [
            BlowupLimits::default().with_max_degree(8193),
            BlowupLimits::unbounded(),
        ] {
            assert_eq!(
                blowup_charts_with_limits(&high, &axes, &origin, limits)
                    .unwrap()
                    .multiplicity(),
                8193
            );
        }
        let overflow = polynomial(&axes, [([u32::MAX, 1], 1)]);
        assert!(matches!(
            blowup_charts_with_limits(&overflow, &axes, &origin, BlowupLimits::unbounded()),
            Err(CurveError::LimitExceeded(_))
        ));
    }

    #[test]
    fn unaddressable_macaulay_matrix_fails_before_monomial_generation() {
        let axes = ["x", "y"].map(Symbol::new);
        let forms = [
            polynomial(&axes, [([u32::MAX - 1, 0], 1)]),
            polynomial(&axes, [([0, 1], 1)]),
        ];
        assert!(matches!(
            macaulay_resultant_with_limits(&forms, &axes, MacaulayLimits::unbounded()),
            Err(CurveError::LimitExceeded(_))
        ));
    }

    #[test]
    fn exceptional_section_keeps_a_large_sparse_exponent() {
        let [x, y] = ["x", "y"].map(Symbol::new);
        let curve = polynomial(std::array::from_ref(&x), [([u32::MAX], 1)]);
        let limits = BlowupLimits::default().with_max_degree(u32::MAX as usize);
        let blowup =
            blowup_charts_with_limits(&curve, &[x, y], &[integer(0), integer(0)], limits).unwrap();
        assert_eq!(blowup.multiplicity(), u32::MAX);
        assert_eq!(blowup.charts()[1].exceptional_section(), curve);
    }

    fn polynomial<const N: usize>(
        variables: &[Symbol; N],
        terms: impl IntoIterator<Item = ([u32; N], i64)>,
    ) -> Polynomial {
        Polynomial {
            variables: variables.to_vec(),
            terms: terms
                .into_iter()
                .map(|(powers, coefficient)| (Monomial(Box::new(powers)), integer(coefficient)))
                .collect(),
        }
    }

    fn integer(value: i64) -> BigRational {
        BigRational::from_integer(value.into())
    }
}
