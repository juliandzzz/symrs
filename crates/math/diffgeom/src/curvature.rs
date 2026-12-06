//! Levi-Civita connection and coordinate curvature in the convention
//! R^ρ{}_{σμν} = ∂_μΓ^ρ_{νσ} − ∂_νΓ^ρ_{μσ} + Γ^ρ_{μλ}Γ^λ_{νσ} − Γ^ρ_{νλ}Γ^λ_{μσ}.

pub use crate::metric::{Connection, Curvature};

#[cfg(test)]
mod tests {
    use symrs::{Expr, Symbol};

    use super::{Connection, Curvature};
    use crate::scalar::{is_zero, negate, normalize, scale};
    use crate::{CoordinateTensor, MetricTensor};

    #[test]
    fn metric_methods_return_contractions_and_affine_geodesic_residuals() {
        let sphere = MetricTensor::sphere2(Expr::integer(1)).unwrap();
        assert!(!sphere.ricci_tensor().unwrap().is_zero());
        assert_expr(&sphere.ricci_scalar().unwrap(), Expr::integer(2));
        assert!(sphere.einstein_tensor().unwrap().is_zero());
        assert_expr(&sphere.kretschmann_scalar().unwrap(), Expr::integer(4));
        let jet = |order, coordinate: &str| {
            Expr::apply(
                "Derivative",
                [
                    Expr::integer(order),
                    Expr::symbol(coordinate),
                    Expr::symbol("u"),
                ],
            )
        };
        let chart = crate::Chart::new(vec![Symbol::new("x")]).unwrap();
        let metric =
            MetricTensor::new(chart, vec![vec![Expr::pow(Expr::symbol("x"), 2).unwrap()]]).unwrap();
        let residuals = metric.geodesic_equations(&Symbol::new("u")).unwrap();
        assert_expr(
            &residuals[0],
            Expr::add([
                jet(2, "x"),
                Expr::mul([
                    Expr::pow(jet(0, "x"), -1).unwrap(),
                    Expr::pow(jet(1, "x"), 2).unwrap(),
                ]),
            ]),
        );
        let conditions = residuals[0].domain_conditions();
        assert!(conditions.contains(&symrs::DomainCondition::NonZero(jet(0, "x"))));
        assert!(conditions.contains(&symrs::DomainCondition::NonZero(
            Expr::pow(jet(0, "x"), 2).unwrap()
        )));
    }

    #[test]
    fn unit_sphere_has_scalar_two_and_metric_compatibility() {
        let metric = MetricTensor::sphere2(Expr::integer(1)).unwrap();
        let connection = metric.connection().unwrap();
        let curvature = metric.curvature().unwrap();
        assert_expr(curvature.ricci_scalar(), Expr::integer(2));
        assert_expr(&curvature.kretschmann().unwrap(), Expr::integer(4));
        assert!(curvature.einstein().unwrap().is_zero());
        assert!(
            connection
                .covariant_derivative(&metric.covariant_tensor().unwrap())
                .unwrap()
                .is_zero()
        );
        let gamma = connection.christoffel_second();
        let theta = Expr::symbol("theta");
        assert_expr(
            gamma.component(&[0, 1, 1]).unwrap(),
            negate(Expr::mul([
                Expr::apply("sin", [theta.clone()]),
                Expr::apply("cos", [theta]),
            ])),
        );
    }

    #[test]
    fn schwarzschild_is_vacuum_and_has_the_exact_kretschmann_scalar() {
        let mass = Expr::symbol("M");
        let metric = MetricTensor::schwarzschild(mass.clone()).unwrap();
        let curvature = Curvature::new(&metric).unwrap();
        let ricci = curvature.ricci();
        assert!(ricci.is_zero(), "Ricci: {ricci:?}");
        assert!(curvature.einstein().unwrap().is_zero());
        let expected = Expr::mul([
            Expr::integer(48),
            Expr::pow(mass, 2).unwrap(),
            Expr::pow(Expr::symbol("r"), -6).unwrap(),
        ]);
        assert_expr(&metric.kretschmann_scalar().unwrap(), expected);
        for axis in [0, 3] {
            let vector = CoordinateTensor::vector(
                metric.chart().clone(),
                (0..4)
                    .map(|i| Expr::integer(i64::from(i == axis)))
                    .collect(),
            )
            .unwrap();
            assert!(metric.is_killing(&vector).unwrap());
        }
    }

    #[test]
    fn flrw_einstein_components_match_both_friedmann_equations() {
        let time = Expr::symbol("t");
        let jet = |order| {
            Expr::apply(
                "Derivative",
                [Expr::integer(order), Expr::symbol("a"), time.clone()],
            )
        };
        let r2 = Expr::pow(Expr::symbol("r"), 2).unwrap();
        let inverse_a2 = Expr::pow(jet(0), -2).unwrap();
        let adot2 = Expr::pow(jet(1), 2).unwrap();
        for k in [-1, 0, 1] {
            let metric = MetricTensor::flrw(&Symbol::new("a"), k).unwrap();
            let curvature = Curvature::new(&metric).unwrap();
            let einstein = curvature.einstein().unwrap();
            let friedmann = Expr::add([adot2.clone(), Expr::integer(k)]);
            assert_expr(
                einstein.component(&[0, 0]).unwrap(),
                scale(Expr::mul([friedmann.clone(), inverse_a2.clone()]), 3, 1),
            );
            let space_scale = negate(Expr::mul([
                inverse_a2.clone(),
                Expr::add([friedmann, scale(Expr::mul([jet(0), jet(2)]), 2, 1)]),
            ]));
            for i in 1..4 {
                assert_expr(
                    einstein.component(&[i, i]).unwrap(),
                    Expr::mul([space_scale.clone(), metric.component(i, i).unwrap()]),
                );
            }
            let expected_rr = Expr::mul([
                space_scale,
                Expr::pow(jet(0), 2).unwrap(),
                Expr::pow(
                    Expr::add([Expr::integer(1), scale(r2.clone(), -i64::from(k), 1)]),
                    -1,
                )
                .unwrap(),
            ]);
            assert_expr(einstein.component(&[1, 1]).unwrap(), expected_rr);
            for i in 0..4 {
                for j in (i + 1)..4 {
                    assert_zero(einstein.component(&[i, j]).unwrap());
                }
            }
            assert!(curvature.weyl().unwrap().is_zero());
        }
    }

    #[test]
    fn geodesic_residuals_and_lie_derivatives_use_coordinate_slot_variance() {
        let metric = MetricTensor::minkowski(2).unwrap();
        let chart = metric.chart();
        let v = CoordinateTensor::vector(chart.clone(), vec![Expr::integer(0), Expr::symbol("x")])
            .unwrap();
        let x = Expr::symbol("x");
        let mixed = CoordinateTensor::from_fn(chart.clone(), 1, 1, |indices| {
            if indices == [0, 1] {
                x.clone()
            } else {
                Expr::integer(0)
            }
        })
        .unwrap();
        assert_expr(
            mixed
                .lie_derivative(&v)
                .unwrap()
                .component(&[0, 1])
                .unwrap(),
            scale(x, 2, 1),
        );
        assert!(!metric.is_killing(&v).unwrap());
        let connection = Connection::new(&metric).unwrap();
        let acceleration = vec![Expr::symbol("d2t"), Expr::symbol("d2x")];
        let residuals = connection
            .geodesic_equations(&[Expr::symbol("dt"), Expr::symbol("dx")], &acceleration)
            .unwrap();
        assert_eq!(residuals, acceleration);
        assert_expr(
            connection
                .covariant_derivative(&mixed)
                .unwrap()
                .component(&[0, 1, 1])
                .unwrap(),
            Expr::integer(1),
        );
    }

    #[test]
    fn pp_wave_has_nonzero_curvature_even_with_zero_scalar_invariants() {
        let x2 = Expr::pow(Expr::symbol("x"), 2).unwrap();
        let y2 = Expr::pow(Expr::symbol("y"), 2).unwrap();
        let metric = MetricTensor::pp_wave(Expr::add([x2, negate(y2)])).unwrap();
        let curvature = Curvature::new(&metric).unwrap();
        assert!(curvature.ricci().is_zero());
        assert_expr(
            curvature
                .riemann_covariant()
                .unwrap()
                .component(&[0, 2, 0, 2])
                .unwrap(),
            Expr::integer(-1),
        );
        assert_expr(
            curvature
                .riemann_covariant()
                .unwrap()
                .component(&[0, 3, 0, 3])
                .unwrap(),
            Expr::integer(1),
        );
        assert_zero(&curvature.kretschmann().unwrap());
    }

    #[test]
    fn static_de_sitter_and_anti_de_sitter_have_opposite_constant_curvatures() {
        let radius = Expr::integer(2);
        for (metric, expected) in [
            (MetricTensor::de_sitter(radius.clone()), 3),
            (MetricTensor::anti_de_sitter(radius), -3),
        ] {
            let curvature = Curvature::new(&metric.unwrap()).unwrap();
            assert_expr(curvature.ricci_scalar(), Expr::integer(expected));
            assert!(curvature.weyl().unwrap().is_zero());
        }
    }

    fn assert_expr(actual: &Expr, expected: Expr) {
        let difference = normalize(Expr::add([actual.clone(), negate(expected.clone())])).unwrap();
        assert!(
            is_zero(&difference),
            "actual: {actual}; expected: {expected}; residual: {difference}"
        );
    }

    fn assert_zero(actual: &Expr) {
        assert!(is_zero(actual), "expected zero; got {actual}");
    }
}
