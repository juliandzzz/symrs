//! Exact symbolic analysis of partial differential equations on symmetric jets.

mod analysis;

mod cauchy;
mod characteristics;
pub mod curvilinear;
mod determining;
#[cfg(test)]
mod field_tests;
pub mod hirota;
mod jet;
mod lie_symmetry;
pub mod noether;
pub mod quasilinear;
mod separation;
mod transport;

pub use analysis::{MAX_PDE_EXPRESSION_NODES, MAX_PDE_RATIONAL_BITS, PdeAnalysisError};
pub use cauchy::{solve_heat_initial_value, solve_wave_initial_value};
pub use characteristics::{
    CharacteristicCurves, CharacteristicSolution, CharacteristicSystem,
    solve_transport_initial_value,
};
pub use determining::{DeterminingSystem, JetSystem, polynomial_point_symmetries};
pub use hirota::{ExponentialTerm, SolitonEquation, SolitonError, hirota_d};
pub use jet::{
    FieldJetSpace, JetAxis, JetCoordinate, JetSpace, SecondOrderPdeType, SolvedJetEquation,
};
pub use lie_symmetry::{
    JetGenerator, LiePointSymmetry, LieProlongation, SimilarityAnsatz, SimilarityReduction,
};
pub use noether::{FieldCurrent, NoetherCurrent, noether_conservation_law};
pub use separation::{SeparablePde, SeparatedEquation, SeparatedMode};
pub use transport::{
    FirstOrderPde, PdeError, PdeInitialCondition, PdeResourceLimit, PdeSolution, PdeSolveOutcome,
    PdeUnsupported, solve_exponential_transport_pde, verify_first_order_pde_solution,
};

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use crate::{DomainCondition, Expr, Symbol, substitute};

    use super::analysis::{neg, normal_form, zero};
    use super::*;
    use JetCoordinate::*;

    #[test]
    fn general_characteristic_vector_field_verifies_user_invariants() {
        let coordinates = symbols(["x", "t", "u"]);
        let x = Expr::symbol("x");
        let u = Expr::symbol("u");
        let invariant = Expr::mul([u.clone(), power(x.clone(), -1)]);
        let system =
            CharacteristicSystem::new(coordinates, [x.clone(), Expr::integer(1), u]).unwrap();
        assert_eq!(system.equations().count(), 3);
        let result = system.invariant_residual(&invariant).unwrap();
        assert!(zero(&result), "{result}");
        assert!(
            result
                .domain_conditions()
                .contains(&DomainCondition::NonZero(x))
        );
        let curves = system.curves().unwrap();
        assert_zero(
            system
                .invariant_residual(curves.initial_position())
                .unwrap(),
        );
        assert_zero(system.invariant_residual(curves.initial_value()).unwrap());
    }

    #[test]
    fn transport_and_linear_damping_solve_nonexponential_initial_data() {
        let [x, t, u] = symbols(["x", "t", "u"]);
        let profile = Expr::add([power(Expr::symbol("x"), 2), Expr::integer(1)]);
        for damping in [Expr::integer(0), Expr::integer(3), Expr::symbol("gamma")] {
            let equation = FirstOrderPde::new(
                x.clone(),
                t.clone(),
                u.clone(),
                Expr::integer(2),
                Expr::integer(1),
                Expr::mul([damping, Expr::symbol("u")]),
            );
            let system = CharacteristicSystem::from_first_order(&equation).unwrap();
            let CharacteristicSolution::Explicit(solution) = system.solve(&profile).unwrap() else {
                panic!("expected graph");
            };
            assert!(zero(&system.explicit_residual(&solution).unwrap()));
            let curves = system.curves().unwrap();
            assert_eq!(
                curves.initial_position(),
                &Expr::add([
                    Expr::symbol("x"),
                    Expr::mul([Expr::integer(-2), Expr::symbol("t")])
                ])
            );
        }
    }

    #[test]
    fn equation_style_transport_preserves_shifted_sine_and_combines_exponentials() {
        let [x, t, u] = ["x", "t", "u"].map(Expr::symbol);
        let [xs, ts, us] = symbols(["x", "t", "u"]);
        let equation = FirstOrderPde::new(
            xs,
            ts,
            us,
            Expr::integer(2),
            Expr::integer(1),
            Expr::mul([Expr::integer(3), u]),
        );
        let profile = Expr::apply("sin", [x.clone()]);
        let sine_solution = solve_transport_initial_value(&equation, &profile).unwrap();
        let shifted = Expr::add([x.clone(), Expr::mul([Expr::integer(-2), t.clone()])]);
        let expected = Expr::mul([
            Expr::apply("sin", [shifted]),
            Expr::apply("exp", [Expr::mul([Expr::integer(-3), t.clone()])]),
        ]);
        assert_eq!(sine_solution.expression(), &expected);
        assert_zero(verify_first_order_pde_solution(&equation, &expected).unwrap());
        let rate = Expr::mul([Expr::integer(7), x]);
        let initial_exponential = Expr::mul([Expr::integer(5), Expr::apply("exp", [rate.clone()])]);
        let exponential_solution =
            solve_transport_initial_value(&equation, &initial_exponential).unwrap();
        let exponent = Expr::add([rate, Expr::mul([Expr::integer(-17), t])]);
        assert_eq!(
            exponential_solution.expression(),
            &Expr::mul([Expr::integer(5), Expr::apply("exp", [exponent])])
        );
    }

    #[test]
    fn characteristic_profiles_cover_linear_spatial_drift_and_affine_source() {
        let [x, t] = ["x", "t"].map(Expr::symbol);
        let one = Expr::integer(1);
        let profile = Expr::apply("exp", [x.clone()]);
        let half = Expr::rational(1, 2).unwrap();
        let cases = [
            (
                [x.clone(), one.clone(), Expr::integer(0)],
                Expr::apply(
                    "exp",
                    [Expr::mul([x.clone(), Expr::apply("exp", [neg(t.clone())])])],
                ),
            ),
            (
                [one.clone(), one, x.clone()],
                Expr::add([
                    Expr::apply("exp", [Expr::add([x.clone(), neg(t.clone())])]),
                    Expr::mul([x.clone(), t.clone()]),
                    neg(Expr::mul([half, power(t.clone(), 2)])),
                ]),
            ),
        ];
        for (velocity, expected) in cases {
            let system = CharacteristicSystem::new(symbols(["x", "t", "u"]), velocity).unwrap();
            let CharacteristicSolution::Explicit(candidate) = system.solve(&profile).unwrap()
            else {
                panic!("expected a graph")
            };
            assert_zero(Expr::add([candidate.clone(), neg(expected)]));
            assert_zero(system.explicit_residual(&candidate).unwrap());
        }
    }

    #[test]
    fn characteristic_graph_transports_an_undefined_differentiable_profile() {
        let [x, t] = ["x", "t"].map(Expr::symbol);
        let system = CharacteristicSystem::new(
            symbols(["x", "t", "u"]),
            [Expr::integer(1), Expr::integer(1), Expr::integer(0)],
        )
        .unwrap();
        let solution = system.solve(&Expr::apply("g", [x.clone()])).unwrap();
        assert_eq!(
            solution,
            CharacteristicSolution::Explicit(Expr::apply("g", [Expr::add([x, neg(t)])]))
        );
    }

    #[test]
    fn affine_burgers_graph_is_solved_with_transverse_guard() {
        let [x, t, u] = ["x", "t", "u"].map(Expr::symbol);
        let system = CharacteristicSystem::new(
            symbols(["x", "t", "u"]),
            [u, Expr::integer(1), Expr::integer(0)],
        )
        .unwrap();
        let CharacteristicSolution::Explicit(solution) = system.solve(&x).unwrap() else {
            panic!("expected an explicit graph");
        };
        let transverse = Expr::add([Expr::integer(1), t]);
        assert_eq!(solution, Expr::mul([x, power(transverse.clone(), -1)]));
        assert!(
            solution
                .domain_conditions()
                .contains(&DomainCondition::NonZero(transverse))
        );
        assert_zero(system.explicit_residual(&solution).unwrap());
    }

    #[test]
    fn inviscid_burgers_implicit_solution_is_transverse_on_initial_line() {
        let ux = Expr::symbol("u");
        let system = CharacteristicSystem::new(
            symbols(["x", "t", "u"]),
            [ux.clone(), Expr::integer(1), Expr::integer(0)],
        )
        .unwrap();
        let profile = Expr::add([power(Expr::symbol("x"), 2), Expr::integer(1)]);
        let CharacteristicSolution::Implicit(relation) = system.solve(&profile).unwrap() else {
            panic!("expected implicit graph");
        };
        assert!(zero(&system.invariant_residual(&relation).unwrap()));
        assert!(!relation.domain_conditions().is_empty());
        let at_zero = substitute(
            &relation,
            &HashMap::from([(Expr::symbol("t"), Expr::integer(0))]),
        )
        .unwrap();
        assert_zero(Expr::add([at_zero, neg(ux), profile]));
    }

    #[test]
    fn separated_heat_wave_and_laplace_modes_are_certified() {
        let coordinates = symbols(["x", "t"]);
        let wave_number = Expr::symbol("k");
        let alpha = Expr::symbol("alpha");
        let speed = Expr::symbol("c");
        for equation in [
            SeparablePde::Heat {
                diffusivity: alpha.clone(),
            },
            SeparablePde::Wave { speed },
            SeparablePde::Laplace,
        ] {
            let mode = equation
                .eigenmode(coordinates.clone(), wave_number.clone())
                .unwrap();
            assert!(zero(mode.verification_residual()));
            assert!(zero(
                &equation.residual(&coordinates, &mode.expression()).unwrap()
            ));
            assert_eq!(
                equation
                    .eigenmode(coordinates.clone(), Expr::integer(0))
                    .unwrap()
                    .expression(),
                Expr::integer(1)
            );
        }
        let heat = SeparablePde::Heat {
            diffusivity: alpha.clone(),
        };
        let lambda = Expr::symbol("lambda");
        let separated = heat.separate(coordinates, lambda.clone()).unwrap();
        assert_eq!(
            separated.second_factor_operator(),
            (1, &Expr::mul([alpha, lambda]))
        );
        assert!(matches!(
            heat.eigenmode(symbols(["x", "x"]), wave_number),
            Err(PdeAnalysisError::InvalidCoordinates)
        ));
    }

    #[test]
    fn total_derivative_uses_symmetric_jets_through_order_three() {
        let j = jets();
        let x = Expr::symbol("x");
        let t = Expr::symbol("t");
        let input = Expr::mul([x.clone(), t.clone(), j.coordinate(Uxt)]);
        let dx = j.total_derivative(&input, JetAxis::X).unwrap();
        let dt = j.total_derivative(&input, JetAxis::T).unwrap();
        assert_zero(Expr::add([
            dx,
            neg(Expr::mul([t.clone(), j.coordinate(Uxt)])),
            neg(Expr::mul([x.clone(), t.clone(), j.coordinate(Uxxt)])),
        ]));
        assert_zero(Expr::add([
            dt,
            neg(Expr::mul([x.clone(), j.coordinate(Uxt)])),
            neg(Expr::mul([x, t, j.coordinate(Uxtt)])),
        ]));
        assert!(matches!(
            j.total_derivative(&j.coordinate(Uxxx), JetAxis::X),
            Err(PdeAnalysisError::InvalidJetOrder)
        ));
    }

    #[test]
    fn heat_galilean_prolongation_and_scaling_are_exact() {
        let j = jets();
        let x = Expr::symbol("x");
        let t = Expr::symbol("t");
        let alpha = Expr::symbol("alpha");
        let heat = heat(j.clone(), alpha.clone());
        let galilean = LiePointSymmetry::new(
            Expr::mul([Expr::integer(2), alpha.clone(), t.clone()]),
            Expr::integer(0),
            neg(Expr::mul([x.clone(), j.coordinate(U)])),
        );
        let prolongation = galilean.prolong(&j, 2).unwrap();
        assert_zero(Expr::add([
            prolongation.coefficient(Ux).unwrap().clone(),
            j.coordinate(U),
            Expr::mul([x.clone(), j.coordinate(Ux)]),
        ]));
        assert_zero(Expr::add([
            prolongation.coefficient(Uxx).unwrap().clone(),
            Expr::mul([Expr::integer(2), j.coordinate(Ux)]),
            Expr::mul([x.clone(), j.coordinate(Uxx)]),
        ]));
        assert_zero(Expr::add([
            prolongation.coefficient(Uxt).unwrap().clone(),
            j.coordinate(Ut),
            Expr::mul([x.clone(), j.coordinate(Uxt)]),
            Expr::mul([Expr::integer(2), alpha.clone(), j.coordinate(Uxx)]),
        ]));
        assert_zero(Expr::add([
            prolongation.coefficient(Utt).unwrap().clone(),
            Expr::mul([x.clone(), j.coordinate(Utt)]),
            Expr::mul([Expr::integer(4), alpha, j.coordinate(Uxt)]),
        ]));
        assert!(galilean.is_symmetry(&heat).unwrap());
        assert!(
            LiePointSymmetry::new(
                x.clone(),
                Expr::mul([Expr::integer(2), t]),
                Expr::integer(0)
            )
            .is_symmetry(&heat)
            .unwrap()
        );
        assert!(
            LiePointSymmetry::new(Expr::integer(1), Expr::integer(0), Expr::integer(0))
                .is_symmetry(&heat)
                .unwrap()
        );
        assert!(
            !LiePointSymmetry::new(x, Expr::integer(0), Expr::integer(0))
                .is_symmetry(&heat)
                .unwrap()
        );
    }

    #[test]
    fn lorentz_and_dilation_preserve_wave_equation() {
        let j = jets();
        let x = Expr::symbol("x");
        let t = Expr::symbol("t");
        let c_squared = power(Expr::symbol("c"), 2);
        let wave = SolvedJetEquation::new(
            j.clone(),
            Utt,
            Expr::mul([c_squared.clone(), j.coordinate(Uxx)]),
        )
        .unwrap();
        let lorentz = LiePointSymmetry::new(
            Expr::mul([c_squared, t.clone()]),
            x.clone(),
            Expr::integer(0),
        );
        assert!(lorentz.is_symmetry(&wave).unwrap());
        assert!(
            LiePointSymmetry::new(x, t, Expr::integer(0))
                .is_symmetry(&wave)
                .unwrap()
        );
    }

    #[test]
    fn burgers_density_flux_verify_and_missing_diffusion_is_detected() {
        let j = jets();
        let nu = Expr::symbol("nu");
        let equation = burgers(j.clone(), nu.clone());
        let density = j.coordinate(U);
        let inviscid_flux = Expr::mul([Expr::rational(1, 2).unwrap(), power(density.clone(), 2)]);
        let flux = Expr::add([
            inviscid_flux.clone(),
            neg(Expr::mul([nu, j.coordinate(Ux)])),
        ]);
        assert!(zero(
            &equation.conservation_residual(&density, &flux).unwrap()
        ));
        assert!(!zero(
            &equation
                .conservation_residual(&density, &inviscid_flux)
                .unwrap()
        ));
        assert!(
            LiePointSymmetry::new(Expr::symbol("t"), Expr::integer(0), Expr::integer(1))
                .is_symmetry(&equation)
                .unwrap()
        );
    }

    #[test]
    fn conservation_restriction_can_use_differential_consequences() {
        let j = jets();
        let equation = SolvedJetEquation::new(
            j.clone(),
            Ut,
            neg(Expr::mul([Expr::integer(2), j.coordinate(Ux)])),
        )
        .unwrap();
        let density = j.coordinate(Uxx);
        let flux = Expr::mul([Expr::integer(2), j.coordinate(Uxx)]);
        assert!(zero(
            &equation.conservation_residual(&density, &flux).unwrap()
        ));
        assert_eq!(
            equation.reduce(&j.coordinate(Uttt)).unwrap(),
            Expr::mul([Expr::integer(-8), j.coordinate(Uxxx)])
        );
    }

    #[test]
    fn exact_determining_systems_have_expected_heat_and_burgers_dimensions() {
        let j = jets();
        let heat = heat(j.clone(), Expr::symbol("alpha"));
        let generators = polynomial_point_symmetries(&heat, 2).unwrap();
        assert_eq!(generators.len(), 8);
        assert!(generators.iter().any(|g| {
            let [xi, tau, eta] = g.infinitesimals();
            zero(tau)
                && xi.contains_symbol(j.independent(JetAxis::T))
                && eta.contains_symbol(j.coordinate_symbol(U))
        }));
        let burgers = burgers(j, Expr::integer(2));
        let basis = polynomial_point_symmetries(&burgers, 2).unwrap();
        assert_eq!(basis.len(), 5);
        assert_eq!(polynomial_point_symmetries(&burgers, 4).unwrap().len(), 5);
    }

    #[test]
    fn sine_gordon_has_three_degree_one_point_symmetries() {
        let jet = jets();
        let sine = Expr::apply("sin", [jet.coordinate(U)]);
        let equation = SolvedJetEquation::new(jet.clone(), Uxt, sine.clone()).unwrap();
        let basis = polynomial_point_symmetries(&equation, 1).unwrap();
        assert_eq!(basis.len(), 3);
        let [zero, one] = [Expr::integer(0), Expr::integer(1)];
        for [xi, tau] in [
            [one.clone(), zero.clone()],
            [zero.clone(), one],
            [Expr::symbol("x"), neg(Expr::symbol("t"))],
        ] {
            assert!(
                LiePointSymmetry::new(xi, tau, zero.clone())
                    .is_symmetry(&equation)
                    .unwrap()
            );
        }
        let quadratic = SolvedJetEquation::new(jet, Uxt, power(sine, 2)).unwrap();
        assert!(matches!(
            polynomial_point_symmetries(&quadratic, 1),
            Err(PdeAnalysisError::Unsupported(_))
        ));
    }

    #[test]
    fn tricomi_type_depends_on_position_and_nonlinear_symbols_are_rejected() {
        let [x, y, u] = symbols(["x", "y", "u"]);
        let jet = JetSpace::new(x, y, u).unwrap();
        let rhs = neg(Expr::mul([Expr::symbol("y"), jet.coordinate(Uxx)]));
        let equation = SolvedJetEquation::new(jet.clone(), Utt, rhs).unwrap();
        use SecondOrderPdeType::*;
        assert_eq!(
            equation.classify_second_order(None).unwrap(),
            (Undetermined, neg(Expr::symbol("y")))
        );
        let zero = Expr::integer(0);
        for (height, kind) in [(-1, Hyperbolic), (0, Parabolic), (1, Elliptic)] {
            assert_eq!(
                equation
                    .classify_second_order(Some([&zero, &Expr::integer(height)]))
                    .unwrap(),
                (kind, Expr::integer(-height))
            );
        }
        let nonlinear =
            SolvedJetEquation::new(jet.clone(), Utt, power(jet.coordinate(Uxx), 2)).unwrap();
        assert!(matches!(
            nonlinear.classify_second_order(None),
            Err(PdeAnalysisError::Unsupported(_))
        ));
    }

    #[test]
    fn heat_mode_sum_checks_time_zero_and_dirichlet_traces() {
        let [x, t] = ["x", "t"].map(Expr::symbol);
        let sine = Expr::apply("sin", [x.clone()]);
        let double = Expr::apply("sin", [Expr::mul([Expr::integer(2), x])]);
        let profile = Expr::add([sine.clone(), double.clone()]);
        let zero = Expr::integer(0);
        let pi = Expr::exact_constant(crate::ExactConstant::Pi);
        let solution = solve_heat_initial_value(
            symbols(["x", "t"]),
            Expr::integer(1),
            &profile,
            Some([&zero, &pi]),
        )
        .unwrap();
        let expected = Expr::add([
            Expr::mul([sine, Expr::apply("exp", [neg(t.clone())])]),
            Expr::mul([
                double,
                Expr::apply("exp", [Expr::mul([Expr::integer(-4), t])]),
            ]),
        ]);
        assert_eq!(solution.expression(), &expected);
        assert_eq!(solution.initial_condition().profile(), &profile);
        assert_zero(solution.verification_residual().clone());
        assert!(matches!(
            solve_heat_initial_value(
                symbols(["x", "t"]),
                Expr::integer(1),
                &profile,
                Some([&zero, &Expr::mul([Expr::rational(1, 2).unwrap(), pi])])
            ),
            Err(PdeAnalysisError::VerificationFailed(
                "homogeneous Dirichlet trace"
            ))
        ));
    }

    #[test]
    fn wave_dalembert_checks_displacement_and_velocity() {
        let [x, t] = ["x", "t"].map(Expr::symbol);
        let displacement = power(x.clone(), 2);
        for squared_speed in [1, 2, 4] {
            let speed2 = Expr::integer(squared_speed);
            let solution =
                solve_wave_initial_value(symbols(["x", "t"]), speed2.clone(), &displacement, &x)
                    .unwrap();
            let expected = Expr::add([
                displacement.clone(),
                Expr::mul([speed2, power(t.clone(), 2)]),
                Expr::mul([x.clone(), t.clone()]),
            ]);
            assert_zero(Expr::add([solution.expression().clone(), neg(expected)]));
            assert_eq!(solution.initial_condition().profile(), &displacement);
            assert_eq!(solution.initial_condition().velocity(), Some(&x));
            assert_zero(solution.verification_residual().clone());
        }
    }

    #[test]
    fn exact_traveling_wave_reduction_of_heat_equation() {
        let equation = heat(jets(), Expr::integer(3));
        let translation =
            LiePointSymmetry::new(Expr::integer(2), Expr::integer(1), Expr::integer(0));
        let reduced = translation
            .traveling_wave_reduction(&equation, symbols(["z", "F", "Fp", "Fpp"]))
            .unwrap();
        assert_eq!(
            reduced.ansatz().variable(),
            &Expr::add([
                Expr::symbol("x"),
                Expr::mul([Expr::integer(-2), Expr::symbol("t")])
            ])
        );
        assert_zero(Expr::add([
            reduced.ode_residual().clone(),
            Expr::mul([Expr::integer(2), Expr::symbol("Fp")]),
            Expr::mul([Expr::integer(3), Expr::symbol("Fpp")]),
        ]));
    }

    #[test]
    fn heat_dilation_derives_and_certifies_rational_power_similarity_variable() {
        let equation = heat(jets(), Expr::integer(3));
        let t = Expr::symbol("t");
        let dilation = LiePointSymmetry::new(
            Expr::symbol("x"),
            Expr::mul([Expr::integer(2), t.clone()]),
            Expr::integer(0),
        );
        let ansatz = dilation
            .scaling_profile(&equation, symbols(["z", "F", "Fp", "Fpp"]))
            .unwrap();
        let inverse_t = Expr::pow(t, -1).unwrap();
        let z = Expr::symbol("z");
        let reduction = dilation
            .reduce_invariant_profile(&equation, &ansatz, [z.clone(), Expr::integer(1)], inverse_t)
            .unwrap();
        assert_zero(Expr::add([
            reduction.ode_residual().clone(),
            Expr::mul([Expr::rational(1, 2).unwrap(), z, Expr::symbol("Fp")]),
            Expr::mul([Expr::integer(3), Expr::symbol("Fpp")]),
        ]));
    }

    #[test]
    fn heat_similarity_square_root_preserves_positive_time_branch() {
        let [x, t, z, fp, fpp] = ["x", "t", "z", "Fp", "Fpp"].map(Expr::symbol);
        let half = Expr::rational(1, 2).unwrap();
        let symmetry = LiePointSymmetry::new(
            Expr::mul([half.clone(), x.clone()]),
            t.clone(),
            Expr::integer(0),
        );
        let powers = [
            Expr::apply("principal_power", [t.clone(), neg(half.clone())]),
            power(Expr::apply("sqrt", [t.clone()]), -1),
        ];
        for power in powers {
            let ansatz = SimilarityAnsatz::new(
                symbols(["z", "F", "Fp", "Fpp"]),
                Expr::mul([x.clone(), power]),
                Expr::integer(1),
                Expr::integer(0),
            )
            .unwrap();
            let reduction = symmetry
                .reduce_invariant_profile(
                    &heat(jets(), Expr::integer(1)),
                    &ansatz,
                    [z.clone(), Expr::integer(1)],
                    Expr::pow(t.clone(), -1).unwrap(),
                )
                .unwrap();
            assert_zero(Expr::add([
                reduction.ode_residual().clone(),
                fpp.clone(),
                Expr::mul([half.clone(), fp.clone(), z.clone()]),
            ]));
            assert!(reduction.domain_conditions().any(|condition| *condition
                == DomainCondition::predicate(
                    crate::math::REAL_POSITIVE_DOMAIN_PREDICATE,
                    [t.clone()]
                )));
        }
    }

    #[test]
    fn wave_scaling_reduction_certifies_factor_and_rejects_bad_section() {
        let j = jets();
        let x = Expr::symbol("x");
        let t = Expr::symbol("t");
        let z = Expr::symbol("z");
        let c_squared = Expr::integer(4);
        let wave = SolvedJetEquation::new(
            j.clone(),
            Utt,
            Expr::mul([c_squared.clone(), j.coordinate(Uxx)]),
        )
        .unwrap();
        let scaling = LiePointSymmetry::new(x.clone(), t.clone(), Expr::integer(0));
        let ansatz = SimilarityAnsatz::new(
            symbols(["z", "F", "Fp", "Fpp"]),
            Expr::mul([x, power(t.clone(), -1)]),
            Expr::integer(1),
            Expr::integer(0),
        )
        .unwrap();
        let factor = power(t.clone(), -2);
        let reduced = scaling
            .reduce_invariant_profile(
                &wave,
                &ansatz,
                [z.clone(), Expr::integer(1)],
                factor.clone(),
            )
            .unwrap();
        let expected = Expr::add([
            Expr::mul([Expr::integer(2), z.clone(), Expr::symbol("Fp")]),
            Expr::mul([
                Expr::add([power(z, 2), neg(c_squared)]),
                Expr::symbol("Fpp"),
            ]),
        ]);
        assert_zero(Expr::add([reduced.ode_residual().clone(), neg(expected)]));
        assert!(
            reduced
                .domain_conditions()
                .any(|condition| condition == &DomainCondition::NonZero(t.clone()))
        );
        assert!(matches!(
            scaling.reduce_invariant_profile(
                &wave,
                &ansatz,
                [Expr::symbol("z"), Expr::integer(2)],
                factor
            ),
            Err(PdeAnalysisError::VerificationFailed(_))
        ));
    }

    fn jets() -> JetSpace {
        JetSpace::new(Symbol::new("x"), Symbol::new("t"), Symbol::new("u")).unwrap()
    }

    fn symbols<const N: usize>(names: [&str; N]) -> [Symbol; N] {
        names.map(Symbol::new)
    }

    fn power(base: Expr, exponent: i32) -> Expr {
        Expr::pow(base, exponent).unwrap()
    }

    fn assert_zero(expression: Expr) {
        let normalized = normal_form(expression).unwrap();
        assert!(zero(&normalized), "expected exact zero, got {normalized}");
    }

    fn heat(j: JetSpace, alpha: Expr) -> SolvedJetEquation {
        SolvedJetEquation::new(j.clone(), Ut, Expr::mul([alpha, j.coordinate(Uxx)])).unwrap()
    }

    fn burgers(j: JetSpace, viscosity: Expr) -> SolvedJetEquation {
        SolvedJetEquation::new(
            j.clone(),
            Ut,
            Expr::add([
                Expr::mul([viscosity, j.coordinate(Uxx)]),
                neg(Expr::mul([j.coordinate(U), j.coordinate(Ux)])),
            ]),
        )
        .unwrap()
    }
}
