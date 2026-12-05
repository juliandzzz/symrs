//! Exact symbolic analysis of scalar PDEs in two independent variables.

mod analysis;

mod characteristics;
mod determining;
pub mod hirota;
mod jet;
mod lie_symmetry;
pub mod noether;
mod separation;
mod transport;

pub use analysis::PdeAnalysisError;
pub use characteristics::{CharacteristicCurves, CharacteristicSolution, CharacteristicSystem};
pub use determining::polynomial_point_symmetries;
pub use hirota::{ExponentialTerm, SolitonEquation, SolitonError, hirota_d};
pub use jet::{JetAxis, JetCoordinate, JetSpace, SolvedJetEquation};
pub use lie_symmetry::{LiePointSymmetry, LieProlongation, SimilarityAnsatz, SimilarityReduction};
pub use noether::{NoetherCurrent, noether_conservation_law};
pub use separation::{SeparablePde, SeparatedEquation, SeparatedMode};
pub use transport::{
    FirstOrderPde, MAX_PDE_EXPRESSION_NODES, MAX_PDE_RATIONAL_BITS, PdeError, PdeInitialCondition,
    PdeResourceLimit, PdeSolution, PdeSolveOutcome, PdeUnsupported,
    solve_exponential_transport_pde, verify_first_order_pde_solution,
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
        assert!(matches!(
            system.curves(),
            Err(PdeAnalysisError::Unsupported(_))
        ));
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
        assert!(matches!(
            polynomial_point_symmetries(&burgers, 4),
            Err(PdeAnalysisError::ResourceLimit)
        ));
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
