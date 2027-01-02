use super::*;
use crate::{diff, exp, ln};

#[test]
fn requested_elementary_integrals_have_exact_derivatives() {
    let x = Symbol::new("x");
    let coordinate = Expr::from(&x);
    let square = pow(&coordinate, 2);
    let mixed = Expr::add([
        Expr::mul([Expr::from(2), coordinate.clone(), exp(&square)]),
        pow(&Expr::mul([coordinate.clone(), ln(&coordinate)]), -1),
    ]);
    let rational_exponential = Expr::mul([
        exp(&coordinate),
        Expr::add([square, Expr::from(1)]),
        pow(&Expr::add([coordinate, Expr::from(1)]), -2),
    ]);
    check_elementary(&mixed, &x);
    check_elementary(&rational_exponential, &x);
}

#[test]
fn required_non_elementary_integrals_have_replayable_distinct_obstructions() {
    let x = Symbol::new("x");
    let coordinate = Expr::from(&x);
    let gaussian = exp(Expr::mul([Expr::from(-1), pow(&coordinate, 2)]));
    let exponential_integral = Expr::mul([exp(&coordinate), pow(&coordinate, -1)]);
    let logarithmic_integral = pow(&ln(&coordinate), -1);
    for integrand in [gaussian, exponential_integral] {
        let certificate = certificate(&integrand, &x);
        assert!(matches!(
            certificate.reason(),
            NonElementaryReason::HyperexponentialRde { exponent: 1, .. }
        ));
    }
    let certificate = certificate(&logarithmic_integral, &x);
    assert!(matches!(
        certificate.reason(),
        NonElementaryReason::NonConstantResidues { .. }
    ));
    assert!(
        !certificate
            .verify_for(certificate.tower(), &RationalFunction::one())
            .unwrap()
    );
}

#[test]
fn reduction_recombines_hermite_terms_distinct_residues_and_laurent_modes() {
    let x = Symbol::new("x");
    let coordinate = Expr::from(&x);
    let t = exp(&coordinate);
    let p = Expr::add([t.clone(), coordinate.clone()]);
    let q = Expr::add([t.clone(), Expr::mul([Expr::from(2), coordinate.clone()])]);
    for pole in 1..=3 {
        let primitive = Expr::add([
            Expr::mul([coordinate.clone(), pow(&p, -pole)]),
            Expr::mul([Expr::from(2), Expr::log_abs(p.clone())]),
            Expr::mul([Expr::from(-3), Expr::log_abs(q.clone())]),
            Expr::mul([coordinate.clone(), pow(&t, -pole)]),
            Expr::mul([coordinate.clone(), pow(&t, pole)]),
        ]);
        check_elementary(&diff(&primitive, &x).unwrap(), &x);
    }
}

#[test]
fn primitive_coefficient_descent_uses_the_logarithmic_growth() {
    let x = Symbol::new("x");
    let coordinate = Expr::from(&x);
    let logarithm = ln(&coordinate);
    let primitive = Expr::add([
        Expr::mul([coordinate.clone(), pow(&logarithm, 2)]),
        pow(&logarithm, 4),
    ]);
    check_elementary(&diff(&primitive, &x).unwrap(), &x);
    let obstruction = Expr::mul([logarithm, pow(&Expr::add([coordinate, Expr::from(1)]), -1)]);
    assert!(matches!(
        certificate(&obstruction, &x).reason(),
        NonElementaryReason::PrimitivePolynomial { degree: 1, .. }
    ));
}

#[test]
fn source_parameters_cannot_alias_generated_tower_coordinates() {
    let x = Symbol::new("x");
    let coordinate = Expr::from(&x);
    let t0 = Expr::symbol("risch::t0");
    let t1 = Expr::symbol("risch::t1");
    for (generator, parameter) in [
        (exp(&coordinate), t0.clone()),
        (ln(&coordinate), t0),
        (exp(exp(&coordinate)), t1),
    ] {
        let input = Expr::add([
            Expr::mul([coordinate.clone(), generator]),
            pow(&parameter, 2),
        ]);
        assert_eq!(
            integrate_risch(&input, &x).unwrap(),
            RischOutcome::Unsupported(RischUnsupported::Expression)
        );
    }
}

#[test]
fn tower_generators_avoid_the_base_and_guard_only_symbols() {
    let x = Symbol::new("risch::t0");
    let coordinate = Expr::from(&x);
    let input = exp(exp(&coordinate)).with_conditions([
        crate::DomainCondition::NonZero(Expr::symbol("risch::t1")),
        crate::DomainCondition::NonZero(Expr::symbol("risch::t3")),
    ]);
    let (tower, encoded) =
        DifferentialTower::from_expression(&input, &x, RischLimits::default()).unwrap();
    for extension in tower.extensions() {
        assert!(!input.contains_symbol(extension.generator()));
    }
    assert_eq!(tower.to_expr(&encoded).unwrap(), input.without_conditions());
    check_elementary(&exp(&coordinate), &x);
    let gaussian = exp(Expr::mul([Expr::from(-1), pow(&coordinate, 2)]))
        .with_conditions(input.domain_conditions().iter().cloned());
    let proof = certificate(&gaussian, &x);
    assert_eq!(
        proof.tower().to_expr(proof.integrand()).unwrap(),
        gaussian.without_conditions()
    );
}

#[test]
fn tower_derivation_checks_nested_dependencies_and_rejects_dependent_generators() {
    let x = Symbol::new("x");
    let coordinate = Expr::from(&x);
    let logarithm = ln(&coordinate);
    let expression = Expr::add([ln(&logarithm), exp(exp(&coordinate))]);
    let (tower, encoding) =
        DifferentialTower::from_expression(&expression, &x, RischLimits::default()).unwrap();
    assert_eq!(tower.extensions().len(), 4);
    assert_eq!(
        tower.differentiate(&encoding).unwrap(),
        tower.encode(&diff(&expression, &x).unwrap()).unwrap()
    );

    let mut tower = DifferentialTower::new(x.clone());
    let coordinate = RationalFunction::variable(x);
    let t = Symbol::new("t");
    tower
        .adjoin(t.clone(), ExtensionKind::Exponential, coordinate.clone())
        .unwrap();
    let dependent = coordinate.add(&coordinate).unwrap();
    assert!(matches!(
        tower.adjoin(Symbol::new("u"), ExtensionKind::Exponential, dependent),
        Err(RischError::Unsupported(RischUnsupported::Extension(_)))
    ));
    assert!(matches!(
        tower.adjoin(
            Symbol::new("u"),
            ExtensionKind::Logarithm,
            RationalFunction::variable(t)
        ),
        Err(RischError::Unsupported(RischUnsupported::Extension(_)))
    ));
}

#[test]
fn base_rde_recovers_generated_solutions_across_poles_and_resonance() {
    let x = Symbol::new("x");
    let coordinate = Expr::from(&x);
    let tower = DifferentialTower::new(x);
    let p = Expr::add([coordinate.clone(), Expr::from(-1)]);
    let q = Expr::add([coordinate.clone(), Expr::from(2)]);
    let multipliers = [
        Expr::mul([q.clone(), pow(&p, -2)]),
        Expr::mul([Expr::from(2), pow(&p, -1)]),
        Expr::mul([Expr::from(-3), pow(&coordinate, -1)]),
    ];
    for multiplier in multipliers {
        let f = tower.encode(&multiplier).unwrap();
        for degree in 0..=4 {
            let candidate = Expr::mul([
                Expr::add([pow(&coordinate, degree), Expr::from(1)]),
                pow(&p, -2),
                pow(&q, -1),
            ]);
            let candidate = tower.encode(&candidate).unwrap();
            let g = tower
                .differentiate(&candidate)
                .unwrap()
                .add(&f.mul(&candidate).unwrap())
                .unwrap();
            let RdeOutcome::Solved(solution) = solve_rde(&tower, &f, &g).unwrap() else {
                panic!("a generated RDE must have its generating solution")
            };
            assert_eq!(
                tower
                    .differentiate(&solution)
                    .unwrap()
                    .add(&f.mul(&solution).unwrap())
                    .unwrap(),
                g
            );
        }
    }
}

#[test]
fn rde_lifts_through_exponential_special_and_normal_denominators() {
    let x = Symbol::new("x");
    let t = Symbol::new("t");
    let x_value = RationalFunction::variable(x.clone());
    let mut tower = DifferentialTower::new(x);
    tower
        .adjoin(t.clone(), ExtensionKind::Exponential, x_value.clone())
        .unwrap();
    let t_value = RationalFunction::variable(t);
    let y = t_value
        .pow(2)
        .unwrap()
        .add(&t_value.reciprocal().unwrap())
        .unwrap()
        .add(
            &t_value
                .add(&x_value)
                .unwrap()
                .pow(2)
                .unwrap()
                .reciprocal()
                .unwrap(),
        )
        .unwrap();
    let g = tower
        .differentiate(&y)
        .unwrap()
        .add(&x_value.mul(&y).unwrap())
        .unwrap();
    let RdeOutcome::Solved(solution) = solve_rde(&tower, &x_value, &g).unwrap() else {
        panic!("constructed tower equation must be solvable")
    };
    assert_eq!(
        tower
            .differentiate(&solution)
            .unwrap()
            .add(&x_value.mul(&solution).unwrap())
            .unwrap(),
        g
    );
}

#[test]
fn resource_limits_and_unrecognized_expressions_are_not_negative_proofs() {
    let x = Symbol::new("x");
    let coordinate = Expr::from(&x);
    assert!(matches!(
        integrate_risch(&Expr::apply("unknown", [coordinate.clone()]), &x).unwrap(),
        RischOutcome::Unsupported(RischUnsupported::Expression)
    ));
    let limits = RischLimits::default().with_max_extensions(0);
    assert!(matches!(
        integrate_risch_with_limits(&exp(&coordinate), &x, limits).unwrap(),
        RischOutcome::Unsupported(RischUnsupported::Limit("tower length"))
    ));
    let limits = RischLimits::default().with_max_rde_degree(0);
    let integrand = Expr::mul([coordinate.clone(), exp(&coordinate)]);
    assert!(matches!(
        integrate_risch_with_limits(&integrand, &x, limits).unwrap(),
        RischOutcome::Unsupported(RischUnsupported::Limit("RDE degree"))
    ));
}

#[test]
fn independent_base_exponentials_form_a_joint_tower_but_dependent_generators_are_rejected() {
    let x = Symbol::new("x");
    let coordinate = Expr::from(&x);
    let square = pow(&coordinate, 2);
    let primitive = Expr::add([exp(&coordinate), exp(&square)]);
    check_elementary(&diff(&primitive, &x).unwrap(), &x);
    let dependent = Expr::add([primitive, exp(Expr::add([coordinate, square]))]);
    assert!(matches!(
        DifferentialTower::from_expression(&dependent, &x, RischLimits::default()),
        Err(RischError::Unsupported(RischUnsupported::Extension(_)))
    ));
    let normalized = super::super::structure::normalize(&dependent, &x).unwrap();
    let (tower, encoded) =
        DifferentialTower::from_expression(&normalized, &x, RischLimits::default()).unwrap();
    assert_eq!(tower.extensions().len(), 2);
    assert!(
        certificate(&dependent, &x)
            .verify_for(&tower, &encoded)
            .unwrap()
    );
}

#[test]
fn nested_primitive_coefficients_use_normal_residue_projection() {
    let x = Symbol::new("x");
    let coordinate = Expr::from(&x);
    let nested = ln(ln(&coordinate));
    let primitive = Expr::add([Expr::mul([coordinate, pow(&nested, 2)]), pow(&nested, 3)]);
    check_elementary(&diff(&primitive, &x).unwrap(), &x);
}

#[test]
fn ambient_rde_can_use_a_logarithm_absent_from_its_input_coordinates() {
    let x = Symbol::new("x");
    let t = Symbol::new("t");
    let coordinate = RationalFunction::variable(x.clone());
    let mut tower = DifferentialTower::new(x);
    tower
        .adjoin(t.clone(), ExtensionKind::Logarithm, coordinate.clone())
        .unwrap();
    assert_eq!(
        solve_rde(
            &tower,
            &RationalFunction::zero(),
            &coordinate.reciprocal().unwrap()
        )
        .unwrap(),
        RdeOutcome::Solved(RationalFunction::variable(t))
    );
}

#[test]
fn conjugate_residues_render_real_arctangents() {
    let x = Symbol::new("x");
    let coordinate = Expr::from(&x);
    let input = Expr::mul([
        pow(&coordinate, -1),
        pow(&Expr::add([pow(&ln(&coordinate), 2), Expr::from(1)]), -1),
    ]);
    check_elementary(&input, &x);
}

#[test]
fn multiple_logarithms_use_independent_residues() {
    let x = Symbol::new("x");
    let coordinate = Expr::from(&x);
    let t = ln(&coordinate);
    let u = ln(Expr::add([coordinate.clone(), Expr::from(1)]));
    for degree in [1, 2, 4] {
        let primitive = Expr::mul([pow(&t, 2), pow(&u, degree)]);
        check_elementary(&diff(&primitive, &x).unwrap(), &x);
    }
    let dependent = Expr::add([t, ln(pow(&coordinate, 2))]);
    assert!(matches!(
        DifferentialTower::from_expression(&dependent, &x, RischLimits::default()),
        Err(RischError::Unsupported(RischUnsupported::Extension(_)))
    ));
    let normalized = super::super::structure::normalize(&dependent, &x).unwrap();
    let RischOutcome::Elementary(primitive) = integrate_risch(&dependent, &x).unwrap() else {
        panic!("the dependent logarithm should reduce to a single generator");
    };
    assert!(
        normalized
            .domain_conditions()
            .iter()
            .all(|guard| primitive.domain_conditions().contains(guard))
    );
    let (tower, encoded) =
        DifferentialTower::from_expression(&normalized, &x, RischLimits::default()).unwrap();
    assert_eq!(tower.extensions().len(), 1);
    assert_eq!(
        tower.encode(&diff(&primitive, &x).unwrap()).unwrap(),
        encoded
    );
}

#[test]
fn limited_integral_checks_the_whole_affine_span() {
    let x = Symbol::new("x");
    let t = RationalFunction::variable(x.clone());
    let a = t.reciprocal().unwrap();
    let b = t
        .add(&RationalFunction::one())
        .unwrap()
        .reciprocal()
        .unwrap();
    let derivative = a.pow(2).unwrap().neg();
    let target = derivative.add(&a).unwrap().sub(&b).unwrap();
    assert!(
        limited_integrate(&x, &target, std::slice::from_ref(&a))
            .unwrap()
            .is_none()
    );
    let (y, c) = limited_integrate(&x, &target, &[a.clone(), b])
        .unwrap()
        .unwrap();
    assert_eq!(y, a);
    assert_eq!(
        c,
        [1, -1].map(|i| num_rational::BigRational::from_integer(i.into()))
    );
}

#[test]
fn higher_degree_conjugate_support_reconstructs_a_rational_ratio() {
    let x = Symbol::new("x");
    let t = ln(Expr::from(&x));
    let ratio = Expr::mul([Expr::add([pow(&t, 2), Expr::from(-1)]), pow(&t, -1)]);
    let primitive = Expr::arctan(ratio);
    check_elementary(&diff(&primitive, &x).unwrap(), &x);
}

#[test]
fn parametric_logarithmic_derivative_recovers_integral_rates_and_rejects_fractional_ones() {
    let x = Symbol::new("x");
    let t = Symbol::new("t");
    let coordinate = RationalFunction::variable(x.clone());
    let mut tower = DifferentialTower::new(x);
    tower
        .adjoin(t.clone(), ExtensionKind::Exponential, coordinate.clone())
        .unwrap();
    let rate = coordinate.pow(2).unwrap();
    let e = RationalFunction::variable(t);
    let y = e.pow(3).unwrap().div(&e.add(&coordinate).unwrap()).unwrap();
    let derivative = tower.differentiate(&y).unwrap().div(&y).unwrap();
    let target = derivative
        .sub(&tower.differentiate(&rate).unwrap())
        .unwrap();
    let (result, n) = parametric_log_derivative(&tower, &target, &rate)
        .unwrap()
        .unwrap();
    assert_eq!(n, -1);
    assert_eq!(result, y);
    let partial = derivative.add(&coordinate).unwrap();
    assert!(
        parametric_log_derivative(&tower, &partial, &rate)
            .unwrap()
            .is_none()
    );
}

#[test]
fn coupled_resonance_uses_preceding_exponential_mode() {
    let x = Symbol::new("x");
    let t = Symbol::new("t");
    let u = Symbol::new("u");
    let coordinate = RationalFunction::variable(x.clone());
    let mut tower = DifferentialTower::new(x);
    tower
        .adjoin(t.clone(), ExtensionKind::Exponential, coordinate.clone())
        .unwrap();
    tower
        .adjoin(u.clone(), ExtensionKind::Logarithm, coordinate.clone())
        .unwrap();
    let g = RationalFunction::variable(t)
        .div(&coordinate)
        .unwrap()
        .mul(&RationalFunction::variable(u))
        .unwrap();
    let f = RationalFunction::one().neg();
    let RdeOutcome::Solved(y) = solve_rde(&tower, &f, &g).unwrap() else {
        panic!("missing resonant solution")
    };
    assert_eq!(tower.differentiate(&y).unwrap().sub(&y).unwrap(), g);
}

#[test]
fn general_coupled_rde_recovers_normal_and_special_poles() {
    use super::polynomial::{monomial, scalar};
    for kind in [ExtensionKind::Exponential, ExtensionKind::Logarithm] {
        let x = Symbol::new("x");
        let t = Symbol::new("t");
        let base = RationalFunction::variable(x.clone());
        let mut tower = DifferentialTower::new(x);
        tower.adjoin(t.clone(), kind, base.clone()).unwrap();
        let coordinate = RationalFunction::variable(t.clone());
        let q = coordinate.add(&base).unwrap();
        let inverse = q.reciprocal().unwrap();
        let logarithmic = tower.differentiate(&q).unwrap().div(&q).unwrap();
        let resonant = logarithmic.mul(&scalar(3)).unwrap().add(&base).unwrap();
        for f in [
            coordinate.clone(),
            inverse.pow(2).unwrap(),
            resonant,
            logarithmic.div(&scalar(2)).unwrap(),
        ] {
            for k in [-2, 0, 3] {
                let y = monomial(&t, k, &base)
                    .unwrap()
                    .add(&inverse.pow(3).unwrap())
                    .unwrap();
                let g = tower
                    .differentiate(&y)
                    .unwrap()
                    .add(&f.mul(&y).unwrap())
                    .unwrap();
                let outcome = solve_rde(&tower, &f, &g).unwrap();
                let RdeOutcome::Solved(solution) = outcome else {
                    panic!("{kind:?}, {k}, {f:?}: {outcome:?}")
                };
                assert_eq!(
                    tower
                        .differentiate(&solution)
                        .unwrap()
                        .add(&f.mul(&solution).unwrap())
                        .unwrap(),
                    g
                );
            }
        }
    }
}

#[test]
fn nested_exponential_modes_decide_elementary_and_obstructed_cases() {
    let x = Symbol::new("x");
    let coordinate = Expr::from(&x);
    for argument in [
        exp(&coordinate),
        pow(&ln(&coordinate), 2),
        pow(&ln(&coordinate), -1),
    ] {
        let primitive = Expr::mul([coordinate.clone(), exp(&argument)]);
        check_elementary(&diff(&primitive, &x).unwrap(), &x);
        let proof = certificate(&exp(&argument), &x);
        assert!(matches!(
            proof.reason(),
            NonElementaryReason::HyperexponentialRde { .. }
        ));
    }
}

#[test]
fn rde_resonance_can_be_above_or_below_apparent_laurent_support() {
    let x = Symbol::new("x");
    let coord = RationalFunction::variable(x.clone());
    let t = Symbol::new("t");
    let mut tower = DifferentialTower::new(x);
    tower
        .adjoin(t.clone(), ExtensionKind::Exponential, coord)
        .unwrap();
    for k in [-4, 5] {
        let y = polynomial::monomial(&t, k, &RationalFunction::one()).unwrap();
        let f = y.reciprocal().unwrap().sub(&polynomial::scalar(k)).unwrap();
        assert_eq!(
            solve_rde(&tower, &f, &RationalFunction::one()).unwrap(),
            RdeOutcome::Solved(y)
        );
    }
}

#[test]
fn sparse_base_rde_does_not_allocate_a_quadratic_ansatz() {
    let x = Symbol::new("x");
    let tower = DifferentialTower::new(x.clone());
    let t = RationalFunction::variable(x);
    for degree in [64, 512, 4096] {
        let y = t.pow(degree).unwrap();
        let g = tower.differentiate(&y).unwrap().add(&y).unwrap();
        assert_eq!(
            solve_rde(&tower, &RationalFunction::one(), &g).unwrap(),
            RdeOutcome::Solved(y)
        );
    }
    let huge = polynomial::scalar(num_bigint::BigInt::from(1) << 100usize)
        .neg()
        .div(&t)
        .unwrap();
    assert!(matches!(
        solve_rde(&tower, &huge, &RationalFunction::one()),
        Err(RischError::Unsupported(RischUnsupported::Limit(_)))
    ));
}

fn pow(base: &Expr, degree: i64) -> Expr {
    Expr::pow(base.clone(), degree).unwrap()
}

fn certificate(expression: &Expr, x: &Symbol) -> Box<NonElementaryCertificate> {
    let RischOutcome::ProvablyNonElementary(certificate) = integrate_risch(expression, x).unwrap()
    else {
        panic!("expected a negative certificate for {expression}")
    };
    assert!(certificate.verify().unwrap());
    certificate
}

fn check_elementary(expression: &Expr, x: &Symbol) {
    let result = integrate_risch(expression, x).unwrap();
    let RischOutcome::Elementary(primitive) = result else {
        panic!("expected an elementary primitive for {expression}, got {result:?}")
    };
    let (tower, encoded) =
        DifferentialTower::from_expression(expression, x, RischLimits::default()).unwrap();
    let derivative = diff(&primitive, x).unwrap();
    assert_eq!(
        tower.encode(&derivative).unwrap(),
        encoded,
        "primitive: {primitive}"
    );
}
