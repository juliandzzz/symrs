use super::*;
use crate::{diff, exp, ln, sin};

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
        integrate_risch(&sin(&coordinate), &x).unwrap(),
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
        integrate_risch(&dependent, &x).unwrap(),
        RischOutcome::Unsupported(RischUnsupported::Extension(_))
    ));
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
fn unrepresented_algebraic_constant_residues_do_not_claim_non_elementarity() {
    let x = Symbol::new("x");
    let coordinate = Expr::from(&x);
    let input = Expr::mul([
        pow(&coordinate, -1),
        pow(&Expr::add([pow(&ln(&coordinate), 2), Expr::from(1)]), -1),
    ]);
    assert_eq!(
        integrate_risch(&input, &x).unwrap(),
        RischOutcome::Unsupported(RischUnsupported::AlgebraicResidues)
    );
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
