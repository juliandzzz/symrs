use std::collections::BTreeMap;

use symrs_algebra::BinaryPrecision;
use symrs_algebra::ball::RealBall;

use super::{
    FormalPrimitive, ObstructionWitness, QuadraticChart, integrate_formal, integrate_with_chart,
};
use crate::{DomainCondition, Expr, Symbol, exp, ln, sin};

#[test]
fn by_parts_binds_the_original_product_and_composes_with_substitution() {
    let var = Symbol::new("x");
    let x = Expr::from(&var);
    let u = Symbol::new("u");
    let t = Expr::from(&u);
    let part = super::integrate_by_parts(&t, &exp(&t), &u).unwrap();
    assert!(
        part.certificate()
            .verify_for(&(&t * exp(&t)), &u, part.expression())
    );
    let square = x.pow_i64(2).unwrap();
    let source = 2 * &x * exp(&square);
    let result = super::substitute_integral(&source, &var, &square, &u).unwrap();
    assert_eq!(result.expression(), &exp(&square));
    assert!(
        result
            .certificate()
            .verify_for(&source, &var, result.expression())
    );
    let dv = 2 * &x * result.expression();
    let composed = super::integrate_by_parts(&square, &dv, &var).unwrap();
    assert!(
        composed
            .certificate()
            .verify_for(&(&square * dv), &var, composed.expression())
    );
}

#[test]
fn by_parts_does_not_misattribute_subintegral_obstructions() {
    let var = Symbol::new("x");
    let x = Expr::from(&var);
    let gaussian = exp(-x.pow_i64(2).unwrap());
    // x exp(-x²) is elementary even though dv alone is not.
    assert!(matches!(
        super::integrate_by_parts(&x, &gaussian, &var),
        Err(ObstructionWitness::Guidance(_))
    ));
}

#[test]
fn substitution_cancels_the_jacobian_but_preserves_source_holes() {
    let var = Symbol::new("x");
    let x = Expr::from(&var);
    let u = Symbol::new("u");
    let inner = x.pow_i64(2).unwrap() + &x;
    let hole = DomainCondition::NonZero(&x - 3);
    let source = ((2 * &x + 1) * crate::cos(&inner)).with_domain_condition(hole.clone());
    let result = super::substitute_integral(&source, &var, &inner, &u).unwrap();
    assert_eq!(result.expression(), &sin(inner).with_domain_condition(hole));
    assert!(result.verify());
}

#[test]
fn substitution_preserves_composite_powers_and_pulls_back_log_guards() {
    let var = Symbol::new("x");
    let x = Expr::from(&var);
    let u = Symbol::new("u");
    let inner = x.pow_i64(2).unwrap() + 1;
    for power in [6, -1] {
        let source = 2 * &x * inner.pow_i64(power).unwrap();
        let result = super::substitute_integral(&source, &var, &inner, &u).unwrap();
        assert!(result.verify());
        assert!(!result.expression().contains_symbol(&u));
        if power == -1 {
            assert!(
                result
                    .validity_conditions()
                    .contains(&DomainCondition::NonZero(inner.clone()))
            );
        }
    }
}

#[test]
fn substitution_rejects_capture_constant_maps_and_residual_variables() {
    let var = Symbol::new("x");
    let x = Expr::from(&var);
    let u = Symbol::new("u");
    let t = Expr::from(&u);
    let square = x.pow_i64(2).unwrap();
    for (source, inner, symbol) in [
        (&x, &square, &var),
        (&(&t * &x), &square, &u),
        (&x, &(&t * &x), &u),
        (&x, &Expr::integer(1), &u),
        (&exp(&square), &square, &u),
    ] {
        assert!(matches!(
            super::substitute_integral(source, &var, inner, symbol),
            Err(ObstructionWitness::Guidance(_))
        ));
    }
}

#[test]
fn complementary_inverse_angles_have_an_exact_product_primitive() {
    use crate::math::{REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, real_arccos, real_arcsin};

    let variable = Symbol::new("x");
    let x = Expr::from(&variable);
    let source = real_arcsin(x.clone()) * real_arccos(x.clone());
    let crate::math::risch::RischOutcome::Elementary(candidate) =
        crate::math::risch::integrate_liouvillian(&source, &variable).unwrap()
    else {
        panic!("expected an elementary inverse-angle product");
    };
    assert!(
        FormalPrimitive::certify(&source, &variable, candidate)
            .unwrap()
            .verify()
    );
    let primitive = integrate_formal(&source, &variable).unwrap();
    assert!(
        primitive
            .certificate()
            .verify_for(&source, &variable, primitive.expression())
    );
    assert!(
        primitive
            .validity_conditions()
            .contains(&DomainCondition::predicate(
                REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [x.clone()]
            ))
    );
    assert_eq!(
        FormalPrimitive::certify(&source, &variable, primitive.expression() - 2 * x),
        Err(ObstructionWitness::UnverifiedDerivative)
    );
}

#[test]
fn derivative_proof_binds_source_variable_formula_and_holes() {
    let variable = Symbol::new("x");
    let x = Expr::from(&variable);
    let hole = DomainCondition::NonZero(&x - 3);
    let source = (2 * &x).with_domain_condition(hole.clone());
    let square = x.pow_i64(2).unwrap();
    let primitive = FormalPrimitive::certify(&source, &variable, square.clone()).unwrap();
    assert!(primitive.validity_conditions().contains(&hole));
    let proof = primitive.certificate();
    assert!(proof.verify_for(&source, &variable, primitive.expression()));
    assert!(!proof.verify_for(&source, &variable, &square));
    assert!(!proof.verify_for(&source, &Symbol::new("z"), primitive.expression()));
    assert!(!proof.verify_for(&x, &variable, primitive.expression()));
    assert_eq!(
        FormalPrimitive::certify(&source, &variable, square + &x),
        Err(ObstructionWitness::UnverifiedDerivative)
    );
    let precision = BinaryPrecision::new(192).unwrap();
    let at = |n: i64| BTreeMap::from([(variable.clone(), RealBall::from_integer(n, precision))]);
    assert!(proof.spot_check(&at(2), precision).unwrap().is_zero());
    assert!(proof.spot_check(&at(3), precision).is_err());
}

#[test]
fn local_atan_identity_does_not_remove_the_chart_boundary() {
    let variable = Symbol::new("x");
    let x = Expr::from(&variable);
    let source = -(&x * &x + 1).pow_i64(-1).unwrap();
    let candidate = Expr::arctan(x.pow_i64(-1).unwrap());
    let primitive = FormalPrimitive::certify(&source, &variable, candidate).unwrap();
    assert!(
        primitive
            .validity_conditions()
            .contains(&DomainCondition::NonZero(x))
    );
    assert!(primitive.verify());
}

#[test]
fn affine_pivot_and_original_guard_survive_cancellation() {
    let variable = Symbol::new("x");
    let x = Expr::from(&variable);
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let divisor = &a * &x + &b;
    let hole = DomainCondition::NonZero(&b - 3);
    let source = divisor
        .pow_i64(-1)
        .unwrap()
        .with_domain_condition(hole.clone());
    let primitive = integrate_formal(&source, &variable).unwrap();
    assert!(primitive.verify());
    for condition in [
        DomainCondition::NonZero(a),
        DomainCondition::NonZero(divisor),
        hole,
    ] {
        assert!(
            primitive.validity_conditions().contains(&condition),
            "{condition:?}"
        );
    }
    let specialized = integrate_formal(&b.pow_i64(-1).unwrap(), &variable).unwrap();
    assert!(specialized.verify());
    assert_eq!(specialized.expression(), &x.div(&b).unwrap());
}

#[test]
fn quadratic_pivots_are_lazy_and_sign_specific() {
    let variable = Symbol::new("x");
    let x = Expr::from(&variable);
    let a = Expr::symbol("a");
    let q = &x * &x + &a;
    let source = q.pow_i64(-1).unwrap();
    let precision = BinaryPrecision::new(160).unwrap();
    for (chart, sign) in [
        (QuadraticChart::Conjugate, 1_i64),
        (QuadraticChart::RealPoles, -1),
    ] {
        let primitive = integrate_with_chart(&source, &variable, chart).unwrap();
        assert!(primitive.verify());
        assert!(
            primitive
                .validity_conditions()
                .contains(&DomainCondition::NonZero(a.clone()))
        );
        let point = |n: i64| {
            BTreeMap::from([
                (variable.clone(), RealBall::from_integer(3, precision)),
                (Symbol::new("a"), RealBall::from_integer(n, precision)),
            ])
        };
        let check = |n| primitive.certificate().spot_check(&point(n), precision);
        assert!(check(2 * sign).unwrap().contains_zero());
        assert!(check(-2 * sign).is_err());
        assert!(check(0).is_err());
    }
    let logarithmic = integrate_formal(&(2 * &x * &source), &variable).unwrap();
    assert!(logarithmic.verify());
    assert!(
        !logarithmic
            .validity_conditions()
            .contains(&DomainCondition::NonZero(a))
    );
    let repeated = integrate_formal(&x.pow_i64(-2).unwrap(), &variable).unwrap();
    assert!(repeated.verify());
}

#[test]
fn mixed_numerator_and_repeated_quadratic_replay_after_division() {
    let variable = Symbol::new("x");
    let x = Expr::from(&variable);
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let numerator = x.pow_i64(4).unwrap() + &a * &x + 1;
    for denominator in [(&x + &b).pow_i64(2).unwrap(), &a * &x * &x + &b * &x + 5] {
        let source = numerator.div(&denominator).unwrap();
        let primitive = integrate_formal(&source, &variable).unwrap();
        assert!(primitive.verify());
    }
}

#[test]
fn corrected_presentation_is_recertified() {
    let variable = Symbol::new("x");
    let x = Expr::from(&variable);
    let candidate = ln(exp(&x)) + sin(Expr::integer(0)) + Expr::arctan(Expr::integer(0)) + 43;
    let proof = FormalPrimitive::certify(&Expr::integer(1), &variable, candidate).unwrap();
    let compact = proof.canonicalized().unwrap();
    assert_eq!(compact.expression().without_conditions(), x);
    assert!(compact.verify());
}

#[test]
fn normalized_dependencies_keep_original_statement_and_domain() {
    let variable = Symbol::new("x");
    let x = Expr::from(&variable);
    let dependency = ln(&x * &x - 1) - ln(&x - 1) - ln(&x + 1);
    let result = integrate_formal(&dependency, &variable).unwrap();
    assert_eq!(result.integrand(), &dependency);
    assert!(result.expression().is_zero());
    assert!(!result.validity_conditions().is_empty());
    assert!(result.verify());
}

#[test]
fn closed_log_relation_is_eliminated_before_linearity_hides_it() {
    let x = Symbol::new("x");
    let source = ln(Expr::integer(6)) - ln(Expr::integer(2)) - ln(Expr::integer(3));
    let primitive = integrate_formal(&source, &x).unwrap();
    assert!(primitive.expression().is_zero());
    assert!(primitive.verify());
}

#[test]
fn sign_definite_discriminant_selects_the_nonempty_chart() {
    let variable = Symbol::new("x");
    let x = Expr::from(&variable);
    let a = Expr::symbol("a");
    let source = (&x * &x - &a * &a).pow_i64(-1).unwrap();
    let primitive = integrate_formal(&source, &variable).unwrap();
    let precision = BinaryPrecision::new(96).unwrap();
    let bindings = BTreeMap::from([
        (variable, RealBall::from_integer(3, precision)),
        (Symbol::new("a"), RealBall::from_integer(1, precision)),
    ]);
    assert!(
        primitive
            .certificate()
            .spot_check(&bindings, precision)
            .unwrap()
            .contains_zero()
    );
    assert!(primitive.verify());
}

#[test]
fn unknown_function_is_not_a_non_elementarity_proof() {
    let variable = Symbol::new("x");
    let x = Expr::from(&variable);
    let unknown = Expr::apply("unknown", [x.clone()]);
    assert!(matches!(
        integrate_formal(&unknown, &variable),
        Err(ObstructionWitness::Unsupported(_))
    ));
    let gaussian = exp(-(&x * &x));
    let Err(ObstructionWitness::NonElementary { certificate, .. }) =
        integrate_formal(&gaussian, &variable)
    else {
        panic!("expected a verified obstruction for exp(-x^2)");
    };
    assert!(certificate.verify().unwrap());
}

#[test]
fn charlwood_and_carlson_primitives_replay_on_the_original_domain() {
    let variable = Symbol::new("x");
    // Charlwood P2 (elementary) and A39 (Carlson).
    for (input, special) in [
        ("x*arcsin(x)*sqrt(1-x^2)^-1", false),
        ("arcsin(x*sqrt(1-x^2))", true),
    ] {
        let source = crate::parse_expr(input).unwrap();
        let primitive = integrate_formal(&source, &variable).unwrap();
        assert!(
            primitive
                .certificate()
                .verify_for(&source, &variable, primitive.expression())
        );
        assert_eq!(primitive.expression().subexprs().any(|node| matches!(node.view(),
            crate::ExprView::Function { function, .. } if function.name().starts_with("Carlson")
        )), special);
    }
}

#[test]
fn normalized_obstruction_binds_the_reduced_tower_and_keeps_source_guards() {
    let variable = Symbol::new("x");
    let x = Expr::from(&variable);
    let dependency = ln(&x * &x - 1) - ln(&x - 1) - ln(&x + 1);
    let gaussian = exp(-(&x * &x));
    let source = &dependency + &gaussian;
    let normalized = super::structure::normalize(&source, &variable).unwrap();
    assert_eq!(normalized.without_conditions(), gaussian);
    let Err(ObstructionWitness::NonElementary {
        certificate,
        conditions,
    }) = integrate_formal(&source, &variable)
    else {
        panic!("expected a verified obstruction on the common log domain");
    };
    assert!(!conditions.is_empty());
    assert_eq!(conditions, normalized.domain_conditions());
    assert_eq!(certificate.validity_conditions(), conditions);
    let tower = certificate.tower();
    assert!(
        certificate
            .verify_for(tower, &tower.encode(&gaussian).unwrap())
            .unwrap()
    );
    assert!(
        !certificate
            .verify_for(tower, &tower.encode(&x).unwrap())
            .unwrap()
    );
}
