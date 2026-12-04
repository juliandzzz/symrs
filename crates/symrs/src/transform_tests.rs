use super::*;
use crate::math::integrate_rational;
use crate::{Polynomial, Symbol};
use num_bigint::BigInt;

fn x() -> Expr {
    Expr::symbol("x")
}

fn inverse(expression: Expr) -> Expr {
    Expr::pow(expression, BigInt::from(-1)).expect("symbolic inverse is representable")
}

fn checked(source: &Expr) -> CheckedTransformation {
    rational_cancellation(source).expect("rational cancellation should check")
}

#[test]
fn cancels_polynomials_and_keeps_removable_holes() {
    let x = x();
    let x_squared = Expr::pow(x.clone(), 2).expect("positive power");
    let numerator = Expr::add([x_squared, Expr::integer(-1)]);
    let denominator = Expr::add([x.clone(), Expr::integer(-1)]);
    let quotient = Expr::mul([numerator, inverse(denominator.clone())]);
    let result = checked(&quotient);
    let expected = Expr::add([x.clone(), Expr::integer(1)])
        .with_domain_condition(DomainCondition::NonZero(denominator.clone()));
    assert_eq!(result.target(), &expected);
    assert_eq!(
        result.required_conditions(),
        &[DomainCondition::NonZero(denominator)]
    );
    let CheckedEvidence::RationalPolynomialIdentity(evidence) = result.evidence() else {
        panic!("direct cancellation should have polynomial evidence")
    };
    assert_eq!(
        evidence.source_cross_product(),
        evidence.target_cross_product()
    );

    let parameter = Expr::symbol("a");
    let difference = Expr::add([x.clone(), Expr::mul([Expr::integer(-1), parameter])]);
    let ratio = Expr::mul([difference.clone(), inverse(difference.clone())]);
    let parameter_result = checked(&ratio);
    assert_eq!(
        parameter_result.target(),
        &Expr::integer(1).with_domain_condition(DomainCondition::NonZero(difference),)
    );

    let sum_of_squares = Expr::add([Expr::pow(x, 2).expect("positive power"), Expr::integer(1)]);
    let square_ratio = Expr::mul([sum_of_squares.clone(), inverse(sum_of_squares.clone())]);
    let square_result = checked(&square_ratio);
    assert_eq!(
        square_result.target(),
        &Expr::integer(1).with_domain_condition(DomainCondition::NonZero(sum_of_squares),)
    );
}

#[test]
fn x_over_x_retains_the_nonzero_assumption() {
    let x = x();
    let source = Expr::mul([x.clone(), inverse(x.clone())]);
    let result = checked(&source);
    let nonzero = DomainCondition::NonZero(x);
    assert_eq!(
        source,
        Expr::integer(1).with_domain_condition(nonzero.clone())
    );
    assert_eq!(result.required_conditions(), std::slice::from_ref(&nonzero));
    assert_eq!(
        result.target(),
        &Expr::integer(1).with_domain_condition(nonzero)
    );
}

#[test]
fn candidates_evidence_and_requirements_are_deterministic() {
    let x = x();
    let denominator = Expr::add([x.clone(), Expr::integer(-1)]);
    let numerator = Expr::add([
        Expr::pow(x.clone(), 2).expect("positive power"),
        Expr::integer(-1),
    ]);
    let source = Expr::mul([numerator, inverse(denominator)]);
    let first = propose_rational_cancellation(&source).expect("candidate");
    let second = propose_rational_cancellation(&source).expect("same candidate");
    assert_eq!(first, second);
    assert_eq!(
        check_transform_candidate(&first).expect("checked result"),
        check_transform_candidate(&second).expect("same checked result"),
    );
}

#[test]
fn rejects_wrong_identities_missing_guards_and_unsupported_predicates() {
    let x = x();
    let wrong = TransformCandidate::new(x.clone(), Expr::add([x.clone(), Expr::integer(1)]), []);
    assert!(matches!(
        check_transform_candidate(&wrong),
        Err(TransformError::UnprovedIdentity { .. })
    ));

    let denominator = Expr::add([x.clone(), Expr::integer(-1)]);
    let quotient = Expr::mul([
        Expr::add([
            Expr::pow(x.clone(), 2).expect("positive power"),
            Expr::integer(-1),
        ]),
        inverse(denominator),
    ]);
    let missing_guard =
        TransformCandidate::new(quotient, Expr::add([x.clone(), Expr::integer(1)]), []);
    assert!(matches!(
        check_transform_candidate(&missing_guard),
        Err(TransformError::InvalidCandidate(
            InvalidCandidateReason::MissingRequiredCondition(_)
        ))
    ));

    let opaque = x.with_domain_condition(DomainCondition::predicate("opaque", []));
    assert!(matches!(
        rational_cancellation(&opaque),
        Err(TransformError::Unsupported(UnsupportedFeature::Predicate(name))) if name == "opaque"
    ));

    let function = Expr::apply("f", [Expr::symbol("x")]);
    assert!(matches!(
        rational_cancellation(&function),
        Err(TransformError::Unsupported(UnsupportedFeature::Function(_)))
    ));
}

#[test]
fn composition_intersects_assumptions_and_requires_shared_syntax() {
    let x = x();
    let denominator = Expr::add([x.clone(), Expr::integer(-1)]);
    let numerator = Expr::add([
        Expr::pow(x.clone(), 2).expect("positive power"),
        Expr::integer(-1),
    ]);
    let source = Expr::mul([numerator, inverse(denominator.clone())]);
    let first = checked(&source);
    let middle = first.target().clone();

    let x_over_x = Expr::mul([x.clone(), inverse(x.clone())]);
    let second_target = Expr::add([x.clone(), x_over_x])
        .with_domain_condition(DomainCondition::NonZero(denominator.clone()));
    let second_conditions = middle
        .domain_conditions()
        .iter()
        .chain(second_target.domain_conditions())
        .cloned()
        .collect::<Vec<_>>();
    let second_candidate =
        TransformCandidate::new(middle.clone(), second_target, second_conditions);
    let second = check_transform_candidate(&second_candidate)
        .expect("second transformation is valid under its own guard");
    let composed = compose_checked_transformations(&first, &second).expect("shared middle");
    let conditions = composed.required_conditions();
    assert!(conditions.contains(&DomainCondition::NonZero(denominator.clone())));
    assert!(conditions.contains(&DomainCondition::NonZero(x.clone())));
    assert_eq!(composed.source(), &source);
    assert_eq!(composed.target(), second.target());
    assert!(matches!(
        composed.evidence(),
        CheckedEvidence::Composition { .. }
    ));

    let unrelated = check_transform_candidate(&TransformCandidate::new(
        Expr::integer(0),
        Expr::integer(0),
        [],
    ))
    .expect("constant identity");
    assert_eq!(
        compose_checked_transformations(&first, &unrelated),
        Err(TransformError::IncompatibleIntermediate),
    );
}

#[test]
fn work_limits_are_distinct_from_failed_proofs() {
    let source = Expr::add([x(), Expr::integer(1)]);
    let limits = TransformLimits {
        max_expression_nodes: 1,
        ..TransformLimits::default()
    };
    assert!(matches!(
        propose_rational_cancellation_with_limits(&source, limits),
        Err(TransformError::ResourceLimited(
            ResourceLimit::ExpressionNodes { .. }
        ))
    ));
}

#[test]
fn integration_client_checks_the_derivative_identity() {
    let x = Expr::symbol("x");
    let x_squared = Expr::pow(x.clone(), 2).expect("positive power");
    let integrand = RationalFunction::new(
        Polynomial::one(),
        Polynomial::from_expr(&x_squared).expect("polynomial denominator"),
    )
    .expect("nonzero polynomial denominator");
    let integral = integrate_rational(&integrand, &Symbol::new("x"))
        .expect("x^-2 has a rational antiderivative");
    let derivative = integral.derivative().expect("differentiate antiderivative");
    let derivative_expression = derivative
        .to_expr()
        .expect("rational derivative expression");
    let product = Expr::mul([x_squared.clone(), derivative_expression]);
    let result = checked(&product);
    assert_eq!(
        result.target(),
        &Expr::integer(1).with_domain_condition(DomainCondition::NonZero(x_squared))
    );
}
