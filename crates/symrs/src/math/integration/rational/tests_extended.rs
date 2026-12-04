use super::*;

#[test]
fn exact_coefficients_constants_zero_and_variable_checks() {
    let x = Symbol::new("x");
    let y = Symbol::new("y");
    let constant = rational_function(polynomial_integers(&x, &[7]), Polynomial::one());
    checked_integral(&constant, &y);
    checked_integral(&RationalFunction::zero(), &x);

    let large = BigInt::from(1_u8) << 300usize;
    let large_coefficient = BigRational::new(large, BigInt::from(7));
    let function = rational_function(
        polynomial(&x, std::slice::from_ref(&large_coefficient)),
        polynomial_integers(&x, &[0, 1]),
    );
    let integral = checked_integral(&function, &x);
    assert_eq!(
        integral.logarithmic_terms()[0].coefficient(),
        &large_coefficient
    );

    let function_in_x = rational_function(Polynomial::one(), polynomial_integers(&x, &[0, 1]));
    assert!(matches!(
        integrate_rational(&function_in_x, &y),
        Err(IntegrationError::VariableMismatch { .. })
    ));
}

#[test]
fn integrates_polynomial_numerator_above_previous_degree_limit_exactly() {
    let x = Symbol::new("x");
    let mut numerator_coefficients = vec![BigRational::zero(); 130];
    numerator_coefficients[129] = BigRational::one();
    let numerator = polynomial(&x, &numerator_coefficients);
    let function = rational_function(numerator.clone(), Polynomial::one());
    let previous_default = RationalIntegrationLimits {
        max_degree: 128,
        ..RationalIntegrationLimits::default()
    };
    assert!(matches!(
        integrate_rational_with_limits(&function, &x, previous_default),
        Err(IntegrationError::ResourceLimit {
            resource: IntegrationResource::Degree,
            limit: 128,
        })
    ));
    let integral = checked_integral(&function, &x);

    let mut expected_coefficients = vec![BigRational::zero(); 131];
    expected_coefficients[130] = rational(1, 130);
    let expected = polynomial(&x, &expected_coefficients);
    assert_eq!(
        integral.rational_part(),
        &RationalFunction::from_polynomial(expected)
    );
}

#[test]
fn reduced_rational_domain_does_not_invent_source_holes() {
    let x = Symbol::new("x");
    let numerator = polynomial_integers(&x, &[-1, 0, 1]);
    let original_denominator = polynomial_integers(&x, &[-2, 1, 1]);
    let function = rational_function(numerator, original_denominator.clone());
    let reduced_denominator = polynomial_integers(&x, &[2, 1]);
    assert_eq!(function.denominator(), &reduced_denominator);

    let integral = checked_integral(&function, &x);
    assert!(
        integral
            .domain_requirements()
            .contains(&reduced_denominator)
    );
    assert!(
        !integral
            .domain_requirements()
            .contains(&original_denominator)
    );

    let source_x = Expr::symbol("x");
    let source_factor = Expr::add([source_x, Expr::integer(-1)]);
    let source = Expr::mul([
        source_factor.clone(),
        Expr::pow(source_factor, -1).expect("nonzero guard on reciprocal"),
    ]);
    assert!(!source.domain_conditions().is_empty());
    let algebraic_value = RationalFunction::from_expr_algebraic(&source).unwrap();
    let source_integral = checked_integral(&algebraic_value, &x);
    assert!(source_integral.domain_requirements().is_empty());
}

#[test]
fn integrates_nonsquare_irreducibles_and_reports_resource_limits() {
    let x = Symbol::new("x");
    let irreducible = rational_function(Polynomial::one(), polynomial_integers(&x, &[2, 0, 1]));
    checked_integral(&irreducible, &x);

    let reciprocal_x = rational_function(Polynomial::one(), polynomial_integers(&x, &[0, 1]));
    let degree_limits = RationalIntegrationLimits {
        max_degree: 0,
        ..RationalIntegrationLimits::default()
    };
    assert!(matches!(
        integrate_rational_with_limits(&reciprocal_x, &x, degree_limits),
        Err(IntegrationError::ResourceLimit {
            resource: IntegrationResource::Degree,
            ..
        })
    ));

    let two_poles = rational_function(Polynomial::one(), polynomial_integers(&x, &[0, -1, 1]));
    let dimension_limits = RationalIntegrationLimits {
        max_partial_fraction_dimension: 1,
        ..RationalIntegrationLimits::default()
    };
    assert!(matches!(
        integrate_rational_with_limits(&two_poles, &x, dimension_limits),
        Err(IntegrationError::ResourceLimit {
            resource: IntegrationResource::PartialFractionDimension,
            ..
        })
    ));
}

#[test]
fn reports_distinct_stage_timings() {
    let x = Symbol::new("x");
    let function = rational_function(Polynomial::one(), polynomial_integers(&x, &[0, -1, 1]));
    let (integral, timings) = integrate_rational_with_timings(&function, &x).unwrap();
    integral.verify_derivative(&function).unwrap();
    assert!(timings.denominator_processing > Duration::ZERO);
    assert!(timings.factor_extraction > Duration::ZERO);
    assert!(timings.partial_fraction_setup > Duration::ZERO);
    assert!(timings.coefficient_solving > Duration::ZERO);
    assert!(timings.antiderivative_construction > Duration::ZERO);
    assert!(timings.derivative_certification > Duration::ZERO);
}
