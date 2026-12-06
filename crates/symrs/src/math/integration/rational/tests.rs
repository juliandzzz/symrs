use super::*;
use crate::polynomial::Monomial;
use std::collections::BTreeMap;
use std::collections::HashMap;

use crate::{DomainCondition, Expr, ExprView};

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
}

fn polynomial(variable: &Symbol, coefficients: &[BigRational]) -> Polynomial {
    let Some(degree) = coefficients
        .iter()
        .rposition(|coefficient| !coefficient.is_zero())
    else {
        return Polynomial::zero();
    };
    let variables = if degree == 0 {
        Vec::new()
    } else {
        vec![variable.clone()]
    };
    let mut terms = BTreeMap::new();
    for (power, coefficient) in coefficients.iter().enumerate() {
        if coefficient.is_zero() {
            continue;
        }
        let exponents = if degree == 0 {
            Vec::new()
        } else {
            vec![u32::try_from(power).expect("test degree fits u32")]
        };
        terms.insert(Monomial(exponents.into_boxed_slice()), coefficient.clone());
    }
    Polynomial { variables, terms }
}

fn polynomial_integers(variable: &Symbol, coefficients: &[i64]) -> Polynomial {
    let coefficients = coefficients
        .iter()
        .map(|coefficient| BigRational::from_integer(BigInt::from(*coefficient)))
        .collect::<Vec<_>>();
    polynomial(variable, &coefficients)
}

fn rational_function(numerator: Polynomial, denominator: Polynomial) -> RationalFunction {
    RationalFunction::new(numerator, denominator).expect("valid test rational function")
}

fn checked_integral(function: &RationalFunction, variable: &Symbol) -> RationalIntegral {
    let integral = integrate_rational(function, variable).expect("supported test integral");
    assert_eq!(integral.derivative().expect("exact derivative"), *function);
    integral
        .verify_derivative(function)
        .expect("exact derivative and domain certificate");
    integral
}

#[test]
fn integrates_required_polynomial_and_pole_examples() {
    let x = Symbol::new("x");
    let one = Polynomial::one();
    let x_poly = polynomial_integers(&x, &[0, 1]);
    let x_minus_one = polynomial_integers(&x, &[-1, 1]);

    let x_cubed = rational_function(polynomial_integers(&x, &[0, 0, 0, 1]), one.clone());
    let cubic_integral = checked_integral(&x_cubed, &x);
    assert_eq!(
        cubic_integral.rational_part(),
        &RationalFunction::from_polynomial(polynomial(
            &x,
            &[
                BigRational::zero(),
                BigRational::zero(),
                BigRational::zero(),
                BigRational::zero(),
                rational(1, 4),
            ],
        ))
    );

    let reciprocal_x = rational_function(one.clone(), x_poly.clone());
    let log_x = checked_integral(&reciprocal_x, &x);
    assert_eq!(log_x.logarithmic_terms().len(), 1);
    assert_eq!(
        log_x.logarithmic_terms()[0].coefficient(),
        &BigRational::one()
    );
    assert_eq!(
        log_x.logarithmic_terms()[0].argument(),
        &polynomial_integers(&x, &[0, 1])
    );

    let half_root_denominator = polynomial(
        &x,
        &[
            BigRational::from_integer(BigInt::from(-1)),
            BigRational::from_integer(BigInt::from(2)),
        ],
    );
    let half_root_function = rational_function(one.clone(), half_root_denominator);
    let half_root_integral = checked_integral(&half_root_function, &x);
    assert_eq!(
        half_root_integral.logarithmic_terms()[0].coefficient(),
        &rational(1, 2)
    );

    let reciprocal_shifted_square =
        rational_function(one.clone(), x_minus_one.mul(&x_minus_one).unwrap());
    let squared_pole_integral = checked_integral(&reciprocal_shifted_square, &x);
    assert_eq!(
        squared_pole_integral.rational_part(),
        &rational_function(
            polynomial(&x, &[BigRational::from_integer(BigInt::from(-1))]),
            x_minus_one.clone(),
        )
    );

    let x_times_x_minus_one = x_poly.mul(&x_minus_one).unwrap();
    let distinct_poles = rational_function(one.clone(), x_times_x_minus_one);
    assert_eq!(
        checked_integral(&distinct_poles, &x)
            .logarithmic_terms()
            .len(),
        2
    );

    let quotient_with_remainder = rational_function(
        polynomial_integers(&x, &[1, 0, 1]),
        polynomial_integers(&x, &[-2, 1]),
    );
    let quotient_integral = checked_integral(&quotient_with_remainder, &x);
    assert_eq!(quotient_integral.logarithmic_terms().len(), 1);
    assert_eq!(
        quotient_integral.logarithmic_terms()[0].coefficient(),
        &BigRational::from_integer(BigInt::from(5))
    );

    let shifted_cubed = x_minus_one
        .mul(&x_minus_one)
        .unwrap()
        .mul(&x_minus_one)
        .unwrap();
    let repeated_pole = rational_function(polynomial_integers(&x, &[3, 2]), shifted_cubed);
    checked_integral(&repeated_pole, &x);
}

#[test]
fn rational_integral_to_expr_preserves_log_abs_domains_and_derivative() {
    let x = Symbol::new("x");
    let x_polynomial = polynomial_integers(&x, &[0, 1]);
    let x_minus_one = polynomial_integers(&x, &[-1, 1]);
    let x_minus_one_squared = x_minus_one.mul(&x_minus_one).unwrap();
    let denominator = x_polynomial.mul(&x_minus_one_squared).unwrap();
    let function = rational_function(polynomial_integers(&x, &[1, 1]), denominator);
    let integral = checked_integral(&function, &x);
    assert_eq!(integral.logarithmic_terms().len(), 2);
    assert_eq!(
        integral.rational_part(),
        &rational_function(polynomial_integers(&x, &[-2]), x_minus_one.clone())
    );

    let expression = integral.to_expr().expect("rational integral converts");
    let mut log_abs_arguments = Vec::new();
    expression.visit_unique(|node| {
        if let ExprView::Function { function, args } = node.view()
            && function.name() == "log_abs"
        {
            log_abs_arguments.extend(args.iter().cloned());
        }
    });
    assert_eq!(log_abs_arguments.len(), 2);
    for argument in &log_abs_arguments {
        assert!(
            expression
                .domain_conditions()
                .contains(&DomainCondition::NonZero(argument.clone()))
        );
    }
    for requirement in integral.domain_requirements() {
        assert!(
            expression
                .domain_conditions()
                .contains(&DomainCondition::NonZero(requirement.to_expr()))
        );
    }

    let derivative = crate::differentiate(&expression, &x).expect("differentiate converted result");
    assert_eq!(
        RationalFunction::from_expr_algebraic(&derivative).expect("rational derivative"),
        function
    );

    let rational_only_function = rational_function(Polynomial::one(), x_minus_one_squared);
    let rational_only_integral = checked_integral(&rational_only_function, &x);
    assert!(rational_only_integral.logarithmic_terms().is_empty());
    let rational_only_expression = rational_only_integral
        .to_expr()
        .expect("rational part converts");
    assert!(
        rational_only_expression
            .domain_conditions()
            .contains(&DomainCondition::NonZero(x_minus_one.to_expr()))
    );
    let rational_only_derivative =
        crate::differentiate(&rational_only_expression, &x).expect("rational part derivative");
    assert_eq!(
        RationalFunction::from_expr_algebraic(&rational_only_derivative)
            .expect("rational derivative"),
        rational_only_function
    );
}

#[test]
fn converted_integrals_compose_and_substitute_their_domains() {
    let x = Symbol::new("x");
    let x_expr = Expr::symbol("x");
    let x_polynomial = polynomial_integers(&x, &[0, 1]);
    let x_minus_one = polynomial_integers(&x, &[-1, 1]);
    let reciprocal_x = rational_function(Polynomial::one(), x_polynomial.clone());
    let reciprocal_shift = rational_function(Polynomial::one(), x_minus_one.clone());
    let integral_x = checked_integral(&reciprocal_x, &x)
        .to_expr()
        .expect("first integral converts");
    let integral_shift = checked_integral(&reciprocal_shift, &x)
        .to_expr()
        .expect("second integral converts");

    let addition = Expr::add([integral_x.clone(), integral_shift.clone()]);
    let subtraction = Expr::add([
        integral_x.clone(),
        Expr::mul([Expr::integer(-1), integral_shift.clone()]),
    ]);
    let scaled = Expr::mul([Expr::integer(3), integral_x.clone()]);
    let assert_derivative = |expression: &Expr, expected: &RationalFunction| {
        let derivative = crate::differentiate(expression, &x).expect("composed derivative");
        assert_eq!(
            RationalFunction::from_expr_algebraic(&derivative).expect("rational derivative"),
            *expected
        );
    };
    assert_derivative(&addition, &reciprocal_x.add(&reciprocal_shift).unwrap());
    assert_derivative(&subtraction, &reciprocal_x.sub(&reciprocal_shift).unwrap());
    let three = RationalFunction::from_rational(BigRational::from_integer(BigInt::from(3)));
    assert_derivative(&scaled, &reciprocal_x.mul(&three).unwrap());

    let nonzero_x = DomainCondition::NonZero(x_expr.clone());
    let nonzero_shift = DomainCondition::NonZero(x_minus_one.to_expr());
    for expression in [&addition, &subtraction] {
        assert!(expression.domain_conditions().contains(&nonzero_x));
        assert!(expression.domain_conditions().contains(&nonzero_shift));
    }
    assert!(scaled.domain_conditions().contains(&nonzero_x));

    let replacement = Expr::add([Expr::symbol("y"), Expr::integer(1)]);
    let substituted =
        crate::substitute(&integral_x, &HashMap::from([(x_expr, replacement.clone())]))
            .expect("substitution preserves guarded expression");
    assert!(
        substituted
            .domain_conditions()
            .contains(&DomainCondition::NonZero(replacement))
    );
}

#[test]
fn handles_mixed_multiplicities_and_logarithmic_derivatives() {
    let x = Symbol::new("x");
    let x_minus_one = polynomial_integers(&x, &[-1, 1]);
    let x_plus_two = polynomial_integers(&x, &[2, 1]);
    let denominator = x_minus_one
        .mul(&x_minus_one)
        .unwrap()
        .mul(
            &x_plus_two
                .mul(&x_plus_two)
                .unwrap()
                .mul(&x_plus_two)
                .unwrap(),
        )
        .unwrap();
    let mixed_poles = rational_function(polynomial_integers(&x, &[3, 2, 1]), denominator);
    let integral = checked_integral(&mixed_poles, &x);
    assert_eq!(integral.logarithmic_terms().len(), 2);

    let nonsplit_denominator = polynomial_integers(&x, &[1, 0, 1]);
    let derivative = polynomial_integers(&x, &[0, 2]);
    let logarithmic_derivative = rational_function(derivative, nonsplit_denominator.clone());
    let log_integral = checked_integral(&logarithmic_derivative, &x);
    assert_eq!(log_integral.logarithmic_terms().len(), 1);
    assert_eq!(
        log_integral.logarithmic_terms()[0].argument(),
        &nonsplit_denominator
    );
}

#[test]
fn integrates_rational_radius_quadratic_powers_and_exactly_differentiates_them() {
    let x = Symbol::new("x");
    let quadratic = polynomial(
        &x,
        &[rational(5, 2), BigRational::one(), BigRational::one()],
    );
    let quadratic_cubed = quadratic.mul(&quadratic).unwrap().mul(&quadratic).unwrap();
    let numerator = polynomial(
        &x,
        &[
            rational(1, 3),
            rational(-2, 5),
            rational(7, 4),
            rational(3, 2),
            rational(-1, 7),
            rational(4, 9),
        ],
    );
    let function = rational_function(numerator, quadratic_cubed.clone());
    let integral = checked_integral(&function, &x);

    assert_eq!(
        integral
            .positive_quadratic
            .as_ref()
            .map(|value| value.exponent),
        Some(3)
    );
    let evidence = integral
        .positive_quadratic
        .as_ref()
        .expect("positive quadratic evidence");
    let radius = evidence
        .radius
        .as_ref()
        .expect("this example has rational radius");
    assert!(radius.is_positive());
    assert_eq!(radius * radius, evidence.radius_squared);
    assert_eq!(
        evidence
            .centered_variable
            .pow(2)
            .unwrap()
            .add(&UniPoly::new(vec![evidence.radius_squared.clone(),])),
        evidence.quadratic
    );
    assert_eq!(
        evidence.quadratic.pow(evidence.exponent).unwrap(),
        dense_from_polynomial(&quadratic_cubed, &x, RationalIntegrationLimits::default()).unwrap()
    );
    assert_eq!(integral.arctangent_terms().len(), 1);
    assert!(!integral.logarithmic_terms().is_empty());
    assert!(!integral.domain_requirements().contains(&quadratic));
    assert!(!integral.domain_requirements().contains(&quadratic_cubed));

    let expression = integral.to_expr().expect("quadratic integral converts");
    let rational_part_denominator = dense_from_polynomial(
        integral.rational_part().denominator(),
        &x,
        RationalIntegrationLimits::default(),
    )
    .unwrap();
    assert!(
        (1..evidence.exponent)
            .any(|power| { evidence.quadratic.pow(power).unwrap() == rational_part_denominator })
    );
    assert!(
        expression
            .domain_conditions()
            .contains(&DomainCondition::NonZero(
                integral.rational_part().denominator().to_expr()
            ))
    );
    let derivative =
        crate::differentiate(&expression, &x).expect("quadratic antiderivative differentiates");
    assert_eq!(
        RationalFunction::from_expr_algebraic(&derivative)
            .expect("quadratic derivative is rational"),
        function
    );
}

#[test]
fn quadratic_log_abs_derivative_coefficient_has_no_nonzero_guard() {
    let x = Symbol::new("x");
    let quadratic = polynomial(
        &x,
        &[rational(5, 2), BigRational::one(), BigRational::one()],
    );
    let multiplier = rational(5, 7);
    let numerator = polynomial(&x, &[multiplier.clone(), rational(10, 7)]);
    let function = rational_function(numerator, quadratic.clone());
    let integral = checked_integral(&function, &x);

    assert_eq!(integral.logarithmic_terms().len(), 1);
    assert_eq!(integral.logarithmic_terms()[0].coefficient(), &multiplier);
    assert_eq!(integral.logarithmic_terms()[0].argument(), &quadratic);
    assert!(integral.arctangent_terms().is_empty());
    assert!(!integral.domain_requirements().contains(&quadratic));

    let expression = integral.to_expr().expect("positive-quadratic log converts");
    assert!(
        !expression
            .domain_conditions()
            .contains(&DomainCondition::NonZero(quadratic.to_expr()))
    );
    let derivative = crate::differentiate(&expression, &x).expect("log_abs term differentiates");
    assert_eq!(
        RationalFunction::from_expr_algebraic(&derivative).expect("log derivative is rational"),
        function
    );
}

#[test]
fn rational_denominator_recognition_fails_closed_outside_supported_shapes() {
    let x = Symbol::new("x");
    assert_eq!(
        IntegrationError::UnsupportedDenominator.to_string(),
        "rational integration supports denominators split over Q, powers <= 33 of one monic irreducible quadratic with positive rational squared radius, constant proper parts over products of two distinct positive even monic quadratics, and a constant-residue conjugate positive-quadratic quartic over a bounded quadratic real extension; recognized logarithmic derivatives are also supported"
    );
    let nonsquare_radius =
        rational_function(Polynomial::one(), polynomial_integers(&x, &[2, 0, 1]));
    checked_integral(&nonsquare_radius, &x);
    let nonsquare_logarithmic_derivative = rational_function(
        polynomial_integers(&x, &[0, 2]),
        polynomial_integers(&x, &[2, 0, 1]),
    );
    let preserved_shortcut = checked_integral(&nonsquare_logarithmic_derivative, &x);
    assert_eq!(preserved_shortcut.logarithmic_terms().len(), 1);

    // x^4+1 is irreducible over Q and remains outside the exact factor classes.
    let unsupported_factor_pattern =
        rational_function(Polynomial::one(), polynomial_integers(&x, &[1, 0, 0, 0, 1]));
    assert_eq!(
        integrate_rational(&unsupported_factor_pattern, &x),
        Err(IntegrationError::UnsupportedDenominator)
    );

    let x_squared_plus_one = polynomial_integers(&x, &[1, 0, 1]);
    let mixed_linear_and_quadratic = rational_function(
        Polynomial::one(),
        x_squared_plus_one
            .mul(&polynomial_integers(&x, &[1, 1]))
            .unwrap(),
    );
    assert_eq!(
        integrate_rational(&mixed_linear_and_quadratic, &x),
        Err(IntegrationError::UnsupportedDenominator)
    );

    let mut power_34 = Polynomial::one();
    for _ in 0..34 {
        power_34 = power_34.mul(&x_squared_plus_one).unwrap();
    }
    let over_maximum_exponent = rational_function(Polynomial::one(), power_34);
    assert_eq!(
        integrate_rational(&over_maximum_exponent, &x),
        Err(IntegrationError::UnsupportedDenominator)
    );
    let mut power_33 = Polynomial::one();
    for _ in 0..33 {
        power_33 = power_33.mul(&x_squared_plus_one).unwrap();
    }
    let maximum_dense =
        dense_from_polynomial(&power_33, &x, RationalIntegrationLimits::default()).unwrap();
    let maximum_evidence =
        recognize_quadratic_power(&maximum_dense, &x, RationalIntegrationLimits::default())
            .unwrap()
            .expect("the inclusive exponent bound is recognized");
    assert_eq!(maximum_evidence.exponent, 33);

    let quadratic_squared = x_squared_plus_one.mul(&x_squared_plus_one).unwrap();
    let limited = rational_function(Polynomial::one(), quadratic_squared);
    let limits = RationalIntegrationLimits {
        max_partial_fraction_dimension: 3,
        ..RationalIntegrationLimits::default()
    };
    assert!(matches!(
        integrate_rational_with_limits(&limited, &x, limits),
        Err(IntegrationError::ResourceLimit {
            resource: IntegrationResource::PartialFractionDimension,
            ..
        })
    ));
}

#[test]
fn integrates_nonsquare_positive_rational_radius_exactly() {
    let x = Symbol::new("x");
    let denominator = polynomial_integers(&x, &[1, 0, 2]);
    let function = rational_function(Polynomial::one(), denominator);
    let integral = checked_integral(&function, &x);

    assert_eq!(integral.arctangent_terms().len(), 1);
    assert_eq!(
        integral.arctangent_terms()[0].radius_squared(),
        &rational(1, 2)
    );
    assert!(integral.domain_requirements().is_empty());
    assert!(
        integral
            .positive_quadratic
            .as_ref()
            .is_some_and(|evidence| {
                evidence.radius.is_none() && evidence.radius_squared == rational(1, 2)
            })
    );

    let antiderivative = integral.to_expr().expect("exact radical antiderivative");
    assert!(antiderivative.domain_conditions().is_empty());
    let expected = function.to_expr().expect("rational input expression");
    crate::check_reduction(
        &expected,
        crate::ReductionCandidate::new(
            antiderivative.clone(),
            Vec::new(),
            expected.domain_conditions().to_vec(),
        ),
        &x,
    )
    .expect("exact radical antiderivative differentiates to integrand");
    integral
        .verify_derivative(&function)
        .expect("exact backend certificate");
}

#[test]
fn maximum_quadratic_exponent_32_passes_exact_derivative_certificate() {
    // Use Q'/Q^32 to exercise the inclusive exponent bound and the exact
    // derivative certificate without a costly high-degree rational part. The
    // reciprocal 1/Q^32 creates a degree-61 numerator over Q^31 and did not
    // finish in a separate 540-second bounded run. This covers exponent-32
    // recognition/certification, not general-input performance at that order.
    let x = Symbol::new("x");
    let x_squared_plus_one = polynomial_integers(&x, &[1, 0, 1]);
    let mut denominator = Polynomial::one();
    for _ in 0..32 {
        denominator = denominator.mul(&x_squared_plus_one).unwrap();
    }
    let function = rational_function(polynomial_integers(&x, &[0, 2]), denominator);
    let integral = checked_integral(&function, &x);
    assert_eq!(
        integral
            .positive_quadratic
            .as_ref()
            .map(|value| value.exponent),
        Some(32)
    );
}

#[test]
fn quadratic_power_33_passes_exact_derivative_certificate() {
    let x = Symbol::new("x");
    let quadratic = polynomial_integers(&x, &[1, 0, 1]);
    let mut denominator = Polynomial::one();
    for _ in 0..33 {
        denominator = denominator.mul(&quadratic).unwrap();
    }
    let derivative = polynomial_integers(&x, &[0, 2]);
    let function = rational_function(derivative, denominator);
    let integral = checked_integral(&function, &x);

    let mut expected_denominator = Polynomial::one();
    for _ in 0..32 {
        expected_denominator = expected_denominator.mul(&quadratic).unwrap();
    }
    let expected = rational_function(polynomial(&x, &[rational(-1, 32)]), expected_denominator);
    assert_eq!(integral.rational_part(), &expected);
    assert_eq!(
        integral
            .positive_quadratic
            .as_ref()
            .map(|evidence| evidence.exponent),
        Some(33)
    );
    assert!(integral.domain_requirements().is_empty());
}

#[test]
fn integrates_product_of_distinct_positive_quadratics_exactly() {
    let x = Symbol::new("x");
    let first = polynomial_integers(&x, &[1, 0, 1]);
    let second = polynomial_integers(&x, &[2, 0, 1]);
    let denominator = first.mul(&second).unwrap();
    let reciprocal = rational_function(Polynomial::one(), denominator.clone());
    let dense_denominator =
        dense_from_polynomial(&denominator, &x, RationalIntegrationLimits::default()).unwrap();
    assert!(matches!(
        factor_rational_linear_denominator(
            &dense_denominator,
            &x,
            RationalIntegrationLimits::default()
        ),
        Err(IntegrationError::UnsupportedDenominator)
    ));
    let integral = checked_integral(&reciprocal, &x);

    // 1/((x^2+1)(x^2+2)) = 1/(x^2+1) - 1/(x^2+2), so the
    // exact primitive is atan(x) - atan(x/sqrt(2))/sqrt(2).
    assert_eq!(integral.arctangent_terms().len(), 2);
    assert_eq!(
        integral.arctangent_terms()[0].radius_squared(),
        &BigRational::one()
    );
    assert_eq!(
        integral.arctangent_terms()[0].rational_scale,
        BigRational::one()
    );
    assert_eq!(
        integral.arctangent_terms()[1].radius_squared(),
        &rational(2, 1)
    );
    assert_eq!(
        integral.arctangent_terms()[1].rational_scale,
        rational(-1, 1)
    );
    assert!(integral.logarithmic_terms().is_empty());
    assert!(integral.domain_requirements().contains(&denominator));

    let expression = integral.to_expr().expect("two-quadratic integral converts");
    let expected = reciprocal.to_expr().expect("rational source expression");
    crate::check_reduction(
        &expected,
        crate::ReductionCandidate::new(
            expression.clone(),
            Vec::new(),
            expected.domain_conditions().to_vec(),
        ),
        &x,
    )
    .expect("two-quadratic antiderivative differentiates to integrand");

    let constant_multiple = rational_function(polynomial_integers(&x, &[3]), denominator.clone());
    let constant_integral = checked_integral(&constant_multiple, &x);
    assert_eq!(constant_integral.arctangent_terms().len(), 2);

    let linear_numerator = rational_function(polynomial_integers(&x, &[0, 2]), denominator.clone());
    assert_eq!(
        integrate_rational(&linear_numerator, &x),
        Err(IntegrationError::UnsupportedDenominator)
    );

    let limited = RationalIntegrationLimits {
        max_partial_fraction_dimension: 3,
        ..RationalIntegrationLimits::default()
    };
    assert!(matches!(
        integrate_rational_with_limits(&reciprocal, &x, limited),
        Err(IntegrationError::ResourceLimit {
            resource: IntegrationResource::PartialFractionDimension,
            limit: 3,
        })
    ));
}

#[test]
fn integrates_constant_residue_quartic_over_quadratic_real_extension() {
    let x = Symbol::new("x");
    let numerator = polynomial_integers(&x, &[1, 0, 2]);
    let denominator = polynomial_integers(&x, &[1, 0, 1, 0, 4]);
    let function = rational_function(numerator, denominator);
    let integral = checked_integral(&function, &x);

    let pair = integral
        .algebraic_quadratic_pair
        .as_ref()
        .expect("quartic factors over the exact real quadratic extension");
    assert_eq!(pair.quadratic_constant, rational(1, 2));
    assert_eq!(pair.center_squared, rational(3, 16));
    assert_eq!(pair.radius_squared, rational(5, 16));
    assert!(integral.domain_requirements().is_empty());

    integral
        .verify_derivative(&function)
        .expect("exact rational derivative certificate");
    assert!(matches!(
        integral
            .to_expr()
            .expect("exact radical ArcTan terms")
            .view(),
        ExprView::Add(_)
    ));
}

#[test]
fn algebraic_quartic_path_fails_closed_outside_shape_and_limits() {
    let x = Symbol::new("x");
    let denominator = polynomial_integers(&x, &[1, 0, 1, 0, 4]);
    let unsupported = rational_function(Polynomial::one(), denominator.clone());
    assert_eq!(
        integrate_rational(&unsupported, &x),
        Err(IntegrationError::UnsupportedDenominator)
    );

    let target = rational_function(polynomial_integers(&x, &[1, 0, 2]), denominator);
    let limited = RationalIntegrationLimits {
        max_partial_fraction_dimension: 1,
        ..RationalIntegrationLimits::default()
    };
    assert!(matches!(
        integrate_rational_with_limits(&target, &x, limited),
        Err(IntegrationError::ResourceLimit {
            resource: IntegrationResource::PartialFractionDimension,
            limit: 1,
        })
    ));
}

#[test]
fn emit_rational_integration_sympy_probe_cases() {
    let x = Symbol::new("x");
    let quadratic = polynomial(
        &x,
        &[rational(5, 2), BigRational::one(), BigRational::one()],
    );
    let quadratic_cubed = quadratic.mul(&quadratic).unwrap().mul(&quadratic).unwrap();
    let mixed_numerator = polynomial(
        &x,
        &[
            rational(1, 3),
            rational(-2, 5),
            rational(7, 4),
            rational(3, 2),
            rational(-1, 7),
            rational(4, 9),
        ],
    );
    let log_numerator = polynomial(&x, &[rational(5, 7), rational(10, 7)]);
    let cases = [
        (
            "quadratic_power_three",
            rational_function(mixed_numerator, quadratic_cubed),
        ),
        (
            "quadratic_log_abs_derivative",
            rational_function(log_numerator, quadratic),
        ),
    ];

    for (name, function) in cases {
        let integral = checked_integral(&function, &x);
        let mut terms = Vec::new();
        let rational_part = integral.rational_part().to_string();
        if rational_part != "0" {
            terms.push(rational_part);
        }
        for term in integral.logarithmic_terms() {
            terms.push(format!(
                "({})*log(Abs({}))",
                term.coefficient(),
                term.argument().to_expr()
            ));
        }
        for term in integral.arctangent_terms() {
            terms.push(format!(
                "({})*atan(({})/({}))",
                term.coefficient(),
                term.centered_variable().to_expr(),
                term.radius()
            ));
        }
        let antiderivative = if terms.is_empty() {
            "0".to_owned()
        } else {
            terms.join(" + ")
        };
        println!("SYMPY_CASE\t{name}\t{function}\t{antiderivative}");
    }
}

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
