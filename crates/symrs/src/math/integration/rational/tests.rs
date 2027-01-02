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
        for guard in DomainCondition::canonical_nonzero(&requirement.to_expr()) {
            assert!(expression.domain_conditions().contains(&guard));
        }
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
            .try_pow(2)
            .unwrap()
            .add(&UniPolynomial::constant(evidence.radius_squared.clone())),
        evidence.quadratic
    );
    assert_eq!(
        evidence.quadratic.try_pow(evidence.exponent).unwrap(),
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
        (1..evidence.exponent).any(|power| {
            evidence.quadratic.try_pow(power).unwrap() == rational_part_denominator
        })
    );
    let guards =
        DomainCondition::canonical_nonzero(&integral.rational_part().denominator().to_expr());
    assert!(!guards.is_empty());
    for guard in guards {
        assert!(expression.domain_conditions().contains(&guard));
    }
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
fn integrates_mixed_denominators_and_honors_explicit_limits() {
    let x = Symbol::new("x");
    let nonsquare_radius =
        rational_function(Polynomial::one(), polynomial_integers(&x, &[2, 0, 1]));
    checked_integral(&nonsquare_radius, &x);
    let nonsquare_logarithmic_derivative = rational_function(
        polynomial_integers(&x, &[0, 2]),
        polynomial_integers(&x, &[2, 0, 1]),
    );
    let preserved_shortcut = checked_integral(&nonsquare_logarithmic_derivative, &x);
    assert_eq!(preserved_shortcut.logarithmic_terms().len(), 1);

    let x_squared_plus_one = polynomial_integers(&x, &[1, 0, 1]);
    let mixed_linear_and_quadratic = rational_function(
        Polynomial::one(),
        x_squared_plus_one
            .mul(&polynomial_integers(&x, &[1, 1]))
            .unwrap(),
    );
    checked_integral(&mixed_linear_and_quadratic, &x);

    let mut power_34 = Polynomial::one();
    for _ in 0..34 {
        power_34 = power_34.mul(&x_squared_plus_one).unwrap();
    }
    let beyond_previous_ceiling = rational_function(Polynomial::one(), power_34);
    checked_integral(&beyond_previous_ceiling, &x);
    let explicit_limit =
        RationalIntegrationLimits::unbounded().with_max_partial_fraction_dimension(66);
    assert_eq!(
        integrate_rational_with_limits(&beyond_previous_ceiling, &x, explicit_limit),
        Err(IntegrationError::ResourceLimit {
            resource: IntegrationResource::PartialFractionDimension,
            limit: 66
        })
    );
    let mut power_33 = Polynomial::one();
    for _ in 0..33 {
        power_33 = power_33.mul(&x_squared_plus_one).unwrap();
    }
    let dense = dense_from_polynomial(&power_33, &x, explicit_limit).unwrap();
    let evidence = recognize_quadratic_power(&dense, explicit_limit)
        .unwrap()
        .expect("the inclusive dimension bound is recognized");
    assert_eq!(evidence.exponent, 33);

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
    crate::math::check_reduction(
        &expected,
        crate::math::ReductionCandidate::new(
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
    crate::math::check_reduction(
        &expected,
        crate::math::ReductionCandidate::new(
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
        checked_integral(&linear_numerator, &x)
            .logarithmic_terms()
            .len(),
        2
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
fn general_quartic_and_specialized_pair_honor_limits() {
    let x = Symbol::new("x");
    let denominator = polynomial_integers(&x, &[1, 0, 1, 0, 4]);
    let reciprocal = rational_function(Polynomial::one(), denominator.clone());
    checked_integral(&reciprocal, &x);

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
fn unbounded_defaults_and_explicit_limits_apply_beyond_previous_ceilings() {
    const LIMITS: RationalIntegrationLimits = RationalIntegrationLimits::unbounded()
        .with_max_degree(300)
        .with_max_partial_fraction_dimension(100)
        .with_max_root_refinements(5000)
        .with_max_coefficient_bits(20_000);
    assert_eq!(
        RationalIntegrationLimits::default(),
        RationalIntegrationLimits::unbounded()
    );
    assert_eq!(LIMITS.max_partial_fraction_dimension, 100);
    assert_eq!(LIMITS.max_root_refinements, 5000);
    let x = Symbol::new("x");
    let wide = BigRational::from_integer(BigInt::one() << 16_384usize);
    let input = UniPolynomial::monomial(257, wide).to_polynomial(&x);
    let function = RationalFunction::from_polynomial(input);
    let integral = checked_integral(&function, &x);
    assert_eq!(
        integrate_rational_with_limits(&function, &x, LIMITS).unwrap(),
        integral
    );
    assert_eq!(
        integrate_rational_with_limits(&function, &x, LIMITS.with_max_coefficient_bits(16_384)),
        Err(IntegrationError::ResourceLimit {
            resource: IntegrationResource::CoefficientBits,
            limit: 16_384
        }),
    );
    assert_eq!(
        integrate_rational_with_limits(&function, &x, LIMITS.with_max_degree(256)),
        Err(IntegrationError::ResourceLimit {
            resource: IntegrationResource::Degree,
            limit: 256
        }),
    );
    assert_eq!(
        integrate_rational_with_limits(&function, &x, LIMITS.with_max_coefficient_bits(0)),
        Err(IntegrationError::InvalidLimits),
    );
}

#[test]
fn dense_conversion_rejects_malformed_support_and_honors_cancellation() {
    let x = Symbol::new("x");
    let malformed = Polynomial {
        variables: vec![x.clone()],
        terms: BTreeMap::from([(Monomial(Box::new([])), BigRational::one())]),
    };
    assert_eq!(
        dense_from_polynomial(&malformed, &x, RationalIntegrationLimits::default()),
        Err(IntegrationError::NotUnivariate),
    );
    let function = RationalFunction::from_polynomial(polynomial_integers(&x, &[1, 2]));
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    assert!(matches!(
        symrs_core::with_cancellation(&token, || integrate_rational(&function, &x)),
        Err(IntegrationError::RationalFunction(
            RationalFunctionError::Polynomial(PolynomialError::Cancelled(_))
        ))
    ));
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

fn sample_difference(
    integral: &RationalIntegral,
    radius: &BigRational,
) -> symrs_algebra::ball::RealBall {
    let precision = crate::math::BinaryPrecision::new(136).unwrap();
    let x = symrs_algebra::ball::RealBall::from_rational(radius, precision);
    let difference = integral
        .enclose_at(&x)
        .unwrap()
        .sub(&integral.enclose_at(&x.neg()).unwrap());
    assert!(difference.radius() < &BigRational::new(1.into(), BigInt::one() << 100usize));
    difference
}

#[test]
fn real_radicals_cross_all_apparent_atan_cuts_without_jumps() {
    use symrs_algebra::ball::RealBall;
    let x = Symbol::new("x");
    let precision = crate::math::BinaryPrecision::new(136).unwrap();
    let pi = RealBall::pi(precision).unwrap();
    let sqrt_two = RealBall::from_integer(2, precision).sqrt().unwrap();
    for (n, full_line) in [
        (4, pi.div(&sqrt_two).unwrap()),
        (6, pi.mul_int(2).div_int(3).unwrap()),
    ] {
        let denominator = UniPolynomial::monomial(n, BigRational::one()) + UniPolynomial::one();
        let function = rational_function(Polynomial::one(), denominator.to_polynomial(&x));
        let integral = checked_integral(&function, &x);
        let expression = integral.to_expr().unwrap();
        assert!(!expression.to_string().contains("RootSum"));
        assert!(expression.free_symbols_iter().all(|symbol| symbol == &x));
        // Subtract both tails from the beta integral. The alternating expansion
        // at 2 has a rigorous error below its first omitted term.
        let mut reference = full_line;
        for k in 1..=36 {
            let exponent = n * k - 1;
            let term = BigRational::new(
                BigInt::from(if k % 2 == 0 { 2 } else { -2 }),
                BigInt::from(exponent) << exponent,
            );
            reference = reference.add(&RealBall::from_rational(&term, precision));
        }
        let tail = BigRational::new(1.into(), BigInt::one() << 144usize);
        assert!(
            sample_difference(&integral, &rational(2, 1))
                .overlaps(&reference.widen(&RealBall::from_rational(&tail, precision)))
        );
    }
}

// Integral of the Taylor polynomial on [-h,h], with an independent rigorous
// uniform error from the exact residual A−D·T and a triangle bound on |D|.
fn check_series_quadrature(
    numerator: &UniPolynomial,
    denominator: &UniPolynomial,
    integral: &RationalIntegral,
) {
    use symrs_algebra::ball::RealBall;
    let h = rational(1, 4);
    let modulus = UniPolynomial::monomial(80, BigRational::one());
    let inverse = denominator.inverse_mod(&modulus).unwrap().unwrap();
    let taylor = numerator.mul(&inverse).residue(&modulus).unwrap();
    let residual = numerator - &denominator.mul(&taylor);
    let bound = |p: &UniPolynomial| {
        p.coefficients()
            .iter()
            .rev()
            .fold(BigRational::zero(), |acc, c| acc * &h + c.abs())
    };
    let minimum = denominator.coefficient(0).abs() * BigInt::from(2) - bound(denominator);
    assert!(minimum.is_positive());
    let error = (&h + &h) * bound(&residual) / minimum;
    let area = taylor
        .coefficients()
        .iter()
        .enumerate()
        .step_by(2)
        .fold(BigRational::zero(), |acc, (i, c)| {
            acc + c * (&h + &h) * h.pow(i as i32) / BigInt::from(i + 1)
        });
    assert!(error < BigRational::new(1.into(), BigInt::one() << 90usize));
    let reference = RealBall::from_midpoint_radius(
        area,
        error,
        crate::math::BinaryPrecision::new(136).unwrap(),
    )
    .unwrap();
    assert!(sample_difference(integral, &h).overlaps(&reference));
}

#[test]
fn coincident_residues_mixed_embeddings_and_dummy_hygiene() {
    let x = Symbol::new("__pole");
    for (numerator, denominator, formal) in [
        (vec![1, 0, 1], vec![1, 0, 1, 0, 1], false),
        // Translating x by 1 defeats the even-quartic shortcut: both nonreal
        // residues now have multiplicity two in the LRT resultant.
        (vec![2, 2, 1], vec![3, 6, 7, 4, 1], false),
        (vec![1, 2], vec![-2, 0, 1], false),
        (vec![1, 2, 3], vec![-2, 0, 0, 0, 1], false),
        (vec![1, 2, 3, 4], vec![2, 0, 1, 0, 1], false),
        (vec![1, 2], vec![3, 1, 0, 1], true),
        (vec![1], vec![1, 0, 0, 0, 0, 0, 0, 0, 1], true),
    ] {
        let poly = |coefficients: Vec<i64>| {
            UniPolynomial::from_coefficients(coefficients.iter().map(|&v| rational(v, 1)))
        };
        let a = poly(numerator);
        let d = poly(denominator);
        let function = a.to_rational_function(&d, &x).unwrap();
        let integral = checked_integral(&function, &x);
        let expression = integral.to_expr().unwrap();
        assert_eq!(expression.to_string().contains("RootSum"), formal);
        if formal {
            let dummy = Symbol::new("__pole1");
            assert!(expression.contains_symbol(&dummy));
            assert!(expression.domain_conditions().iter().all(|guard| {
                matches!(guard, DomainCondition::NonZero(p) if !p.contains_symbol(&dummy))
            }));
        }
        check_series_quadrature(&a, &d, &integral);
    }
}

#[test]
fn hermite_descent_handles_missing_orders_and_independent_primary_blocks() {
    let x = Symbol::new("x");
    let a = UniPolynomial::from_coefficients([rational(1, 1), rational(1, 3)]);
    let q = UniPolynomial::monomial(4, BigRational::one()) + UniPolynomial::one();
    let linear = UniPolynomial::from_coefficients([rational(-2, 1), BigRational::one()]);
    for (m, n) in [(2, 0), (3, 2), (5, 0)] {
        let d = q
            .try_pow(m)
            .unwrap()
            .try_mul(&linear.try_pow(n).unwrap())
            .unwrap();
        let function = a.to_rational_function(&d, &x).unwrap();
        let integral = checked_integral(&function, &x);
        assert!(!integral.rational_part().is_zero());
        check_series_quadrature(&a, &d, &integral);
    }
}

#[test]
fn high_degree_simple_poles_stay_compact_and_tampering_is_rejected() {
    let x = Symbol::new("x");
    for degree in [8, 16, 32, 64] {
        let denominator =
            UniPolynomial::monomial(degree, BigRational::one()) + UniPolynomial::one();
        let function = rational_function(Polynomial::one(), denominator.to_polynomial(&x));
        let mut integral = checked_integral(&function, &x);
        assert_eq!(integral.logarithmic_traces.len(), 1);
        assert_eq!(integral.logarithmic_traces[0].residues.degree(), Some(1));
        integral.logarithmic_traces[0].residues = UniPolynomial::one();
        assert_eq!(
            integral.verify_derivative(&function),
            Err(IntegrationError::CertificateMismatch)
        );
    }
}
