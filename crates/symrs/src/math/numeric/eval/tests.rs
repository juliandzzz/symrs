use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed};

use super::{NumericEvaluationError, SpecialEvalError, evaluate_complex, evaluate_real};
use crate::math::{BinaryPrecision, HighPrecisionComplex, HighPrecisionReal};
use crate::math::{REAL_POSITIVE_DOMAIN_PREDICATE, REAL_PRODUCT_LOG_DOMAIN_PREDICATE};
use crate::{DomainCondition, Expr, Symbol};

fn precision() -> BinaryPrecision {
    BinaryPrecision::new(192).unwrap()
}

fn real(numerator: i64, denominator: i64) -> HighPrecisionReal {
    HighPrecisionReal::from_rational(
        &BigRational::new(BigInt::from(numerator), BigInt::from(denominator)),
        precision(),
    )
    .unwrap()
}

fn exact(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
}

fn real_bindings(name: &str, value: HighPrecisionReal) -> BTreeMap<Symbol, HighPrecisionReal> {
    BTreeMap::from([(Symbol::new(name), value)])
}

#[test]
fn evaluates_exact_rational_dag_with_explicit_real_bindings() {
    let x = Expr::symbol("x");
    let expression = Expr::add([Expr::pow(x, 2).unwrap(), Expr::rational(1, 3).unwrap()]);
    let value = evaluate_real(&expression, &real_bindings("x", real(2, 3)), precision()).unwrap();
    let error = (value.to_rational() - exact(7, 9)).abs();
    assert!(error < BigRational::new(BigInt::from(8), BigInt::one() << 192));
}

#[test]
fn evaluates_supported_real_functions_and_checks_their_domains() {
    let log_two = Expr::apply("log", [Expr::integer(2)]);
    let log_value = evaluate_real(&log_two, &BTreeMap::new(), precision()).unwrap();
    let reference = BigRational::new(
        BigInt::parse_bytes(b"69314718055994530941723212145817656807550013436026", 10).unwrap(),
        BigInt::from(10).pow(50),
    );
    assert!(
        (log_value.to_rational() - reference).abs()
            < BigRational::new(BigInt::one(), BigInt::from(10).pow(45))
    );

    let x = Expr::symbol("x");
    let log_x = Expr::apply("log", [x.clone()]);
    let zero_binding = real_bindings("x", real(0, 1));
    assert!(matches!(
        evaluate_real(&log_x, &zero_binding, precision()),
        Err(NumericEvaluationError::DomainViolation(_))
    ));
    let negative_binding = real_bindings("x", real(-1, 1));
    assert!(matches!(
        evaluate_real(&log_x, &negative_binding, precision()),
        Err(NumericEvaluationError::DomainViolation(_))
    ));
    let sqrt_negative = Expr::apply("sqrt", [Expr::integer(-1)]);
    assert!(matches!(
        evaluate_real(&sqrt_negative, &BTreeMap::new(), precision()),
        Err(NumericEvaluationError::HighPrecision(
            super::HighPrecisionError::NegativeSquareRoot
        ))
    ));
}

#[test]
fn checks_inherited_domain_conditions_before_numeric_simplification() {
    let x = Expr::symbol("x");
    let reciprocal = Expr::pow(x, -1).unwrap();
    assert!(matches!(
        evaluate_real(&reciprocal, &real_bindings("x", real(0, 1)), precision()),
        Err(NumericEvaluationError::DomainViolation(_))
    ));

    let guarded = Expr::integer(7).with_domain_condition(DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [Expr::integer(-1)],
    ));
    assert!(matches!(
        evaluate_real(&guarded, &BTreeMap::new(), precision()),
        Err(NumericEvaluationError::DomainViolation(_))
    ));

    let opaque = Expr::integer(7).with_domain_condition(DomainCondition::predicate(
        "test::opaque_domain",
        [Expr::integer(1)],
    ));
    assert!(matches!(
        evaluate_real(&opaque, &BTreeMap::new(), precision()),
        Err(NumericEvaluationError::UndeterminedDomainPredicate(_))
    ));
}

#[test]
fn complex_rational_arithmetic_is_supported_but_analytic_branches_are_not() {
    let z = Expr::symbol("z");
    let expression = Expr::add([Expr::pow(z, 2).unwrap(), Expr::integer(1)]);
    let p = precision();
    let binding = HighPrecisionComplex::new(
        HighPrecisionReal::from_integer(&BigInt::from(1), p).unwrap(),
        HighPrecisionReal::from_integer(&BigInt::from(2), p).unwrap(),
    )
    .unwrap();
    let bindings = BTreeMap::from([(Symbol::new("z"), binding)]);
    let value = evaluate_complex(&expression, &bindings, p).unwrap();
    assert_eq!(
        value.real().to_rational(),
        BigRational::from_integer(BigInt::from(-2))
    );
    assert_eq!(
        value.imaginary().to_rational(),
        BigRational::from_integer(BigInt::from(4))
    );

    let exp_z = Expr::apply("exp", [Expr::symbol("z")]);
    assert!(matches!(
        evaluate_complex(&exp_z, &bindings, p),
        Err(NumericEvaluationError::NonRealFunctionArgument(_))
    ));
}

#[test]
fn numeric_bindings_must_match_the_explicit_precision() {
    let x = Expr::symbol("x");
    let wrong_precision = BTreeMap::from([(
        Symbol::new("x"),
        HighPrecisionReal::one(BinaryPrecision::new(64).unwrap()),
    )]);
    assert!(matches!(
        evaluate_real(&x, &wrong_precision, precision()),
        Err(NumericEvaluationError::HighPrecision(
            super::HighPrecisionError::PrecisionMismatch { .. }
        ))
    ));
}

#[test]
fn exact_domain_checks_fail_closed_for_function_valued_guards() {
    let x = Expr::symbol("x");
    let exponential = Expr::apply("exp", [x]);
    let guarded_reciprocal = Expr::pow(exponential, -1).unwrap();
    let bindings = real_bindings("x", real(1, 1));
    assert!(matches!(
        evaluate_real(&guarded_reciprocal, &bindings, precision()),
        Err(NumericEvaluationError::UndeterminedDomainPredicate(_))
    ));
}

#[test]
fn validates_special_function_domains_before_fixed_point_rounding() {
    let bits = BinaryPrecision::new(2).unwrap();
    let bindings = BTreeMap::new();
    let below_branch = Expr::rational(-369, 1000).unwrap();
    let below_zero = Expr::rational(-1, 1000).unwrap();
    // Both arguments round into the binary64 domain via 2-bit fixed point.
    for expression in [
        Expr::apply("ProductLog", [below_branch]),
        Expr::apply("ExpIntegralE", [Expr::integer(2), below_zero]),
    ] {
        assert!(matches!(
            evaluate_real(&expression, &bindings, bits),
            Err(NumericEvaluationError::SpecialFunction {
                source: SpecialEvalError::Domain,
                ..
            })
        ));
    }
}

#[test]
fn guarded_product_log_compares_rationals_without_binary64_rounding() {
    let bits = BinaryPrecision::new(53).unwrap();
    let guard = |z: Expr| {
        Expr::apply("ProductLog", [z.clone()]).with_domain_condition(DomainCondition::predicate(
            REAL_PRODUCT_LOG_DOMAIN_PREDICATE,
            [z],
        ))
    };
    let bindings = BTreeMap::new();
    assert!(evaluate_real(&guard(Expr::rational(-9, 25).unwrap()), &bindings, bits).is_ok());
    assert!(matches!(
        evaluate_real(&guard(Expr::rational(-37, 100).unwrap()), &bindings, bits),
        Err(NumericEvaluationError::DomainViolation(_))
    ));
    let uncertain = Expr::rational(
        -367_879_441_171_442_321_595_523_770_161_i128,
        10_i128.pow(30),
    )
    .unwrap();
    assert!(matches!(
        evaluate_real(&guard(uncertain), &bindings, bits),
        Err(NumericEvaluationError::UndeterminedDomainPredicate(_))
    ));
}

#[test]
fn exactly_proves_nonzero_guards_at_product_log_zero() {
    let bits = BinaryPrecision::new(53).unwrap();
    let binding = real_bindings("x", HighPrecisionReal::zero(bits));
    let x = Expr::symbol("x");
    let zero = Expr::integer(0);
    for w in [
        Expr::apply("ProductLog", [x.clone()]),
        Expr::apply("product_log", [zero, x]),
    ] {
        let reciprocal = Expr::pow(Expr::add([Expr::integer(1), w]), -1).unwrap();
        assert_eq!(
            evaluate_real(&reciprocal, &binding, bits).unwrap(),
            HighPrecisionReal::one(bits),
        );
    }
}

#[test]
fn evaluates_real_rational_powers_and_checks_the_exact_base_domain() {
    let x = Expr::symbol("x");
    let bindings = real_bindings("x", real(-8, 1));
    let tolerance = BigRational::new(BigInt::one(), BigInt::one() << 180);
    for (exponent, expected) in [(exact(1, 3), exact(-2, 1)), (exact(2, 3), exact(4, 1))] {
        let value = evaluate_real(
            &Expr::pow_rational(x.clone(), exponent).unwrap(),
            &bindings,
            precision(),
        )
        .unwrap();
        assert!((value.to_rational() - expected).abs() < tolerance);
    }
    let invalid = Expr::pow_rational(x.clone(), exact(3, 2)).unwrap();
    assert!(matches!(
        evaluate_real(&invalid, &bindings, precision()),
        Err(NumericEvaluationError::DomainViolation(_))
    ));
    let reciprocal = Expr::pow(Expr::pow_rational(x.clone(), exact(1, 2)).unwrap(), -1).unwrap();
    let value = evaluate_real(&reciprocal, &real_bindings("x", real(4, 1)), precision()).unwrap();
    assert_eq!(value.to_rational(), exact(1, 2));
    let named = crate::math::real_power(x, Expr::rational(3, 2).unwrap());
    let value = evaluate_real(&named, &real_bindings("x", real(4, 1)), precision()).unwrap();
    assert!((value.to_rational() - exact(8, 1)).abs() < tolerance);
}
