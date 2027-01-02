#![allow(clippy::mutable_key_type)] // Expr's only interior state is a derived hash cache.

use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs::math::{
    BinaryPrecision, GuardedCancellationError, HighPrecisionReal, NumericEvaluationError,
    certify_guarded_cancellation, evaluate_real, verify_guarded_cancellation_certificate,
};
use symrs::transform::TransformLimits;
use symrs::{DomainCondition, Expr, ExprError, Symbol, substitute};

fn square_difference_quotient(name: &str) -> (Expr, Expr) {
    let x = Expr::symbol(name);
    let denominator = Expr::add([x.clone(), Expr::integer(-1)]);
    let numerator = Expr::add([
        Expr::pow(x, 2).expect("positive integer power is defined"),
        Expr::integer(-1),
    ]);
    let reciprocal =
        Expr::pow(denominator.clone(), -1).expect("symbolic reciprocal carries a nonzero guard");
    (Expr::mul([numerator, reciprocal]), denominator)
}

#[test]
fn table_agrees_with_model_on_finite_sample() {
    // These exact Option-valued results come from CAS.C15.test_case_table_values.
    let cases = [
        ("x2", 2_i64, Some(3_i64)),
        ("x4", 4_i64, Some(5_i64)),
        ("x1", 1_i64, None),
    ];
    let limits = TransformLimits::default();

    for (name, sample, model_value) in cases {
        let (source, denominator) = square_difference_quotient(name);
        let required_guard = DomainCondition::NonZero(denominator);
        let certificate =
            certify_guarded_cancellation(&source, std::slice::from_ref(&required_guard), limits)
                .expect("the explicit matching guard is an accepted assumption");

        let x = Expr::symbol(name);
        let expected_target =
            Expr::add([x, Expr::integer(1)]).with_domain_condition(required_guard.clone());
        assert_eq!(certificate.result(), &expected_target);
        assert!(certificate.required_conditions().contains(&required_guard));
        verify_guarded_cancellation_certificate(&certificate, limits)
            .expect("the exact certificate rechecks");

        let replacements = HashMap::from([(Expr::symbol(name), Expr::integer(sample))]);
        match model_value {
            Some(expected) => {
                let lean_value = BigRational::from_integer(BigInt::from(expected));
                let source_at = substitute(&source, &replacements)
                    .expect("the sample satisfies the source denominator guard");
                let target_at = substitute(certificate.result(), &replacements)
                    .expect("the sample satisfies the target denominator guard");
                assert_eq!(source_at.as_rational(), Some(&lean_value));
                assert_eq!(target_at.as_rational(), Some(&lean_value));
            }
            None => {
                // At x=1 both Lean Option evaluations are none. Rust must reject
                // numerical evaluation with its typed source-domain error.
                assert!(matches!(
                    substitute(&source, &replacements),
                    Err(ExprError::UndefinedZeroPower)
                ));
                let precision = BinaryPrecision::new(64).expect("supported precision");
                let value = HighPrecisionReal::from_integer(&BigInt::from(sample), precision)
                    .expect("sample integer fits the exact numeric input bounds");
                let bindings = BTreeMap::from([(Symbol::new(name), value)]);
                assert!(matches!(
                    evaluate_real(&source, &bindings, precision),
                    Err(NumericEvaluationError::DomainViolation(_))
                ));
                assert!(matches!(
                    evaluate_real(certificate.result(), &bindings, precision),
                    Err(NumericEvaluationError::DomainViolation(_))
                ));
            }
        }
    }
}

#[test]
fn certifier_rejects_a_missing_nonzero_assumption() {
    let (source, denominator) = square_difference_quotient("x");
    let required_guard = DomainCondition::NonZero(denominator);

    assert!(matches!(
        certify_guarded_cancellation(&source, &[], TransformLimits::default()),
        Err(GuardedCancellationError::UnprovenCondition { condition })
            if condition == required_guard
    ));
}
