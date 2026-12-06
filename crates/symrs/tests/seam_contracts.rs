#![allow(clippy::mutable_key_type)] // Expr's interior hash cache is excluded from equality and hashing.

//! Cross-layer contracts between symbolic domain producers and the numeric guard consumer.
//!
//! Every package predicate used by the symbolic evaluators, calculus, and special
//! functions is exercised through math::numeric::eval::check_source_conditions.
//! Real-only predicates must reject exact non-real arguments with a typed error;
//! predicates with transcendental thresholds must fail closed when the comparison
//! cannot be certified. The same matrix is checked against Assumptions whenever
//! that exact engine returns a definite answer.

use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;

use symrs::math::numeric::eval::{
    binary64_work_precision, check_source_conditions, evaluate_complex, evaluate_real_binary64,
};
use symrs::math::transcendental_solver::REAL_VALUE_PREDICATE;
use symrs::math::{
    self, COMPLEX_LOG_BRANCH_PREDICATE, COMPLEX_SQRT_BRANCH_PREDICATE,
    ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE, ELLIPTIC_PI_REAL_DOMAIN_PREDICATE,
    GAMMA_DUPLICATION_DOMAIN_PREDICATE, GAMMA_REFLECTION_DOMAIN_PREDICATE,
    HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE,
    INVERSE_HYPERBOLIC_REAL_POSITIVE_DOMAIN_PREDICATE, LAPLACE_TIME_DOMAIN_PREDICATE,
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_ARCCOSH_DOMAIN_PREDICATE,
    REAL_ARCSEC_DOMAIN_PREDICATE, REAL_ARCSECH_DOMAIN_PREDICATE, REAL_ARCSINH_DOMAIN_PREDICATE,
    REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE, REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
    REAL_ERF_DOMAIN_PREDICATE, REAL_GAMMA_DOMAIN_PREDICATE, REAL_LOG_INTEGRAL_DOMAIN_PREDICATE,
    REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
    REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_POLYGAMMA_DOMAIN_PREDICATE,
    REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    REAL_POWER_DOMAIN_PREDICATE, REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE,
    REAL_PRODUCT_LOG_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
};
use symrs::{
    Assumptions, DomainCondition, ExactConstant, Expr, ExprExt, HighPrecisionComplex,
    HighPrecisionReal, NumericEvaluationError, PredicateDecision, Symbol, substitute,
};

/// Expected result of one predicate-guard evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Verdict {
    /// The exact numeric guard checker must accept the argument list.
    Accept,
    /// The exact numeric guard checker must report DomainViolation.
    Reject,
    /// A real-only predicate must report NonRealDomainPredicate.
    NonReal,
    /// The argument is too close to a transcendental threshold to certify.
    Undetermined,
}

/// One row of the predicate matrix.
struct PredicateCase {
    predicate: &'static str,
    arguments: Vec<Expr>,
    verdict: Verdict,
    /// Whether Assumptions is expected to be able to reason about this row.
    check_assumptions: bool,
}

impl PredicateCase {
    fn new(predicate: &'static str, arguments: Vec<Expr>, verdict: Verdict) -> Self {
        Self {
            predicate,
            arguments,
            verdict,
            check_assumptions: matches!(verdict, Verdict::Accept | Verdict::Reject),
        }
    }

    fn display(&self) -> String {
        let arguments = self
            .arguments
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        format!("{}[{arguments}]", self.predicate)
    }
}

fn integer(value: i64) -> Expr {
    Expr::integer(value)
}

fn rational(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).expect("test rational must have a nonzero denominator")
}

fn normalized_rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
}

fn sqrt(value: i64) -> Expr {
    Expr::pow_rational(Expr::integer(value), normalized_rational(1, 2))
        .expect("test radicand must be nonnegative")
}

fn pi() -> Expr {
    Expr::exact_constant(ExactConstant::Pi)
}

fn e() -> Expr {
    Expr::exact_constant(ExactConstant::EulerNumber)
}

fn imaginary_unit() -> Expr {
    Expr::exact_constant(ExactConstant::ImaginaryUnit)
}

fn pi_multiple(numerator: i64, denominator: i64) -> Expr {
    Expr::mul([rational(numerator, denominator), pi()])
}

fn negative(expression: Expr) -> Expr {
    Expr::mul([integer(-1), expression])
}

fn half(value: Expr) -> Expr {
    Expr::mul([rational(1, 2), value])
}

fn reciprocal_e() -> Expr {
    Expr::pow(e(), -1).expect("a reciprocal of E is defined")
}

fn assert_guard_outcome(
    verdict: Verdict,
    actual: &Result<(), NumericEvaluationError>,
    predicate: &str,
    label: &str,
) {
    let matches_verdict = match (verdict, actual) {
        (Verdict::Accept, Ok(())) => true,
        (Verdict::Reject, Err(NumericEvaluationError::DomainViolation(name))) => name == predicate,
        (Verdict::NonReal, Err(NumericEvaluationError::NonRealDomainPredicate(name))) => {
            name == predicate
        }
        (Verdict::Undetermined, Err(NumericEvaluationError::UndeterminedDomainPredicate(name))) => {
            name == predicate
        }
        _ => false,
    };
    assert!(
        matches_verdict,
        "unexpected predicate decision for {label}: {actual:?}"
    );
}

#[test]
fn every_requested_predicate_enforces_exact_valid_and_invalid_arguments() {
    let empty_conditions = BTreeMap::new();
    let empty_bindings = BTreeMap::new();
    for case in predicate_matrix() {
        let label = case.display();
        let condition = DomainCondition::predicate(case.predicate, case.arguments.iter().cloned());
        let checked = check_source_conditions(std::slice::from_ref(&condition), &empty_conditions);
        assert_guard_outcome(case.verdict, &checked, case.predicate, &label);

        let guarded_literal = Expr::integer(0).with_domain_condition(condition);
        let evaluated = evaluate_real_binary64(&guarded_literal, &empty_bindings).map(|value| {
            assert_eq!(
                value, 0.0,
                "guarded literal {label} changed the literal value"
            );
        });
        assert_guard_outcome(
            case.verdict,
            &evaluated,
            case.predicate,
            &format!("{label} via guarded literal"),
        );
    }
}

#[test]
fn assumptions_agree_with_the_numeric_guard_checker_when_they_decide() {
    let assumptions = Assumptions::new();
    for case in predicate_matrix()
        .into_iter()
        .filter(|case| case.check_assumptions)
    {
        let condition = DomainCondition::predicate(case.predicate, case.arguments.iter().cloned());
        let decision = assumptions.decide_domain_condition(&condition);
        match decision {
            PredicateDecision::Unknown => {}
            PredicateDecision::True => assert_eq!(
                case.verdict,
                Verdict::Accept,
                "Assumptions accepted {} but the numeric checker did not",
                case.display()
            ),
            PredicateDecision::False => assert_eq!(
                case.verdict,
                Verdict::Reject,
                "Assumptions rejected {} but the numeric checker did not",
                case.display()
            ),
        }
    }
}

fn predicate_matrix() -> Vec<PredicateCase> {
    let mut cases = Vec::new();

    push_pair_arity(
        &mut cases,
        REAL_POSITIVE_DOMAIN_PREDICATE,
        vec![integer(1), rational(2, 3), sqrt(2), pi(), e()],
        vec![
            integer(0),
            integer(-1),
            rational(-2, 3),
            negative(sqrt(2)),
            negative(pi()),
        ],
    );
    push_non_real(
        &mut cases,
        REAL_POSITIVE_DOMAIN_PREDICATE,
        vec![imaginary_unit()],
    );
    push_pair_arity(
        &mut cases,
        INVERSE_HYPERBOLIC_REAL_POSITIVE_DOMAIN_PREDICATE,
        vec![rational(1, 3), sqrt(2), pi()],
        vec![integer(0), rational(-1, 3), negative(pi())],
    );
    push_non_real(
        &mut cases,
        INVERSE_HYPERBOLIC_REAL_POSITIVE_DOMAIN_PREDICATE,
        vec![imaginary_unit()],
    );
    push_pair_arity(
        &mut cases,
        REAL_NONNEGATIVE_DOMAIN_PREDICATE,
        vec![integer(0), rational(1, 2), sqrt(2), pi()],
        vec![rational(-1, 2), negative(sqrt(2)), negative(pi())],
    );
    push_non_real(
        &mut cases,
        REAL_NONNEGATIVE_DOMAIN_PREDICATE,
        vec![imaginary_unit()],
    );
    push_pair_arity(
        &mut cases,
        RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
        vec![integer(0), rational(1, 2), sqrt(2), pi()],
        vec![rational(-1, 2), negative(sqrt(2)), negative(pi())],
    );
    push_non_real(
        &mut cases,
        RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
        vec![imaginary_unit()],
    );
    push_pair_arity(
        &mut cases,
        "real.negative",
        vec![integer(-1), negative(sqrt(2)), negative(pi())],
        vec![integer(0), integer(1), sqrt(2), pi()],
    );
    push_non_real(&mut cases, "real.negative", vec![imaginary_unit()]);
    push_pair_arity(
        &mut cases,
        "real.nonpositive",
        vec![integer(0), integer(-1), negative(pi())],
        vec![integer(1), sqrt(2), pi()],
    );
    push_non_real(&mut cases, "real.nonpositive", vec![imaginary_unit()]);
    push_pair_arity(
        &mut cases,
        "real.zero",
        vec![integer(0)],
        vec![rational(1, 2), integer(-1), sqrt(2), pi()],
    );
    push_non_real(&mut cases, "real.zero", vec![imaginary_unit()]);
    push_pair_arity(
        &mut cases,
        "real.nonzero",
        vec![integer(1), integer(-1), sqrt(2), pi()],
        vec![integer(0)],
    );
    push_non_real(&mut cases, "real.nonzero", vec![imaginary_unit()]);

    for predicate in [
        REAL_VALUE_PREDICATE,
        REAL_ERF_DOMAIN_PREDICATE,
        REAL_ARCSINH_DOMAIN_PREDICATE,
    ] {
        push_pair_arity(
            &mut cases,
            predicate,
            vec![integer(1), rational(-1, 2), sqrt(2), pi()],
            vec![],
        );
        push_non_real(&mut cases, predicate, vec![imaginary_unit()]);
    }

    push_pair_arity(
        &mut cases,
        REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
        vec![
            integer(-1),
            integer(0),
            integer(1),
            rational(1, 2),
            half(sqrt(2)),
            pi_multiple(1, 4),
        ],
        vec![
            rational(3, 2),
            rational(-3, 2),
            integer(2),
            integer(-2),
            pi_multiple(1, 2),
            pi_multiple(-1, 2),
        ],
    );
    push_non_real(
        &mut cases,
        REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
        vec![imaginary_unit()],
    );
    push_pair_arity(
        &mut cases,
        REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
        vec![
            integer(0),
            rational(1, 2),
            rational(-1, 2),
            half(sqrt(2)),
            pi_multiple(1, 4),
        ],
        vec![
            integer(-1),
            integer(1),
            rational(3, 2),
            rational(-3, 2),
            pi_multiple(1, 2),
        ],
    );
    push_non_real(
        &mut cases,
        REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
        vec![imaginary_unit()],
    );
    push_pair_arity(
        &mut cases,
        REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
        vec![
            integer(2),
            integer(-2),
            sqrt(2),
            negative(sqrt(2)),
            pi(),
            negative(pi()),
        ],
        vec![
            integer(-1),
            integer(1),
            integer(0),
            rational(1, 2),
            rational(-1, 2),
        ],
    );
    push_non_real(
        &mut cases,
        REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
        vec![imaginary_unit()],
    );
    push_pair_arity(
        &mut cases,
        REAL_ARCSEC_DOMAIN_PREDICATE,
        vec![
            integer(1),
            integer(-1),
            integer(2),
            integer(-2),
            sqrt(2),
            negative(sqrt(2)),
            pi(),
            negative(pi()),
        ],
        vec![integer(0), rational(1, 2), rational(-1, 2)],
    );
    push_non_real(
        &mut cases,
        REAL_ARCSEC_DOMAIN_PREDICATE,
        vec![imaginary_unit()],
    );
    push_pair_arity(
        &mut cases,
        REAL_ARCSECH_DOMAIN_PREDICATE,
        vec![rational(1, 2), integer(1), half(sqrt(2))],
        vec![integer(0), rational(-1, 2), rational(3, 2), pi()],
    );
    push_non_real(
        &mut cases,
        REAL_ARCSECH_DOMAIN_PREDICATE,
        vec![imaginary_unit()],
    );
    push_pair_arity(
        &mut cases,
        REAL_ARCCOSH_DOMAIN_PREDICATE,
        vec![integer(1), integer(2), sqrt(2), pi()],
        vec![integer(0), rational(1, 2), integer(-1), negative(sqrt(2))],
    );
    push_non_real(
        &mut cases,
        REAL_ARCCOSH_DOMAIN_PREDICATE,
        vec![imaginary_unit()],
    );
    push_pair_arity(
        &mut cases,
        REAL_LOG_INTEGRAL_DOMAIN_PREDICATE,
        vec![rational(1, 2), integer(2), e(), pi()],
        vec![integer(1), integer(0), integer(-1), negative(pi())],
    );
    push_non_real(
        &mut cases,
        REAL_LOG_INTEGRAL_DOMAIN_PREDICATE,
        vec![imaginary_unit()],
    );
    push_pair_arity(
        &mut cases,
        REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE,
        vec![
            integer(0),
            rational(1, 2),
            rational(-1, 2),
            half(sqrt(2)),
            pi_multiple(1, 4),
        ],
        vec![
            integer(-1),
            integer(1),
            integer(2),
            integer(-2),
            pi_multiple(1, 2),
        ],
    );
    push_non_real(
        &mut cases,
        REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE,
        vec![imaginary_unit()],
    );
    push_pair_arity(
        &mut cases,
        LAPLACE_TIME_DOMAIN_PREDICATE,
        vec![integer(0), rational(1, 2), sqrt(2), pi()],
        vec![rational(-1, 2), integer(-1), negative(pi())],
    );
    push_non_real(
        &mut cases,
        LAPLACE_TIME_DOMAIN_PREDICATE,
        vec![imaginary_unit()],
    );

    push_pair_arity(
        &mut cases,
        REAL_GAMMA_DOMAIN_PREDICATE,
        vec![
            rational(1, 2),
            integer(1),
            integer(2),
            rational(-1, 2),
            sqrt(2),
            pi(),
        ],
        vec![integer(0), integer(-1), integer(-2)],
    );
    push_non_real(
        &mut cases,
        REAL_GAMMA_DOMAIN_PREDICATE,
        vec![imaginary_unit()],
    );
    push_pair_arity(
        &mut cases,
        GAMMA_REFLECTION_DOMAIN_PREDICATE,
        vec![rational(1, 2), rational(-1, 2), sqrt(2), pi()],
        vec![integer(0), integer(1), integer(-1), integer(-2)],
    );
    push_non_real(
        &mut cases,
        GAMMA_REFLECTION_DOMAIN_PREDICATE,
        vec![imaginary_unit()],
    );
    push_pair_arity(
        &mut cases,
        GAMMA_DUPLICATION_DOMAIN_PREDICATE,
        vec![
            rational(1, 2),
            integer(1),
            rational(1, 4),
            rational(3, 4),
            sqrt(2),
            pi(),
            negative(sqrt(2)),
        ],
        vec![integer(0), rational(-1, 2), integer(-1), rational(-3, 2)],
    );
    push_non_real(
        &mut cases,
        GAMMA_DUPLICATION_DOMAIN_PREDICATE,
        vec![imaginary_unit()],
    );

    push_multi(
        &mut cases,
        REAL_POLYGAMMA_DOMAIN_PREDICATE,
        vec![
            vec![integer(0), integer(1)],
            vec![integer(2), rational(1, 2)],
            vec![integer(3), pi()],
            vec![integer(0), sqrt(2)],
        ],
        vec![
            vec![integer(-1), integer(1)],
            vec![rational(1, 2), integer(1)],
            vec![integer(0), integer(0)],
            vec![integer(0), integer(-1)],
            vec![integer(2), negative(sqrt(2))],
        ],
    );
    push_non_real(
        &mut cases,
        REAL_POLYGAMMA_DOMAIN_PREDICATE,
        vec![imaginary_unit(), integer(1)],
    );
    push_non_real(
        &mut cases,
        REAL_POLYGAMMA_DOMAIN_PREDICATE,
        vec![integer(0), imaginary_unit()],
    );

    push_multi(
        &mut cases,
        REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
        vec![
            vec![integer(2), rational(1, 2)],
            vec![integer(0), rational(1, 2)],
            vec![integer(-2), rational(1, 3)],
            vec![sqrt(2), rational(1, 2)],
            vec![pi(), rational(1, 2)],
            vec![integer(-2), integer(0)],
        ],
        vec![
            vec![integer(-1), rational(1, 2)],
            vec![negative(sqrt(2)), rational(1, 2)],
            vec![integer(0), rational(-1, 2)],
            vec![integer(0), integer(0)],
            vec![integer(-2), rational(-1, 2)],
        ],
    );
    push_non_real(
        &mut cases,
        REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
        vec![imaginary_unit(), rational(1, 2)],
    );
    push_undetermined(
        &mut cases,
        REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
        vec![integer(2), sqrt(2)],
    );
    push_multi(
        &mut cases,
        REAL_POWER_DOMAIN_PREDICATE,
        vec![
            vec![integer(2), rational(1, 2)],
            vec![sqrt(2), pi()],
            vec![pi(), sqrt(2)],
            vec![e(), rational(1, 3)],
        ],
        vec![
            vec![integer(-1), rational(1, 2)],
            vec![integer(0), rational(1, 2)],
            vec![negative(sqrt(2)), integer(2)],
            vec![integer(0), pi()],
        ],
    );
    push_non_real(
        &mut cases,
        REAL_POWER_DOMAIN_PREDICATE,
        vec![imaginary_unit(), rational(1, 2)],
    );
    push_non_real(
        &mut cases,
        REAL_POWER_DOMAIN_PREDICATE,
        vec![integer(2), imaginary_unit()],
    );

    push_multi(
        &mut cases,
        ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE,
        vec![
            vec![pi_multiple(1, 3), rational(1, 2)],
            vec![integer(0), integer(0)],
            vec![rational(1, 2), half(sqrt(2))],
            vec![pi(), rational(-1, 2)],
            vec![integer(1), negative(half(sqrt(2)))],
        ],
        vec![
            vec![integer(0), integer(1)],
            vec![integer(0), integer(-1)],
            vec![integer(0), integer(2)],
            vec![pi_multiple(1, 3), negative(sqrt(2))],
            vec![integer(0), pi_multiple(1, 2)],
        ],
    );
    push_non_real(
        &mut cases,
        ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE,
        vec![imaginary_unit(), rational(1, 2)],
    );
    push_non_real(
        &mut cases,
        ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE,
        vec![integer(0), imaginary_unit()],
    );
    push_multi(
        &mut cases,
        ELLIPTIC_PI_REAL_DOMAIN_PREDICATE,
        vec![
            vec![integer(0), pi_multiple(1, 3), rational(1, 2)],
            vec![integer(-1), integer(0), integer(0)],
            vec![rational(1, 2), pi(), half(sqrt(2))],
            vec![integer(0), integer(0), rational(-1, 2)],
        ],
        vec![
            vec![integer(1), integer(0), integer(0)],
            vec![integer(2), integer(0), rational(1, 2)],
            vec![integer(0), integer(0), integer(1)],
            vec![integer(0), integer(0), integer(-1)],
            vec![integer(0), integer(0), integer(2)],
        ],
    );
    push_non_real(
        &mut cases,
        ELLIPTIC_PI_REAL_DOMAIN_PREDICATE,
        vec![imaginary_unit(), integer(0), integer(0)],
    );
    push_non_real(
        &mut cases,
        ELLIPTIC_PI_REAL_DOMAIN_PREDICATE,
        vec![integer(0), imaginary_unit(), integer(0)],
    );
    push_non_real(
        &mut cases,
        ELLIPTIC_PI_REAL_DOMAIN_PREDICATE,
        vec![integer(0), integer(0), imaginary_unit()],
    );

    push_multi(
        &mut cases,
        HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE,
        vec![
            vec![rational(1, 2)],
            vec![integer(2)],
            vec![pi()],
            vec![e()],
            vec![rational(-1, 2)],
            vec![rational(1, 2), integer(2), rational(-3, 2)],
        ],
        vec![
            vec![integer(0)],
            vec![integer(-1)],
            vec![integer(-2)],
            vec![integer(2), integer(0)],
            vec![integer(1), integer(-3)],
        ],
    );
    push_non_real(
        &mut cases,
        HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE,
        vec![imaginary_unit()],
    );
    push_non_real(
        &mut cases,
        HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE,
        vec![rational(1, 2), imaginary_unit()],
    );

    push_multi(
        &mut cases,
        REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE,
        vec![
            vec![integer(1), integer(0)],
            vec![integer(-1), integer(-1)],
            vec![integer(0), integer(1)],
            vec![integer(0), sqrt(2)],
            vec![pi(), integer(-1)],
            vec![integer(0), pi()],
            vec![negative(pi()), negative(pi())],
        ],
        vec![
            vec![integer(0), integer(0)],
            vec![integer(-1), integer(0)],
            vec![negative(sqrt(2)), integer(0)],
            vec![negative(pi()), integer(0)],
        ],
    );
    push_non_real(
        &mut cases,
        REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE,
        vec![imaginary_unit(), integer(1)],
    );
    push_non_real(
        &mut cases,
        REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE,
        vec![integer(1), imaginary_unit()],
    );

    for predicate in [
        REAL_PRODUCT_LOG_DOMAIN_PREDICATE,
        REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE,
    ] {
        push_pair_arity(
            &mut cases,
            predicate,
            vec![
                integer(0),
                integer(1),
                rational(-1, 4),
                rational(-9, 25),
                rational(-9, 25),
            ],
            vec![
                integer(-1),
                integer(-2),
                rational(-1, 2),
                rational(-37, 100),
                negative(sqrt(2)),
                negative(pi()),
            ],
        );
        push_pair_arity(&mut cases, predicate, vec![sqrt(2), pi()], vec![]);
        push_non_real(&mut cases, predicate, vec![imaginary_unit()]);
        push_undetermined(
            &mut cases,
            predicate,
            vec![Expr::mul([integer(-1), reciprocal_e()])],
        );
    }

    for predicate in [COMPLEX_LOG_BRANCH_PREDICATE, COMPLEX_SQRT_BRANCH_PREDICATE] {
        push_multi(
            &mut cases,
            predicate,
            vec![
                vec![integer(1)],
                vec![integer(2)],
                vec![sqrt(2)],
                vec![pi()],
                vec![e()],
                vec![imaginary_unit()],
                vec![Expr::add([integer(1), imaginary_unit()])],
            ],
            vec![
                vec![integer(0)],
                vec![integer(-1)],
                vec![integer(-2)],
                vec![negative(sqrt(2))],
                vec![negative(pi())],
                vec![negative(e())],
            ],
        );
        push_undetermined(
            &mut cases,
            predicate,
            vec![Expr::add([sqrt(2), imaginary_unit()])],
        );
    }

    cases
}

fn push_pair_arity(
    cases: &mut Vec<PredicateCase>,
    predicate: &'static str,
    valid: Vec<Expr>,
    invalid: Vec<Expr>,
) {
    for argument in valid {
        cases.push(PredicateCase::new(
            predicate,
            vec![argument],
            Verdict::Accept,
        ));
    }
    for argument in invalid {
        cases.push(PredicateCase::new(
            predicate,
            vec![argument],
            Verdict::Reject,
        ));
    }
}

fn push_multi(
    cases: &mut Vec<PredicateCase>,
    predicate: &'static str,
    valid: Vec<Vec<Expr>>,
    invalid: Vec<Vec<Expr>>,
) {
    for arguments in valid {
        cases.push(PredicateCase::new(predicate, arguments, Verdict::Accept));
    }
    for arguments in invalid {
        cases.push(PredicateCase::new(predicate, arguments, Verdict::Reject));
    }
}

fn push_non_real(cases: &mut Vec<PredicateCase>, predicate: &'static str, arguments: Vec<Expr>) {
    cases.push(PredicateCase::new(predicate, arguments, Verdict::NonReal));
}

fn push_undetermined(
    cases: &mut Vec<PredicateCase>,
    predicate: &'static str,
    arguments: Vec<Expr>,
) {
    cases.push(PredicateCase::new(
        predicate,
        arguments,
        Verdict::Undetermined,
    ));
}

#[test]
fn guarded_literal_evaluation_uses_the_same_exact_domain_checks() {
    let empty = BTreeMap::new();

    let accepted = Expr::integer(7).with_domain_condition(DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [sqrt(2)],
    ));
    assert_eq!(
        evaluate_real_binary64(&accepted, &empty).expect("positive algebraic guard"),
        7.0
    );

    let accepted = Expr::integer(7).with_domain_condition(DomainCondition::predicate(
        REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
        [pi_multiple(1, 4)],
    ));
    assert_eq!(
        evaluate_real_binary64(&accepted, &empty).expect("transcendental closed interval guard"),
        7.0
    );

    let rejected = Expr::integer(7).with_domain_condition(DomainCondition::predicate(
        REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
        [pi_multiple(1, 2)],
    ));
    assert!(matches!(
        evaluate_real_binary64(&rejected, &empty),
        Err(NumericEvaluationError::DomainViolation(name))
            if name == REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE
    ));

    let non_real = Expr::integer(7).with_domain_condition(DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [imaginary_unit()],
    ));
    assert!(matches!(
        evaluate_real_binary64(&non_real, &empty),
        Err(NumericEvaluationError::NonRealDomainPredicate(name))
            if name == REAL_POSITIVE_DOMAIN_PREDICATE
    ));

    let undetermined = Expr::integer(7).with_domain_condition(DomainCondition::predicate(
        REAL_PRODUCT_LOG_DOMAIN_PREDICATE,
        [Expr::mul([integer(-1), reciprocal_e()])],
    ));
    assert!(matches!(
        evaluate_real_binary64(&undetermined, &empty),
        Err(NumericEvaluationError::UndeterminedDomainPredicate(name))
            if name == REAL_PRODUCT_LOG_DOMAIN_PREDICATE
    ));

    let opaque = Expr::integer(7).with_domain_condition(DomainCondition::predicate(
        "test::opaque_domain",
        [integer(1)],
    ));
    assert!(matches!(
        evaluate_real_binary64(&opaque, &empty),
        Err(NumericEvaluationError::UndeterminedDomainPredicate(_))
    ));
}

#[test]
fn source_condition_checks_use_exact_bindings() {
    let precision = binary64_work_precision();
    let symbol = Symbol::new("x");
    let condition = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [Expr::symbol("x")]);

    let two = HighPrecisionReal::from_rational(&normalized_rational(2, 1), precision)
        .expect("representable rational");
    let accepted = BTreeMap::from([(symbol.clone(), HighPrecisionComplex::from_real(two.clone()))]);
    assert_eq!(
        check_source_conditions(std::slice::from_ref(&condition), &accepted),
        Ok(())
    );

    let minus_three = HighPrecisionReal::from_rational(&normalized_rational(-3, 1), precision)
        .expect("representable rational");
    let rejected = BTreeMap::from([(symbol.clone(), HighPrecisionComplex::from_real(minus_three))]);
    assert!(matches!(
        check_source_conditions(std::slice::from_ref(&condition), &rejected),
        Err(NumericEvaluationError::DomainViolation(name))
            if name == REAL_POSITIVE_DOMAIN_PREDICATE
    ));

    let complex = HighPrecisionComplex::new(
        two,
        HighPrecisionReal::from_rational(&normalized_rational(1, 1), precision)
            .expect("representable rational"),
    )
    .expect("valid complex binding");
    let non_real = BTreeMap::from([(symbol, complex)]);
    assert!(matches!(
        check_source_conditions(&[condition], &non_real),
        Err(NumericEvaluationError::NonRealDomainPredicate(name))
            if name == REAL_POSITIVE_DOMAIN_PREDICATE
    ));
}

fn binary64_real(numerator: i64, denominator: i64) -> HighPrecisionReal {
    HighPrecisionReal::from_rational(
        &normalized_rational(numerator, denominator),
        binary64_work_precision(),
    )
    .expect("binary64 working precision represents the test rational")
}

fn evaluate_at(expression: &Expr, numerator: i64, denominator: i64) -> f64 {
    let bindings = BTreeMap::from([(Symbol::new("x"), binary64_real(numerator, denominator))]);
    evaluate_real_binary64(expression, &bindings).expect("guard-carrying expression evaluates")
}

fn evaluate_constant(expression: &Expr) -> f64 {
    evaluate_real_binary64(expression, &BTreeMap::new()).expect("constant expression evaluates")
}

#[test]
fn exact_constants_and_inverse_values_evaluate_to_binary64() {
    assert!((evaluate_constant(&pi()) - std::f64::consts::PI).abs() <= f64::EPSILON);
    assert!((evaluate_constant(&sqrt(2)) - std::f64::consts::SQRT_2).abs() <= 2.0 * f64::EPSILON);

    for (expression, expected, tolerance) in [
        (
            math::real_arcsin(rational(1, 2)),
            std::f64::consts::FRAC_PI_6,
            1e-12,
        ),
        (
            math::real_arccos(rational(1, 2)),
            std::f64::consts::FRAC_PI_3,
            1e-12,
        ),
        (
            math::real_arcsin(integer(1)),
            std::f64::consts::FRAC_PI_2,
            1e-12,
        ),
        (math::real_arccos(integer(-1)), std::f64::consts::PI, 1e-12),
        (
            math::real_arcsinh(integer(1)),
            (1.0 + std::f64::consts::SQRT_2).ln(),
            1e-12,
        ),
        (
            math::real_arccosh(integer(2)),
            (2.0 + 3.0_f64.sqrt()).ln(),
            1e-12,
        ),
    ] {
        let value = evaluate_constant(&expression);
        assert!(
            (value - expected).abs() <= tolerance,
            "{expression} evaluated to {value}, expected {expected}"
        );
    }
}

#[test]
fn calculus_derivatives_evaluate_to_binary64_across_supported_heads() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");

    let derivative = math::differentiate(&math::real_arcsin(x.clone()), &variable)
        .expect("real arcsin derivative");
    let value = evaluate_at(&derivative, 1, 2);
    assert!((value - 2.0 / 3.0_f64.sqrt()).abs() <= 1e-12);

    let derivative = math::differentiate(&math::real_arcsinh(x.clone()), &variable)
        .expect("real arcsinh derivative");
    let value = evaluate_at(&derivative, 1, 2);
    assert!((value - 1.0 / 1.25_f64.sqrt()).abs() <= 1e-12);

    let derivative = math::differentiate(&math::real_arccosh(x.clone()), &variable)
        .expect("real arccosh derivative");
    let value = evaluate_at(&derivative, 2, 1);
    assert!((value - 1.0 / 3.0_f64.sqrt()).abs() <= 1e-12);

    let derivative = math::differentiate(&Expr::apply("ArcSec", [x.clone()]), &variable)
        .expect("arcsec derivative");
    let value = evaluate_at(&derivative, 2, 1);
    assert!((value - 1.0 / (2.0 * 3.0_f64.sqrt())).abs() <= 1e-12);

    let derivative = math::differentiate(&Expr::apply("ArcSech", [x.clone()]), &variable)
        .expect("arcsech derivative");
    let value = evaluate_at(&derivative, 1, 2);
    assert!((value + 1.0 / (0.5 * 0.75_f64.sqrt())).abs() <= 1e-12);

    let product_log = math::product_log(x.clone()).expect("symbolic ProductLog");
    let derivative = math::differentiate(&product_log, &variable).expect("ProductLog derivative");
    let omega = evaluate_constant(&math::product_log(integer(1)).expect("W(1)"));
    let value = evaluate_at(&derivative, 1, 1);
    assert!((value - omega / (1.0 + omega)).abs() <= 1e-12);

    let log_integral = math::log_integral(x.clone()).expect("symbolic LogIntegral");
    let derivative = math::differentiate(&log_integral, &variable).expect("LogIntegral derivative");
    let value = evaluate_at(&derivative, 2, 1);
    assert!((value - 2.0_f64.ln().recip()).abs() <= 1e-12);

    let polylog = math::polylog(2, x.clone()).expect("symbolic PolyLog(2, x)");
    let derivative = math::differentiate(&polylog, &variable).expect("PolyLog derivative");
    let value = evaluate_at(&derivative, 1, 2);
    assert!((value - 2.0 * 2.0_f64.ln()).abs() <= 1e-12);

    let erf = math::erf(x.clone());
    let derivative = math::differentiate(&erf, &variable).expect("erf derivative");
    assert!(derivative.domain_conditions().iter().any(|condition| matches!(
        condition,
        DomainCondition::Predicate { name, .. } if name.as_ref() == REAL_ERF_DOMAIN_PREDICATE
    )));
    let value = evaluate_at(&derivative, 1, 2);
    let expected = 2.0 * (-0.25_f64).exp() / std::f64::consts::PI.sqrt();
    assert!((value - expected).abs() <= 1e-12);

    // Substitute an algebraic value before evaluating so the LambertW guard
    // must certify an algebraic argument rather than a dyadic symbol binding.
    let algebraic_argument = sqrt(2);
    let product_log = math::product_log(x.clone()).expect("symbolic ProductLog");
    let derivative = math::differentiate(&product_log, &variable).expect("ProductLog derivative");
    let substituted = substitute(
        &derivative,
        &HashMap::from([(x.clone(), algebraic_argument.clone())]),
    )
    .expect("algebraic substitution into the ProductLog derivative");
    let value = evaluate_constant(&substituted);
    let omega = evaluate_constant(&math::product_log(algebraic_argument).expect("W(sqrt(2))"));
    let expected = (-omega).exp() / (1.0 + omega);
    assert!((value - expected).abs() <= 1e-12);
}

#[test]
fn native_integration_and_differentiation_round_trip_to_binary64() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let quadratic = Expr::add([integer(1), Expr::pow(x.clone(), 2).expect("x squared")]);

    let reciprocal =
        Expr::pow(quadratic.clone(), -1).expect("reciprocal of 1 + x^2 carries a nonzero guard");
    let antiderivative = reciprocal
        .integrate(&variable)
        .expect("the exact rational backend integrates 1/(1 + x^2)");
    let pi_over_four = evaluate_at(&antiderivative, 1, 1) - evaluate_at(&antiderivative, 0, 1);
    assert!(
        (pi_over_four - std::f64::consts::FRAC_PI_4).abs() <= 1e-12,
        "1/(1 + x^2) integrated to {pi_over_four}, expected pi/4"
    );

    let integrand = Expr::mul([
        integer(2),
        x.clone(),
        Expr::pow(quadratic, -1).expect("reciprocal of 1 + x^2"),
    ]);
    let antiderivative = integrand
        .integrate(&variable)
        .expect("the exact rational backend integrates 2x/(1 + x^2)");
    let log_two = evaluate_at(&antiderivative, 1, 1) - evaluate_at(&antiderivative, 0, 1);
    assert!(
        (log_two - 2.0_f64.ln()).abs() <= 1e-12,
        "2x/(1 + x^2) integrated to {log_two}, expected ln(2)"
    );

    let derivative = math::differentiate(&antiderivative, &variable)
        .expect("the certified antiderivative differentiates");
    let derivative_at_one = evaluate_at(&derivative, 1, 1);
    let integrand_at_one = evaluate_at(&integrand, 1, 1);
    assert!((derivative_at_one - integrand_at_one).abs() <= 1e-12);

    // Native integration does not expose a tan strategy here; verify the
    // logarithmic antiderivative seam directly instead of editing integration.
    let cosine = Expr::apply("cos", [x.clone()]);
    let antiderivative = Expr::mul([integer(-1), Expr::apply("log_abs", [cosine])]);
    let value = evaluate_at(&antiderivative, 1, 2) - evaluate_at(&antiderivative, 0, 1);
    let expected = -(0.5_f64.cos().ln());
    assert!((value - expected).abs() <= 1e-12);
    let derivative = math::differentiate(&antiderivative, &variable)
        .expect("the logarithmic tangent antiderivative differentiates");
    assert!((evaluate_at(&derivative, 1, 2) - 0.5_f64.tan()).abs() <= 1e-12);
}

#[test]
fn principal_complex_cube_root_stays_consistent_with_the_real_odd_root() {
    let one_third = Expr::from_normalized_rational(normalized_rational(1, 3));
    let principal =
        math::principal_power(integer(-8), one_third.clone()).expect("principal cube root of -8");
    let expected = Expr::add([integer(1), Expr::mul([imaginary_unit(), sqrt(3)])]);
    assert_eq!(principal, expected);

    let precision = binary64_work_precision();
    let value = evaluate_complex(&principal, &BTreeMap::new(), precision)
        .expect("the exact complex cube root evaluates");
    assert!((value.real().to_f64().expect("finite real") - 1.0).abs() <= 1e-12);
    assert!(
        (value.imaginary().to_f64().expect("finite imaginary") - 3.0_f64.sqrt()).abs() <= 1e-12
    );

    // The principal sixth root of -1 is the cube root of I and must stay exact.
    let sixth_root = math::principal_power(
        integer(-1),
        Expr::from_normalized_rational(normalized_rational(1, 6)),
    )
    .expect("principal sixth root of -1");
    let expected_sixth = Expr::add([
        Expr::mul([rational(1, 2), sqrt(3)]),
        Expr::mul([imaginary_unit(), rational(1, 2)]),
    ]);
    assert_eq!(sixth_root, expected_sixth);
    let value = evaluate_complex(&sixth_root, &BTreeMap::new(), precision)
        .expect("the exact sixth root evaluates");
    assert!((value.real().to_f64().expect("finite real") - 3.0_f64.sqrt() / 2.0).abs() <= 1e-12);
    assert!((value.imaginary().to_f64().expect("finite imaginary") - 0.5).abs() <= 1e-12);

    // The real odd-root API must remain on the real branch and disagree with the
    // principal complex cube root, which is 1 + I*sqrt(3).
    let real_root =
        math::real_rational_power(integer(-8), normalized_rational(1, 3)).expect("real odd root");
    assert_eq!(real_root, integer(-2));
    assert_eq!(evaluate_constant(&real_root), -2.0);
}
