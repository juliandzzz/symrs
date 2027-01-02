use num_bigint::BigInt;
use num_rational::BigRational;

use crate::{DomainCondition, Expr, Symbol};

use super::{
    CertifiedLimit, GeneralLimitOutcome, LimitCertificate, LimitCertificateEvidence,
    LimitCoordinateChange, LimitDirection, LimitError, LimitLeadingTerm, LimitLimits, LimitOutcome,
    LimitSign, LimitTarget, LimitValue, MAX_LIMIT_TAYLOR_ORDER, RationalContinuityDomainCheck,
    RationalContinuityHead, limit, limit_at,
};

fn variable() -> (Expr, Symbol) {
    (Expr::symbol("x"), Symbol::new("x"))
}

fn power(base: Expr, exponent: i64) -> Expr {
    Expr::pow(base, exponent).expect("test power is defined")
}

fn ratio(numerator: Expr, denominator: Expr) -> Expr {
    Expr::mul([numerator, power(denominator, -1)])
}

fn eval(expression: &Expr, direction: LimitDirection) -> LimitOutcome {
    limit(
        expression,
        &Symbol::new("x"),
        direction,
        LimitLimits::default(),
    )
    .expect("default limits are valid")
}

fn assert_finite(outcome: LimitOutcome, numerator: i64, denominator: i64) {
    let expected = BigRational::new(BigInt::from(numerator), BigInt::from(denominator));
    let LimitOutcome::Finite(value) = outcome else {
        panic!("expected a finite limit, received {outcome:?}");
    };
    assert_eq!(value.as_rational(), Some(&expected));
}

fn rational_target(numerator: i64, denominator: i64, direction: LimitDirection) -> LimitTarget {
    LimitTarget::AtRational {
        point: BigRational::new(BigInt::from(numerator), BigInt::from(denominator)),
        direction,
    }
}

fn eval_general(
    expression: &Expr,
    target: LimitTarget,
    limits: LimitLimits,
) -> GeneralLimitOutcome {
    limit_at(expression, &Symbol::new("x"), target, limits)
        .expect("general-limit configuration is valid")
}

fn try_eval_general(
    expression: &Expr,
    target: LimitTarget,
    limits: LimitLimits,
) -> Result<GeneralLimitOutcome, LimitError> {
    limit_at(expression, &Symbol::new("x"), target, limits)
}

fn assert_general_finite(
    outcome: GeneralLimitOutcome,
    numerator: i64,
    denominator: i64,
) -> LimitCertificate {
    let expected = BigRational::new(BigInt::from(numerator), BigInt::from(denominator));
    let GeneralLimitOutcome::Certified(CertifiedLimit { value, certificate }) = outcome else {
        panic!("expected a finite general limit, received {outcome:?}");
    };
    let LimitValue::Finite(value) = value else {
        panic!("expected a finite general limit, received {value:?}");
    };
    assert_eq!(value.as_rational(), Some(&expected));
    certificate
}

fn assert_general_value(outcome: GeneralLimitOutcome, expected: LimitValue) -> LimitCertificate {
    let GeneralLimitOutcome::Certified(CertifiedLimit { value, certificate }) = outcome else {
        panic!("expected a certified general limit, received {outcome:?}");
    };
    assert_eq!(value, expected);
    certificate
}

mod asymptotic;
mod basic;
mod complex;
mod general;
mod oscillation;
mod parameters;
mod piecewise;
