use std::{cmp::Ordering, collections::BTreeMap};

use num_bigint::BigInt;
use num_rational::BigRational;

use super::{
    MAX_NUMERICAL_IVP_ATTEMPTS, MAX_NUMERICAL_IVP_DIMENSION, MAX_NUMERICAL_IVP_PRECISION_BITS,
    NumericalIvp, NumericalIvpError, NumericalIvpOptions, integrate_ivp,
};
use crate::{BinaryPrecision, Expr, HighPrecisionReal, NumericEvaluationError, Symbol};

fn precision(bits: u32) -> BinaryPrecision {
    BinaryPrecision::new(bits).expect("valid precision")
}

fn real(numerator: i64, denominator: i64, precision: BinaryPrecision) -> HighPrecisionReal {
    HighPrecisionReal::from_rational(
        &BigRational::new(BigInt::from(numerator), BigInt::from(denominator)),
        precision,
    )
    .expect("representable rational")
}

fn scalar_problem(rhs: Expr) -> NumericalIvp {
    NumericalIvp::new(Symbol::new("t"), vec![Symbol::new("y")], vec![rhs])
        .expect("valid scalar IVP")
}

fn options(
    precision: BinaryPrecision,
    tolerance: (i64, i64),
    initial_step: (i64, i64),
    minimum_step: (i64, i64),
    max_attempts: usize,
) -> NumericalIvpOptions {
    NumericalIvpOptions::new(
        precision,
        real(tolerance.0, tolerance.1, precision),
        HighPrecisionReal::zero(precision),
        real(initial_step.0, initial_step.1, precision),
        real(minimum_step.0, minimum_step.1, precision),
        max_attempts,
    )
    .expect("valid options")
}

#[test]
fn constant_rhs_is_exact_and_repeated_runs_are_deterministic() {
    let p = precision(128);
    let problem = scalar_problem(Expr::integer(1));
    let settings = options(p, (1, 100_000), (1, 1), (1, 1_000_000), 100);
    let initial_state = [HighPrecisionReal::zero(p)];
    let parameters = BTreeMap::new();
    let first = integrate_ivp(
        &problem,
        &HighPrecisionReal::zero(p),
        &HighPrecisionReal::one(p),
        &initial_state,
        &parameters,
        &settings,
    )
    .expect("constant derivative integrates exactly");
    let second = integrate_ivp(
        &problem,
        &HighPrecisionReal::zero(p),
        &HighPrecisionReal::one(p),
        &initial_state,
        &parameters,
        &settings,
    )
    .expect("repeat run is deterministic");

    assert_eq!(first, second);
    assert_eq!(first.final_state, vec![HighPrecisionReal::one(p)]);
    assert_eq!(first.statistics.attempted_steps, 1);
    assert_eq!(first.statistics.accepted_steps, 1);
    assert_eq!(first.statistics.rejected_steps, 0);
    assert_eq!(first.statistics.rhs_evaluations, 2);
    assert!(first.statistics.max_accepted_error_ratio.is_zero());
    assert_eq!(first.working_precision.bits(), p.bits() + 64);
}

#[test]
fn two_state_system_uses_each_state_binding_in_coordinate_order() {
    let p = precision(128);
    let problem = NumericalIvp::new(
        Symbol::new("t"),
        vec![Symbol::new("x"), Symbol::new("y")],
        vec![Expr::symbol("y"), Expr::integer(0)],
    )
    .expect("two-state system");
    let settings = options(p, (1, 100_000), (1, 1), (1, 1_000_000), 100);
    let result = integrate_ivp(
        &problem,
        &HighPrecisionReal::zero(p),
        &HighPrecisionReal::one(p),
        &[
            HighPrecisionReal::zero(p),
            HighPrecisionReal::from_f64(2.0, p).unwrap(),
        ],
        &BTreeMap::new(),
        &settings,
    )
    .expect("coupled state system");

    assert_eq!(
        result.final_state,
        vec![
            HighPrecisionReal::from_f64(2.0, p).unwrap(),
            HighPrecisionReal::from_f64(2.0, p).unwrap()
        ]
    );
    assert_eq!(result.statistics.accepted_steps, 1);
}

#[test]
fn adaptive_error_indicator_tracks_exponential_ivp_against_closed_form() {
    let p = precision(128);
    let problem = scalar_problem(Expr::symbol("y"));
    let settings = options(p, (1, 100_000), (1, 1), (1, 1_000_000), 5_000);
    let result = integrate_ivp(
        &problem,
        &HighPrecisionReal::zero(p),
        &HighPrecisionReal::one(p),
        &[HighPrecisionReal::one(p)],
        &BTreeMap::new(),
        &settings,
    )
    .expect("adaptive exponential IVP");
    let exact = HighPrecisionReal::one(p).exp().expect("exp(1) reference");
    let error = exact.checked_sub(&result.final_state[0]).unwrap().abs();
    let observed_bound = real(1, 5_000, p);
    let one = HighPrecisionReal::one(result.working_precision);

    assert!(error.compare(&observed_bound).unwrap() != Ordering::Greater);
    assert!(result.statistics.rejected_steps > 0);
    assert_eq!(
        result.statistics.accepted_steps + result.statistics.rejected_steps,
        result.statistics.attempted_steps
    );
    assert_eq!(
        result.statistics.rhs_evaluations,
        2 * result.statistics.attempted_steps
    );
    assert!(
        result
            .statistics
            .max_accepted_error_ratio
            .compare(&one)
            .unwrap()
            != Ordering::Greater
    );
}

#[test]
fn linear_time_rhs_matches_the_exact_quadratic_solution() {
    let p = precision(128);
    let problem = scalar_problem(Expr::symbol("t"));
    let settings = options(p, (1, 100_000), (1, 1), (1, 1_000_000), 5_000);
    let result = integrate_ivp(
        &problem,
        &HighPrecisionReal::zero(p),
        &HighPrecisionReal::one(p),
        &[HighPrecisionReal::zero(p)],
        &BTreeMap::new(),
        &settings,
    )
    .expect("linear time RHS");
    let exact = real(1, 2, p);
    let error = exact.checked_sub(&result.final_state[0]).unwrap().abs();
    let observed_bound = real(1, 1_000_000_000_000, p);

    assert!(error.compare(&observed_bound).unwrap() != Ordering::Greater);
    assert!(result.statistics.rejected_steps > 0);
}

#[test]
fn minimum_step_returns_typed_tolerance_failure() {
    let p = precision(32);
    let problem = scalar_problem(Expr::symbol("y"));
    let smallest_output_ulp = (1_i64, 1_i64 << p.bits());
    let settings = options(p, smallest_output_ulp, (1, 1), (1, 2), 100);
    let error = integrate_ivp(
        &problem,
        &HighPrecisionReal::zero(p),
        &HighPrecisionReal::one(p),
        &[HighPrecisionReal::one(p)],
        &BTreeMap::new(),
        &settings,
    )
    .expect_err("minimum step cannot satisfy one-ulp tolerance");
    assert!(matches!(
        error,
        NumericalIvpError::ToleranceNotMet {
            attempted_steps: 1,
            error_ratio,
        } if error_ratio.is_positive()
    ));
}

#[test]
fn unsupported_rhs_functions_fail_closed() {
    let p = precision(64);
    let problem = scalar_problem(Expr::apply("AiryAi", [Expr::symbol("y")]));
    let settings = options(p, (1, 100), (1, 10), (1, 1_000), 100);
    let error = integrate_ivp(
        &problem,
        &HighPrecisionReal::zero(p),
        &HighPrecisionReal::one(p),
        &[HighPrecisionReal::one(p)],
        &BTreeMap::new(),
        &settings,
    )
    .expect_err("unsupported Airy function is refused");
    assert!(matches!(
        error,
        NumericalIvpError::NumericEvaluation(NumericEvaluationError::UnsupportedFunction(_))
    ));
}

#[test]
fn attempt_limit_returns_an_error_not_a_partial_final_state() {
    let p = precision(64);
    let problem = scalar_problem(Expr::symbol("y"));
    let settings = options(p, (1, 1_000_000), (1, 1), (1, 1_000_000), 1);
    let error = integrate_ivp(
        &problem,
        &HighPrecisionReal::zero(p),
        &HighPrecisionReal::one(p),
        &[HighPrecisionReal::one(p)],
        &BTreeMap::new(),
        &settings,
    )
    .expect_err("one rejected step cannot reach final time");
    assert!(matches!(
        error,
        NumericalIvpError::MaximumAttempts {
            attempted: 1,
            accepted: 0,
            rejected: 1,
        }
    ));
}

#[test]
fn constructor_and_runtime_enforce_dimensions_precision_and_attempt_bounds() {
    let duplicate = NumericalIvp::new(
        Symbol::new("t"),
        vec![Symbol::new("t")],
        vec![Expr::integer(1)],
    );
    assert!(matches!(
        duplicate,
        Err(NumericalIvpError::DuplicateVariableSymbol(_))
    ));
    let too_many = NumericalIvp::new(
        Symbol::new("t"),
        (0..=MAX_NUMERICAL_IVP_DIMENSION)
            .map(|index| Symbol::new(format!("y{index}")))
            .collect(),
        vec![Expr::integer(0); MAX_NUMERICAL_IVP_DIMENSION + 1],
    );
    assert!(matches!(
        too_many,
        Err(NumericalIvpError::DimensionLimit { .. })
    ));

    let p = precision(64);
    let problem = scalar_problem(Expr::integer(1));
    let settings = options(p, (1, 10), (1, 1), (1, 10), 1);
    assert!(matches!(
        integrate_ivp(
            &problem,
            &HighPrecisionReal::zero(p),
            &HighPrecisionReal::one(p),
            &[HighPrecisionReal::zero(precision(32))],
            &BTreeMap::new(),
            &settings,
        ),
        Err(NumericalIvpError::PrecisionMismatch { .. })
    ));
    assert!(matches!(
        NumericalIvpOptions::new(
            precision(MAX_NUMERICAL_IVP_PRECISION_BITS + 1),
            real(1, 10, precision(MAX_NUMERICAL_IVP_PRECISION_BITS + 1)),
            HighPrecisionReal::zero(precision(MAX_NUMERICAL_IVP_PRECISION_BITS + 1)),
            HighPrecisionReal::one(precision(MAX_NUMERICAL_IVP_PRECISION_BITS + 1)),
            real(1, 10, precision(MAX_NUMERICAL_IVP_PRECISION_BITS + 1)),
            1,
        ),
        Err(NumericalIvpError::PrecisionLimit { .. })
    ));
    assert!(matches!(
        NumericalIvpOptions::new(
            p,
            real(1, 10, p),
            HighPrecisionReal::zero(p),
            HighPrecisionReal::one(p),
            real(1, 10, p),
            MAX_NUMERICAL_IVP_ATTEMPTS + 1,
        ),
        Err(NumericalIvpError::InvalidAttemptLimit { .. })
    ));
}
