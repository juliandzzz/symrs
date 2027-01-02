//! Bounded adaptive real initial-value problem integration.

use std::{cmp::Ordering, collections::BTreeMap, collections::BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use thiserror::Error;

use super::eval::{NumericEvaluationError, evaluate_real};
use crate::math::{
    BinaryPrecision, HighPrecisionError, HighPrecisionReal, MAX_BINARY_PRECISION_BITS,
};
use crate::{Expr, Symbol};

/// Extra working precision used for stage evaluations and local error tests.
pub const NUMERICAL_IVP_GUARD_BITS: u32 = 64;
/// Maximum requested precision; the guard bits must also fit the evaluator.
pub const MAX_NUMERICAL_IVP_PRECISION_BITS: u32 =
    MAX_BINARY_PRECISION_BITS - NUMERICAL_IVP_GUARD_BITS;
/// Maximum number of dependent variables in one integrated system.
pub const MAX_NUMERICAL_IVP_DIMENSION: usize = 16;
/// Maximum number of fixed parameter bindings.
pub const MAX_NUMERICAL_IVP_PARAMETERS: usize = 64;
/// Maximum accepted plus rejected adaptive step attempts.
pub const MAX_NUMERICAL_IVP_ATTEMPTS: usize = 20_000;

/// A real-valued first-order initial-value problem y' = f(t, y).
///
/// Each derivative expression is evaluated through the existing real numeric
/// evaluator. The independent variable and dependent-variable symbols must be
/// distinct; other symbols are explicit parameter bindings at integration time.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NumericalIvp {
    time_variable: Symbol,
    state_variables: Box<[Symbol]>,
    derivatives: Box<[Expr]>,
}

impl NumericalIvp {
    /// Creates a first-order real system with one derivative expression per
    /// state variable.
    ///
    /// # Errors
    /// Returns an error for an empty or oversized state, mismatched derivative
    /// count, or duplicate time/state symbols.
    pub fn new(
        time_variable: Symbol,
        state_variables: Vec<Symbol>,
        derivatives: Vec<Expr>,
    ) -> Result<Self, NumericalIvpError> {
        let dimension = state_variables.len();
        if dimension == 0 || dimension > MAX_NUMERICAL_IVP_DIMENSION {
            return Err(NumericalIvpError::DimensionLimit {
                actual: dimension,
                maximum: MAX_NUMERICAL_IVP_DIMENSION,
            });
        }
        if derivatives.len() != dimension {
            return Err(NumericalIvpError::EquationCountMismatch {
                states: dimension,
                derivatives: derivatives.len(),
            });
        }

        let mut symbols = BTreeSet::new();
        symbols.insert(time_variable.clone());
        for symbol in &state_variables {
            if !symbols.insert(symbol.clone()) {
                return Err(NumericalIvpError::DuplicateVariableSymbol(
                    symbol.name().to_owned(),
                ));
            }
        }

        Ok(Self {
            time_variable,
            state_variables: state_variables.into_boxed_slice(),
            derivatives: derivatives.into_boxed_slice(),
        })
    }

    /// Returns the number of dependent variables.
    pub fn dimension(&self) -> usize {
        self.state_variables.len()
    }

    /// Returns the independent-variable symbol.
    pub fn time_variable(&self) -> &Symbol {
        &self.time_variable
    }

    /// Returns the dependent-variable symbols in state-vector order.
    pub fn state_variables(&self) -> &[Symbol] {
        &self.state_variables
    }

    /// Returns the right-hand-side expressions in state-vector order.
    pub fn derivatives(&self) -> &[Expr] {
        &self.derivatives
    }
}

/// Validated precision, tolerance, step, and work limits for an IVP run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NumericalIvpOptions {
    precision: BinaryPrecision,
    absolute_tolerance: HighPrecisionReal,
    relative_tolerance: HighPrecisionReal,
    initial_step: HighPrecisionReal,
    minimum_step: HighPrecisionReal,
    max_attempts: usize,
}

impl NumericalIvpOptions {
    /// Creates options for one adaptive Heun-Euler integration.
    ///
    /// Tolerances and step sizes must use the requested precision. Absolute
    /// tolerance must be positive; relative tolerance may be zero. Step sizes
    /// are positive magnitudes, and minimum_step may not exceed initial_step.
    ///
    /// # Errors
    /// Returns an error when precision exceeds the guard-bit limit, numeric
    /// inputs use another precision, tolerances or step sizes are invalid, or
    /// max_attempts is outside 1..=MAX_NUMERICAL_IVP_ATTEMPTS.
    pub fn new(
        precision: BinaryPrecision,
        absolute_tolerance: HighPrecisionReal,
        relative_tolerance: HighPrecisionReal,
        initial_step: HighPrecisionReal,
        minimum_step: HighPrecisionReal,
        max_attempts: usize,
    ) -> Result<Self, NumericalIvpError> {
        if precision.bits() > MAX_NUMERICAL_IVP_PRECISION_BITS {
            return Err(NumericalIvpError::PrecisionLimit {
                requested: precision.bits(),
                maximum: MAX_NUMERICAL_IVP_PRECISION_BITS,
            });
        }
        for value in [
            &absolute_tolerance,
            &relative_tolerance,
            &initial_step,
            &minimum_step,
        ] {
            require_precision(value, precision)?;
        }
        if !absolute_tolerance.is_positive() || relative_tolerance.is_negative() {
            return Err(NumericalIvpError::InvalidTolerance);
        }
        if !initial_step.is_positive()
            || !minimum_step.is_positive()
            || minimum_step.compare(&initial_step)? == Ordering::Greater
        {
            return Err(NumericalIvpError::InvalidStepSize);
        }
        if max_attempts == 0 || max_attempts > MAX_NUMERICAL_IVP_ATTEMPTS {
            return Err(NumericalIvpError::InvalidAttemptLimit {
                requested: max_attempts,
                maximum: MAX_NUMERICAL_IVP_ATTEMPTS,
            });
        }

        Ok(Self {
            precision,
            absolute_tolerance,
            relative_tolerance,
            initial_step,
            minimum_step,
            max_attempts,
        })
    }

    /// Returns the requested output precision.
    pub const fn precision(&self) -> BinaryPrecision {
        self.precision
    }

    /// Returns the configured maximum number of attempted steps.
    pub const fn max_attempts(&self) -> usize {
        self.max_attempts
    }
}

/// Diagnostics for accepted and rejected adaptive steps.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NumericalIvpStatistics {
    /// Total accepted plus rejected step attempts.
    pub attempted_steps: usize,
    /// Steps whose embedded local-error ratio was at most one.
    pub accepted_steps: usize,
    /// Steps rejected because their embedded local-error ratio exceeded one.
    pub rejected_steps: usize,
    /// Successful vector-field evaluations; two per completed attempt.
    pub rhs_evaluations: usize,
    /// Largest accepted per-coordinate normalized error indicator, at working precision.
    pub max_accepted_error_ratio: HighPrecisionReal,
}

/// The final state and deterministic work summary of a successful IVP run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NumericalIvpResult {
    /// Requested final time, rounded only to the configured output precision.
    pub final_time: HighPrecisionReal,
    /// Final state in the order supplied to NumericalIvp::new.
    pub final_state: Vec<HighPrecisionReal>,
    /// Requested output precision.
    pub precision: BinaryPrecision,
    /// Internal precision used for stage and error-estimator arithmetic.
    pub working_precision: BinaryPrecision,
    /// Accepted/rejected-step and local-error diagnostics.
    pub statistics: NumericalIvpStatistics,
}

/// Errors raised by IVP construction, adaptive stepping, or real RHS evaluation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum NumericalIvpError {
    /// The number of state variables must be between one and the supported maximum.
    #[error("IVP dimension {actual} is outside supported range 1..={maximum}")]
    DimensionLimit { actual: usize, maximum: usize },
    /// There must be one right-hand side for every state variable.
    #[error("IVP has {states} states but {derivatives} derivative expressions")]
    EquationCountMismatch { states: usize, derivatives: usize },
    /// The supplied initial state has another dimension than the IVP.
    #[error("initial state has {actual} values, expected {expected}")]
    InitialStateDimensionMismatch { expected: usize, actual: usize },
    /// The independent variable and dependent variables must be distinct.
    #[error("IVP variable {0} is declared more than once")]
    DuplicateVariableSymbol(String),
    /// A parameter binding may not replace a time or state variable.
    #[error("parameter binding shadows IVP variable {0}")]
    ParameterShadowsVariable(String),
    /// The fixed parameter map exceeds its explicit resource bound.
    #[error("IVP has {actual} parameters; maximum supported is {maximum}")]
    ParameterLimit { actual: usize, maximum: usize },
    /// The requested precision leaves insufficient room for guard bits.
    #[error("requested precision {requested} exceeds IVP limit {maximum} bits")]
    PrecisionLimit { requested: u32, maximum: u32 },
    /// A time, state, parameter, or option value has another precision.
    #[error("precision mismatch: expected {expected} bits, received {actual} bits")]
    PrecisionMismatch { expected: u32, actual: u32 },
    /// Absolute tolerance must be positive and relative tolerance nonnegative.
    #[error("IVP absolute tolerance must be positive and relative tolerance nonnegative")]
    InvalidTolerance,
    /// Initial and minimum step magnitudes must be positive with minimum <= initial.
    #[error("IVP step sizes must be positive and minimum step must not exceed initial step")]
    InvalidStepSize,
    /// The attempted-step limit is zero or exceeds the module's hard limit.
    #[error("IVP attempt limit {requested} is outside 1..={maximum}")]
    InvalidAttemptLimit { requested: usize, maximum: usize },
    /// The step limit was reached before the final time.
    #[error(
        "IVP reached its attempt limit after {attempted} attempts ({accepted} accepted, {rejected} rejected)"
    )]
    MaximumAttempts {
        attempted: usize,
        accepted: usize,
        rejected: usize,
    },
    /// The requested local criterion cannot be met without violating minimum_step.
    #[error(
        "IVP local error ratio {error_ratio} exceeds one at the minimum step after {attempted_steps} attempts"
    )]
    ToleranceNotMet {
        attempted_steps: usize,
        error_ratio: HighPrecisionReal,
    },
    /// A nonzero step could not advance the fixed-point time value.
    #[error("IVP step size cannot advance time at the working precision")]
    StepUnderflow { attempted_steps: usize },
    /// An RHS expression or source-domain check is outside supported evaluation.
    #[error(transparent)]
    NumericEvaluation(#[from] NumericEvaluationError),
    /// A checked fixed-point operation exceeded its numeric limits.
    #[error(transparent)]
    HighPrecision(#[from] HighPrecisionError),
}

/// Integrates a real first-order IVP with an adaptive embedded Euler-Heun pair.
///
/// Each trial computes an Euler predictor and a Heun corrector. For every state
/// coordinate i, it accepts the step exactly when
/// abs(y_heun[i] - y_euler[i]) <= abs_tol + rel_tol * max(abs(y[i]), abs(y_heun[i])).
/// The infinity norm of these ratios controls step size. This is a deterministic
/// local error indicator, not a rigorous global error enclosure.
///
/// # Errors
/// Returns typed dimension, precision, resource, tolerance, unsupported-function,
/// domain, or fixed-point arithmetic errors. It never returns a partial state as
/// if the requested final time had been reached.
pub fn integrate_ivp(
    problem: &NumericalIvp,
    initial_time: &HighPrecisionReal,
    final_time: &HighPrecisionReal,
    initial_state: &[HighPrecisionReal],
    parameters: &BTreeMap<Symbol, HighPrecisionReal>,
    options: &NumericalIvpOptions,
) -> Result<NumericalIvpResult, NumericalIvpError> {
    if initial_state.len() != problem.dimension() {
        return Err(NumericalIvpError::InitialStateDimensionMismatch {
            expected: problem.dimension(),
            actual: initial_state.len(),
        });
    }
    if parameters.len() > MAX_NUMERICAL_IVP_PARAMETERS {
        return Err(NumericalIvpError::ParameterLimit {
            actual: parameters.len(),
            maximum: MAX_NUMERICAL_IVP_PARAMETERS,
        });
    }

    let output_precision = options.precision;
    for value in [initial_time, final_time]
        .into_iter()
        .chain(initial_state.iter())
        .chain(parameters.values())
    {
        require_precision(value, output_precision)?;
    }
    for symbol in parameters.keys() {
        if symbol == &problem.time_variable
            || problem.state_variables.iter().any(|state| state == symbol)
        {
            return Err(NumericalIvpError::ParameterShadowsVariable(
                symbol.name().to_owned(),
            ));
        }
    }

    let working_precision =
        BinaryPrecision::new(output_precision.bits() + NUMERICAL_IVP_GUARD_BITS)?;
    let mut time = initial_time.with_precision(working_precision)?;
    let end_time = final_time.with_precision(working_precision)?;
    let mut state = initial_state
        .iter()
        .map(|value| value.with_precision(working_precision))
        .collect::<Result<Vec<_>, _>>()?;
    let mut evaluator = RhsEvaluator::new(problem, parameters, working_precision)?;

    let zero = HighPrecisionReal::zero(working_precision);
    let one = HighPrecisionReal::one(working_precision);
    let half = rational(1, 2, working_precision)?;
    let safety = rational(9, 10, working_precision)?;
    let minimum_factor = rational(
        MIN_STEP_FACTOR_NUMERATOR,
        MIN_STEP_FACTOR_DENOMINATOR,
        working_precision,
    )?;
    let maximum_factor = rational(
        MAX_STEP_FACTOR_NUMERATOR,
        MAX_STEP_FACTOR_DENOMINATOR,
        working_precision,
    )?;
    let growth_cutoff = rational(81, 400, working_precision)?;
    let absolute_tolerance = options
        .absolute_tolerance
        .with_precision(working_precision)?;
    let relative_tolerance = options
        .relative_tolerance
        .with_precision(working_precision)?;
    let minimum_step = options.minimum_step.with_precision(working_precision)?;
    let mut step_size = options.initial_step.with_precision(working_precision)?;

    let mut attempted_steps = 0;
    let mut accepted_steps = 0;
    let mut rejected_steps = 0;
    let mut rhs_evaluations = 0;
    let mut max_accepted_error_ratio = zero.clone();

    while time != end_time {
        if attempted_steps == options.max_attempts {
            return Err(NumericalIvpError::MaximumAttempts {
                attempted: attempted_steps,
                accepted: accepted_steps,
                rejected: rejected_steps,
            });
        }

        let remaining = end_time.checked_sub(&time)?.abs();
        let magnitude = if step_size.compare(&remaining)? == Ordering::Greater {
            remaining.clone()
        } else {
            step_size.clone()
        };
        let forward = end_time.compare(&time)? == Ordering::Greater;
        let signed_step = if forward {
            magnitude.clone()
        } else {
            magnitude.negated()
        };
        let trial_time = if magnitude == remaining {
            end_time.clone()
        } else {
            time.checked_add(&signed_step)?
        };
        if trial_time == time {
            return Err(NumericalIvpError::StepUnderflow {
                attempted_steps: attempted_steps + 1,
            });
        }

        let first_slope = evaluator.evaluate(&time, &state)?;
        let euler_state = euler_step(&state, &signed_step, &first_slope)?;
        let second_slope = evaluator.evaluate(&trial_time, &euler_state)?;
        let corrected_state = heun_step(&state, &signed_step, &first_slope, &second_slope, &half)?;
        let error_ratio = local_error_ratio(
            &euler_state,
            &corrected_state,
            &state,
            &absolute_tolerance,
            &relative_tolerance,
        )?;
        attempted_steps += 1;
        rhs_evaluations += 2;

        if error_ratio.compare(&one)? != Ordering::Greater {
            accepted_steps += 1;
            if error_ratio.compare(&max_accepted_error_ratio)? == Ordering::Greater {
                max_accepted_error_ratio = error_ratio.clone();
            }
            state = corrected_state;
            time = trial_time;
            if time == end_time {
                break;
            }
            let factor = step_factor(
                &error_ratio,
                &one,
                &safety,
                &minimum_factor,
                &maximum_factor,
                &growth_cutoff,
            )?;
            step_size = magnitude.checked_mul(&factor)?;
            if step_size.compare(&minimum_step)? == Ordering::Less {
                step_size = minimum_step.clone();
            }
        } else {
            rejected_steps += 1;
            let factor = step_factor(
                &error_ratio,
                &one,
                &safety,
                &minimum_factor,
                &maximum_factor,
                &growth_cutoff,
            )?;
            let reduced_step = magnitude.checked_mul(&factor)?;
            if magnitude.compare(&minimum_step)? != Ordering::Greater
                || reduced_step.compare(&minimum_step)? == Ordering::Less
            {
                return Err(NumericalIvpError::ToleranceNotMet {
                    attempted_steps,
                    error_ratio,
                });
            }
            step_size = reduced_step;
        }
    }

    let final_state = state
        .iter()
        .map(|value| value.with_precision(output_precision))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(NumericalIvpResult {
        final_time: final_time.clone(),
        final_state,
        precision: output_precision,
        working_precision,
        statistics: NumericalIvpStatistics {
            attempted_steps,
            accepted_steps,
            rejected_steps,
            rhs_evaluations,
            max_accepted_error_ratio,
        },
    })
}

const MIN_STEP_FACTOR_NUMERATOR: i64 = 1;
const MIN_STEP_FACTOR_DENOMINATOR: i64 = 5;
const MAX_STEP_FACTOR_NUMERATOR: i64 = 2;
const MAX_STEP_FACTOR_DENOMINATOR: i64 = 1;

struct RhsEvaluator<'a> {
    problem: &'a NumericalIvp,
    bindings: BTreeMap<Symbol, HighPrecisionReal>,
}

impl<'a> RhsEvaluator<'a> {
    fn new(
        problem: &'a NumericalIvp,
        parameters: &BTreeMap<Symbol, HighPrecisionReal>,
        precision: BinaryPrecision,
    ) -> Result<Self, NumericalIvpError> {
        let mut bindings = parameters
            .iter()
            .map(|(symbol, value)| Ok((symbol.clone(), value.with_precision(precision)?)))
            .collect::<Result<BTreeMap<_, _>, HighPrecisionError>>()?;
        bindings.insert(
            problem.time_variable.clone(),
            HighPrecisionReal::zero(precision),
        );
        for symbol in &problem.state_variables {
            bindings.insert(symbol.clone(), HighPrecisionReal::zero(precision));
        }
        Ok(Self { problem, bindings })
    }

    fn evaluate(
        &mut self,
        time: &HighPrecisionReal,
        state: &[HighPrecisionReal],
    ) -> Result<Vec<HighPrecisionReal>, NumericalIvpError> {
        self.bindings
            .insert(self.problem.time_variable.clone(), time.clone());
        for (symbol, value) in self.problem.state_variables.iter().zip(state) {
            self.bindings.insert(symbol.clone(), value.clone());
        }
        self.problem
            .derivatives
            .iter()
            .map(|expression| {
                evaluate_real(expression, &self.bindings, time.precision())
                    .map_err(NumericalIvpError::from)
            })
            .collect()
    }
}

fn euler_step(
    state: &[HighPrecisionReal],
    step: &HighPrecisionReal,
    slope: &[HighPrecisionReal],
) -> Result<Vec<HighPrecisionReal>, HighPrecisionError> {
    state
        .iter()
        .zip(slope)
        .map(|(value, derivative)| step.checked_mul(derivative)?.checked_add(value))
        .collect()
}

fn heun_step(
    state: &[HighPrecisionReal],
    step: &HighPrecisionReal,
    first_slope: &[HighPrecisionReal],
    second_slope: &[HighPrecisionReal],
    half: &HighPrecisionReal,
) -> Result<Vec<HighPrecisionReal>, HighPrecisionError> {
    state
        .iter()
        .zip(first_slope.iter().zip(second_slope))
        .map(|(value, (first, second))| {
            let mean_slope = first.checked_add(second)?.checked_mul(half)?;
            step.checked_mul(&mean_slope)?.checked_add(value)
        })
        .collect()
}

fn local_error_ratio(
    euler_state: &[HighPrecisionReal],
    heun_state: &[HighPrecisionReal],
    previous_state: &[HighPrecisionReal],
    absolute_tolerance: &HighPrecisionReal,
    relative_tolerance: &HighPrecisionReal,
) -> Result<HighPrecisionReal, HighPrecisionError> {
    let precision = absolute_tolerance.precision();
    let mut maximum = HighPrecisionReal::zero(precision);
    for ((euler, heun), previous) in euler_state.iter().zip(heun_state).zip(previous_state) {
        let absolute_error = heun.checked_sub(euler)?.abs();
        let magnitude = if previous.abs().compare(&heun.abs())? == Ordering::Greater {
            previous.abs()
        } else {
            heun.abs()
        };
        let scale = absolute_tolerance.checked_add(&relative_tolerance.checked_mul(&magnitude)?)?;
        let ratio = absolute_error.checked_div(&scale)?;
        if ratio.compare(&maximum)? == Ordering::Greater {
            maximum = ratio;
        }
    }
    Ok(maximum)
}

fn step_factor(
    error_ratio: &HighPrecisionReal,
    one: &HighPrecisionReal,
    safety: &HighPrecisionReal,
    minimum: &HighPrecisionReal,
    maximum: &HighPrecisionReal,
    growth_cutoff: &HighPrecisionReal,
) -> Result<HighPrecisionReal, HighPrecisionError> {
    if error_ratio.is_zero() || error_ratio.compare(growth_cutoff)? == Ordering::Less {
        return Ok(maximum.clone());
    }
    let reciprocal = one.checked_div(error_ratio)?;
    let proposed = reciprocal.sqrt()?.checked_mul(safety)?;
    if proposed.compare(minimum)? == Ordering::Less {
        Ok(minimum.clone())
    } else if proposed.compare(maximum)? == Ordering::Greater {
        Ok(maximum.clone())
    } else {
        Ok(proposed)
    }
}

fn rational(
    numerator: i64,
    denominator: i64,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal, HighPrecisionError> {
    HighPrecisionReal::from_rational(
        &BigRational::new(BigInt::from(numerator), BigInt::from(denominator)),
        precision,
    )
}

fn require_precision(
    value: &HighPrecisionReal,
    expected: BinaryPrecision,
) -> Result<(), NumericalIvpError> {
    if value.precision() != expected {
        Err(NumericalIvpError::PrecisionMismatch {
            expected: expected.bits(),
            actual: value.precision().bits(),
        })
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::{cmp::Ordering, collections::BTreeMap};

    use num_bigint::BigInt;
    use num_rational::BigRational;

    use super::{
        MAX_NUMERICAL_IVP_ATTEMPTS, MAX_NUMERICAL_IVP_DIMENSION, MAX_NUMERICAL_IVP_PRECISION_BITS,
        NumericalIvp, NumericalIvpError, NumericalIvpOptions, integrate_ivp,
    };
    use crate::math::{BinaryPrecision, HighPrecisionReal, NumericEvaluationError};
    use crate::{Expr, Symbol};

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
}
