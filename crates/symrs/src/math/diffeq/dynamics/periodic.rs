//! Floquet monodromy and planar Melnikov integrals.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_rational::BigRational;
use thiserror::Error;

use crate::math::elementary_simplification::exact_trig_value;
use crate::math::{
    Assumptions, BinaryPrecision, CompiledEvaluator, CompiledEvaluatorCompileError,
    ComplexBranchError, DefiniteIntegralBound, DefiniteIntegralError, DifferentiationError,
    HighPrecisionError, HighPrecisionReal, NumericEvaluationError, Predicate, PredicateDecision,
    SymbolicExprMatrix, SymbolicMatrixError, definite_integral_with_bounds, differentiate,
    is_exact_positive, principal_log, principal_sqrt, radical_roots,
};
use crate::traversal::substitute_symbols;
use crate::{
    DomainCondition, ExactConstant, Expr, ExprError, RationalFunction, Symbol, substitute,
};

/// One constant-coefficient segment of a piecewise-constant period.
#[derive(Clone, Copy, Debug)]
pub struct FloquetSegment<'a> {
    pub coefficient: &'a SymbolicExprMatrix,
    pub duration: &'a Expr,
}

/// Work budget for one exact piecewise-constant period.
#[derive(Clone, Copy, Debug)]
pub struct FloquetLimits {
    max_segments: usize,
}

impl Default for FloquetLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl FloquetLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_segments: usize::MAX,
        }
    }

    /// Sets the maximum number of chronological segments accepted per period.
    #[must_use]
    pub const fn with_max_segments(mut self, max_segments: usize) -> Self {
        self.max_segments = max_segments;
        self
    }
}

const MAX_NUMERICAL_DIMENSION: usize = 16;
const MAX_NUMERICAL_PARAMETERS: usize = 64;
const MAX_COARSE_STEPS: u32 = u32::MAX / 2;
const RK4_GUARD_BITS: u32 = 64;

/// Fixed-grid resolution for RK4 and its refinement. The step count specifies the grid, not a work ceiling.
#[derive(Clone, Copy, Debug)]
pub struct FloquetNumericalLimits {
    coarse_steps: u32,
}

impl Default for FloquetNumericalLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl FloquetNumericalLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self { coarse_steps: 64 }
    }

    /// Sets the coarse steps per period. The fine grid uses twice as many.
    #[must_use]
    pub const fn with_coarse_steps(mut self, coarse_steps: u32) -> Self {
        self.coarse_steps = coarse_steps;
        self
    }
}

/// One multiplier counted with its algebraic multiplicity and log branch.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FloquetMode {
    pub multiplier: Expr,
    /// Principal `Log(multiplier)/period`, with any required branch guards.
    /// Other exponents differ by integer multiples of `2πi/period`.
    pub exponent: Expr,
    /// Symbolically distinct multipliers can coincide at parameter specializations.
    pub multiplicity: usize,
}

/// Exact monodromy and characteristic data on their returned guard domains.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExactFloquet {
    pub period: Expr,
    pub monodromy: SymbolicExprMatrix,
    pub modes: Vec<FloquetMode>,
}

/// Refined RK4 monodromy and its coarse/fine discrepancy.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NumericalFloquet {
    period: HighPrecisionReal,
    monodromy: Vec<Vec<HighPrecisionReal>>,
    /// Maximum absolute entry difference between the two runs, at working precision.
    /// This is a grid-sensitivity indicator, not an enclosure of the true error.
    pub max_entry_discrepancy: HighPrecisionReal,
    /// Number of uniform steps used to compute the reported monodromy.
    pub fine_steps: u32,
}

impl NumericalFloquet {
    /// Returns the approximate monodromy in row order.
    pub fn monodromy(&self) -> &[Vec<HighPrecisionReal>] {
        &self.monodromy
    }

    /// Computes symbolic characteristic data of the rounded monodromy, not of
    /// the unknown true propagator. No forward error estimate for eigenvalues
    /// or exponents follows from the reported grid discrepancy.
    ///
    /// # Errors
    /// Returns an error if the rounded matrix has an unsupported spectrum or a
    /// zero multiplier, or if a symbolic matrix budget is exceeded.
    pub fn estimated_spectrum(&self) -> Result<Vec<FloquetMode>, PeriodicError> {
        let rows = self
            .monodromy
            .iter()
            .map(|row| {
                row.iter()
                    .map(|value| Expr::from_normalized_rational(value.to_rational()))
                    .collect()
            })
            .collect();
        let monodromy = SymbolicExprMatrix::from_rows(rows)?;
        let period = Expr::from_normalized_rational(self.period.to_rational());
        floquet_modes(&monodromy, &period)
    }
}

/// Exact first-order splitting function and simple-zero condition for Duffing.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DuffingMelnikov {
    pub function: Expr,
    /// If true for the input parameters, the Melnikov function has simple zeros.
    /// This implies transverse homoclinic intersections for sufficiently small
    /// nonzero perturbation. If false, this first-order criterion is inconclusive.
    pub simple_zero_condition: Predicate,
}

/// Invalid periodic-analysis input, an unsupported operation, or failed verification.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PeriodicError {
    #[error("periods, segment durations, and frequencies must be provably positive real values")]
    InvalidPeriod,
    #[error("expected nonempty square matrices of a common dimension")]
    InvalidDimensions,
    #[error("the number of segments exceeds the Floquet limit of {maximum}")]
    SegmentLimit { maximum: usize },
    #[error("time, state and phase symbols must be distinct and used only in their declared roles")]
    SymbolConflict,
    #[error("exact propagator has a time-dependent domain condition not certified on the period")]
    LocalPropagatorGuard,
    #[error("could not certify {identity} in propagator entry ({row}, {column})")]
    UnverifiedPropagator {
        identity: &'static str,
        row: usize,
        column: usize,
    },
    #[error("unsupported exact Floquet spectrum")]
    UnsupportedSpectrum,
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Branch(#[from] ComplexBranchError),
    #[error("numerical Floquet dimension {actual} exceeds the limit of {maximum}")]
    NumericalDimension { actual: usize, maximum: usize },
    #[error("numerical Floquet parameter count {actual} exceeds the limit of {maximum}")]
    NumericalParameters { actual: usize, maximum: usize },
    #[error("the number of coarse RK4 steps must be in 1..={maximum}")]
    InvalidStepBudget { maximum: u32 },
    #[error(transparent)]
    Compile(#[from] CompiledEvaluatorCompileError),
    #[error(transparent)]
    Evaluation(#[from] NumericEvaluationError),
    #[error(transparent)]
    Arithmetic(#[from] HighPrecisionError),
}

/// Computes the exact monodromy of chronological constant-coefficient segments.
///
/// The first segment acts first: `M = exp(A_last Δt_last) ... exp(A_first Δt_first)`.
/// Their durations sum to the period. Coefficient matrices are constant in time;
/// symbolic entries designate fixed parameters.
///
/// # Errors
/// Rejects invalid dimensions or durations, excess segments, and unsupported
/// exact matrix exponentials or characteristic data.
pub fn floquet_piecewise_constant(
    segments: &[FloquetSegment<'_>],
    limits: FloquetLimits,
) -> Result<ExactFloquet, PeriodicError> {
    let first = segments.first().ok_or(PeriodicError::InvalidDimensions)?;
    let dimension = square_dimension(first.coefficient)?;
    if segments.len() > limits.max_segments {
        return Err(PeriodicError::SegmentLimit {
            maximum: limits.max_segments,
        });
    }
    for segment in segments {
        if segment.coefficient.shape() != (dimension, dimension) {
            return Err(PeriodicError::InvalidDimensions);
        }
        require_positive(segment.duration)?;
    }
    let period = Expr::add(segments.iter().map(|segment| segment.duration.clone()));
    let mut monodromy = SymbolicExprMatrix::identity(dimension)?;
    for segment in segments {
        let mut guards = segment.coefficient.domain_conditions().to_vec();
        guards.extend(segment.duration.domain_conditions().iter().cloned());
        let entries = segment
            .coefficient
            .iter_stored()
            .map(|(row, column, entry)| {
                (
                    row,
                    column,
                    Expr::mul([segment.duration.clone(), entry.clone()]),
                )
            });
        let guarded_zero = (0, 0, Expr::integer(0).with_conditions(guards));
        let scaled =
            SymbolicExprMatrix::from_triplets(dimension, dimension, entries.chain([guarded_zero]))?;
        monodromy = scaled.matrix_exp(None)?.mul(&monodromy)?;
    }
    exact_floquet(monodromy, period)
}

/// Checks a supplied normalized exact fundamental matrix `Φ` and returns `Φ(T)`.
///
/// Certifies `Φ(0) = I` and `Φ' = A Φ` by exact symbolic identities, retaining
/// parameter guards. The caller must supply a continuous coefficient matrix
/// with period `T` and a differentiable candidate on the whole period;
/// neither periodicity nor regularity is inferred from sampled values.
///
/// # Errors
/// Rejects invalid dimensions or period, guards that depend on time, failed
/// symbolic checks, and unsupported spectral data.
pub fn floquet_from_propagator(
    coefficient: &SymbolicExprMatrix,
    propagator: &SymbolicExprMatrix,
    time: &Symbol,
    period: &Expr,
) -> Result<ExactFloquet, PeriodicError> {
    let dimension = square_dimension(coefficient)?;
    if propagator.shape() != (dimension, dimension) {
        return Err(PeriodicError::InvalidDimensions);
    }
    if period.contains_symbol(time) {
        return Err(PeriodicError::SymbolConflict);
    }
    require_positive(period)?;
    let guards = verify_propagator(coefficient, propagator, time)?;
    let endpoint = HashMap::from([(time.clone(), period.clone())]);
    let entries = endpoint_entries(propagator, &endpoint, guards)?;
    let monodromy = SymbolicExprMatrix::from_triplets(dimension, dimension, entries)?;
    exact_floquet(monodromy, period.clone())
}

/// Estimates monodromy for a real continuous periodic `A(t)` by integrating
/// `Φ' = A(t) Φ` from zero to one period using classical fourth-order Runge–Kutta.
///
/// The caller supplies the period; periodicity and continuity are not verified.
/// The coefficient must use supported real high-precision expressions. The fine
/// grid uses twice as many steps as the coarse grid; RK4 reports their maximum
/// entry discrepancy without interpreting it as an error bound or guaranteed
/// tolerance. Both grids can miss unresolved structure or be unstable for stiff
/// coefficients. Arithmetic uses 64 guard bits above the input period precision.
///
/// # Errors
/// Rejects invalid dimensions, period, work limits, parameter bindings (including
/// precision mismatches), and unsupported expression evaluation or arithmetic.
pub fn floquet_numeric(
    coefficient: &SymbolicExprMatrix,
    time: &Symbol,
    period: &HighPrecisionReal,
    parameters: &BTreeMap<Symbol, HighPrecisionReal>,
    limits: FloquetNumericalLimits,
) -> Result<NumericalFloquet, PeriodicError> {
    let dimension = square_dimension(coefficient)?;
    if dimension > MAX_NUMERICAL_DIMENSION {
        return Err(PeriodicError::NumericalDimension {
            actual: dimension,
            maximum: MAX_NUMERICAL_DIMENSION,
        });
    }
    if !period.is_positive() {
        return Err(PeriodicError::InvalidPeriod);
    }
    if limits.coarse_steps == 0 || limits.coarse_steps > MAX_COARSE_STEPS {
        return Err(PeriodicError::InvalidStepBudget {
            maximum: MAX_COARSE_STEPS,
        });
    }
    if parameters.contains_key(time) {
        return Err(PeriodicError::SymbolConflict);
    }
    if parameters.len() > MAX_NUMERICAL_PARAMETERS {
        return Err(PeriodicError::NumericalParameters {
            actual: parameters.len(),
            maximum: MAX_NUMERICAL_PARAMETERS,
        });
    }
    let precision = period.precision();
    for parameter in parameters.values() {
        if parameter.precision() != precision {
            return Err(HighPrecisionError::PrecisionMismatch {
                left: precision.bits(),
                right: parameter.precision().bits(),
            }
            .into());
        }
    }
    let working = BinaryPrecision::new(precision.bits() + RK4_GUARD_BITS)?;
    let mut evaluator = CoefficientEvaluator::new(coefficient, time, parameters, working)?;
    let integration_period = period.with_precision(working)?;
    let fine_steps = 2 * limits.coarse_steps;
    let coarse = integrate_rk4(&mut evaluator, &integration_period, limits.coarse_steps)?;
    let fine = integrate_rk4(&mut evaluator, &integration_period, fine_steps)?;
    let max_entry_discrepancy = max_discrepancy(&coarse, &fine, working)?;
    let monodromy = fine
        .chunks_exact(dimension)
        .map(|row| {
            row.iter()
                .map(|entry| entry.with_precision(precision))
                .collect()
        })
        .collect::<Result<_, _>>()?;
    Ok(NumericalFloquet {
        period: period.clone(),
        monodromy,
        max_entry_discrepancy,
        fine_steps,
    })
}

/// Forms `det(f(q₀(t)), g(q₀(t), t + t₀))` for a planar drift and perturbation.
///
/// Substitutions within each field are simultaneous: the phase shift in `g`
/// does not also shift the orbit. Verification that `q₀` is a homoclinic orbit
/// of `f` and that the perturbation satisfies Melnikov's hypotheses is up to the caller.
///
/// # Errors
/// Rejects symbol capture, a time-dependent drift, or undefined substitutions.
pub fn melnikov_integrand(
    state: [&Symbol; 2],
    time: &Symbol,
    phase: &Symbol,
    drift: &[Expr; 2],
    perturbation: &[Expr; 2],
    orbit: &[Expr; 2],
) -> Result<Expr, PeriodicError> {
    if state[0] == state[1]
        || time == phase
        || state.contains(&time)
        || state.contains(&phase)
        || drift.iter().any(|entry| entry.contains_symbol(time))
        || drift
            .iter()
            .chain(perturbation)
            .chain(orbit)
            .any(|entry| entry.contains_symbol(phase))
        || orbit
            .iter()
            .any(|entry| state.iter().any(|symbol| entry.contains_symbol(symbol)))
    {
        return Err(PeriodicError::SymbolConflict);
    }
    let mut replacements: HashMap<_, _> = state
        .into_iter()
        .zip(orbit.iter().cloned())
        .map(|(symbol, entry)| (Expr::symbol(symbol.name()), entry))
        .collect();
    let [f0, f1] = evaluate_field(drift, &replacements)?;
    let t = Expr::symbol(time.name());
    replacements.insert(t.clone(), Expr::add([t, Expr::symbol(phase.name())]));
    let [g0, g1] = evaluate_field(perturbation, &replacements)?;
    Ok(Expr::add([
        Expr::mul([f0, g1]),
        Expr::mul([Expr::integer(-1), f1, g0]),
    ]))
}

/// Integrates a Melnikov integrand over the entire real line with the checked
/// definite integrator, including separate convergence checks at both ends.
///
/// # Errors
/// Propagates divergence, unsupported exact integrands, and resource exhaustion.
pub fn melnikov_integral(
    integrand: &Expr,
    time: &Symbol,
    assumptions: &Assumptions,
) -> Result<Expr, DefiniteIntegralError> {
    definite_integral_with_bounds(
        integrand,
        time,
        DefiniteIntegralBound::NegativeInfinity,
        DefiniteIntegralBound::PositiveInfinity,
        assumptions,
    )
}

/// Exact splitting for `x'' = x − x³ + ε(γ cos(ωt) − δ x')` and the positive loop.
///
/// The loop has `x = √2 sech(t)`. The damping integral of `(x')²`
/// becomes `∫₋₁¹ 2u² du = 4/3` under `u = tanh(t)`. Integration by parts
/// reduces the forcing integral to the cosine transform of `sech(t)`: setting
/// `v = exp(2t)` in its complex Fourier integral gives
/// `B((1+iω)/2, (1−iω)/2) = π/cosh(πω/2)` by Euler reflection.
/// With real damping and forcing the splitting is `−4δ/3 + B₁ sin(ωt₀)`,
/// where `B₁ = γ√2 πω/cosh(πω/2)`. The simple-zero condition is
/// `B₁² > (4δ/3)²`, excluding the tangent case and identically zero splitting.
///
/// # Errors
/// Requires a provably positive frequency and a phase absent from all parameters.
pub fn duffing_melnikov(
    damping: &Expr,
    forcing: &Expr,
    frequency: &Expr,
    phase: &Symbol,
) -> Result<DuffingMelnikov, PeriodicError> {
    if [damping, forcing, frequency]
        .iter()
        .any(|entry| entry.contains_symbol(phase))
    {
        return Err(PeriodicError::SymbolConflict);
    }
    require_positive(frequency)?;
    let pi_omega = Expr::mul([Expr::exact_constant(ExactConstant::Pi), frequency.clone()]);
    let cosh_arg = Expr::mul([rational(1, 2), pi_omega.clone()]);
    let amplitude = Expr::mul([
        forcing.clone(),
        principal_sqrt(Expr::integer(2))?,
        pi_omega,
        Expr::pow(Expr::apply("cosh", [cosh_arg]), -1)?,
    ]);
    let offset = Expr::mul([rational(-4, 3), damping.clone()]);
    let sine = Expr::apply(
        "sin",
        [Expr::mul([frequency.clone(), Expr::symbol(phase.name())])],
    );
    let simple_zero_condition = Predicate::positive(Expr::add([
        Expr::pow(amplitude.clone(), 2)?,
        Expr::mul([Expr::integer(-1), Expr::pow(offset.clone(), 2)?]),
    ]));
    Ok(DuffingMelnikov {
        function: Expr::add([offset, Expr::mul([amplitude, sine])]),
        simple_zero_condition,
    })
}

fn square_dimension(matrix: &SymbolicExprMatrix) -> Result<usize, PeriodicError> {
    let (rows, columns) = matrix.shape();
    if rows == 0 || rows != columns {
        return Err(PeriodicError::InvalidDimensions);
    }
    Ok(rows)
}

fn require_positive(value: &Expr) -> Result<(), PeriodicError> {
    if is_exact_positive(value) != PredicateDecision::True {
        return Err(PeriodicError::InvalidPeriod);
    }
    Ok(())
}

fn exact_floquet(
    monodromy: SymbolicExprMatrix,
    period: Expr,
) -> Result<ExactFloquet, PeriodicError> {
    let modes = floquet_modes(&monodromy, &period)?;
    Ok(ExactFloquet {
        period,
        monodromy,
        modes,
    })
}

fn floquet_modes(
    matrix: &SymbolicExprMatrix,
    period: &Expr,
) -> Result<Vec<FloquetMode>, PeriodicError> {
    let roots = if matrix.rows() == 2 && matrix.get(0, 1).is_some() && matrix.get(1, 0).is_some() {
        // The quadratic formula accepts opaque coefficients such as exp(Δt A).
        let trace = matrix.trace()?;
        let determinant = Expr::add([
            Expr::mul([matrix[(0, 0)].clone(), matrix[(1, 1)].clone()]),
            Expr::mul([
                Expr::integer(-1),
                matrix[(0, 1)].clone(),
                matrix[(1, 0)].clone(),
            ]),
        ]);
        let coefficients = [
            determinant,
            Expr::mul([Expr::integer(-1), trace]),
            Expr::integer(1),
        ];
        radical_roots(&coefficients).ok_or(PeriodicError::UnsupportedSpectrum)?
    } else {
        let used = matrix_symbols(matrix);
        let variable = fresh_symbols(&used)
            .next()
            .expect("finitely many occupied symbols");
        matrix.eigenvalues(&variable)?
    };
    let inverse_period = Expr::pow(period.clone(), -1)?;
    roots
        .into_iter()
        .map(|(root, multiplicity)| {
            let multiplier = root.with_conditions(matrix.domain_conditions().iter().cloned());
            let exponent = Expr::mul([principal_log(multiplier.clone())?, inverse_period.clone()]);
            Ok(FloquetMode {
                multiplier,
                exponent,
                multiplicity,
            })
        })
        .collect()
}

fn verify_propagator(
    coefficient: &SymbolicExprMatrix,
    propagator: &SymbolicExprMatrix,
    time: &Symbol,
) -> Result<BTreeSet<DomainCondition>, PeriodicError> {
    let source_conditions = coefficient
        .domain_conditions()
        .iter()
        .chain(propagator.domain_conditions());
    let mut guards = BTreeSet::new();
    collect_global_guards(&mut guards, source_conditions, time)?;
    let product = coefficient.mul(propagator)?;
    collect_global_guards(&mut guards, product.domain_conditions(), time)?;
    let origin = HashMap::from([(time.clone(), Expr::integer(0))]);
    for row in 0..propagator.rows() {
        for column in 0..propagator.columns() {
            let entry = &propagator[(row, column)];
            let initial = substitute_symbols(entry, &origin, rebuild_endpoint)?;
            let derivative = differentiate(entry, time)?;
            collect_global_guards(
                &mut guards,
                initial
                    .domain_conditions()
                    .iter()
                    .chain(derivative.domain_conditions()),
                time,
            )?;
            let expected = Expr::integer(i64::from(row == column));
            for (identity, lhs, rhs) in [
                ("Φ(0) = I", &initial, &expected),
                ("Φ' = A Φ", &derivative, &product[(row, column)]),
            ] {
                if !certified_equal(lhs, rhs) {
                    return Err(PeriodicError::UnverifiedPropagator {
                        identity,
                        row,
                        column,
                    });
                }
            }
        }
    }
    Ok(guards)
}

fn collect_global_guards<'a>(
    output: &mut BTreeSet<DomainCondition>,
    conditions: impl IntoIterator<Item = &'a DomainCondition>,
    time: &Symbol,
) -> Result<(), PeriodicError> {
    for condition in conditions {
        if Expr::integer(0)
            .with_domain_condition(condition.clone())
            .contains_symbol(time)
        {
            return Err(PeriodicError::LocalPropagatorGuard);
        }
        output.insert(condition.clone());
    }
    Ok(())
}

fn matrix_symbols(matrix: &SymbolicExprMatrix) -> BTreeSet<Symbol> {
    let guards = Expr::integer(0).with_conditions(matrix.domain_conditions().iter().cloned());
    matrix
        .iter_stored()
        .flat_map(|(_, _, entry)| entry.free_symbols_iter())
        .chain(guards.free_symbols_iter())
        .cloned()
        .collect()
}

fn fresh_symbols(used: &BTreeSet<Symbol>) -> impl Iterator<Item = Symbol> + '_ {
    (0..)
        .map(|index| Symbol::new(format!("__floquet_{index}")))
        .filter(|symbol| !used.contains(symbol))
}

struct CoefficientEvaluator<'a> {
    time: &'a Symbol,
    bindings: BTreeMap<Symbol, HighPrecisionReal>,
    dimension: usize,
    entries: Vec<(usize, usize, CompiledEvaluator)>,
    guards: Option<CompiledEvaluator>,
}

impl<'a> CoefficientEvaluator<'a> {
    fn new(
        coefficient: &SymbolicExprMatrix,
        time: &'a Symbol,
        parameters: &BTreeMap<Symbol, HighPrecisionReal>,
        working: BinaryPrecision,
    ) -> Result<Self, PeriodicError> {
        let bindings = parameters
            .iter()
            .map(|(symbol, entry)| Ok((symbol.clone(), entry.with_precision(working)?)))
            .collect::<Result<_, HighPrecisionError>>()?;
        let entries = coefficient
            .iter_stored()
            .map(|(row, column, entry)| Ok((row, column, CompiledEvaluator::compile(entry)?)))
            .collect::<Result<_, CompiledEvaluatorCompileError>>()?;
        let conditions = coefficient.domain_conditions();
        let guards = if conditions.is_empty() {
            None
        } else {
            Some(CompiledEvaluator::compile(
                &Expr::integer(0).with_conditions(conditions.iter().cloned()),
            )?)
        };
        Ok(Self {
            time,
            bindings,
            dimension: coefficient.rows(),
            entries,
            guards,
        })
    }

    fn evaluate(
        &mut self,
        time: &HighPrecisionReal,
    ) -> Result<Vec<(usize, usize, HighPrecisionReal)>, NumericEvaluationError> {
        let working = time.precision();
        self.bindings.insert(self.time.clone(), time.clone());
        if let Some(guards) = &self.guards {
            guards.evaluate_real(&self.bindings, working)?;
        }
        self.entries
            .iter()
            .map(|(row, column, evaluator)| {
                Ok((
                    *row,
                    *column,
                    evaluator.evaluate_real(&self.bindings, working)?,
                ))
            })
            .collect()
    }
}

fn integrate_rk4(
    coefficient: &mut CoefficientEvaluator<'_>,
    period: &HighPrecisionReal,
    steps: u32,
) -> Result<Vec<HighPrecisionReal>, PeriodicError> {
    let working = period.precision();
    let n = coefficient.dimension;
    let zero = HighPrecisionReal::zero(working);
    let one = HighPrecisionReal::one(working);
    let mut state = vec![zero.clone(); n * n];
    for i in 0..n {
        state[i * n + i] = one.clone();
    }
    let half_step = period.checked_div(&HighPrecisionReal::from_integer(
        &(2 * steps).into(),
        working,
    )?)?;
    let step = half_step.checked_add(&half_step)?;
    let sixth_step = step.checked_div(&HighPrecisionReal::from_integer(&6.into(), working)?)?;
    let mut left = coefficient.evaluate(&zero)?;
    for i in 0..steps {
        let middle_time = grid_time(&half_step, 2 * i + 1)?;
        let right_time = if i + 1 == steps {
            period.clone()
        } else {
            grid_time(&half_step, 2 * i + 2)?
        };
        let middle = coefficient.evaluate(&middle_time)?;
        let right = coefficient.evaluate(&right_time)?;
        let k1 = matrix_slope(&left, &state, n, &zero)?;
        let k2 = matrix_slope(&middle, &shift_state(&state, &k1, &half_step)?, n, &zero)?;
        let k3 = matrix_slope(&middle, &shift_state(&state, &k2, &half_step)?, n, &zero)?;
        let k4 = matrix_slope(&right, &shift_state(&state, &k3, &step)?, n, &zero)?;
        for (index, entry) in state.iter_mut().enumerate() {
            let inner = k2[index].checked_add(&k3[index])?;
            let weighted = k1[index]
                .checked_add(&k4[index])?
                .checked_add(&inner)?
                .checked_add(&inner)?;
            *entry = entry.checked_add(&sixth_step.checked_mul(&weighted)?)?;
        }
        left = right;
    }
    Ok(state)
}

fn grid_time(
    half_step: &HighPrecisionReal,
    index: u32,
) -> Result<HighPrecisionReal, HighPrecisionError> {
    half_step.checked_mul(&HighPrecisionReal::from_integer(
        &index.into(),
        half_step.precision(),
    )?)
}

fn matrix_slope(
    coefficient: &[(usize, usize, HighPrecisionReal)],
    state: &[HighPrecisionReal],
    n: usize,
    zero: &HighPrecisionReal,
) -> Result<Vec<HighPrecisionReal>, HighPrecisionError> {
    let mut slope = vec![zero.clone(); state.len()];
    for (row, column, entry) in coefficient {
        for j in 0..n {
            let index = row * n + j;
            slope[index] = slope[index].checked_add(&entry.checked_mul(&state[column * n + j])?)?;
        }
    }
    Ok(slope)
}

fn shift_state(
    state: &[HighPrecisionReal],
    slope: &[HighPrecisionReal],
    step: &HighPrecisionReal,
) -> Result<Vec<HighPrecisionReal>, HighPrecisionError> {
    state
        .iter()
        .zip(slope)
        .map(|(entry, rate)| entry.checked_add(&step.checked_mul(rate)?))
        .collect()
}

fn max_discrepancy(
    coarse: &[HighPrecisionReal],
    fine: &[HighPrecisionReal],
    working: BinaryPrecision,
) -> Result<HighPrecisionReal, HighPrecisionError> {
    let mut maximum = HighPrecisionReal::zero(working);
    for (coarse, fine) in coarse.iter().zip(fine) {
        let delta = coarse.checked_sub(fine)?.abs();
        if delta.compare(&maximum)?.is_gt() {
            maximum = delta;
        }
    }
    Ok(maximum)
}

fn evaluate_field(
    field: &[Expr; 2],
    replacements: &HashMap<Expr, Expr>,
) -> Result<[Expr; 2], ExprError> {
    Ok([
        substitute(&field[0], replacements)?,
        substitute(&field[1], replacements)?,
    ])
}

fn endpoint_entries(
    propagator: &SymbolicExprMatrix,
    endpoint: &HashMap<Symbol, Expr>,
    guards: BTreeSet<DomainCondition>,
) -> Result<Vec<(usize, usize, Expr)>, ExprError> {
    let mut entries = propagator
        .iter_stored()
        .map(|(row, column, entry)| {
            Ok((
                row,
                column,
                substitute_symbols(entry, endpoint, rebuild_endpoint)?,
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if !guards.is_empty() {
        entries.push((0, 0, Expr::integer(0).with_conditions(guards)));
    }
    Ok(entries)
}

fn certified_equal(lhs: &Expr, rhs: &Expr) -> bool {
    let lhs = lhs.without_conditions();
    let rhs = rhs.without_conditions();
    lhs == rhs
        || matches!(
            (RationalFunction::from_expr_algebraic(&lhs), RationalFunction::from_expr_algebraic(&rhs)),
            (Ok(a), Ok(b)) if a == b
        )
}

fn rebuild_endpoint(name: &str, args: Vec<Expr>) -> Result<Expr, ExprError> {
    if let [argument] = args.as_slice() {
        let value = match name {
            "exp" | "cosh" if argument.is_zero() => Some(Expr::integer(1)),
            "sinh" if argument.is_zero() => Some(Expr::integer(0)),
            _ => exact_trig_value(name, argument),
        };
        if let Some(value) = value {
            return Ok(value.with_conditions(argument.domain_conditions().iter().cloned()));
        }
    }
    Ok(Expr::apply(name, args))
}

fn rational(numerator: i64, denominator: i64) -> Expr {
    Expr::from_normalized_rational(BigRational::new(numerator.into(), denominator.into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::DefiniteIntegralDivergence;

    #[test]
    fn exact_noncommuting_segments_act_in_chronological_order() {
        let first = integer_matrix(&[&[0, 1], &[0, 0]]);
        let second = integer_matrix(&[&[0, 0], &[1, 0]]);
        let duration = Expr::integer(1);
        let segments = [
            FloquetSegment {
                coefficient: &first,
                duration: &duration,
            },
            FloquetSegment {
                coefficient: &second,
                duration: &duration,
            },
        ];
        let result = floquet_piecewise_constant(&segments, FloquetLimits::default()).unwrap();
        assert_eq!(result.monodromy, integer_matrix(&[&[1, 1], &[1, 2]]));
        assert_eq!(result.period, Expr::integer(2));
        assert_eq!(result.modes.len(), 2);
        let center = rational(3, 2);
        let offset = principal_sqrt(rational(5, 4)).unwrap();
        let expected = BTreeSet::from([
            (Expr::add([center.clone(), offset.clone()]), 1),
            (Expr::add([center, -offset]), 1),
        ]);
        let actual: BTreeSet<_> = result
            .modes
            .iter()
            .map(|mode| (mode.multiplier.clone(), mode.multiplicity))
            .collect();
        assert_eq!(actual, expected);
        assert!(matches!(
            floquet_piecewise_constant(&segments, FloquetLimits::default().with_max_segments(1)),
            Err(PeriodicError::SegmentLimit { maximum: 1 }),
        ));
        assert!(matches!(
            floquet_piecewise_constant(
                &[FloquetSegment {
                    coefficient: &first,
                    duration: &Expr::integer(0)
                }],
                FloquetLimits::default()
            ),
            Err(PeriodicError::InvalidPeriod),
        ));
    }

    #[test]
    fn exact_propagator_checks_normalization_and_differential_equation() {
        let time = Symbol::new("t");
        let t = Expr::symbol("t");
        let coefficient =
            SymbolicExprMatrix::from_rows(vec![vec![Expr::apply("cos", [t.clone()])]]).unwrap();
        let propagator = SymbolicExprMatrix::from_rows(vec![vec![Expr::apply(
            "exp",
            [Expr::apply("sin", [t.clone()])],
        )]])
        .unwrap();
        let period = Expr::mul([Expr::integer(2), Expr::exact_constant(ExactConstant::Pi)]);
        let exact = floquet_from_propagator(&coefficient, &propagator, &time, &period).unwrap();
        assert_eq!(exact.monodromy, integer_matrix(&[&[1]]));
        assert_eq!(exact.modes[0].multiplier, Expr::integer(1));
        assert!(exact.modes[0].exponent.is_zero());
        assert!(matches!(
            floquet_from_propagator(&coefficient, &integer_matrix(&[&[1]]), &time, &period),
            Err(PeriodicError::UnverifiedPropagator {
                identity: "Φ' = A Φ",
                row: 0,
                column: 0
            })
        ));
        assert!(matches!(
            floquet_from_propagator(&coefficient, &integer_matrix(&[&[0]]), &time, &period),
            Err(PeriodicError::UnverifiedPropagator {
                identity: "Φ(0) = I",
                row: 0,
                column: 0
            })
        ));
        let guarded = SymbolicExprMatrix::from_rows(vec![vec![
            Expr::integer(0).with_domain_condition(DomainCondition::NonZero(t)),
        ]])
        .unwrap();
        assert!(matches!(
            floquet_from_propagator(&guarded, &integer_matrix(&[&[1]]), &time, &period),
            Err(PeriodicError::LocalPropagatorGuard)
        ));
    }

    #[test]
    fn negative_multiplier_uses_complex_log_and_keeps_multiplicity() {
        let time = Symbol::new("t");
        let t = Expr::symbol("t");
        let sin = Expr::apply("sin", [t.clone()]);
        let cos = Expr::apply("cos", [t]);
        let phi =
            SymbolicExprMatrix::from_rows(vec![vec![cos.clone(), -&sin], vec![sin, cos]]).unwrap();
        let period = Expr::exact_constant(ExactConstant::Pi);
        let result =
            floquet_from_propagator(&integer_matrix(&[&[0, -1], &[1, 0]]), &phi, &time, &period)
                .unwrap();
        assert_eq!(result.monodromy, integer_matrix(&[&[-1, 0], &[0, -1]]));
        assert_eq!(result.modes.len(), 1);
        assert_eq!(result.modes[0].multiplicity, 2);
        assert_eq!(result.modes[0].multiplier, Expr::integer(-1));
        assert_eq!(
            result.modes[0].exponent.without_conditions(),
            Expr::exact_constant(ExactConstant::ImaginaryUnit)
        );
    }

    #[test]
    fn numeric_periodic_system_agrees_with_known_monodromy() {
        let time = Symbol::new("t");
        let angle = Expr::mul([
            Expr::integer(2),
            Expr::exact_constant(ExactConstant::Pi),
            Expr::symbol("t"),
        ]);
        // a(t) = 1 + sin(2πt), so the exact scalar multiplier is exp(∫₀¹ a(t) dt) = e.
        let drift = Expr::add([Expr::integer(1), Expr::apply("sin", [angle])]);
        let coefficient = SymbolicExprMatrix::from_rows(vec![vec![drift]]).unwrap();
        let p = BinaryPrecision::new(96).unwrap();
        let one = HighPrecisionReal::one(p);
        let run = |coarse_steps| {
            floquet_numeric(
                &coefficient,
                &time,
                &one,
                &BTreeMap::new(),
                FloquetNumericalLimits::default().with_coarse_steps(coarse_steps),
            )
            .unwrap()
        };
        let coarse = run(16);
        let fine = run(32);
        assert_eq!(fine.fine_steps, 64);
        let exact = one.exp().unwrap();
        let error = fine.monodromy()[0][0]
            .checked_sub(&exact)
            .unwrap()
            .abs()
            .to_rational();
        assert!(
            error < BigRational::new(1.into(), 100_000.into()),
            "{error}"
        );
        assert!(fine.max_entry_discrepancy.is_positive());
        assert!(
            fine.max_entry_discrepancy
                .compare(&coarse.max_entry_discrepancy)
                .unwrap()
                .is_lt()
        );
        assert_eq!(
            fine.estimated_spectrum().unwrap()[0].multiplier,
            Expr::from_normalized_rational(fine.monodromy()[0][0].to_rational())
        );
    }

    #[test]
    fn numeric_integration_uses_precision_beyond_binary64_and_enforces_work_limit() {
        let time = Symbol::new("t");
        let parameter = Symbol::new("a");
        let coefficient =
            SymbolicExprMatrix::from_triplets(2, 2, [(0, 1, Expr::symbol(parameter.name()))])
                .unwrap();
        let p = BinaryPrecision::new(96).unwrap();
        let fraction = BigRational::new(1.into(), (1_u128 << 70).into());
        let large_and_small = BigRational::from_integer(1.into()) + fraction;
        let value = HighPrecisionReal::from_rational(&large_and_small, p).unwrap();
        let params = BTreeMap::from([(parameter, value)]);
        let one = HighPrecisionReal::one(p);
        let limits = FloquetNumericalLimits::default().with_coarse_steps(4);
        let result = floquet_numeric(&coefficient, &time, &one, &params, limits).unwrap();
        assert_eq!(result.monodromy()[0][1].to_rational(), large_and_small);
        assert_eq!(result.monodromy()[0][0], one);
        assert_eq!(result.monodromy()[1][1], one);
        assert!(result.monodromy()[1][0].is_zero());
        assert_eq!(
            result.estimated_spectrum().unwrap(),
            vec![FloquetMode {
                multiplier: Expr::integer(1),
                exponent: Expr::integer(0),
                multiplicity: 2,
            }]
        );
        assert!(matches!(
            floquet_numeric(
                &coefficient,
                &time,
                &one,
                &params,
                limits.with_coarse_steps(0)
            ),
            Err(PeriodicError::InvalidStepBudget { .. }),
        ));
        assert!(matches!(
            floquet_numeric(
                &coefficient,
                &time,
                &HighPrecisionReal::zero(p),
                &params,
                limits
            ),
            Err(PeriodicError::InvalidPeriod),
        ));
    }

    #[test]
    fn numeric_rk4_checks_domain_guards_of_cancelled_entries() {
        let time = Symbol::new("t");
        let guarded_zero =
            Expr::integer(0).with_domain_condition(DomainCondition::NonZero(Expr::symbol("t")));
        let coefficient = SymbolicExprMatrix::from_rows(vec![vec![guarded_zero]]).unwrap();
        let period = HighPrecisionReal::one(BinaryPrecision::new(96).unwrap());
        assert!(matches!(
            floquet_numeric(
                &coefficient,
                &time,
                &period,
                &BTreeMap::new(),
                FloquetNumericalLimits::default()
            ),
            Err(PeriodicError::Evaluation(_)),
        ));
    }

    #[test]
    fn melnikov_phase_shifts_only_the_perturbation_and_checks_improper_integrals() {
        let (x, y, t, p) = (
            Expr::symbol("x"),
            Expr::symbol("y"),
            Expr::symbol("t"),
            Expr::symbol("t0"),
        );
        let state = [x.as_symbol().unwrap(), y.as_symbol().unwrap()];
        let time = t.as_symbol().unwrap();
        let phase = p.as_symbol().unwrap();
        let zero = Expr::integer(0);
        let integrand = melnikov_integrand(
            state,
            time,
            phase,
            &[y.clone(), zero.clone()],
            &[zero.clone(), Expr::add([x.clone(), t.clone()])],
            &[zero.clone(), t.clone()],
        )
        .unwrap();
        assert_eq!(integrand, Expr::mul([t.clone(), Expr::add([t.clone(), p])]));
        let cauchy = Expr::pow(
            Expr::add([Expr::integer(1), Expr::pow(t.clone(), 2).unwrap()]),
            -1,
        )
        .unwrap();
        let assumptions = Assumptions::new();
        assert_eq!(
            melnikov_integral(&cauchy, time, &assumptions).unwrap(),
            Expr::exact_constant(ExactConstant::Pi)
        );
        assert!(matches!(
            melnikov_integral(&Expr::pow(t.clone(), -1).unwrap(), time, &assumptions),
            Err(DefiniteIntegralError::Divergent(
                DefiniteIntegralDivergence::InteriorPole
            ))
        ));
    }

    #[test]
    fn duffing_offset_and_strict_simple_zero_criterion() {
        let phase = Symbol::new("t0");
        let (zero, one) = (Expr::integer(0), Expr::integer(1));
        let result = duffing_melnikov(&one, &one, &one, &phase).unwrap();
        let at_origin = substitute_symbols(
            &result.function,
            &HashMap::from([(phase.clone(), zero.clone())]),
            rebuild_endpoint,
        )
        .unwrap();
        let u = Symbol::new("u");
        let damping_kernel =
            Expr::mul([Expr::integer(2), Expr::pow(Expr::symbol("u"), 2).unwrap()]);
        let facts = Assumptions::new();
        let damping = definite_integral_with_bounds(
            &damping_kernel,
            &u,
            DefiniteIntegralBound::Finite(&Expr::integer(-1)),
            DefiniteIntegralBound::Finite(&one),
            &facts,
        )
        .unwrap();
        assert_eq!(at_origin.without_conditions(), -damping);
        let split = duffing_melnikov(&zero, &one, &one, &phase).unwrap();
        let at_max = substitute_symbols(
            &split.function,
            &HashMap::from([(
                phase.clone(),
                Expr::mul([rational(1, 2), Expr::exact_constant(ExactConstant::Pi)]),
            )]),
            rebuild_endpoint,
        )
        .unwrap();
        assert_eq!(is_exact_positive(&at_max), PredicateDecision::True);
        let no_split = duffing_melnikov(&zero, &zero, &one, &phase).unwrap();
        assert_eq!(
            facts.decide(&no_split.simple_zero_condition),
            PredicateDecision::False
        );
        assert!(matches!(
            duffing_melnikov(&one, &one, &zero, &phase),
            Err(PeriodicError::InvalidPeriod)
        ));
    }

    fn integer_matrix(rows: &[&[i32]]) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(
            rows.iter()
                .map(|row| row.iter().map(|&x| Expr::integer(x)).collect())
                .collect(),
        )
        .unwrap()
    }
}
