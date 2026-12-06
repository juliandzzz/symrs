//! Multiprecision continuation of exact rational connections.

mod arithmetic;
mod contour;

use rayon::prelude::*;
use symrs_algebra::high_precision::{
    BinaryPrecision, HighPrecisionComplex as Complex, HighPrecisionReal as Real,
};

use super::connection::{Connection, ConnectionJet};
use super::frobenius::{LogBranch, log_coefficients};
use super::multiparam::{MultiParameterDifferentialEquation, ParameterPath};
pub use super::series::{MpBoundarySeed, MpLaurentSeries};
use super::{DifferentialEquationSystem, EvaluationOptions, FlowError};
use arithmetic::{Arithmetic, binary_unit, exp, log, max_real, multiply, scale};
use contour::Contour;

/// Coefficient vectors in matrix row order, at the selected binary precision.
pub type MpTransportedValues = Vec<MpLaurentSeries>;

/// A logarithmic Frobenius germ `z^exponent P(z, log(z), epsilon)`.
/// The boundary values are `P(0, 0, epsilon)`, not values at the singular point.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MpLogFrobeniusSeed {
    boundary: MpBoundarySeed,
    exponent: MpLaurentSeries,
    branch: LogBranch,
}

/// Reusable Taylor and logarithmic Frobenius evaluator with fixed fractional-bit precision.
/// Internal guard bits reduce rounding loss; local tail estimates are not rigorous bounds.
pub struct MpIntegralEvaluator {
    arithmetic: Arithmetic,
    connection: Connection<Arithmetic>,
    contour: Contour,
    dimension: usize,
    options: EvaluationOptions,
    pool: Option<rayon::ThreadPool>,
}

struct State {
    values: Vec<Vec<Complex>>,
    min_power: i32,
    error: Real,
}

impl MpLogFrobeniusSeed {
    /// Constructs a mode normalized by the leading log-free Laurent vector.
    pub fn new(
        boundary: MpBoundarySeed,
        exponent: MpLaurentSeries,
        branch: LogBranch,
    ) -> Result<Self, FlowError> {
        if exponent.min_power() != 0 || exponent.precision() != boundary.precision() {
            return Err(FlowError::InvalidInput(
                "Frobenius exponent must start at epsilon^0 and match the boundary precision"
                    .into(),
            ));
        }
        Ok(Self {
            boundary,
            exponent,
            branch,
        })
    }
}

impl MpIntegralEvaluator {
    /// Compiles an exact connection at `precision`. The evaluator accepts 32–4096
    /// fractional bits; increasing the local series order reduces step counts at
    /// high precision. The requested precision also determines the tail tolerance.
    pub fn new(
        system: &DifferentialEquationSystem,
        precision: BinaryPrecision,
        options: EvaluationOptions,
    ) -> Result<Self, FlowError> {
        if precision.bits() < 32
            || !(8..=1024).contains(&options.series_order)
            || !(options.step_safety > 0.0 && options.step_safety < 1.0)
        {
            return Err(FlowError::InvalidInput("expected precision of at least 32 bits, 8 <= series_order <= 1024, and 0 < step_safety < 1".into()));
        }
        let arithmetic = Arithmetic::new(precision)?;
        Ok(Self {
            arithmetic,
            connection: Connection::compile(system, arithmetic)?,
            contour: Contour::new(system, arithmetic, options.step_safety, options.thresholds)?,
            dimension: system.dimension(),
            options,
            pool: worker_pool(options.threads)?,
        })
    }

    pub fn precision(&self) -> BinaryPrecision {
        self.arithmetic.requested()
    }

    /// Returns polished poles of the lowest-regulator denominator, rounded to the
    /// requested precision. Binary64 seeds must be resolvable before refinement.
    pub fn singular_poles(&self) -> Result<Vec<Complex>, FlowError> {
        self.contour.rounded_poles(self.arithmetic)
    }

    /// Continues a regular seed and returns an absolute error estimate per master.
    pub fn evaluate(
        &self,
        seed: &MpBoundarySeed,
        destination: &Complex,
    ) -> Result<(MpTransportedValues, Vec<Real>), FlowError> {
        self.evaluate_inner(seed, destination, None)
    }

    /// Continues a Frobenius seed on the principal branch, with `+i0` for a negative initial ray.
    pub fn evaluate_frobenius(
        &self,
        seed: &MpBoundarySeed,
        exponent: &MpLaurentSeries,
        destination: &Complex,
    ) -> Result<(MpTransportedValues, Vec<Real>), FlowError> {
        self.evaluate_inner(seed, destination, Some((exponent, LogBranch::default())))
    }

    /// Continues a resonant or ordinary Frobenius germ on its explicit log branch.
    pub fn evaluate_log_frobenius(
        &self,
        seed: &MpLogFrobeniusSeed,
        destination: &Complex,
    ) -> Result<(MpTransportedValues, Vec<Real>), FlowError> {
        self.evaluate_inner(
            &seed.boundary,
            destination,
            Some((&seed.exponent, seed.branch)),
        )
    }

    /// Evaluates independent points in input order; small batches stay serial.
    pub fn evaluate_many(
        &self,
        seed: &MpBoundarySeed,
        destinations: &[Complex],
    ) -> Result<Vec<(MpTransportedValues, Vec<Real>)>, FlowError> {
        ordered_batch(
            destinations,
            self.options.threads,
            self.pool.as_ref(),
            |destination| self.evaluate(seed, destination),
        )
    }

    fn evaluate_inner(
        &self,
        seed: &MpBoundarySeed,
        destination: &Complex,
        mode: Option<(&MpLaurentSeries, LogBranch)>,
    ) -> Result<(MpTransportedValues, Vec<Real>), FlowError> {
        if seed.precision() != self.precision()
            || destination.precision() != self.precision()
            || seed.values().len() != self.dimension
        {
            return Err(FlowError::InvalidInput(
                "boundary and destination must match evaluator precision and basis dimension"
                    .into(),
            ));
        }
        let mut state = State::new(self.arithmetic, seed, self.options.epsilon_order)?;
        let mut center = self.arithmetic.input(seed.coordinate())?;
        let destination = self.arithmetic.input(destination)?;
        if self.contour.at_pole(&center)? != mode.is_some() || self.contour.at_pole(&destination)? {
            return Err(FlowError::Numerical(
                "only a Frobenius start may be at a connection pole".into(),
            ));
        }
        let waypoints = self
            .contour
            .waypoints(&center, &destination, mode.is_some())?;
        if let Some((exponent, branch)) = mode {
            if exponent.min_power() != 0 || exponent.precision() != self.precision() {
                return Err(FlowError::InvalidInput(
                    "Frobenius exponent must start at epsilon^0 and match the boundary precision"
                        .into(),
                ));
            }
            let exponent = state.exponent(self.arithmetic, exponent)?;
            let goal = self.contour.limit_step(&center, &waypoints[0], true)?;
            center = self.advance(&mut state, &center, goal, Some((&exponent, branch)))?;
        }
        let mut steps = 0;
        for goal in waypoints {
            while center != goal {
                if steps == 16_384 {
                    return Err(FlowError::Numerical(
                        "too many multiprecision transport steps".into(),
                    ));
                }
                let target = self.contour.limit_step(&center, &goal, false)?;
                center = self.advance(&mut state, &center, target, None)?;
                steps += 1;
            }
        }
        state.finish(self.arithmetic, self.dimension)
    }

    fn advance(
        &self,
        state: &mut State,
        center: &Complex,
        mut target: Complex,
        mode: Option<(&[Complex], LogBranch)>,
    ) -> Result<Complex, FlowError> {
        let half = Real::from_f64(0.5, self.arithmetic.working())?;
        for _ in 0..64 {
            let step = target.checked_sub(center)?;
            if step.is_zero() {
                return Err(FlowError::Numerical(
                    "multiprecision Taylor step underflow".into(),
                ));
            }
            if state.step(
                &self.connection,
                self.arithmetic,
                center,
                &step,
                self.options.series_order,
                mode,
            )? {
                return Ok(target);
            }
            target = center.checked_add(&scale(&step, &half)?)?;
        }
        Err(FlowError::Numerical(
            "multiprecision Taylor tail did not converge".into(),
        ))
    }
}

impl MultiParameterDifferentialEquation {
    /// Continues the boundary at the start of `path` using multiprecision arithmetic.
    /// Each segment uses its own threshold prescription in the local coordinate.
    pub fn evaluate_mp_path(
        &self,
        boundary: &[MpLaurentSeries],
        path: &ParameterPath,
        precision: BinaryPrecision,
        options: EvaluationOptions,
    ) -> Result<(MpTransportedValues, Vec<Real>), FlowError> {
        if boundary.len() != self.dimension() {
            return Err(FlowError::InvalidInput(
                "path boundary dimension does not match the system".into(),
            ));
        }
        let initial = (
            boundary.to_vec(),
            vec![Real::zero(precision); self.dimension()],
        );
        path.try_fold_segments(initial, |(values, errors), segment| {
            let system = self.pullback_along_segment(segment)?;
            let evaluator = MpIntegralEvaluator::new(
                &system,
                precision,
                EvaluationOptions {
                    thresholds: segment.prescription(),
                    threads: 1,
                    ..options
                },
            )?;
            let error = errors
                .into_iter()
                .try_fold(Real::zero(precision), max_real)?;
            let seed =
                MpBoundarySeed::new(Complex::zero(precision), values)?.with_abs_error(error)?;
            evaluator.evaluate(&seed, &Complex::one(precision))
        })
    }

    /// Evaluates paths in input order, with Rayon for sufficiently large batches.
    pub fn evaluate_mp_paths(
        &self,
        boundary: &[MpLaurentSeries],
        paths: &[ParameterPath],
        precision: BinaryPrecision,
        options: EvaluationOptions,
    ) -> Result<Vec<(MpTransportedValues, Vec<Real>)>, FlowError> {
        let pool = worker_pool(options.threads)?;
        ordered_batch(paths, options.threads, pool.as_ref(), |path| {
            self.evaluate_mp_path(boundary, path, precision, options)
        })
    }
}

impl State {
    fn new(
        arithmetic: Arithmetic,
        seed: &MpBoundarySeed,
        max_power: i32,
    ) -> Result<Self, FlowError> {
        let min_power = seed
            .values()
            .iter()
            .map(MpLaurentSeries::min_power)
            .min()
            .expect("validated nonempty boundary");
        if !max_power
            .checked_sub(min_power)
            .is_some_and(|span| (0..64).contains(&span))
            || seed
                .values()
                .iter()
                .any(|series| series.max_power() < max_power)
        {
            return Err(FlowError::InvalidInput(
                "boundary must cover the requested regulator order (up to 64 coefficients)".into(),
            ));
        }
        let values = (min_power..=max_power)
            .map(|power| {
                seed.values()
                    .iter()
                    .map(|series| arithmetic.input(&series.coefficient(power)))
                    .collect()
            })
            .collect::<Result<_, _>>()?;
        let error = seed.abs_error().map_or_else(
            || Ok(Real::zero(arithmetic.working())),
            |error| error.with_precision(arithmetic.working()),
        )?;
        Ok(Self {
            values,
            min_power,
            error,
        })
    }

    fn step(
        &mut self,
        connection: &Connection<Arithmetic>,
        arithmetic: Arithmetic,
        center: &Complex,
        step: &Complex,
        order: usize,
        mode: Option<(&[Complex], LogBranch)>,
    ) -> Result<bool, FlowError> {
        let probe_order = order.saturating_add(connection.degree_lag().max(8));
        if probe_order > 2_048 {
            return Err(FlowError::InvalidInput(
                "connection degree and local series order exceed the multiprecision probe limit"
                    .into(),
            ));
        }
        let jet = connection.jet(
            center.clone(),
            step.clone(),
            probe_order,
            self.values.len(),
            mode.is_some(),
        )?;
        let (terms, mode_amplification) = if let Some((exponent, branch)) = mode {
            frobenius_terms(
                arithmetic,
                &jet,
                &self.values,
                exponent,
                &log(step, branch)?,
            )?
        } else {
            (
                taylor_terms(&jet, &self.values)?,
                Real::one(step.precision()),
            )
        };
        let (values, tail, magnitude) = sum_terms(&terms, order)?;
        let scale = max_real(magnitude, Real::one(step.precision()))?;
        if tail
            .compare(&arithmetic.tolerance(12)?.checked_mul(&scale)?)?
            .is_gt()
        {
            return Ok(false);
        }
        let roundoff = arithmetic.working_tolerance(12)?.checked_mul(&scale)?;
        let mut error = tail.checked_add(&roundoff)?;
        if !self.error.is_zero() {
            let dimension = self.values[0].len();
            let amplification = matrix_jet_norm(&jet, dimension, usize::from(mode.is_some()))?
                .exp()?
                .checked_mul(&mode_amplification)?;
            error = error.checked_add(&self.error.checked_mul(&amplification)?)?;
        }
        self.values = values;
        self.error = error;
        Ok(true)
    }

    fn exponent(
        &self,
        arithmetic: Arithmetic,
        exponent: &MpLaurentSeries,
    ) -> Result<Vec<Complex>, FlowError> {
        (0..self.values.len())
            .map(|power| arithmetic.input(&exponent.coefficient(power as i32)))
            .collect()
    }

    fn finish(
        self,
        arithmetic: Arithmetic,
        dimension: usize,
    ) -> Result<(MpTransportedValues, Vec<Real>), FlowError> {
        let values = (0..dimension)
            .map(|row| {
                let coefficients = self
                    .values
                    .iter()
                    .map(|power| arithmetic.output(&power[row]))
                    .collect::<Result<_, _>>()?;
                MpLaurentSeries::new(self.min_power, coefficients)
            })
            .collect::<Result<_, _>>()?;
        Ok((
            values,
            vec![
                binary_unit(arithmetic.requested().bits(), arithmetic.requested())?
                    .checked_add(&self.error.with_precision(arithmetic.requested())?)?;
                dimension
            ],
        ))
    }
}

fn taylor_terms(
    jet: &ConnectionJet<Complex>,
    seed: &[Vec<Complex>],
) -> Result<ConnectionJet<Complex>, FlowError> {
    let dimension = seed[0].len();
    let precision = seed[0][0].precision();
    let mut terms = vec![vec![vec![Complex::zero(precision); dimension]; seed.len()]; jet.len()];
    terms[0].clone_from_slice(seed);
    for degree in 1..jet.len() {
        let divisor = Real::from_integer(&degree.into(), precision)?;
        for regulator in 0..seed.len() {
            let mut rhs = vec![Complex::zero(precision); dimension];
            for (shift, matrix) in jet[..degree].iter().enumerate() {
                for (offset, coefficients) in matrix[..=regulator].iter().enumerate() {
                    let previous = &terms[degree - shift - 1][regulator - offset];
                    for (row, entries) in rhs.iter_mut().zip(coefficients.chunks_exact(dimension)) {
                        for (entry, value) in entries.iter().zip(previous) {
                            if !entry.is_zero() && !value.is_zero() {
                                *row = row.checked_add(&multiply(entry, value)?)?;
                            }
                        }
                    }
                }
            }
            for value in &mut rhs {
                *value = Complex::new(
                    value.real().checked_div(&divisor)?,
                    value.imaginary().checked_div(&divisor)?,
                )?;
            }
            terms[degree][regulator] = rhs;
        }
    }
    Ok(terms)
}

fn frobenius_terms(
    arithmetic: Arithmetic,
    jet: &ConnectionJet<Complex>,
    seed: &[Vec<Complex>],
    exponent: &[Complex],
    log_step: &Complex,
) -> Result<(ConnectionJet<Complex>, Real), FlowError> {
    let precision = arithmetic.working();
    let factor = exponential_jet(exponent, log_step)?;
    let mut amplitude = Real::zero(precision);
    for term in &factor {
        amplitude = amplitude.checked_add(&abs_sum(term)?)?;
    }
    let polynomials = log_coefficients(&arithmetic, jet, seed, exponent)?;
    let mut terms =
        vec![vec![vec![Complex::zero(precision); seed[0].len()]; seed.len()]; jet.len()];
    for (degree, polynomial) in polynomials.iter().enumerate() {
        for (regulator, coefficient) in polynomial.iter().enumerate() {
            let mut at_log = vec![Complex::zero(precision); seed[0].len()];
            for layer in coefficient.iter().rev() {
                for (value, constant) in at_log.iter_mut().zip(layer) {
                    *value = multiply(value, log_step)?.checked_add(constant)?;
                }
            }
            for (epsilon, scale) in factor.iter().take(seed.len() - regulator).enumerate() {
                for (value, evaluated) in terms[degree][regulator + epsilon].iter_mut().zip(&at_log)
                {
                    *value = value.checked_add(&multiply(scale, evaluated)?)?;
                }
            }
        }
    }
    Ok((terms, amplitude))
}

fn exponential_jet(exponent: &[Complex], log_step: &Complex) -> Result<Vec<Complex>, FlowError> {
    let precision = log_step.precision();
    let logarithm = exponent
        .iter()
        .map(|x| multiply(x, log_step))
        .collect::<Result<Vec<_>, _>>()?;
    let mut exponential = vec![exp(&logarithm[0])?];
    for degree in 1..logarithm.len() {
        let mut coefficient = Complex::zero(precision);
        for power in 1..=degree {
            let scale_factor = Real::from_rational(
                &num_rational::BigRational::new(power.into(), degree.into()),
                precision,
            )?;
            coefficient = coefficient.checked_add(&scale(
                &multiply(&logarithm[power], &exponential[degree - power])?,
                &scale_factor,
            )?)?;
        }
        exponential.push(coefficient);
    }
    Ok(exponential)
}

fn sum_terms(
    terms: &ConnectionJet<Complex>,
    order: usize,
) -> Result<(Vec<Vec<Complex>>, Real, Real), FlowError> {
    let precision = terms[0][0][0].precision();
    let mut values = terms[0].clone();
    let mut tail = Real::zero(precision);
    let mut magnitude = Real::zero(precision);
    for (degree, term) in terms.iter().enumerate() {
        for (sum, coeff) in values.iter_mut().zip(term) {
            for (sum, value) in sum.iter_mut().zip(coeff) {
                let size = abs_sum(value)?;
                if degree > order {
                    tail = tail.checked_add(&size)?;
                } else {
                    magnitude = magnitude.checked_add(&size)?;
                    if degree != 0 {
                        *sum = sum.checked_add(value)?;
                    }
                }
            }
        }
    }
    Ok((values, tail, magnitude))
}

fn matrix_jet_norm(
    jet: &ConnectionJet<Complex>,
    dimension: usize,
    start: usize,
) -> Result<Real, FlowError> {
    let mut total = Real::zero(jet[0][0][0].precision());
    for matrix in jet.iter().skip(start).flatten() {
        let mut max_row = Real::zero(total.precision());
        for row in matrix.chunks_exact(dimension) {
            let mut norm = Real::zero(total.precision());
            for entry in row {
                norm = norm.checked_add(&abs_sum(entry)?)?;
            }
            max_row = max_real(max_row, norm)?;
        }
        total = total.checked_add(&max_row)?;
    }
    Ok(total)
}

fn abs_sum(value: &Complex) -> Result<Real, FlowError> {
    Ok(value.real().abs().checked_add(&value.imaginary().abs())?)
}

fn worker_pool(threads: usize) -> Result<Option<rayon::ThreadPool>, FlowError> {
    if threads < 2 {
        return Ok(None);
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map(Some)
        .map_err(|error| {
            FlowError::InvalidInput(format!(
                "cannot build multiprecision flow worker pool: {error}"
            ))
        })
}

fn ordered_batch<T: Sync, R: Send>(
    inputs: &[T],
    threads: usize,
    pool: Option<&rayon::ThreadPool>,
    evaluate: impl Fn(&T) -> Result<R, FlowError> + Sync,
) -> Result<Vec<R>, FlowError> {
    if threads == 1 || inputs.len() < 4 {
        return inputs.iter().map(evaluate).collect();
    }
    let run = || inputs.par_iter().map(&evaluate).collect::<Vec<_>>();
    match pool {
        Some(pool) => pool.install(run),
        None => run(),
    }
    .into_iter()
    .collect()
}
