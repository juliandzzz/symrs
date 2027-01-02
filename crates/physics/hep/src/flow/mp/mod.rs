//! Multiprecision continuation of exact rational connections.

mod arithmetic;
mod contour;
mod enclosure;
mod frame;
mod matrix;
mod recurrence;
mod resonance;
mod transition;

#[cfg(test)]
mod tests;

use symrs_algebra::GaussianRational;
use symrs_algebra::high_precision::{
    BinaryPrecision, HighPrecisionComplex as Complex, HighPrecisionReal as Real,
};

use crate::ibp::batch::BatchPool;

use super::connection::{Connection, ConnectionJet};
use super::frobenius::{LogBranch, log_coefficients};
use super::multiparam::{MultiParameterDifferentialEquation, ParameterPath};
pub use super::series::{MpBoundarySeed, MpLaurentSeries};
use super::{DifferentialEquationSystem, EvaluationOptions, FlowError};
use arithmetic::{Arithmetic, exp, log, max_real, multiply, scale};
use contour::Contour;
use enclosure::{Ball, Grid};
pub use matrix::MpMatrixJet;
use recurrence::{Center, Recurrence};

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
/// Regular continuation encloses errors for the stored dyadic input and actual
/// polygonal path. Vector logarithmic mode extraction is an estimate; matrix
/// transport instead encloses the normalized Frobenius germ and all later steps.
pub struct MpIntegralEvaluator {
    arithmetic: Arithmetic,
    connection: Connection<Arithmetic>,
    recurrence: Recurrence,
    grid: Grid,
    contour: Contour,
    dimension: usize,
    options: EvaluationOptions,
    pool: BatchPool,
}

struct State {
    values: Vec<Vec<Ball>>,
    min_power: i32,
}

enum SingularStart<'a> {
    Mode(Vec<Complex>, LogBranch),
    Frame {
        pole: &'a GaussianRational,
        branch: LogBranch,
        below: bool,
    },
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
    /// Compiles an exact connection at `precision` (at least 32 fractional bits).
    /// Increasing the local series order reduces step counts at
    /// high precision. The requested precision also determines the tail tolerance.
    pub fn new(
        system: &DifferentialEquationSystem,
        precision: BinaryPrecision,
        options: EvaluationOptions,
    ) -> Result<Self, FlowError> {
        symrs_core::check_cancelled()?;
        if precision.bits() < 32
            || options.series_order < 8
            || std::alloc::Layout::array::<Ball>(options.series_order.saturating_add(1)).is_err()
            || !(options.step_safety > 0.0 && options.step_safety < 1.0)
        {
            return Err(FlowError::InvalidInput("expected precision of at least 32 bits, a storable series_order >= 8, and 0 < step_safety < 1".into()));
        }
        let arithmetic = Arithmetic::new(precision)?;
        let grid = Grid::new(precision)?;
        Ok(Self {
            arithmetic,
            connection: Connection::compile(system, arithmetic)?,
            recurrence: Recurrence::compile(system, &grid)?,
            grid,
            contour: Contour::new(system, arithmetic, options.step_safety, options.thresholds)?,
            dimension: system.dimension(),
            options,
            pool: BatchPool::new(options.threads),
        })
    }

    pub fn precision(&self) -> BinaryPrecision {
        self.arithmetic.requested()
    }

    /// Returns isolated poles of the lowest-regulator denominator, rounded to the
    /// requested precision after certification at working precision.
    pub fn singular_poles(&self) -> Result<Vec<Complex>, FlowError> {
        self.contour.rounded_poles(self.arithmetic)
    }

    /// Continues a regular seed. Each bound covers all retained powers of a
    /// master, including the final rounding and any supplied seed uncertainty.
    /// Without seed uncertainty the stored boundary is treated as exact.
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
        super::evaluate_batch(&self.pool, destinations, 4, |destination| {
            self.evaluate(seed, destination)
        })
    }

    fn evaluate_inner(
        &self,
        seed: &MpBoundarySeed,
        destination: &Complex,
        mode: Option<(&MpLaurentSeries, LogBranch)>,
    ) -> Result<(MpTransportedValues, Vec<Real>), FlowError> {
        symrs_core::check_cancelled()?;
        if seed.precision() != self.precision()
            || destination.precision() != self.precision()
            || seed.values().len() != self.dimension
        {
            return Err(FlowError::InvalidInput(
                "boundary and destination must match evaluator precision and basis dimension"
                    .into(),
            ));
        }
        let state = State::new(&self.grid, seed, self.options.epsilon_order)?;
        let mode = if let Some((exponent, branch)) = mode {
            if exponent.min_power() != 0 || exponent.precision() != self.precision() {
                return Err(FlowError::InvalidInput(
                    "Frobenius exponent must start at epsilon^0 and match the boundary precision"
                        .into(),
                ));
            }
            Some(SingularStart::Mode(
                state.exponent(self.arithmetic, exponent)?,
                branch,
            ))
        } else {
            None
        };
        self.continue_state(state, seed.coordinate(), destination, mode)?
            .finish(&self.grid, self.precision(), self.dimension)
    }

    fn continue_state(
        &self,
        mut state: State,
        start: &Complex,
        destination: &Complex,
        mode: Option<SingularStart<'_>>,
    ) -> Result<State, FlowError> {
        let mut center = self.arithmetic.input(start)?;
        let destination = self.arithmetic.input(destination)?;
        if self.contour.at_pole(&center)? != mode.is_some() || self.contour.at_pole(&destination)? {
            return Err(FlowError::Numerical(
                "only a Frobenius start may be at a connection pole".into(),
            ));
        }
        let waypoints = self
            .contour
            .waypoints(&center, &destination, mode.is_some())?;
        // The contour plans with a dyadic proxy c. A frame travels in the
        // translated chart x = pole + (center - c), including every regular leg.
        let offset = match &mode {
            Some(SingularStart::Frame { pole, .. }) => self
                .grid
                .gaussian(&((*pole).clone() - exact_point(&center))),
            _ => Ball::default(),
        };
        if let Some(start) = mode.as_ref() {
            let goal = self.contour.limit_step(&center, &waypoints[0], true)?;
            center = self.advance(&mut state, &center, goal, &offset, Some(start))?;
        }
        for goal in waypoints {
            while center != goal {
                symrs_core::check_cancelled()?;
                let target = self.contour.limit_step(&center, &goal, false)?;
                center = self.advance(&mut state, &center, target, &offset, None)?;
            }
        }
        Ok(state)
    }

    fn advance(
        &self,
        state: &mut State,
        center: &Complex,
        mut target: Complex,
        offset: &Ball,
        mode: Option<&SingularStart<'_>>,
    ) -> Result<Complex, FlowError> {
        let half = Real::from_f64(0.5, self.arithmetic.working())?;
        loop {
            symrs_core::check_cancelled()?;
            let step = target.checked_sub(center)?;
            if step.is_zero() {
                return Err(FlowError::Numerical(
                    "multiprecision Taylor step underflow".into(),
                ));
            }
            let accepted = if let Some(start) = mode {
                match start {
                    SingularStart::Mode(exponent, branch) => {
                        self.start_mode(state, center, &step, exponent, *branch)?
                    }
                    SingularStart::Frame {
                        pole,
                        branch,
                        below,
                    } => {
                        // A shortened lower ray can round onto the negative axis.
                        // Use the -π boundary value there, not the principal +π.
                        let cut = *below && step.real().is_negative() && step.imaginary().is_zero();
                        let winding = i64::from(branch.winding()) - i64::from(cut);
                        self.start_frame(state, pole, &step, winding)?
                    }
                }
            } else {
                let mut at = self.grid.point(center);
                at.add(offset);
                self.regular_step(state, &at, &self.grid.point(&step))?
            };
            if accepted {
                return Ok(target);
            }
            let next = center.checked_add(&scale(&step, &half)?)?;
            if next == target {
                return Err(FlowError::Numerical(
                    "multiprecision Taylor tail did not converge".into(),
                ));
            }
            target = next;
        }
    }

    fn regular_step(
        &self,
        state: &mut State,
        center: &Ball,
        step: &Ball,
    ) -> Result<bool, FlowError> {
        let order = self.options.series_order;
        let rows = self.recurrence.translate(
            &self.grid,
            Center::Ordinary(center),
            step,
            order,
            state.values.len(),
        )?;
        let Some(next) = transition::transport(&self.grid, &rows, order, &state.values)? else {
            return Ok(false);
        };
        state.values = next;
        Ok(true)
    }

    fn start_mode(
        &self,
        state: &mut State,
        center: &Complex,
        step: &Complex,
        exponent: &[Complex],
        branch: LogBranch,
    ) -> Result<bool, FlowError> {
        let arithmetic = self.arithmetic;
        let order = self.options.series_order;
        let connection = &self.connection;
        let probe_order = connection.probe_order(order, state.values.len(), 8)?;
        let jet = connection.jet(
            center.clone(),
            step.clone(),
            probe_order,
            state.values.len(),
            true,
        )?;
        let grid = &self.grid;
        let input = state
            .values
            .iter()
            .map(|row| {
                row.iter()
                    .map(|v| grid.output(v, arithmetic.working()).map(|(z, _)| z))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (terms, mode_amplification) =
            frobenius_terms(arithmetic, &jet, &input, exponent, &log(step, branch)?)?;
        let (values, tail, magnitude) = sum_terms(&terms, order)?;
        let scale = max_real(magnitude, Real::one(step.precision()))?;
        if tail
            .compare(&arithmetic.tolerance(12)?.checked_mul(&scale)?)?
            .is_gt()
        {
            return Ok(false);
        }
        let roundoff = arithmetic.working_tolerance(12)?.checked_mul(&scale)?;
        let (_, seed_error) = grid.output(&state.values[0][0], arithmetic.working())?;
        let estimate = tail
            .checked_add(&roundoff)?
            .checked_add(&seed_error.checked_mul(&mode_amplification)?)?;
        let radius = grid.units(&estimate);
        state.values = values
            .iter()
            .map(|row| row.iter().map(|v| grid.with_error(v, &radius)).collect())
            .collect();
        Ok(true)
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
        let grid = Grid::new(precision)?;
        let seed = MpBoundarySeed::new(Complex::zero(precision), boundary.to_vec())?;
        let initial = State::new(&grid, &seed, options.epsilon_order)?;
        // Carry the same componentwise enclosures across legs; neither round
        // to output precision nor reseed every master with the largest radius.
        let state = path.try_fold_segments(initial, |state, segment| {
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
            evaluator.continue_state(state, seed.coordinate(), &Complex::one(precision), None)
        })?;
        state.finish(&grid, precision, self.dimension())
    }

    /// Evaluates paths in input order, with Rayon for sufficiently large batches.
    pub fn evaluate_mp_paths(
        &self,
        boundary: &[MpLaurentSeries],
        paths: &[ParameterPath],
        precision: BinaryPrecision,
        options: EvaluationOptions,
    ) -> Result<Vec<(MpTransportedValues, Vec<Real>)>, FlowError> {
        super::evaluate_batch(&BatchPool::new(options.threads), paths, 4, |path| {
            self.evaluate_mp_path(boundary, path, precision, options)
        })
    }
}

fn exact_point(point: &Complex) -> GaussianRational {
    GaussianRational::new(point.real().to_rational(), point.imaginary().to_rational())
        .expect("finite dyadic coordinates are rational")
}

impl State {
    fn new(grid: &Grid, seed: &MpBoundarySeed, max_power: i32) -> Result<Self, FlowError> {
        let min_power = seed
            .values()
            .iter()
            .map(MpLaurentSeries::min_power)
            .min()
            .expect("validated nonempty boundary");
        super::series::series_length::<Complex>(min_power, max_power)?;
        if seed
            .values()
            .iter()
            .any(|series| series.max_power() < max_power)
        {
            return Err(FlowError::InvalidInput(
                "boundary must cover the requested regulator order".into(),
            ));
        }
        // A complex absolute error r implies |Re|+|Im| <= 2r.
        let radius = seed
            .abs_error()
            .map_or_else(Default::default, |error| grid.units(error) * 2);
        let values = (min_power..=max_power)
            .map(|power| {
                symrs_core::check_cancelled()?;
                Ok::<_, FlowError>(
                    seed.values()
                        .iter()
                        .map(|series| grid.with_error(&series.coefficient(power), &radius))
                        .collect(),
                )
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { values, min_power })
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
        grid: &Grid,
        precision: BinaryPrecision,
        dimension: usize,
    ) -> Result<(MpTransportedValues, Vec<Real>), FlowError> {
        let mut errors = vec![Real::zero(precision); dimension];
        let mut values = Vec::with_capacity(dimension);
        for (row, error) in errors.iter_mut().enumerate() {
            let mut coefficients = Vec::with_capacity(self.values.len());
            for power in &self.values {
                let (value, bound) = grid.output(&power[row], precision)?;
                if bound.compare(error)?.is_gt() {
                    *error = bound;
                }
                coefficients.push(value);
            }
            values.push(MpLaurentSeries::new(self.min_power, coefficients)?);
        }
        Ok((values, errors))
    }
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
            symrs_core::check_cancelled()?;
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
        symrs_core::check_cancelled()?;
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
        symrs_core::check_cancelled()?;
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

fn abs_sum(value: &Complex) -> Result<Real, FlowError> {
    Ok(value.real().abs().checked_add(&value.imaginary().abs())?)
}
