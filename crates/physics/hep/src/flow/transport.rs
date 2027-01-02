use crate::ibp::batch::BatchPool;

use super::connection::{Connection, ConnectionJet};
use super::frobenius::{F64Frobenius, LogFrobeniusSeed, Lu, log_coefficients};
use super::{BoundarySeed, Complex64, DifferentialEquationSystem, FlowError, LaurentSeries};

/// Coefficient vectors in the same row order as the connection matrix.
pub type TransportedValues = Vec<LaurentSeries>;

/// Continuation prescription for destinations and starting points on the real axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThresholdPrescription {
    /// Follow the straight line; report real thresholds on that line as errors.
    #[default]
    Straight,
    /// Pass above every crossed real pole, selecting the `rho + i0` sheet.
    Upper,
}

/// Numerical continuation settings.
#[derive(Clone, Copy, Debug)]
pub struct EvaluationOptions {
    /// Highest local Taylor/Frobenius degree.
    pub series_order: usize,
    /// Highest retained regulator power (inclusive).
    pub epsilon_order: i32,
    /// Maximum regular step as a fraction of the distance to the nearest pole.
    pub step_safety: f64,
    /// Batch parallelism: zero uses ambient Rayon, one runs serially. Nested
    /// batches reuse the calling pool. Scalar evaluations never start a pool.
    pub threads: usize,
    pub thresholds: ThresholdPrescription,
}

impl Default for EvaluationOptions {
    fn default() -> Self {
        Self {
            series_order: 48,
            epsilon_order: 1,
            step_safety: 0.4,
            threads: 0,
            thresholds: ThresholdPrescription::Straight,
        }
    }
}

/// Compiled connection for repeated transport from a boundary point.
///
/// Each error vector estimates the maximum absolute error over the returned
/// regulator coefficients of each master. Without a seed error, only errors
/// introduced by transport are estimated; the total uncertainty is unknown.
/// See [`BoundarySeed::propagated_abs_error`]. These estimates are not bounds.
pub struct IntegralEvaluator {
    connection: Connection,
    poles: Vec<Complex64>,
    dimension: usize,
    options: EvaluationOptions,
    pool: BatchPool,
}

struct State {
    values: Vec<Vec<Complex64>>,
    errors: Vec<f64>,
}

#[derive(Clone, Copy)]
enum SingularMode<'a> {
    Nonresonant(&'a LaurentSeries),
    Logarithmic(&'a LogFrobeniusSeed),
}

impl SingularMode<'_> {
    fn exponent(&self) -> &LaurentSeries {
        match self {
            Self::Nonresonant(exponent) => exponent,
            Self::Logarithmic(seed) => seed.exponent(),
        }
    }

    fn logarithm(self, step: Complex64) -> Complex64 {
        match self {
            Self::Nonresonant(_) => step.ln(),
            Self::Logarithmic(seed) => seed.branch().logarithm(step),
        }
    }
}

impl IntegralEvaluator {
    pub fn new(
        system: &DifferentialEquationSystem,
        options: EvaluationOptions,
    ) -> Result<Self, FlowError> {
        symrs_core::check_cancelled()?;
        if options.series_order < 4
            || !crate::fits_dense_buffer::<Complex64>(&[options.series_order.saturating_add(1)])
            || !(options.step_safety > 0.0 && options.step_safety < 1.0)
        {
            return Err(FlowError::InvalidInput(
                "expected a storable series_order >= 4 and 0 < step_safety < 1".into(),
            ));
        }
        Ok(Self {
            connection: Connection::new(system)?,
            poles: system.singular_poles()?,
            dimension: system.dimension(),
            options,
            pool: BatchPool::new(options.threads),
        })
    }

    /// Transport a regular boundary value and estimate per-master errors.
    pub fn evaluate(
        &self,
        boundary: &BoundarySeed,
        destination: Complex64,
    ) -> Result<(TransportedValues, Vec<f64>), FlowError> {
        self.evaluate_inner(boundary, destination, None)
    }

    /// Continue a nonresonant Frobenius mode from a regular-singular point.
    ///
    /// `boundary` contains the leading vector in `(rho - start)^exponent`
    /// times a regular series, not the value of the solution at the pole.
    /// The series exponent must start at ε^0, and the initial ray fixes the
    /// branch of the logarithm. Logarithmic Jordan modes are not accepted.
    pub fn evaluate_frobenius(
        &self,
        boundary: &BoundarySeed,
        exponent: &LaurentSeries,
        destination: Complex64,
    ) -> Result<(TransportedValues, Vec<f64>), FlowError> {
        self.evaluate_inner(
            boundary,
            destination,
            Some(SingularMode::Nonresonant(exponent)),
        )
    }

    /// Continue a logarithmic Frobenius mode from a regular-singular point.
    ///
    /// The seed fixes the leading log-free coefficient and branch. At spatial
    /// resonances after the leading term, the free constant in the shifted
    /// residue's generalized zero eigenspace is set to zero.
    ///
    /// The exponent and every retained seed coefficient must be compatible
    /// with the local polynomial-in-log solution. Numerical rank is determined
    /// relative to the residue and shift scales in double precision; near
    /// unresolved degeneracies, rank selection is not an exact spectral test.
    pub fn evaluate_log_frobenius(
        &self,
        seed: &LogFrobeniusSeed,
        destination: Complex64,
    ) -> Result<(TransportedValues, Vec<f64>), FlowError> {
        self.evaluate_inner(
            seed.boundary(),
            destination,
            Some(SingularMode::Logarithmic(seed)),
        )
    }

    /// Evaluate independent destinations in input order, using Rayon when enabled.
    pub fn evaluate_many(
        &self,
        boundary: &BoundarySeed,
        destinations: &[Complex64],
    ) -> Result<Vec<(TransportedValues, Vec<f64>)>, FlowError> {
        super::evaluate_batch(&self.pool, destinations, 2, |&destination| {
            self.evaluate(boundary, destination)
        })
    }

    fn evaluate_inner(
        &self,
        boundary: &BoundarySeed,
        destination: Complex64,
        mode: Option<SingularMode<'_>>,
    ) -> Result<(TransportedValues, Vec<f64>), FlowError> {
        symrs_core::check_cancelled()?;
        let mut center = boundary.coordinate();
        if !center.is_finite()
            || !destination.is_finite()
            || boundary.values().len() != self.dimension
        {
            return Err(FlowError::InvalidInput(
                "invalid boundary coordinates or basis dimension".into(),
            ));
        }
        if (mode.is_none() && self.at_pole(center)) || self.at_pole(destination) {
            return Err(FlowError::Numerical(
                "regular transport cannot start or finish at a connection pole".into(),
            ));
        }
        let min_power = boundary
            .values()
            .iter()
            .map(LaurentSeries::min_power)
            .min()
            .expect("nonempty basis");
        let max_power = self.options.epsilon_order;
        super::series::series_length::<Complex64>(min_power, max_power)?;
        if boundary
            .values()
            .iter()
            .any(|series| series.max_power() < max_power)
        {
            return Err(FlowError::InvalidInput(
                "boundary must cover the requested regulator order".into(),
            ));
        }
        let mut errors = vec![0.0; self.dimension];
        if let Some(error) = boundary.abs_error() {
            if !error.is_finite() || error < 0.0 {
                return Err(FlowError::InvalidInput(
                    "invalid boundary error estimate".into(),
                ));
            }
            errors.fill(error);
        }
        let mut state = State {
            values: (min_power..=max_power)
                .map(|power| {
                    symrs_core::check_cancelled()?;
                    Ok(boundary
                        .values()
                        .iter()
                        .map(|series| series.coefficient(power))
                        .collect())
                })
                .collect::<Result<_, FlowError>>()?,
            errors,
        };
        let waypoints = self.waypoints(center, destination, mode.is_some())?;
        if let Some(mode) = mode {
            let exponent = mode.exponent();
            if exponent.min_power() != 0 || !self.at_pole(center) {
                return Err(FlowError::InvalidInput(
                    "Frobenius data require an exponent starting at ε^0 and a pole at the start"
                        .into(),
                ));
            }
            let goal = waypoints[0];
            let radius = self.nearest_pole(center, true);
            let target = safe_endpoint(center, goal, radius * self.options.step_safety);
            (center, state) = self.advance(state, center, target, Some(mode))?;
        }
        for goal in waypoints {
            while center != goal {
                symrs_core::check_cancelled()?;
                let radius = self.nearest_pole(center, false);
                let target = safe_endpoint(center, goal, radius * self.options.step_safety);
                (center, state) = self.advance(state, center, target, None)?;
            }
        }
        let values = (0..self.dimension)
            .map(|row| {
                LaurentSeries::new(
                    min_power,
                    state.values.iter().map(|column| column[row]).collect(),
                )
            })
            .collect::<Result<_, _>>()?;
        Ok((values, state.errors))
    }

    fn advance(
        &self,
        state: State,
        center: Complex64,
        mut target: Complex64,
        mode: Option<SingularMode<'_>>,
    ) -> Result<(Complex64, State), FlowError> {
        let order = self.options.series_order;
        // Estimate truncation from omitted terms, not from terms already summed.
        let probe_order = self.connection.probe_order(order, state.values.len(), 4)?;
        loop {
            symrs_core::check_cancelled()?;
            let step = target - center;
            if step == Complex64::ZERO || !step.is_finite() {
                return Err(FlowError::Numerical(
                    "path has no representable progress".into(),
                ));
            }
            let jet = self.connection.jet(
                center,
                step,
                probe_order,
                state.values.len(),
                mode.is_some(),
            )?;
            let singular = if let Some(mode) = mode {
                let log = mode.logarithm(step);
                let factor = exponential_jet(mode.exponent(), log, state.values.len())?;
                Some((mode, log, factor))
            } else {
                None
            };
            let (values, tail, roundoff) = match &singular {
                Some((SingularMode::Logarithmic(seed), log, factor)) => {
                    let exponent: Vec<_> = (0..state.values.len())
                        .map(|e| seed.exponent().coefficient(e as i32))
                        .collect();
                    let coefficients = log_coefficients(
                        &F64Frobenius::LOGARITHMIC,
                        &jet,
                        &state.values,
                        &exponent,
                    )?;
                    sum_coefficients(
                        &coefficients,
                        order,
                        state.values.len(),
                        self.dimension,
                        |series, epsilon, row| {
                            evaluate_log_term(series, *log, factor, epsilon, row)
                        },
                    )?
                }
                regular_or_nonresonant => {
                    let coefficients = match mode {
                        Some(mode) => frobenius_coefficients(&jet, &state.values, mode.exponent())?,
                        None => taylor_coefficients(&jet, &state.values)?,
                    };
                    sum_coefficients(
                        &coefficients,
                        order,
                        state.values.len(),
                        self.dimension,
                        |series, epsilon, row| {
                            let coefficient = match regular_or_nonresonant {
                                Some((_, _, factor)) => factor
                                    .iter()
                                    .take(epsilon + 1)
                                    .enumerate()
                                    .fold(Complex64::ZERO, |sum, (j, &f)| {
                                        sum + f * series[epsilon - j][row]
                                    }),
                                None => series[epsilon][row],
                            };
                            (coefficient, coefficient.norm())
                        },
                    )?
                }
            };
            if values
                .iter()
                .flatten()
                .all(|coefficient| coefficient.is_finite())
                && tail.iter().zip(&roundoff).all(|(tail, roundoff)| {
                    tail.is_finite()
                        && roundoff.is_finite()
                        && *tail <= 16.0 * (f64::EPSILON + roundoff)
                })
            {
                let inherited = state.errors.iter().copied().fold(0.0, f64::max);
                let inherited = if inherited == 0.0 {
                    0.0
                } else {
                    let log_growth = match &singular {
                        Some((SingularMode::Logarithmic(_), log, _)) => {
                            coefficient_norm(&jet[..1], self.dimension) * log.norm()
                        }
                        _ => 0.0,
                    };
                    let regular = &jet[usize::from(mode.is_some())..];
                    let amplitude = singular.as_ref().map_or(1.0, |(_, _, factor)| {
                        factor.iter().map(|value| value.norm()).sum()
                    });
                    inherited
                        * (coefficient_norm(regular, self.dimension) + log_growth).exp()
                        * amplitude
                };
                let errors: Vec<_> = tail
                    .into_iter()
                    .zip(roundoff)
                    .map(|(tail, roundoff)| inherited + tail + roundoff)
                    .collect();
                if errors.iter().any(|error| !error.is_finite()) {
                    return Err(FlowError::Numerical(
                        "non-finite transport error estimate".into(),
                    ));
                }
                return Ok((target, State { values, errors }));
            }
            let next = center + step * 0.5;
            if next == target {
                return Err(FlowError::Numerical("Taylor tail did not converge".into()));
            }
            target = next;
        }
    }

    fn at_pole(&self, point: Complex64) -> bool {
        self.poles.iter().any(|&pole| same_point(point, pole))
    }

    fn nearest_pole(&self, center: Complex64, omit_center: bool) -> f64 {
        self.poles
            .iter()
            .filter(|&&pole| !omit_center || !same_point(center, pole))
            .map(|&pole| (pole - center).norm())
            .fold(f64::INFINITY, f64::min)
    }

    fn waypoints(
        &self,
        start: Complex64,
        end: Complex64,
        omit_start: bool,
    ) -> Result<Vec<Complex64>, FlowError> {
        if start.im != 0.0
            || end.im != 0.0
            || self.options.thresholds == ThresholdPrescription::Straight
        {
            self.check_segment(start, end, omit_start)?;
            return Ok(vec![end]);
        }
        let sign = (end.re - start.re).signum();
        let mut crossed: Vec<_> = self
            .poles
            .iter()
            .filter(|pole| {
                pole.im == 0.0
                    && (pole.re - start.re) * sign > 0.0
                    && (end.re - pole.re) * sign > 0.0
            })
            .map(|pole| pole.re)
            .collect();
        crossed.sort_by(|a, b| (sign * a).total_cmp(&(sign * b)));
        let mut path = Vec::new();
        for (i, &pole) in crossed.iter().enumerate() {
            symrs_core::check_cancelled()?;
            let previous = if i == 0 { start.re } else { crossed[i - 1] };
            let next = crossed.get(i + 1).copied().unwrap_or(end.re);
            let adjacent = self.nearest_pole(pole.into(), true);
            let radius = 0.3
                * (pole - previous)
                    .abs()
                    .min((next - pole).abs())
                    .min(adjacent);
            path.push((pole - sign * radius).into());
            for j in 1..8 {
                let angle = std::f64::consts::PI * f64::from(j) / 8.0;
                path.push(Complex64::new(
                    pole - sign * radius * angle.cos(),
                    radius * angle.sin(),
                ));
            }
            path.push((pole + sign * radius).into());
        }
        path.push(end);
        for (i, (from, &to)) in std::iter::once(start)
            .chain(path.iter().copied())
            .zip(&path)
            .enumerate()
        {
            self.check_segment(from, to, omit_start && i == 0)?;
        }
        Ok(path)
    }

    fn check_segment(
        &self,
        from: Complex64,
        to: Complex64,
        omit_start: bool,
    ) -> Result<(), FlowError> {
        for &pole in &self.poles {
            if from == to || (omit_start && same_point(from, pole)) {
                continue;
            }
            let t = (pole - from) / (to - from);
            if (0.0..=1.0).contains(&t.re) && t.im.abs() <= 16.0 * f64::EPSILON {
                return Err(FlowError::Numerical(
                    "path intersects a pole; choose another path or a threshold prescription"
                        .into(),
                ));
            }
        }
        Ok(())
    }
}

fn safe_endpoint(center: Complex64, goal: Complex64, max_step: f64) -> Complex64 {
    let difference = goal - center;
    let distance = difference.norm();
    if distance <= max_step {
        goal
    } else {
        center + difference * (max_step / distance)
    }
}

fn same_point(a: Complex64, b: Complex64) -> bool {
    (a - b).norm() <= 32.0 * f64::EPSILON * a.norm().max(b.norm())
}

fn taylor_coefficients(
    jet: &ConnectionJet,
    seed: &[Vec<Complex64>],
) -> Result<ConnectionJet, FlowError> {
    let order = jet.len() - 1;
    let mut coefficients = vec![vec![vec![Complex64::ZERO; seed[0].len()]; seed.len()]; order + 1];
    coefficients[0].clone_from_slice(seed);
    for degree in 1..=order {
        for epsilon in 0..seed.len() {
            symrs_core::check_cancelled()?;
            let mut rhs = convolution(jet, &coefficients, degree - 1, epsilon);
            rhs.iter_mut()
                .for_each(|entry| *entry = *entry / degree as f64);
            coefficients[degree][epsilon] = rhs;
        }
    }
    Ok(coefficients)
}

fn frobenius_coefficients(
    jet: &ConnectionJet,
    seed: &[Vec<Complex64>],
    exponent: &LaurentSeries,
) -> Result<Vec<Vec<Vec<Complex64>>>, FlowError> {
    let dim = seed[0].len();
    let epsilon_count = seed.len();
    let mut shifted = jet.clone();
    for (epsilon, residue) in shifted[0].iter_mut().enumerate() {
        for i in 0..dim {
            residue[i * dim + i] -= exponent.coefficient(epsilon as i32);
        }
    }
    let mut coefficients = vec![vec![vec![Complex64::ZERO; dim]; epsilon_count]; jet.len()];
    coefficients[0].clone_from_slice(seed);
    let residue_scale = coefficient_norm(&shifted[..1], dim).max(1.0);
    let seed_scale = seed
        .iter()
        .flatten()
        .map(|value| value.norm())
        .fold(1.0, f64::max);
    for epsilon in 0..epsilon_count {
        symrs_core::check_cancelled()?;
        let residual = convolution(&shifted, &coefficients, 0, epsilon);
        if residual
            .iter()
            .any(|value| value.norm() > 256.0 * f64::EPSILON * residue_scale * seed_scale)
        {
            return Err(FlowError::InvalidInput(
                "Frobenius seed is not a residue eigenvector at the supplied exponent".into(),
            ));
        }
    }
    for degree in 1..jet.len() {
        let mut matrix: Vec<_> = shifted[0][0].iter().map(|value| -*value).collect();
        for i in 0..dim {
            matrix[i * dim + i] += (degree as f64).into();
        }
        let scale = matrix.iter().map(|value| value.norm()).fold(1.0, f64::max);
        let lu = Lu::factor(&F64Frobenius::NONRESONANT, matrix, dim, &scale.into())?.ok_or_else(
            || FlowError::Numerical("resonant or ill-conditioned Frobenius recurrence".into()),
        )?;
        for epsilon in 0..epsilon_count {
            symrs_core::check_cancelled()?;
            // The one unknown term in the convolution is zero until this solve.
            let mut rhs = convolution(&shifted, &coefficients, degree, epsilon);
            lu.solve(&F64Frobenius::NONRESONANT, &mut rhs)?;
            coefficients[degree][epsilon] = rhs;
        }
    }
    Ok(coefficients)
}

fn convolution(
    jet: &ConnectionJet,
    solution: &[Vec<Vec<Complex64>>],
    degree: usize,
    epsilon: usize,
) -> Vec<Complex64> {
    let dim = solution[0][0].len();
    let mut rhs = vec![Complex64::ZERO; dim];
    for (j, matrices) in jet.iter().enumerate().take(degree + 1) {
        for (k, matrix) in matrices.iter().enumerate().take(epsilon + 1) {
            let vector = &solution[degree - j][epsilon - k];
            for (output, row) in rhs.iter_mut().zip(matrix.chunks_exact(dim)) {
                for (&entry, &value) in row.iter().zip(vector) {
                    *output += entry * value;
                }
            }
        }
    }
    rhs
}

fn exponential_jet(
    exponent: &LaurentSeries,
    log_step: Complex64,
    length: usize,
) -> Result<Vec<Complex64>, FlowError> {
    let mut coefficients = vec![Complex64::ZERO; length];
    coefficients[0] = (exponent.coefficient(0) * log_step).exp();
    for n in 1..length {
        symrs_core::check_cancelled()?;
        for k in 1..=n {
            let term = exponent.coefficient(k as i32)
                * log_step
                * coefficients[n - k]
                * (k as f64 / n as f64);
            coefficients[n] += term;
        }
    }
    Ok(coefficients)
}

fn evaluate_log_term(
    series: &[Vec<Vec<Complex64>>],
    log: Complex64,
    factor: &[Complex64],
    epsilon: usize,
    row: usize,
) -> (Complex64, f64) {
    let log_norm = log.norm();
    let mut value = Complex64::ZERO;
    let mut absolute_sum = 0.0;
    for (j, &factor) in factor.iter().take(epsilon + 1).enumerate() {
        if factor != Complex64::ZERO {
            let mut polynomial = Complex64::ZERO;
            let mut magnitude = 0.0;
            for vector in series[epsilon - j].iter().rev() {
                polynomial = polynomial * log + vector[row];
                magnitude = magnitude * log_norm + vector[row].norm();
            }
            value += factor * polynomial;
            absolute_sum += factor.norm() * magnitude;
        }
    }
    (value, absolute_sum)
}

type TransportedValuesByPower = Vec<Vec<Complex64>>;

fn sum_coefficients<C>(
    coefficients: &[C],
    order: usize,
    epsilon_count: usize,
    dim: usize,
    evaluate: impl Fn(&C, usize, usize) -> (Complex64, f64),
) -> Result<(TransportedValuesByPower, Vec<f64>, Vec<f64>), FlowError> {
    let mut values = vec![vec![Complex64::ZERO; dim]; epsilon_count];
    let mut tail = vec![0.0_f64; dim];
    let mut roundoff = vec![0.0_f64; dim];
    for (epsilon, vector) in values.iter_mut().enumerate() {
        symrs_core::check_cancelled()?;
        for (row, value) in vector.iter_mut().enumerate() {
            let mut sums = [0.0, 0.0];
            for (degree, series) in coefficients.iter().enumerate().rev() {
                let (coefficient, absolute_sum) = evaluate(series, epsilon, row);
                if degree > order {
                    sums[1] += coefficient.norm();
                } else {
                    sums[0] += absolute_sum;
                    *value += coefficient;
                }
            }
            roundoff[row] = roundoff[row].max(sums[0] * (8.0 * f64::EPSILON));
            tail[row] = if sums[1].is_finite() {
                tail[row].max(sums[1])
            } else {
                f64::INFINITY
            };
        }
    }
    Ok((values, tail, roundoff))
}

fn coefficient_norm(jet: &[Vec<Vec<Complex64>>], dim: usize) -> f64 {
    jet.iter()
        .flat_map(|coefficients| coefficients.iter())
        .map(|matrix| {
            matrix
                .chunks_exact(dim)
                .map(|row| row.iter().map(|value| value.norm()).sum::<f64>())
                .fold(0.0, f64::max)
        })
        .sum()
}
