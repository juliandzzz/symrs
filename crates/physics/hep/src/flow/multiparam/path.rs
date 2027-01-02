//! Exact piecewise complex-rational parameter paths.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use symrs_algebra::{HighPrecisionComplex, RationalFunction, Symbol};

use crate::flow::FlowError;
use crate::flow::series::Complex64;
use crate::flow::transport::ThresholdPrescription;
use crate::ibp::batch::BatchPool;

use super::gaussian::ComplexRational;
use super::path_parameter;

type ExactPoint = Vec<(BigRational, BigRational)>;

/// One piece of a [`ParameterPath`]: exact `gamma_i(t)` on `t` in `[0, 1]`.
#[derive(Clone, Debug)]
pub struct PathSegment {
    coordinates: Vec<ComplexRational>,
    start: Vec<Complex64>,
    end: Vec<Complex64>,
    start_exact: ExactPoint,
    end_exact: ExactPoint,
    prescription: ThresholdPrescription,
}

impl PathSegment {
    /// Builds a straight complex segment from f64 endpoints.
    ///
    /// Finite f64 values convert exactly to dyadic `BigRational` endpoints, so
    /// the pullback remains exact and repeated conversion round-trips losslessly.
    pub fn linear(
        start: Vec<Complex64>,
        end: Vec<Complex64>,
        prescription: ThresholdPrescription,
    ) -> Result<Self, FlowError> {
        if start.is_empty() || start.len() != end.len() {
            return Err(FlowError::InvalidInput(
                "path segment requires equally sized nonempty endpoint vectors".into(),
            ));
        }
        let start_exact = start
            .iter()
            .map(|value| exact_point(value.re, value.im))
            .collect::<Result<Vec<_>, _>>()?;
        let end_exact = end
            .iter()
            .map(|value| exact_point(value.re, value.im))
            .collect::<Result<Vec<_>, _>>()?;
        Self::from_exact_linear(start_exact, end_exact, prescription)
    }

    /// Builds a straight complex segment from high-precision endpoints.
    ///
    /// The endpoints' exact rational components are preserved; no rounding
    /// through f64 occurs in the stored path.
    pub fn linear_mp(
        start: &[HighPrecisionComplex],
        end: &[HighPrecisionComplex],
        prescription: ThresholdPrescription,
    ) -> Result<Self, FlowError> {
        if start.is_empty() || start.len() != end.len() {
            return Err(FlowError::InvalidInput(
                "path segment requires equally sized nonempty endpoint vectors".into(),
            ));
        }
        let exact = |value: &HighPrecisionComplex| {
            (value.real().to_rational(), value.imaginary().to_rational())
        };
        Self::from_exact_linear(
            start.iter().map(exact).collect(),
            end.iter().map(exact).collect(),
            prescription,
        )
    }

    /// Builds a segment from exact complex-rational coordinate maps.
    ///
    /// Each coordinate may use only the path symbol `t`.  Start and end values
    /// are evaluated exactly, so [`ParameterPath::new`] can check continuity
    /// without floating-point tolerances.
    pub fn rational(
        coordinates: Vec<ComplexRational>,
        prescription: ThresholdPrescription,
    ) -> Result<Self, FlowError> {
        if coordinates.is_empty() {
            return Err(FlowError::InvalidInput(
                "path segment requires at least one coordinate".into(),
            ));
        }
        let parameter = path_parameter();
        for coordinate in &coordinates {
            symrs_core::check_cancelled()?;
            coordinate.validate(&parameter)?;
        }
        let zero = BigRational::zero();
        let one = BigRational::from_integer(BigInt::from(1));
        let start_exact = coordinates
            .iter()
            .map(|coordinate| coordinate.evaluate_exact(&zero, &parameter))
            .collect::<Result<Vec<_>, _>>()?;
        let end_exact = coordinates
            .iter()
            .map(|coordinate| coordinate.evaluate_exact(&one, &parameter))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            coordinates,
            start: exact_point_to_f64(&start_exact)?,
            end: exact_point_to_f64(&end_exact)?,
            start_exact,
            end_exact,
            prescription,
        })
    }

    /// The segment's f64 start point.
    pub fn start(&self) -> &[Complex64] {
        &self.start
    }

    /// The segment's f64 end point.
    pub fn end(&self) -> &[Complex64] {
        &self.end
    }

    /// The per-segment transport prescription.
    pub fn prescription(&self) -> ThresholdPrescription {
        self.prescription
    }

    /// Number of complex coordinates.
    pub fn dimension(&self) -> usize {
        self.coordinates.len()
    }

    /// Exact coordinate maps and their derivatives in the target `parameter`.
    ///
    /// Substitutes the canonical path symbol by `parameter` when a regulator or spectator
    /// collision forced a rename, then differentiates the complex-rational
    /// coordinates exactly.
    pub(crate) fn coordinates_and_derivatives(
        &self,
        parameter: &Symbol,
    ) -> Result<Vec<(ComplexRational, ComplexRational)>, FlowError> {
        let source = path_parameter();
        let replacements = if parameter == &source {
            HashMap::new()
        } else {
            HashMap::from([(source, RationalFunction::variable(parameter.clone()))])
        };
        let mut maps = Vec::with_capacity(self.coordinates.len());
        for coordinate in &self.coordinates {
            symrs_core::check_cancelled()?;
            let coordinate = coordinate.substitute(&replacements)?;
            let derivative = coordinate.derivative(parameter)?;
            maps.push((coordinate, derivative));
        }
        Ok(maps)
    }

    /// Evaluates the segment at local `t`.
    pub fn evaluate(&self, t: f64) -> Result<Vec<Complex64>, FlowError> {
        if !t.is_finite() {
            return Err(FlowError::InvalidInput(
                "path coordinate must be finite".into(),
            ));
        }
        self.coordinates
            .iter()
            .map(|coordinate| coordinate.evaluate(t))
            .collect()
    }

    fn from_exact_linear(
        start: ExactPoint,
        end: ExactPoint,
        prescription: ThresholdPrescription,
    ) -> Result<Self, FlowError> {
        if start.is_empty() || start.len() != end.len() {
            return Err(FlowError::InvalidInput(
                "path segment requires equally sized nonempty endpoint vectors".into(),
            ));
        }
        let parameter = path_parameter();
        let t = RationalFunction::variable(parameter);
        let coordinates = start
            .iter()
            .zip(&end)
            .map(|(start, end)| ComplexRational::linear(start, end, &t))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            coordinates,
            start: exact_point_to_f64(&start)?,
            end: exact_point_to_f64(&end)?,
            start_exact: start,
            end_exact: end,
            prescription,
        })
    }
}

/// A piecewise complex-rational parameter path.
#[derive(Clone, Debug)]
pub struct ParameterPath {
    segments: Vec<PathSegment>,
    boundaries: Vec<f64>,
}

impl ParameterPath {
    /// Builds a path from straight segments between consecutive points.
    ///
    /// Segment boundaries are uniform over `[0, 1]`; one prescription is
    /// required per segment.
    pub fn linear(
        points: &[Vec<Complex64>],
        prescriptions: &[ThresholdPrescription],
    ) -> Result<Self, FlowError> {
        if points.len() < 2 {
            return Err(FlowError::InvalidInput(
                "a path requires at least two points".into(),
            ));
        }
        if prescriptions.len() != points.len() - 1 {
            return Err(FlowError::InvalidInput(
                "a path requires one prescription per segment".into(),
            ));
        }
        let dimension = points[0].len();
        if dimension == 0 || points.iter().any(|point| point.len() != dimension) {
            return Err(FlowError::InvalidInput(
                "path points must be nonempty and equally sized".into(),
            ));
        }
        let segments = points
            .windows(2)
            .zip(prescriptions)
            .map(|(pair, &prescription)| {
                PathSegment::linear(pair[0].clone(), pair[1].clone(), prescription)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let count = segments.len() as f64;
        let boundaries = (0..=segments.len())
            .map(|index| index as f64 / count)
            .collect();
        Self::new(segments, boundaries)
    }

    /// Assembles a path from explicit segments and global boundaries.
    ///
    /// `boundaries` must be strictly increasing from `0` to `1` and have one
    /// more entry than `segments`.  Consecutive segments must agree exactly at
    /// their shared endpoint; f64 proximity is not accepted.
    pub fn new(segments: Vec<PathSegment>, boundaries: Vec<f64>) -> Result<Self, FlowError> {
        if segments.is_empty() {
            return Err(FlowError::InvalidInput(
                "a path requires at least one segment".into(),
            ));
        }
        if boundaries.len() != segments.len() + 1 {
            return Err(FlowError::InvalidInput(
                "path boundaries must have one more entry than segments".into(),
            ));
        }
        let dimension = segments[0].dimension();
        if segments
            .iter()
            .any(|segment| segment.dimension() != dimension)
        {
            return Err(FlowError::InvalidInput(
                "all path segments must have the same dimension".into(),
            ));
        }
        if boundaries[0] != 0.0
            || boundaries[boundaries.len() - 1] != 1.0
            || boundaries
                .windows(2)
                .any(|pair| pair[0].partial_cmp(&pair[1]) != Some(std::cmp::Ordering::Less))
        {
            return Err(FlowError::InvalidInput(
                "path boundaries must increase strictly from 0 to 1".into(),
            ));
        }
        for (index, pair) in segments.windows(2).enumerate() {
            symrs_core::check_cancelled()?;
            if pair[0].end_exact != pair[1].start_exact {
                return Err(FlowError::InvalidInput(format!(
                    "path segments are not exactly continuous at boundary {}",
                    index + 1
                )));
            }
        }
        Ok(Self {
            segments,
            boundaries,
        })
    }

    /// Folds every segment in order, encapsulating the segment sequence.
    ///
    /// Transport drivers use this to advance an owned state without exposing
    /// the segment storage.
    pub(crate) fn try_fold_segments<T>(
        &self,
        initial: T,
        mut step: impl FnMut(T, &PathSegment) -> Result<T, FlowError>,
    ) -> Result<T, FlowError> {
        let mut state = initial;
        for segment in &self.segments {
            symrs_core::check_cancelled()?;
            state = step(state, segment)?;
        }
        Ok(state)
    }

    /// Global segment boundaries in `[0, 1]`.
    pub fn boundaries(&self) -> &[f64] {
        &self.boundaries
    }

    /// Evaluates the path at global coordinate `t` in `[0, 1]`.
    pub fn evaluate(&self, t: f64) -> Result<Vec<Complex64>, FlowError> {
        if !t.is_finite() || !(0.0..=1.0).contains(&t) {
            return Err(FlowError::InvalidInput(
                "path coordinate must lie in [0, 1]".into(),
            ));
        }
        let index = self
            .boundaries
            .windows(2)
            .position(|pair| t <= pair[1])
            .unwrap_or(self.segments.len() - 1);
        let start = self.boundaries[index];
        let end = self.boundaries[index + 1];
        self.segments[index].evaluate((t - start) / (end - start))
    }

    /// Evaluates independent global coordinates in input order.
    ///
    /// At least two coordinates can run in parallel. One thread forces serial
    /// evaluation; zero and nested calls reuse the current Rayon pool.
    pub fn evaluate_batch(
        &self,
        points: &[f64],
        threads: usize,
    ) -> Result<Vec<Vec<Complex64>>, FlowError> {
        crate::flow::evaluate_batch(&BatchPool::new(threads), points, 2, |t| self.evaluate(*t))
    }
}

fn exact_point(real: f64, imaginary: f64) -> Result<(BigRational, BigRational), FlowError> {
    Ok((
        BigRational::from_float(real)
            .ok_or_else(|| FlowError::InvalidInput("path endpoint must be finite".into()))?,
        BigRational::from_float(imaginary)
            .ok_or_else(|| FlowError::InvalidInput("path endpoint must be finite".into()))?,
    ))
}

fn exact_point_to_f64(point: &[(BigRational, BigRational)]) -> Result<Vec<Complex64>, FlowError> {
    point
        .iter()
        .map(|(real, imaginary)| {
            Ok(Complex64::new(
                rational_to_f64(real)?,
                rational_to_f64(imaginary)?,
            ))
        })
        .collect()
}

fn rational_to_f64(value: &BigRational) -> Result<f64, FlowError> {
    value
        .to_f64()
        .filter(|value| value.is_finite())
        .ok_or_else(|| FlowError::InvalidInput("path coordinate is outside the f64 range".into()))
}
