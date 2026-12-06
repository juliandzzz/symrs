//! Certified concentration windows for repeated one-compartment regimens.

mod kinetics;

use std::collections::VecDeque;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::ball::{Error as BallError, RealBall};
use thiserror::Error;

use super::normalized_rational;

/// Route-specific parameters; `amount` in the regimen is the total dose per cycle.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DosingRoute<T> {
    IvBolus,
    IvInfusion {
        duration: T,
    },
    Oral {
        absorption_rate: T,
        bioavailability: T,
    },
}

/// Independent one-compartment parameters at periodic steady state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DosingRegimen<T> {
    pub amount: T,
    pub volume: T,
    pub elimination_rate: T,
    pub interval: T,
    pub route: DosingRoute<T>,
}

pub type DoseParameterBox = DosingRegimen<RealBall>;
pub type RationalDosePoint = DosingRegimen<BigRational>;

/// Closed concentration target, applied throughout a dosing cycle.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TherapeuticWindow {
    minimum: BigRational,
    maximum: BigRational,
}

impl TherapeuticWindow {
    /// Creates a window with `0 <= minimum <= maximum`.
    ///
    /// # Errors
    /// Returns [`WindowError::InvalidWindow`] for invalid bounds.
    pub fn new(minimum: BigRational, maximum: BigRational) -> Result<Self, WindowError> {
        let minimum = normalized_rational(&minimum).ok_or(WindowError::InvalidWindow)?;
        let maximum = normalized_rational(&maximum).ok_or(WindowError::InvalidWindow)?;
        if minimum.is_negative() || maximum < minimum {
            return Err(WindowError::InvalidWindow);
        }
        Ok(Self { minimum, maximum })
    }

    pub const fn minimum(&self) -> &BigRational {
        &self.minimum
    }

    pub const fn maximum(&self) -> &BigRational {
        &self.maximum
    }
}

/// Bounds on cells visited and bisections along a search path.
#[derive(Clone, Copy, Debug)]
pub struct WindowLimits {
    max_boxes: usize,
    max_depth: u32,
}

impl Default for WindowLimits {
    fn default() -> Self {
        Self {
            max_boxes: 1024,
            max_depth: 20,
        }
    }
}

impl WindowLimits {
    #[must_use]
    pub const fn with_max_boxes(mut self, max_boxes: usize) -> Self {
        self.max_boxes = max_boxes;
        self
    }

    #[must_use]
    pub const fn with_max_depth(mut self, max_depth: u32) -> Self {
        self.max_depth = max_depth;
        self
    }
}

/// Enclosures of the cycle minimum and cycle maximum, respectively.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConcentrationExtrema {
    pub trough: RealBall,
    pub peak: RealBall,
}

/// A counterexample at exact rational parameter values in the input box.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WindowWitness {
    pub point: RationalDosePoint,
    pub extrema: ConcentrationExtrema,
    pub violation: WindowViolation,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WindowViolation {
    TroughBelowMinimum,
    PeakAboveMaximum,
}

/// Result of a universal check, not an optimization or a clinical recommendation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WindowOutcome {
    /// Both closed inequalities hold throughout the input box and every cycle.
    Certified(Box<ConcentrationExtrema>),
    /// One strict violation refutes the universal claim.
    Violated(Box<WindowWitness>),
    /// Neither a proof nor a counterexample was established.
    Inconclusive(WindowInconclusive),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WindowInconclusive {
    BoxLimit,
    DepthLimit,
    UnresolvedPoint,
    Arithmetic(BallError),
}

#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum WindowError {
    #[error(
        "concentration window must satisfy 0 <= minimum <= maximum with supported rational bounds"
    )]
    InvalidWindow,
    #[error("the parameter box must have {0} throughout")]
    InvalidParameterBox(&'static str),
}

/// Checks `minimum <= C(t) <= maximum` at steady state for every point of `parameters`.
/// Bolus cycles include the post-dose peak and the left-limit pre-dose trough.
/// Interval precision comes from the input balls; increase it on rounding-limited results.
///
/// # Errors
/// Rejects boxes that include inadmissible parameter values.
pub fn certify_therapeutic_window(
    parameters: &DoseParameterBox,
    window: &TherapeuticWindow,
    limits: WindowLimits,
) -> Result<WindowOutcome, WindowError> {
    let parameters = parameters.try_map(normalize_ball)?;
    parameters.validate()?;
    Ok(search_window(&parameters, window, limits))
}

fn search_window(
    parameters: &DoseParameterBox,
    window: &TherapeuticWindow,
    limits: WindowLimits,
) -> WindowOutcome {
    let widths = parameters
        .coordinates()
        .map(|value| value.map(RealBall::width));
    let mut pending = VecDeque::from([(parameters.clone(), 0)]);
    let mut certified: Option<ConcentrationExtrema> = None;
    let mut unresolved = None;
    for _ in 0..limits.max_boxes {
        let Some((cell, depth)) = pending.pop_front() else {
            break;
        };
        let extrema = kinetics::extrema(&cell);
        if let Ok(bounds) = &extrema
            && bounds.trough.lower() >= window.minimum
            && bounds.peak.upper() <= window.maximum
        {
            certified = Some(match certified {
                Some(previous) => previous.hull(bounds),
                None => bounds.clone(),
            });
            continue;
        }

        let split_axis = cell.split_axis(&widths);
        let point_extrema = if split_axis.is_some() {
            kinetics::extrema(&cell.midpoint_cell())
        } else {
            extrema
        };
        if let Ok(bounds) = &point_extrema
            && let Some(violation) = bounds.violation(window)
        {
            return WindowOutcome::Violated(Box::new(WindowWitness {
                point: cell.map(|ball| ball.midpoint().clone()),
                extrema: bounds.clone(),
                violation,
            }));
        }

        if let Some(axis) = split_axis
            && depth < limits.max_depth
        {
            pending.extend(cell.bisect(axis).map(|child| (child, depth + 1)));
        } else {
            unresolved.get_or_insert_with(|| match point_extrema {
                Err(error) => WindowInconclusive::Arithmetic(error),
                Ok(_) if split_axis.is_some() => WindowInconclusive::DepthLimit,
                Ok(_) => WindowInconclusive::UnresolvedPoint,
            });
        }
    }
    if !pending.is_empty() {
        return WindowOutcome::Inconclusive(WindowInconclusive::BoxLimit);
    }
    if let Some(reason) = unresolved {
        return WindowOutcome::Inconclusive(reason);
    }
    WindowOutcome::Certified(Box::new(
        certified.expect("a nonempty partition was certified"),
    ))
}

impl ConcentrationExtrema {
    fn hull(self, other: &Self) -> Self {
        Self {
            trough: self.trough.hull(&other.trough),
            peak: self.peak.hull(&other.peak),
        }
    }

    fn violation(&self, window: &TherapeuticWindow) -> Option<WindowViolation> {
        if self.trough.upper() < window.minimum {
            Some(WindowViolation::TroughBelowMinimum)
        } else if self.peak.lower() > window.maximum {
            Some(WindowViolation::PeakAboveMaximum)
        } else {
            None
        }
    }
}

impl DoseParameterBox {
    fn validate(&self) -> Result<(), WindowError> {
        let invalid = WindowError::InvalidParameterBox;
        if self.amount.lower().is_negative() {
            return Err(invalid("nonnegative dose amount"));
        }
        for (ball, condition) in [
            (&self.volume, "positive volume"),
            (&self.elimination_rate, "positive elimination rate"),
            (&self.interval, "positive dosing interval"),
        ] {
            if !ball.is_strictly_positive() {
                return Err(invalid(condition));
            }
        }
        match &self.route {
            DosingRoute::IvInfusion { duration }
                if !duration.is_strictly_positive() || duration.upper() > self.interval.lower() =>
            {
                Err(invalid("0 < infusion duration <= dosing interval"))
            }
            DosingRoute::Oral {
                absorption_rate,
                bioavailability,
            } => {
                if !absorption_rate.is_strictly_positive() {
                    return Err(invalid("positive absorption rate"));
                }
                if bioavailability.lower().is_negative()
                    || bioavailability.upper() > BigRational::one()
                {
                    return Err(invalid("bioavailability in [0, 1]"));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn midpoint_cell(&self) -> Self {
        self.map(|ball| RealBall::from_rational(ball.midpoint(), ball.precision()))
    }

    fn split_axis(&self, widths: &[Option<BigRational>; 6]) -> Option<usize> {
        // Normalize to the original axis widths so units cannot starve a narrow axis.
        self.coordinates()
            .into_iter()
            .zip(widths)
            .enumerate()
            .filter_map(|(axis, (value, original))| {
                let width = value?.width();
                let original = original.as_ref()?;
                (!width.is_zero()).then(|| (width / original, axis))
            })
            .max()
            .map(|(_, axis)| axis)
    }

    fn bisect(&self, axis: usize) -> [Self; 2] {
        let value = self.coordinates()[axis].expect("split axis is present");
        let midpoint = value.midpoint().clone();
        [(value.lower(), midpoint.clone()), (midpoint, value.upper())].map(|(lower, upper)| {
            let mut child = self.clone();
            *child.coordinate_mut(axis) = RealBall::from_bounds(lower, upper, value.precision())
                .expect("bisection preserves endpoint order");
            child
        })
    }

    fn coordinates(&self) -> [Option<&RealBall>; 6] {
        let (first, second) = match &self.route {
            DosingRoute::IvBolus => (None, None),
            DosingRoute::IvInfusion { duration } => (Some(duration), None),
            DosingRoute::Oral {
                absorption_rate,
                bioavailability,
            } => (Some(absorption_rate), Some(bioavailability)),
        };
        [
            Some(&self.amount),
            Some(&self.volume),
            Some(&self.elimination_rate),
            Some(&self.interval),
            first,
            second,
        ]
    }

    fn coordinate_mut(&mut self, axis: usize) -> &mut RealBall {
        match (axis, &mut self.route) {
            (0, _) => &mut self.amount,
            (1, _) => &mut self.volume,
            (2, _) => &mut self.elimination_rate,
            (3, _) => &mut self.interval,
            (4, DosingRoute::IvInfusion { duration }) => duration,
            (
                4,
                DosingRoute::Oral {
                    absorption_rate, ..
                },
            ) => absorption_rate,
            (
                5,
                DosingRoute::Oral {
                    bioavailability, ..
                },
            ) => bioavailability,
            _ => unreachable!("split axis is present"),
        }
    }
}

fn normalize_ball(ball: &RealBall) -> Result<RealBall, WindowError> {
    let invalid =
        WindowError::InvalidParameterBox("valid rational centers and radii within the bit limit");
    let midpoint = normalized_rational(ball.midpoint()).ok_or_else(|| invalid.clone())?;
    let radius = normalized_rational(ball.radius()).ok_or_else(|| invalid.clone())?;
    RealBall::from_midpoint_radius(midpoint, radius, ball.precision()).map_err(|_| invalid)
}

impl<T> DosingRegimen<T> {
    fn map<U>(&self, mut convert: impl FnMut(&T) -> U) -> DosingRegimen<U> {
        match self.try_map(|value| Ok::<_, std::convert::Infallible>(convert(value))) {
            Ok(value) => value,
            Err(impossible) => match impossible {},
        }
    }

    fn try_map<U, E>(
        &self,
        mut convert: impl FnMut(&T) -> Result<U, E>,
    ) -> Result<DosingRegimen<U>, E> {
        Ok(DosingRegimen {
            amount: convert(&self.amount)?,
            volume: convert(&self.volume)?,
            elimination_rate: convert(&self.elimination_rate)?,
            interval: convert(&self.interval)?,
            route: match &self.route {
                DosingRoute::IvBolus => DosingRoute::IvBolus,
                DosingRoute::IvInfusion { duration } => DosingRoute::IvInfusion {
                    duration: convert(duration)?,
                },
                DosingRoute::Oral {
                    absorption_rate,
                    bioavailability,
                } => DosingRoute::Oral {
                    absorption_rate: convert(absorption_rate)?,
                    bioavailability: convert(bioavailability)?,
                },
            },
        })
    }
}

#[cfg(test)]
mod tests;
