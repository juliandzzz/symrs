//! Certified concentration windows for repeated one-compartment regimens.

mod kinetics;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::ball::subdivision::{Branch, Outcome, SubdivisionLimits, subdivide};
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
#[derive(Clone, Copy, Debug, Default)]
pub struct WindowLimits(SubdivisionLimits);

impl WindowLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self(SubdivisionLimits::unbounded())
    }

    #[must_use]
    pub const fn with_max_boxes(mut self, max_boxes: usize) -> Self {
        self.0 = self.0.with_max_boxes(max_boxes);
        self
    }

    #[must_use]
    pub const fn with_max_depth(mut self, max_depth: u32) -> Self {
        self.0 = self.0.with_max_depth(max_depth as usize);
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
    // Mapping the regimen in both directions keeps the selected route and axis order identical.
    let mut domain = Vec::new();
    let indices = parameters.map(|x| {
        domain.push(x.clone());
        domain.len() - 1
    });
    let regimen = |cell: &[RealBall]| indices.map(|&axis| cell[axis].clone());
    let mut certified: Option<ConcentrationExtrema> = None;
    let search = subdivide(domain, limits.0, |cell| {
        let parameters = regimen(cell);
        let extrema = kinetics::extrema(&parameters);
        if let Ok(bounds) = &extrema
            && bounds.trough.lower() >= window.minimum
            && bounds.peak.upper() <= window.maximum
        {
            certified = Some(match certified.take() {
                Some(previous) => previous.hull(bounds),
                None => bounds.clone(),
            });
            return Ok(Branch::Accept);
        }
        let point = if cell.iter().all(|x| x.radius().is_zero()) {
            extrema
        } else {
            kinetics::extrema(&parameters.midpoint_cell())
        };
        if let Ok(bounds) = point
            && let Some(violation) = bounds.violation(window)
        {
            return Ok(Branch::Witness(Box::new(WindowWitness {
                point: parameters.map(|ball| ball.midpoint().clone()),
                extrema: bounds,
                violation,
            })));
        }
        Ok(Branch::Split)
    });
    let reason = match search {
        Ok(Outcome::Covered { .. }) => {
            return WindowOutcome::Certified(Box::new(
                certified.expect("nonempty parameter partition"),
            ));
        }
        Ok(Outcome::Witness(witness)) => return WindowOutcome::Violated(witness),
        Ok(Outcome::BoxLimit) => WindowInconclusive::BoxLimit,
        Ok(Outcome::Unresolved(cell)) => match kinetics::extrema(&regimen(&cell).midpoint_cell()) {
            Err(error) => WindowInconclusive::Arithmetic(error),
            Ok(_) if cell.iter().all(|x| x.radius().is_zero()) => {
                WindowInconclusive::UnresolvedPoint
            }
            Ok(_) => WindowInconclusive::DepthLimit,
        },
        Err(error) => WindowInconclusive::Arithmetic(error),
    };
    WindowOutcome::Inconclusive(reason)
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
