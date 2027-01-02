use num_rational::BigRational;

use super::elliptic::{biharmonic, helmholtz, laplace};
use super::residual::{
    lorentz_residual, proper_time, radial_laplacian, reduce_classical_residual,
    smooth_radial_laplacian,
};
use super::{
    GreenError, GreenLimits, difference, neg, quotient, sym, validate_assumptions, zero_decision,
};
use crate::math::PredicateDecision::{False, True, Unknown};
use crate::math::analysis::integral_transforms::dirac_delta;
use crate::math::bessel_j;
use crate::math::reasoning::numeric_predicates::is_real_expression;
use crate::{Assumptions, Expr, Predicate, Symbol, cos, differentiate, exp, pi};

/// Constant-coefficient operator acting on the fundamental solution, with right-hand side `+δ`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PdeOperator {
    /// `−Δ`.
    Laplace,
    /// `−Δ − k²`, with the outgoing radiation convention and `k > 0`.
    OutgoingHelmholtz { wave_number: Expr },
    /// `∂t − κΔ`, with diffusivity `κ > 0`.
    Heat { diffusivity: Expr },
    /// `∂t² − c²Δ`, with wave speed `c > 0`.
    Wave { speed: Expr },
    /// `∂t² − c²Δ + m²`, with `c > 0` and `m >= 0`.
    KleinGordon { speed: Expr, mass: Expr },
    /// `Δ²`.
    Biharmonic,
}

/// Formal argument symbols of a radial kernel: `r` represents Euclidean distance.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SpacetimeCoordinates {
    Radial(Symbol),
    RadialTime { radius: Symbol, time: Symbol },
}

/// Closed support of the distribution on Euclidean space or spacetime.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DistributionSupport {
    AllSpace,
    /// `t >= 0` (including its boundary as a closed support).
    FutureTimeHalfSpace,
    /// `ct >= r`.
    ClosedForwardCone {
        speed: Expr,
    },
    /// `ct = r`, `t >= 0`.
    ForwardConeShell {
        speed: Expr,
    },
}

/// Region on which the displayed regular formula represents the distribution classically.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClassicalRegion {
    /// `r > 0`.
    AwayFromOrigin,
    /// `t > 0`, including the spatial origin.
    PositiveTime,
    /// `ct > r`, including the spatial axis at positive times.
    ForwardConeInterior,
}

/// An exact radial distribution, written as a restricted regular part and optional cone shell.
/// Retarded regular parts are extended by zero off their indicated region; they are not
/// multiplied by a step function inside an `Expr`, which would impose branch guards globally.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FundamentalSolution {
    operator: PdeOperator,
    dimension: u32,
    coordinates: SpacetimeCoordinates,
    support: DistributionSupport,
    regular: Option<(ClassicalRegion, Expr)>,
    shell: Option<Expr>,
}

impl FundamentalSolution {
    #[must_use]
    pub fn operator(&self) -> &PdeOperator {
        &self.operator
    }

    #[must_use]
    pub fn dimension(&self) -> u32 {
        self.dimension
    }

    #[must_use]
    pub fn coordinates(&self) -> &SpacetimeCoordinates {
        &self.coordinates
    }

    #[must_use]
    pub fn support(&self) -> &DistributionSupport {
        &self.support
    }

    /// The non-distributional branch, if present; never includes the delta shell.
    #[must_use]
    pub fn regular_part(&self) -> Option<(ClassicalRegion, &Expr)> {
        self.regular
            .as_ref()
            .map(|(region, value)| (*region, value))
    }

    /// A cone distribution with respect to the Cartesian spacetime measure.
    /// At the apex it denotes the joint distribution, not evaluation of `1/r` at zero.
    #[must_use]
    pub fn shell(&self) -> Option<&Expr> {
        self.shell.as_ref()
    }

    /// Computes the actual classical PDE residual on the indicated regular branch.
    /// Returns `None` for a shell-only solution, or the computed expression (possibly
    /// not reduced to zero by the simplifier). No check of a shell, interface, apex,
    /// distributional normalization, or radiation condition is implied.
    ///
    /// # Errors
    /// Returns a typed error for invalid limits or a failed symbolic operation.
    pub fn classical_residual(&self, limits: GreenLimits) -> Result<Option<Expr>, GreenError> {
        limits.validate()?;
        limits.dimension(self.dimension)?;
        let Some((_, body)) = &self.regular else {
            return Ok(None);
        };
        limits.expressions([body])?;
        let (r, t) = self.coordinates.symbols();
        let residual = match &self.operator {
            PdeOperator::Laplace => neg(radial_laplacian(body, r, self.dimension)?),
            PdeOperator::Biharmonic => radial_laplacian(
                &radial_laplacian(body, r, self.dimension)?,
                r,
                self.dimension,
            )?,
            PdeOperator::OutgoingHelmholtz { wave_number } => difference(
                neg(radial_laplacian(body, r, self.dimension)?),
                Expr::mul([Expr::pow(wave_number.clone(), 2)?, body.clone()]),
            ),
            PdeOperator::Heat { diffusivity } => difference(
                differentiate(body, t.expect("checked retarded coordinates"))?,
                Expr::mul([
                    diffusivity.clone(),
                    smooth_radial_laplacian(body, r, self.dimension)?,
                ]),
            ),
            PdeOperator::Wave { speed } | PdeOperator::KleinGordon { speed, .. } => {
                let mass = match &self.operator {
                    PdeOperator::KleinGordon { mass, .. } => Some(mass),
                    _ => None,
                };
                return Ok(Some(lorentz_residual(
                    body,
                    [r, t.expect("checked retarded coordinates")],
                    self.dimension,
                    speed,
                    mass,
                    limits,
                )?));
            }
        };
        Ok(Some(reduce_classical_residual(&residual, r, limits)?))
    }
}

/// Constructs an exact fundamental solution. Laplace supports `d >= 2`, heat and
/// biharmonic `d >= 1`, and outgoing Helmholtz, wave and Klein–Gordon `1 <= d <= 3`
/// subject to resource limits. Evolution kernels are retarded.
///
/// # Errors
/// Returns a typed error for mismatched coordinates, unsupported dimensions, parameter
/// sign restrictions that are false or unproved, or failed exact operations.
pub fn fundamental_solution(
    operator: PdeOperator,
    dimension: u32,
    coordinates: SpacetimeCoordinates,
    assumptions: &Assumptions,
    limits: GreenLimits,
) -> Result<FundamentalSolution, GreenError> {
    limits.validate()?;
    validate_dimension(&operator, dimension)?;
    limits.dimension(dimension)?;
    let (radial, time) = coordinates.symbols();
    let t = match (&operator, time) {
        (
            PdeOperator::Heat { .. } | PdeOperator::Wave { .. } | PdeOperator::KleinGordon { .. },
            Some(t),
        ) if t != radial => Some(t),
        (
            PdeOperator::Laplace | PdeOperator::Biharmonic | PdeOperator::OutgoingHelmholtz { .. },
            None,
        ) => None,
        _ => return Err(GreenError::InvalidCoordinates),
    };
    let coordinate_symbols: Vec<_> = std::iter::once(radial).chain(t).collect();
    validate_assumptions(assumptions, &coordinate_symbols, limits)?;
    let parameters = operator.parameters();
    limits.expressions(parameters.iter().flatten().map(|p| p.value))?;
    for parameter in parameters.into_iter().flatten() {
        parameter.validate(&coordinate_symbols, assumptions)?;
    }
    let r = sym(radial);
    let (support, regular, shell) = match &operator {
        PdeOperator::Laplace => elliptic(laplace(dimension, r)?),
        PdeOperator::Biharmonic => elliptic(biharmonic(dimension, r)?),
        PdeOperator::OutgoingHelmholtz { wave_number } => {
            elliptic(helmholtz(dimension, r, wave_number)?)
        }
        PdeOperator::Heat { diffusivity } => (
            DistributionSupport::FutureTimeHalfSpace,
            Some((
                ClassicalRegion::PositiveTime,
                heat(
                    dimension,
                    r,
                    sym(t.expect("checked retarded coordinates")),
                    diffusivity,
                )?,
            )),
            None,
        ),
        PdeOperator::Wave { speed } | PdeOperator::KleinGordon { speed, .. } => {
            let mass = match &operator {
                PdeOperator::KleinGordon { mass, .. } => match zero_decision(mass, assumptions) {
                    True => None,
                    False => Some(mass),
                    Unknown if dimension != 3 => Some(mass),
                    Unknown => {
                        return Err(GreenError::Undecidable(
                            "mass is zero or nonzero (determines support in d = 3)",
                        ));
                    }
                },
                _ => None,
            };
            hyperbolic(
                dimension,
                r,
                sym(t.expect("checked retarded coordinates")),
                speed,
                mass,
            )?
        }
    };
    limits.expressions(regular.iter().map(|(_, body)| body).chain(shell.iter()))?;
    Ok(FundamentalSolution {
        operator,
        dimension,
        coordinates,
        support,
        regular,
        shell,
    })
}

impl SpacetimeCoordinates {
    fn symbols(&self) -> (&Symbol, Option<&Symbol>) {
        match self {
            Self::Radial(r) => (r, None),
            Self::RadialTime { radius, time } => (radius, Some(time)),
        }
    }
}

impl PdeOperator {
    pub(super) fn parameter_expressions(&self) -> impl Iterator<Item = &Expr> {
        self.parameters().into_iter().flatten().map(|p| p.value)
    }

    fn parameters(&self) -> [Option<Parameter<'_>>; 2] {
        let positive = |name, value| {
            Some(Parameter {
                name,
                value,
                admits_zero: false,
            })
        };
        match self {
            Self::Laplace | Self::Biharmonic => [None, None],
            Self::OutgoingHelmholtz { wave_number } => {
                [positive("positive wave number", wave_number), None]
            }
            Self::Heat { diffusivity } => [positive("positive diffusivity", diffusivity), None],
            Self::Wave { speed } => [positive("positive wave speed", speed), None],
            Self::KleinGordon { speed, mass } => [
                positive("positive wave speed", speed),
                Some(Parameter {
                    name: "nonnegative mass",
                    value: mass,
                    admits_zero: true,
                }),
            ],
        }
    }
}

struct Parameter<'a> {
    name: &'static str,
    value: &'a Expr,
    admits_zero: bool,
}

impl Parameter<'_> {
    fn validate(
        &self,
        coordinates: &[&Symbol],
        assumptions: &Assumptions,
    ) -> Result<(), GreenError> {
        if coordinates
            .iter()
            .any(|coord| self.value.contains_symbol(coord))
            || !is_real_expression(self.value)
        {
            return Err(GreenError::InvalidParameter(self.name));
        }
        let predicate = if self.admits_zero {
            Predicate::nonnegative(self.value.clone())
        } else {
            Predicate::positive(self.value.clone())
        };
        match assumptions.decide(&predicate) {
            True => Ok(()),
            False => Err(GreenError::InvalidParameter(self.name)),
            Unknown => Err(GreenError::Undecidable(self.name)),
        }
    }
}

fn validate_dimension(operator: &PdeOperator, dimension: u32) -> Result<(), GreenError> {
    let allowed = match operator {
        PdeOperator::Laplace => dimension >= 2,
        PdeOperator::Heat { .. } | PdeOperator::Biharmonic => dimension >= 1,
        _ => (1..=3).contains(&dimension),
    };
    if !allowed {
        return Err(GreenError::InvalidDimension(dimension));
    }
    Ok(())
}

type KernelParts = (
    DistributionSupport,
    Option<(ClassicalRegion, Expr)>,
    Option<Expr>,
);

fn elliptic(body: Expr) -> KernelParts {
    (
        DistributionSupport::AllSpace,
        Some((ClassicalRegion::AwayFromOrigin, body)),
        None,
    )
}

fn heat(dimension: u32, r: Expr, t: Expr, diffusivity: &Expr) -> Result<Expr, GreenError> {
    let scale = Expr::mul([Expr::integer(4), diffusivity.clone(), t]);
    Ok(Expr::mul([
        Expr::pow_rational(
            Expr::mul([pi(), scale.clone()]),
            BigRational::new((-i64::from(dimension)).into(), 2.into()),
        )?,
        exp(quotient(neg(Expr::pow(r, 2)?), scale)?),
    ]))
}

fn hyperbolic(
    d: u32,
    r: Expr,
    t: Expr,
    c: &Expr,
    mass: Option<&Expr>,
) -> Result<KernelParts, GreenError> {
    let c_squared = Expr::pow(c.clone(), 2)?;
    let shell = if d == 3 {
        let lag = difference(t.clone(), quotient(r.clone(), c.clone())?);
        Some(quotient(
            dirac_delta(lag),
            Expr::mul([Expr::integer(4), pi(), c_squared.clone(), r.clone()]),
        )?)
    } else {
        None
    };
    let speed = c.clone();
    if d == 3 && mass.is_none() {
        return Ok((DistributionSupport::ForwardConeShell { speed }, None, shell));
    }
    let tau = proper_time(r, t, c_squared.clone())?;
    let argument = |m: &Expr| Expr::mul([m.clone(), tau.clone()]);
    let body = match (d, mass) {
        (1, mass) => {
            let numerator = match mass {
                Some(m) => bessel_j(0, argument(m))?,
                None => Expr::integer(1),
            };
            quotient(numerator, Expr::mul([Expr::integer(2), c.clone()]))?
        }
        (2, mass) => quotient(
            mass.map_or_else(|| Expr::integer(1), |m| cos(argument(m))),
            Expr::mul([Expr::integer(2), pi(), c_squared, tau]),
        )?,
        (3, Some(m)) => quotient(
            neg(Expr::mul([m.clone(), bessel_j(1, argument(m))?])),
            Expr::mul([Expr::integer(4), pi(), Expr::pow(c.clone(), 3)?, tau]),
        )?,
        _ => unreachable!("checked hyperbolic dimension and kernel kind"),
    };
    Ok((
        DistributionSupport::ClosedForwardCone { speed },
        Some((ClassicalRegion::ForwardConeInterior, body)),
        shell,
    ))
}
