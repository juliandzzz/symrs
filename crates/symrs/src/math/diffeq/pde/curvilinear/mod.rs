//! Scalar Laplace–Beltrami operators and product separation on orthogonal charts.
//! Scale factors are smooth, real and nonzero on the chart interior. A signed
//! product is a valid volume density here: its sign cancels in the divergence.

use std::collections::BTreeSet;

use symrs_core::check_cancelled;

use super::analysis::{PdeAnalysisError, neg, normal_form, zero};
use super::separation::{second_derivative, validate_parameter};
use crate::{Expr, Symbol, differentiate};

mod spectrum;
mod sturm_liouville;
pub use spectrum::{Eigenmode, SpectrumBoundary};
pub use sturm_liouville::{ProductSeparation, SturmLiouville};

/// A spatial chart with `ds² = Σ hᵢ² dxᵢ²`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OrthogonalChart {
    variables: Vec<Symbol>,
    scale_factors: Vec<Expr>,
}

/// Scalar equations in the chart. The time coordinate, when present, is external.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ChartPde {
    /// `Δu = 0`.
    Laplace,
    /// `Δu + eigenvalue * u = 0` (the eigenvalue is the squared wave number).
    Helmholtz { eigenvalue: Expr },
    /// `u_tt = speed² Δu`.
    Wave { time: Symbol, speed: Expr },
    /// `u_t = diffusivity Δu`.
    Diffusion { time: Symbol, diffusivity: Expr },
}

impl OrthogonalChart {
    /// Requires one nonzero scale factor for each distinct coordinate.
    pub fn new(variables: Vec<Symbol>, scale_factors: Vec<Expr>) -> Result<Self, PdeAnalysisError> {
        check_cancelled()?;
        if variables.is_empty() || variables.len() != scale_factors.len() {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        let mut seen = BTreeSet::new();
        for (variable, scale) in variables.iter().zip(&scale_factors) {
            check_cancelled()?;
            if !seen.insert(variable) || zero(scale) {
                return Err(PdeAnalysisError::InvalidCoordinates);
            }
        }
        Ok(Self {
            variables,
            scale_factors,
        })
    }

    /// Euclidean coordinates in any positive dimension.
    pub fn cartesian(variables: Vec<Symbol>) -> Result<Self, PdeAnalysisError> {
        let scales = vec![Expr::integer(1); variables.len()];
        Self::new(variables, scales)
    }

    /// Cylindrical coordinates `(r, φ, z)`.
    pub fn cylindrical([r, phi, z]: [Symbol; 3]) -> Result<Self, PdeAnalysisError> {
        let scales = vec![Expr::integer(1), Expr::from(&r), Expr::integer(1)];
        Self::new(vec![r, phi, z], scales)
    }

    /// Spherical coordinates `(r, θ, φ)` with colatitude θ and azimuth φ.
    pub fn spherical([r, theta, phi]: [Symbol; 3]) -> Result<Self, PdeAnalysisError> {
        let azimuth = Expr::mul([Expr::from(&r), Expr::apply("sin", [Expr::from(&theta)])]);
        let scales = vec![Expr::integer(1), Expr::from(&r), azimuth];
        Self::new(vec![r, theta, phi], scales)
    }

    /// Ordered spatial coordinates, also the order of the spatial factors.
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// The diagonal square roots `hᵢ` supplied by the chart.
    pub fn scale_factors(&self) -> &[Expr] {
        &self.scale_factors
    }

    /// `Δu = Σ ∂ᵢ((H/hᵢ²) ∂ᵢu) / H`, `H = ∏ hᵢ`. No separability assumption.
    pub fn laplace_beltrami(&self, field: &Expr) -> Result<Expr, PdeAnalysisError> {
        check_cancelled()?;
        let volume = Expr::mul(self.scale_factors.iter().cloned());
        let mut divergence = Vec::with_capacity(self.variables.len());
        for (x, h) in self.variables.iter().zip(&self.scale_factors) {
            check_cancelled()?;
            let flux = Expr::mul([
                volume.clone(),
                Expr::pow(h.clone(), -2)?,
                differentiate(field, x)?,
            ]);
            divergence.push(differentiate(&flux, x)?);
        }
        reduce(Expr::mul([Expr::add(divergence), Expr::pow(volume, -1)?]))
    }

    /// Evaluates the original PDE on an arbitrary candidate, not just a product.
    pub fn residual(&self, equation: &ChartPde, field: &Expr) -> Result<Expr, PdeAnalysisError> {
        self.validate(equation)?;
        let laplacian = self.laplace_beltrami(field)?;
        reduce(match equation {
            ChartPde::Laplace => return Ok(laplacian),
            ChartPde::Helmholtz { eigenvalue } => {
                Expr::add([laplacian, Expr::mul([eigenvalue.clone(), field.clone()])])
            }
            ChartPde::Wave { time, speed } => Expr::add([
                second_derivative(field, time)?,
                neg(Expr::mul([Expr::pow(speed.clone(), 2)?, laplacian])),
            ]),
            ChartPde::Diffusion { time, diffusivity } => Expr::add([
                differentiate(field, time)?,
                neg(Expr::mul([diffusivity.clone(), laplacian])),
            ]),
        })
    }

    fn validate(&self, equation: &ChartPde) -> Result<(), PdeAnalysisError> {
        let (time, coefficient) = match equation {
            ChartPde::Laplace => return Ok(()),
            ChartPde::Helmholtz { eigenvalue } => {
                return validate_parameter(eigenvalue, &self.variables);
            }
            ChartPde::Wave { time, speed } => (time, speed),
            ChartPde::Diffusion { time, diffusivity } => (time, diffusivity),
        };
        if self.variables.contains(time)
            || coefficient.contains_symbol(time)
            || self.scale_factors.iter().any(|h| h.contains_symbol(time))
        {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        validate_parameter(coefficient, &self.variables)
    }
}

fn reduce(value: Expr) -> Result<Expr, PdeAnalysisError> {
    use crate::math::simplify::field_bridge::{BridgeError, OpaquePolicy, normalize_opaque};
    let value = normal_form(value)?;
    if value.as_rational().is_some() {
        return Ok(value);
    }
    normalize_opaque(&value, OpaquePolicy::SplitFractionalPowers, None).map_err(|error| match error
    {
        BridgeError::Cancelled(e) => e.into(),
        BridgeError::Expression(e) => e.into(),
        BridgeError::Rational(e) => e.into(),
        BridgeError::Limit { .. } => PdeAnalysisError::ResourceLimit,
        BridgeError::OpaqueAtom(_) => {
            PdeAnalysisError::Unsupported("rational reduction of chart residual")
        }
    })
}

#[cfg(test)]
mod tests;
