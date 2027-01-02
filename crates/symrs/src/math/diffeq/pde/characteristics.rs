//! Two-coordinate initial-value interface to the general characteristic flow.

use crate::{Expr, Symbol};

use super::analysis::{PdeAnalysisError, neg, zero};
pub use super::quasilinear::CharacteristicSolution;
use super::quasilinear::{CharacteristicFoot, QuasilinearPde};
use super::transport::{FirstOrderPde, PdeSolution};

/// Characteristic ODE `(dx/ds, dt/ds, du/ds) = (b, a, c)` for `a*u_t + b*u_x = c`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CharacteristicSystem {
    equation: QuasilinearPde,
    time: Symbol,
}

/// Certified first integrals, giving the starting position and value at `t = 0`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CharacteristicCurves(CharacteristicFoot);

/// Solves an explicit characteristic initial-value problem on the time-zero line.
pub fn solve_transport_initial_value(
    pde: &FirstOrderPde,
    profile: &Expr,
) -> Result<PdeSolution, PdeAnalysisError> {
    let system = CharacteristicSystem::from_first_order(pde)?;
    let CharacteristicSolution::Explicit(expression) = system.solve(profile)? else {
        return Err(PdeAnalysisError::Unsupported(
            "initial data yield an implicit characteristic graph",
        ));
    };
    let residual = system.explicit_residual(&expression)?;
    if !zero(&residual) {
        return Err(PdeAnalysisError::VerificationFailed(
            "explicit transport graph",
        ));
    }
    Ok(PdeSolution::verified_initial_value(
        expression,
        residual,
        profile.clone(),
        None,
    ))
}

impl CharacteristicSystem {
    /// Constructs the characteristic system. Coordinates and velocities are
    /// ordered `(x,t,u)`; coefficients may depend on all three coordinates.
    pub fn new(coordinates: [Symbol; 3], velocity: [Expr; 3]) -> Result<Self, PdeAnalysisError> {
        let [x, time, u] = coordinates;
        let [b, a, c] = velocity;
        let equation = QuasilinearPde::new([x, time.clone()], u, [b, a], c)?;
        Ok(Self { equation, time })
    }

    /// Converts the existing residual convention `b*u_x + a*u_t + remainder = 0`.
    pub fn from_first_order(pde: &FirstOrderPde) -> Result<Self, PdeAnalysisError> {
        let [b, a, remainder] = pde.quasilinear_coefficients();
        Self::new(
            [
                pde.spatial_variable().clone(),
                pde.temporal_variable().clone(),
                pde.dependent_variable().clone(),
            ],
            [b.clone(), a.clone(), neg(remainder.clone())],
        )
    }

    /// Pairs each ODE dependent coordinate with its right-hand side.
    pub fn equations(&self) -> impl Iterator<Item = (&Symbol, &Expr)> {
        self.equation.equations()
    }

    /// Returns the characteristic derivative of an expression. A zero value
    /// certifies a first integral on the domains of the system and expression.
    pub fn invariant_residual(&self, invariant: &Expr) -> Result<Expr, PdeAnalysisError> {
        self.equation.invariant_residual(invariant)
    }

    /// Computes the inverse characteristic flow to `t = 0`.
    pub fn curves(&self) -> Result<CharacteristicCurves, PdeAnalysisError> {
        Ok(CharacteristicCurves(self.equation.curves(&self.time)?))
    }

    /// Solves from a differentiable profile `u(x,0) = profile(x)`.
    pub fn solve(&self, profile: &Expr) -> Result<CharacteristicSolution, PdeAnalysisError> {
        self.equation.solve(&self.time, profile)
    }

    /// Substitutes an explicit graph into the quasilinear PDE.
    pub fn explicit_residual(&self, candidate: &Expr) -> Result<Expr, PdeAnalysisError> {
        self.equation.explicit_residual(candidate)
    }
}

impl CharacteristicCurves {
    /// The invariant equal to `x` on the initial line.
    pub fn initial_position(&self) -> &Expr {
        &self.0.initial_positions()[0]
    }

    /// The invariant equal to `u` on the initial line.
    pub fn initial_value(&self) -> &Expr {
        self.0.initial_value()
    }
}
