//! Characteristic vector fields and exact local solutions of quasilinear PDEs.

#![allow(clippy::mutable_key_type)] // Expr substitution keys have only a derived hash cache.

use std::collections::{BTreeSet, HashMap};

use crate::{DomainCondition, Expr, Symbol, differentiate, substitute};

use super::analysis::{PdeAnalysisError, bounded, neg, normal_form, zero};
use super::transport::FirstOrderPde;

/// Characteristic ODE `(dx/ds, dt/ds, du/ds) = (b, a, c)` for `a*u_t + b*u_x = c`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CharacteristicSystem {
    coordinates: [Symbol; 3],
    velocity: [Expr; 3],
}

/// Certified first integrals, giving the starting position and value at `t = 0`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CharacteristicCurves {
    initial_position: Expr,
    initial_value: Expr,
}

/// A graph solution or a local implicit graph, certified by exact differentiation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CharacteristicSolution {
    /// An explicit value for `u(x,t)`.
    Explicit(Expr),
    /// The relation `equation = 0` defines a smooth local graph where the
    /// attached `NonZero` condition on its `u` derivative holds.
    Implicit(Expr),
}

impl CharacteristicSystem {
    /// Constructs the characteristic system. Coordinates and velocities are
    /// ordered `(x,t,u)`; coefficients may depend on all three coordinates.
    pub fn new(coordinates: [Symbol; 3], velocity: [Expr; 3]) -> Result<Self, PdeAnalysisError> {
        if coordinates.iter().collect::<BTreeSet<_>>().len() != coordinates.len() {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        bounded(&velocity.each_ref())?;
        Ok(Self {
            coordinates,
            velocity,
        })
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
        self.coordinates.iter().zip(&self.velocity)
    }

    /// Returns the characteristic derivative of an expression. A zero value
    /// certifies a first integral on the domains of the system and expression.
    pub fn invariant_residual(&self, invariant: &Expr) -> Result<Expr, PdeAnalysisError> {
        bounded(&[invariant])?;
        let terms = self
            .equations()
            .map(|(coordinate, speed)| {
                Ok(Expr::mul([
                    speed.clone(),
                    differentiate(invariant, coordinate)?,
                ]))
            })
            .collect::<Result<Vec<_>, PdeAnalysisError>>()?;
        normal_form(Expr::add(terms))
    }

    /// Finds exact invariants for constant-speed transport, linear damping, and
    /// inviscid Burgers (including a constant scaling of `u*u_x`).
    pub fn curves(&self) -> Result<CharacteristicCurves, PdeAnalysisError> {
        let [b, a, c] = &self.velocity;
        let a = normal_form(a.clone())?;
        if zero(&a) {
            return Err(PdeAnalysisError::Unsupported(
                "initial time is characteristic",
            ));
        }
        let [x, t, u] = self
            .coordinates
            .each_ref()
            .map(|symbol| Expr::symbol(symbol.name()));
        let inverse_a = Expr::pow(a, -1)?;
        let speed = normal_form(Expr::mul([b.clone(), inverse_a.clone()]))?;
        let source = normal_form(Expr::mul([c.clone(), inverse_a]))?;
        let rate = linear_rate(&source, &self.coordinates, &u)?;
        let constant_speed = is_parameter(&speed, &self.coordinates);
        if !constant_speed {
            if !zero(&rate) {
                return Err(PdeAnalysisError::Unsupported(
                    "constant transport, linear damping, or inviscid Burgers required",
                ));
            }
            linear_rate(&speed, &self.coordinates, &u)?;
        }
        let initial_position = Expr::add([x, neg(Expr::mul([speed, t.clone()]))]);
        let initial_value = Expr::mul([u, exponential(neg(Expr::mul([rate, t])))]);
        for invariant in [&initial_position, &initial_value] {
            if !zero(&self.invariant_residual(invariant)?) {
                return Err(PdeAnalysisError::VerificationFailed(
                    "characteristic invariant",
                ));
            }
        }
        Ok(CharacteristicCurves {
            initial_position,
            initial_value,
        })
    }

    /// Solves from a profile `u(x,0) = profile(x)`. In the Burgers case
    /// the implicit graph is valid locally before characteristics intersect.
    pub fn solve(&self, profile: &Expr) -> Result<CharacteristicSolution, PdeAnalysisError> {
        bounded(&[profile])?;
        let [x, t, u] = &self.coordinates;
        if profile
            .free_symbols_iter()
            .any(|symbol| symbol == t || symbol == u)
        {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        let curves = self.curves()?;
        let shifted = substitute(
            profile,
            &HashMap::from([(Expr::symbol(x.name()), curves.initial_position.clone())]),
        )?;
        let ratio = differentiate(&curves.initial_value, u)?;
        let time_zero = HashMap::from([(Expr::symbol(t.name()), Expr::integer(0))]);
        let initial_difference =
            Expr::add([substitute(&shifted, &time_zero)?, neg(profile.clone())]);
        require_zero(
            normalize_exponential_at_zero(initial_difference)?,
            "initial profile",
        )?;
        let initial_ratio = normalize_exponential_at_zero(substitute(&ratio, &time_zero)?)?;
        require_zero(
            Expr::add([initial_ratio, Expr::integer(-1)]),
            "initial value invariant",
        )?;

        if shifted.contains_symbol(u) {
            let relation = Expr::add([curves.initial_value, neg(shifted)]);
            if !zero(&self.invariant_residual(&relation)?) {
                return Err(PdeAnalysisError::VerificationFailed(
                    "implicit characteristic graph",
                ));
            }
            let transverse = normal_form(differentiate(&relation, u)?)?;
            if zero(&transverse) {
                return Err(PdeAnalysisError::VerificationFailed(
                    "implicit graph is not transverse",
                ));
            }
            Ok(CharacteristicSolution::Implicit(
                relation.with_domain_condition(DomainCondition::NonZero(transverse)),
            ))
        } else {
            let scale = reciprocal_exponential(ratio)?;
            let candidate = Expr::mul([shifted, scale]);
            if !zero(&self.explicit_residual(&candidate)?) {
                return Err(PdeAnalysisError::VerificationFailed(
                    "explicit characteristic graph",
                ));
            }
            Ok(CharacteristicSolution::Explicit(candidate))
        }
    }

    /// Substitutes an explicit graph into the quasilinear PDE.
    pub fn explicit_residual(&self, candidate: &Expr) -> Result<Expr, PdeAnalysisError> {
        bounded(&[candidate])?;
        let [x, t, u] = &self.coordinates;
        if candidate.contains_symbol(u) {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        let replacement = HashMap::from([(Expr::symbol(u.name()), candidate.clone())]);
        let [b, a, c] = &self.velocity;
        normal_form(Expr::add([
            Expr::mul([substitute(b, &replacement)?, differentiate(candidate, x)?]),
            Expr::mul([substitute(a, &replacement)?, differentiate(candidate, t)?]),
            neg(substitute(c, &replacement)?),
        ]))
    }
}

impl CharacteristicCurves {
    /// The invariant equal to `x` on the initial line.
    pub fn initial_position(&self) -> &Expr {
        &self.initial_position
    }

    /// The invariant equal to `u` on the initial line.
    pub fn initial_value(&self) -> &Expr {
        &self.initial_value
    }
}

fn is_parameter(expression: &Expr, coordinates: &[Symbol; 3]) -> bool {
    expression
        .free_symbols_iter()
        .all(|symbol| !coordinates.contains(symbol))
}

fn linear_rate(
    expression: &Expr,
    coordinates: &[Symbol; 3],
    u: &Expr,
) -> Result<Expr, PdeAnalysisError> {
    let rate = normal_form(differentiate(expression, &coordinates[2])?)?;
    let constant = normal_form(Expr::add([
        expression.clone(),
        neg(Expr::mul([rate.clone(), u.clone()])),
    ]))?;
    if !zero(&constant) || !is_parameter(&rate, coordinates) {
        return Err(PdeAnalysisError::Unsupported(
            "coefficient is not a constant multiple of u",
        ));
    }
    Ok(rate)
}

fn exponential(argument: Expr) -> Expr {
    if zero(&argument) {
        Expr::integer(1).with_conditions(argument.domain_conditions().iter().cloned())
    } else {
        Expr::apply("exp", [argument])
    }
}

fn reciprocal_exponential(ratio: Expr) -> Result<Expr, PdeAnalysisError> {
    match ratio.view() {
        crate::ExprView::Function {
            function,
            args: [argument],
        } if function.name() == "exp" => Ok(exponential(neg(argument.clone()))
            .with_conditions(ratio.domain_conditions().iter().cloned())),
        _ => Ok(Expr::pow(ratio, -1)?),
    }
}

fn normalize_exponential_at_zero(expression: Expr) -> Result<Expr, PdeAnalysisError> {
    let mut replacements = HashMap::new();
    expression.visit_unique(|node| {
        if let crate::ExprView::Function {
            function,
            args: [argument],
        } = node.view()
            && function.name() == "exp"
            && zero(argument)
        {
            replacements.insert(node.clone(), exponential(argument.clone()));
        }
    });
    Ok(substitute(&expression, &replacements)?)
}

fn require_zero(expression: Expr, label: &'static str) -> Result<(), PdeAnalysisError> {
    if !zero(&normal_form(expression)?) {
        return Err(PdeAnalysisError::VerificationFailed(label));
    }
    Ok(())
}
