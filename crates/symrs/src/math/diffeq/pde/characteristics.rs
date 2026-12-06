//! Characteristic vector fields and exact local solutions of quasilinear PDEs.

#![allow(clippy::mutable_key_type)] // Expr substitution keys have only a derived hash cache.

use std::collections::{BTreeSet, HashMap};

use crate::{DomainCondition, Expr, Symbol, differentiate, substitute};

use super::analysis::{PdeAnalysisError, bounded, elementary_normal_form, neg, normal_form, zero};
use super::transport::{FirstOrderPde, PdeSolution};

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
    let residual = Expr::integer(0).with_conditions(expression.domain_conditions().iter().cloned());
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

    /// Finds exact invariants for constant drift with homogeneous linear reaction,
    /// spatially linear homogeneous drift, affine forcing along straight
    /// characteristics, or homogeneous inviscid Burgers transport.
    pub fn curves(&self) -> Result<CharacteristicCurves, PdeAnalysisError> {
        let [b, a, c] = &self.velocity;
        let a = normal_form(a.clone())?;
        if zero(&a) || !is_parameter(&a, &self.coordinates) {
            return Err(PdeAnalysisError::Unsupported(
                "characteristics require a nonzero constant time coefficient",
            ));
        }
        let [x, t, u] = self
            .coordinates
            .each_ref()
            .map(|symbol| Expr::symbol(symbol.name()));
        let inverse_a = Expr::pow(a, -1)?;
        let speed = normal_form(Expr::mul([b.clone(), inverse_a.clone()]))?;
        let source = normal_form(Expr::mul([c.clone(), inverse_a]))?;
        let (rate, forcing) = constant_slope(&source, &self.coordinates[2], &self.coordinates)?;
        let straight = is_parameter(&speed, &self.coordinates);
        let initial_position = if straight {
            Expr::add([x.clone(), neg(Expr::mul([speed.clone(), t.clone()]))])
        } else {
            let (slope, shift) = constant_slope(&speed, &self.coordinates[0], &self.coordinates)?;
            if zero(&shift) {
                Expr::mul([x.clone(), exponential(neg(Expr::mul([slope, t.clone()])))])
            } else if zero(&forcing) && zero(&rate) {
                let (_, remainder) =
                    constant_slope(&speed, &self.coordinates[2], &self.coordinates)?;
                if !zero(&remainder) {
                    return Err(PdeAnalysisError::Unsupported(
                        "Burgers speed must be proportional to u",
                    ));
                }
                Expr::add([x.clone(), neg(Expr::mul([speed.clone(), t.clone()]))])
            } else {
                return Err(PdeAnalysisError::Unsupported(
                    "unsupported characteristic drift",
                ));
            }
        };
        let initial_value = if zero(&forcing) {
            Expr::mul([u, exponential(neg(Expr::mul([rate, t.clone()])))])
        } else if straight && zero(&rate) {
            let (dx, rest) = constant_slope(&forcing, &self.coordinates[0], &self.coordinates)?;
            let (dt, offset) = constant_slope(&rest, &self.coordinates[1], &self.coordinates)?;
            if !is_parameter(&offset, &self.coordinates) {
                return Err(PdeAnalysisError::Unsupported(
                    "forcing must be affine in space and time",
                ));
            }
            let half_t_squared = Expr::mul([Expr::rational(1, 2)?, Expr::pow(t.clone(), 2)?]);
            let integral = Expr::add([
                Expr::mul([t, Expr::add([Expr::mul([dx.clone(), x]), offset])]),
                Expr::mul([half_t_squared, Expr::add([dt, neg(Expr::mul([dx, speed]))])]),
            ]);
            Expr::add([u, neg(integral)])
        } else {
            return Err(PdeAnalysisError::Unsupported(
                "forcing requires constant drift and no reaction",
            ));
        };
        let certify = |invariant: Expr| {
            let residual = require_zero(
                self.invariant_residual(&invariant)?,
                "characteristic invariant",
            )?;
            Ok::<_, PdeAnalysisError>(
                invariant.with_conditions(residual.domain_conditions().iter().cloned()),
            )
        };
        Ok(CharacteristicCurves {
            initial_position: certify(initial_position)?,
            initial_value: certify(initial_value)?,
        })
    }

    /// Solves from a differentiable profile `u(x,0) = profile(x)`. In the
    /// Burgers case a non-affine relation is valid locally on its transverse branch.
    pub fn solve(&self, profile: &Expr) -> Result<CharacteristicSolution, PdeAnalysisError> {
        bounded(&[profile])?;
        let [_, t, u] = &self.coordinates;
        if profile.contains_symbol(t) || profile.contains_symbol(u) {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        let [x_expr, t_expr, u_expr] = self
            .coordinates
            .each_ref()
            .map(|symbol| Expr::symbol(symbol.name()));
        let curves = self.curves()?;
        let at_zero = HashMap::from([(t_expr, Expr::integer(0))]);
        for (invariant, data) in [
            (&curves.initial_position, &x_expr),
            (&curves.initial_value, &u_expr),
        ] {
            require_zero(
                Expr::add([substitute(invariant, &at_zero)?, neg(data.clone())]),
                "characteristic initial data",
            )?;
        }
        let shifted = substitute(profile, &HashMap::from([(x_expr, curves.initial_position)]))?;
        let value_coefficient = differentiate(&curves.initial_value, u)?;
        let relation = Expr::add([curves.initial_value, neg(shifted.clone())]);
        let transverse = if shifted.contains_symbol(u) {
            normal_form(differentiate(&relation, u)?)?
        } else {
            value_coefficient
        };
        if zero(&transverse) {
            return Err(PdeAnalysisError::VerificationFailed(
                "implicit graph is not transverse",
            ));
        }
        if !transverse.contains_symbol(u) {
            let offset = substitute(
                &relation.without_conditions(),
                &HashMap::from([(u_expr.clone(), Expr::integer(0))]),
            )?;
            if shifted.contains_symbol(u) {
                require_zero(
                    Expr::add([
                        relation.clone(),
                        neg(offset.clone()),
                        neg(Expr::mul([transverse.clone(), u_expr.clone()])),
                    ]),
                    "affine characteristic relation",
                )?;
            }
            let candidate = compact_exponential_product(Expr::mul([
                neg(offset),
                reciprocal_exponential(transverse.without_conditions())?,
            ]))?;
            let guards = Expr::integer(0).with_conditions(
                relation
                    .domain_conditions()
                    .iter()
                    .chain(transverse.domain_conditions())
                    .cloned(),
            );
            let guards = substitute(&guards, &HashMap::from([(u_expr, candidate.clone())]))?;
            let candidate = candidate.with_conditions(guards.domain_conditions().iter().cloned());
            bounded(&[&candidate])?;
            // Both first integrals have zero characteristic derivative. The chain
            // rule therefore certifies the graph for any differentiable profile.
            Ok(CharacteristicSolution::Explicit(candidate))
        } else {
            require_zero(
                self.invariant_residual(&relation)?,
                "implicit characteristic graph",
            )?;
            Ok(CharacteristicSolution::Implicit(
                relation.with_domain_condition(DomainCondition::NonZero(transverse)),
            ))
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

fn constant_slope(
    expression: &Expr,
    variable: &Symbol,
    coordinates: &[Symbol; 3],
) -> Result<(Expr, Expr), PdeAnalysisError> {
    let slope = normal_form(differentiate(expression, variable)?)?;
    if !is_parameter(&slope, coordinates) {
        return Err(PdeAnalysisError::Unsupported(
            "coefficient is not affine with constant slope",
        ));
    }
    let offset = normal_form(Expr::add([
        expression.clone(),
        neg(Expr::mul([slope.clone(), Expr::symbol(variable.name())])),
    ]))?;
    Ok((slope, offset))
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

fn compact_exponential_product(value: Expr) -> Result<Expr, PdeAnalysisError> {
    let crate::ExprView::Mul(factors) = value.view() else {
        return Ok(value);
    };
    let (exponentials, others): (Vec<_>, Vec<_>) = factors.iter().cloned().partition(|factor|
        matches!(factor.view(), crate::ExprView::Function { function, args: [_] } if function.name() == "exp"));
    if exponentials.len() < 2 {
        return Ok(value);
    }
    let exponential = elementary_normal_form(Expr::mul(exponentials))?;
    Ok(Expr::mul(others.into_iter().chain([exponential]))
        .with_conditions(value.domain_conditions().iter().cloned()))
}

fn require_zero(expression: Expr, label: &'static str) -> Result<Expr, PdeAnalysisError> {
    let residual = elementary_normal_form(expression)?;
    if !zero(&residual) {
        return Err(PdeAnalysisError::VerificationFailed(label));
    }
    Ok(residual)
}
