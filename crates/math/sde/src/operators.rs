//! Itô pushforwards and spatial operators for evolution equations.

use symrs::{DifferentiationError, Expr, ExprView, Symbol, SymbolicExprMatrix};

use super::calculus::{SdeError, check_expression, checked_simplify, partial};

const FIELD_JET: &str = "symrs::systems::sde::partial";

/// An evolution equation with an exact spatial operator and a distinguished time coordinate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SdePde {
    operator: SpatialOperator,
    direction: EvolutionDirection,
}

impl SdePde {
    pub(super) fn forward(operator: SpatialOperator) -> Self {
        Self {
            operator,
            direction: EvolutionDirection::Forward,
        }
    }

    pub(super) fn backward(operator: SpatialOperator, discount: &Expr) -> Result<Self, SdeError> {
        Ok(Self {
            operator: operator.discounted(discount)?,
            direction: EvolutionDirection::Backward,
        })
    }

    /// Returns `(lhs, rhs)` for an unknown field of the state coordinates followed by time.
    /// Partial derivatives are explicit `symrs::systems::sde::partial(expression, variable, ...)`
    /// nodes, with a repeated variable for repeated differentiation.
    pub fn symbolic_equation(&self, field_name: &str) -> Result<(Expr, Expr), SdeError> {
        let (dt, spatial) = self.operator.symbolic_terms(field_name, self.direction)?;
        match self.direction {
            EvolutionDirection::Forward => Ok((dt, spatial)),
            EvolutionDirection::Backward => Ok((
                checked_simplify(Expr::add([dt, spatial]))?,
                Expr::integer(0),
            )),
        }
    }

    /// Evaluates left minus right on an explicit candidate field (for example a stationary density).
    pub fn residual(&self, field: &Expr) -> Result<Expr, SdeError> {
        let dt = self.operator.time_derivative(field)?;
        let spatial = match self.direction {
            EvolutionDirection::Forward => negate_terms(&self.operator.apply_adjoint(field)?),
            EvolutionDirection::Backward => self.operator.apply(field)?,
        };
        checked_simplify(Expr::add([dt, spatial]))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EvolutionDirection {
    Forward,
    Backward,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SpatialOperator {
    time: Symbol,
    states: Vec<Symbol>,
    zeroth: Expr,
    first: Vec<Expr>,
    covariance: SymbolicExprMatrix,
}

impl SpatialOperator {
    pub(super) fn new(
        states: Vec<Symbol>,
        time: Symbol,
        first: Vec<Expr>,
        covariance: SymbolicExprMatrix,
    ) -> Self {
        Self {
            time,
            states,
            zeroth: Expr::integer(0),
            first,
            covariance,
        }
    }

    pub(super) fn material_derivative(
        &self,
        field: &Expr,
        gradient: &[Expr],
    ) -> Result<Expr, SdeError> {
        checked_simplify(Expr::add([
            self.time_derivative(field)?,
            self.apply_with_gradient(field, gradient)?,
        ]))
    }

    fn symbolic_terms(
        &self,
        field_name: &str,
        direction: EvolutionDirection,
    ) -> Result<(Expr, Expr), SdeError> {
        let field = Expr::apply(
            field_name,
            self.states.iter().chain([&self.time]).map(symbol),
        );
        let dt = field_jet(&field, [&self.time]);
        let spatial = match direction {
            EvolutionDirection::Forward => {
                self.adjoint_action(&field, |product, state, derivative| {
                    Ok(field_jet(product, std::iter::once(state).chain(derivative)))
                })?
            }
            EvolutionDirection::Backward => {
                let gradient = self
                    .states
                    .iter()
                    .map(|state| field_jet(&field, [state]))
                    .collect::<Vec<_>>();
                self.action(&field, &gradient, |i, j| {
                    Ok(field_jet(&field, [&self.states[i], &self.states[j]]))
                })?
            }
        };
        Ok((dt, spatial))
    }

    fn time_derivative(&self, field: &Expr) -> Result<Expr, SdeError> {
        field_partial(field, &self.time)
    }

    fn discounted(mut self, rate: &Expr) -> Result<Self, SdeError> {
        check_expression(rate)?;
        self.zeroth = Expr::mul([Expr::integer(-1), rate.clone()]);
        Ok(self)
    }

    fn apply_adjoint(&self, field: &Expr) -> Result<Expr, SdeError> {
        self.adjoint_action(field, |product, state, derivative| {
            let first = field_partial(product, state)?;
            match derivative {
                Some(second) => field_partial(&first, second),
                None => Ok(first),
            }
        })
    }

    fn adjoint_action(
        &self,
        field: &Expr,
        mut derivative: impl FnMut(&Expr, &Symbol, Option<&Symbol>) -> Result<Expr, SdeError>,
    ) -> Result<Expr, SdeError> {
        let mut terms = Vec::new();
        for (coefficient, coordinate) in self.first.iter().zip(&self.states) {
            let flux = Expr::mul([coefficient.clone(), field.clone()]);
            terms.push(negate_terms(&derivative(&flux, coordinate, None)?));
        }
        for (i, j, coefficient) in self.diffusion_terms() {
            let flux = Expr::mul([coefficient, field.clone()]);
            terms.push(derivative(&flux, &self.states[i], Some(&self.states[j]))?);
        }
        self.spatial_sum(terms)
    }

    pub(super) fn apply(&self, field: &Expr) -> Result<Expr, SdeError> {
        self.apply_with_gradient(field, &self.gradient(field)?)
    }

    pub(super) fn gradient(&self, field: &Expr) -> Result<Vec<Expr>, SdeError> {
        self.states
            .iter()
            .map(|state| field_partial(field, state))
            .collect()
    }

    fn apply_with_gradient(&self, field: &Expr, gradient: &[Expr]) -> Result<Expr, SdeError> {
        self.action(field, gradient, |i, j| {
            field_partial(&gradient[i], &self.states[j])
        })
    }

    fn action(
        &self,
        field: &Expr,
        gradient: &[Expr],
        mut second_derivative: impl FnMut(usize, usize) -> Result<Expr, SdeError>,
    ) -> Result<Expr, SdeError> {
        let mut terms = vec![Expr::mul([self.zeroth.clone(), field.clone()])];
        terms.extend(
            self.first
                .iter()
                .zip(gradient)
                .map(|(coefficient, derivative)| {
                    Expr::mul([coefficient.clone(), derivative.clone()])
                }),
        );
        for (i, j, coefficient) in self.diffusion_terms() {
            terms.push(Expr::mul([coefficient, second_derivative(i, j)?]));
        }
        self.spatial_sum(terms)
    }

    fn diffusion_terms(&self) -> impl Iterator<Item = (usize, usize, Expr)> + '_ {
        // Symmetric off-diagonal entries account for both orders of the mixed partial.
        self.covariance
            .iter_stored()
            .filter(|(i, j, _)| i <= j)
            .map(|(i, j, value)| {
                (
                    i,
                    j,
                    if i == j {
                        Expr::mul([half(), value.clone()])
                    } else {
                        value.clone()
                    },
                )
            })
    }

    fn spatial_sum(&self, terms: Vec<Expr>) -> Result<Expr, SdeError> {
        checked_simplify(
            Expr::add(terms).with_conditions(self.covariance.domain_conditions().iter().cloned()),
        )
    }
}

fn half() -> Expr {
    Expr::rational(1, 2).expect("nonzero constant denominator")
}

fn symbol(coordinate: &Symbol) -> Expr {
    Expr::symbol(coordinate.name())
}
fn negate_terms(value: &Expr) -> Expr {
    let terms = match value.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(value),
    };
    Expr::add(
        terms
            .iter()
            .map(|term| Expr::mul([Expr::integer(-1), term.clone()])),
    )
    .with_conditions(value.domain_conditions().iter().cloned())
}

fn field_partial(value: &Expr, coordinate: &Symbol) -> Result<Expr, SdeError> {
    match partial(value, coordinate) {
        Err(SdeError::Differentiation(DifferentiationError::UnsupportedFunction { .. })) => {
            let derivative = field_jet(value, [coordinate]);
            check_expression(&derivative)?;
            Ok(derivative)
        }
        result => result,
    }
}

fn field_jet<'a>(
    field: &Expr,
    derivative_coordinates: impl IntoIterator<Item = &'a Symbol>,
) -> Expr {
    if field.as_rational().is_some() {
        return Expr::integer(0).with_conditions(field.domain_conditions().iter().cloned());
    }
    let args = match field.view() {
        ExprView::Function { function, args } if function.name() == FIELD_JET => args,
        _ => std::slice::from_ref(field),
    };
    Expr::apply(
        FIELD_JET,
        args.iter()
            .cloned()
            .chain(derivative_coordinates.into_iter().map(symbol)),
    )
    .with_conditions(field.domain_conditions().iter().cloned())
}
