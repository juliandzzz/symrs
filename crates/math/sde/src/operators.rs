//! Itô pushforwards and spatial operators for evolution equations.

use symrs::math::DifferentiationError;
use symrs::{Expr, ExprView, Symbol, SymbolicExprMatrix};

use super::calculus::{SdeError, checked_simplify, partial};
use super::polynomial::{self, Generator, Terms};
use symrs::math::parametric::symbolic::ExpansionError;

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
            EvolutionDirection::Backward => Ok((Expr::add([dt, spatial]), Expr::integer(0))),
        }
    }

    /// Evaluates left minus right on an explicit candidate field (for example a stationary density).
    pub fn residual(&self, field: &Expr) -> Result<Expr, SdeError> {
        self.operator.evolution_residual(field, self.direction)
    }

    pub(super) fn forward_operator(&self) -> Option<&SpatialOperator> {
        (self.direction == EvolutionDirection::Forward).then_some(&self.operator)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EvolutionDirection {
    Forward,
    Backward,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SpatialOperator {
    pub(super) time: Symbol,
    pub(super) states: Vec<Symbol>,
    zeroth: Expr,
    pub(super) first: Vec<Expr>,
    pub(super) covariance: SymbolicExprMatrix,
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

    // Conjugating by exp(g) keeps that factor out of all derivative and
    // coefficient operations. Only the drift and killing term change.
    fn evolution_residual(
        &self,
        field: &Expr,
        direction: EvolutionDirection,
    ) -> Result<Expr, SdeError> {
        symrs::check_cancelled()?;
        let factors = match field.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(field),
        };
        let mut amplitude = Vec::new();
        let mut exponents = Vec::new();
        let mut exponentials = Vec::new();
        for factor in factors {
            if let ExprView::Function {
                function,
                args: [argument],
            } = factor.view()
                && function.name() == "exp"
            {
                exponents.push(argument.clone());
                exponentials.push(factor.clone());
            } else {
                amplitude.push(factor.clone());
            }
        }
        if direction == EvolutionDirection::Forward
            && !exponents.is_empty()
            && let Some(result) = self.product_residual(factors)?
        {
            return Ok(result.with_conditions(field.domain_conditions().iter().cloned()));
        }
        // With additive noise, ∂ₜ − L* has the same non-divergence form as
        // ∂ₜ + L, with covariance −D and potential div b. Keep the flux
        // derivatives intact for multiplicative noise and general fields.
        let mut conjugated = self.clone();
        if direction == EvolutionDirection::Forward {
            if exponents.is_empty()
                || self.covariance.iter_stored().any(|(_, _, entry)| {
                    self.states.iter().any(|state| entry.contains_symbol(state))
                })
            {
                return checked_simplify(Expr::add([
                    self.time_derivative(field)?,
                    negate_terms(&self.apply_adjoint(field)?),
                ]));
            }
            conjugated.zeroth = self
                .first
                .iter()
                .zip(&self.states)
                .map(|(drift, state)| field_partial(drift, state))
                .sum::<Result<_, _>>()?;
            conjugated.covariance = self.covariance.try_map_entries(|value| Ok(-value))?;
        }
        if exponents.is_empty() {
            return self.backward_amplitude(field);
        }
        let phase = Expr::add(exponents);
        let gradient = self.gradient(&phase)?;
        let mut potential = vec![conjugated.zeroth.clone(), self.time_derivative(&phase)?];
        for (drift, derivative) in self.first.iter().zip(&gradient) {
            potential.push(drift * derivative);
        }
        for (i, j, coefficient) in self.diffusion_terms() {
            symrs::check_cancelled()?;
            let coefficient = match direction {
                EvolutionDirection::Forward => -coefficient,
                EvolutionDirection::Backward => coefficient,
            };
            conjugated.first[i] += &coefficient * &gradient[j];
            conjugated.first[j] += &coefficient * &gradient[i];
            let second = field_partial(&gradient[i], &self.states[j])?;
            potential.push(coefficient * Expr::add([second, &gradient[i] * &gradient[j]]));
        }
        conjugated.zeroth = Expr::add(potential);
        let mut residual = if amplitude.is_empty() && direction == EvolutionDirection::Forward {
            conjugated
                .zeroth
                .with_conditions(self.covariance.domain_conditions().iter().cloned())
        } else {
            conjugated.backward_amplitude(&Expr::mul(amplitude))?
        };
        if direction == EvolutionDirection::Forward && !residual.is_zero() {
            residual = symrs::expand(&residual).map_err(DifferentiationError::from)?;
            if !residual.is_zero() {
                residual = checked_simplify(residual)?;
            }
        }
        exponentials.push(residual);
        Ok(Expr::mul(exponentials).with_conditions(field.domain_conditions().iter().cloned()))
    }

    // For independent spatial factors and diagonal covariance, Leibniz gives
    // Σᵢ (∂ₜ − Lᵢ*)pᵢ ∏ⱼ≠ᵢ pⱼ. This never expands a tensor product and
    // never divides by a factor, even at a node of a Hermite polynomial.
    fn product_residual(&self, factors: &[Expr]) -> Result<Option<Expr>, SdeError> {
        if self.states.len() == 1
            || factors.len() == 1
            || self.covariance.iter_stored().any(|(i, j, _)| i != j)
        {
            return Ok(None);
        }
        let axes: std::collections::BTreeMap<_, _> = self
            .states
            .iter()
            .enumerate()
            .map(|(i, x)| (x, i))
            .collect();
        let mut groups = vec![Vec::new(); self.states.len()];
        for factor in factors {
            symrs::check_cancelled()?;
            let mut active = factor.free_symbols_iter().filter_map(|x| axes.get(x));
            let i = active.next().copied().unwrap_or(0);
            if active.next().is_some() {
                return Ok(None);
            }
            groups[i].push(factor.clone());
        }
        let fields = groups.into_iter().map(Expr::mul).collect::<Vec<_>>();
        let mut terms = Vec::new();
        for (i, factor) in fields.iter().enumerate() {
            symrs::check_cancelled()?;
            let scalar = Self::new(
                vec![self.states[i].clone()],
                self.time.clone(),
                vec![self.first[i].clone()],
                SymbolicExprMatrix::from_rows(vec![vec![self.covariance.entry(i, i)?]])?,
            );
            let mut residual = scalar.evolution_residual(factor, EvolutionDirection::Forward)?;
            if !residual.is_zero() {
                residual *= Expr::mul(fields[..i].iter().chain(&fields[i + 1..]).cloned());
            }
            terms.push(residual);
        }
        Ok(Some(Expr::add(terms).with_conditions(
            self.covariance.domain_conditions().iter().cloned(),
        )))
    }

    fn backward_amplitude(&self, field: &Expr) -> Result<Expr, SdeError> {
        let (amplitude, generator, mut terms) = match self.polynomial_action(field) {
            Ok(action) => action,
            // General fields and non-polynomial models retain the calculus
            // semantics, including formal jets for unknown functions.
            Err(ExpansionError::NotPolynomial | ExpansionError::ZeroDivisor) => {
                return self.material_derivative(field, &self.gradient(field)?);
            }
            Err(ExpansionError::Cancelled(e)) => return Err(e.into()),
            Err(ExpansionError::DegreeOverflow) => {
                return Err(SdeError::Limit {
                    resource: "coordinate power",
                    limit: u32::MAX as usize,
                });
            }
            Err(ExpansionError::Limit) => {
                return Err(SdeError::Limit {
                    resource: "projection work",
                    limit: usize::MAX,
                });
            }
        };
        for (powers, value) in amplitude {
            if value.contains_symbol(&self.time) {
                let dt = field_partial(&value, &self.time)?;
                *terms.entry(powers).or_insert_with(|| Expr::integer(0)) += dt;
            }
        }
        let mut result = Vec::new();
        for (powers, coefficient) in terms {
            symrs::check_cancelled()?;
            if coefficient.is_zero() {
                continue;
            }
            let monomial = self
                .states
                .iter()
                .zip(powers)
                .filter(|(_, power)| *power != 0)
                .map(|(state, degree)| Expr::pow(symbol(state), degree).expect("positive power"));
            result.push(Expr::mul(std::iter::once(coefficient).chain(monomial)));
        }
        Ok(Expr::add(result).with_conditions(
            generator
                .domain()
                .iter()
                .chain(field.domain_conditions())
                .cloned(),
        ))
    }

    fn polynomial_action(&self, field: &Expr) -> Result<(Terms, Generator, Terms), ExpansionError> {
        let amplitude = polynomial::project(field, &self.states)?;
        let generator = Generator::project(
            &self.states,
            &self.first,
            &self.covariance,
            Some(&self.zeroth),
        )?;
        let mut terms = Terms::new();
        for (powers, value) in &amplitude {
            generator.accumulate(powers, value, &mut terms)?;
        }
        Ok((amplitude, generator, terms))
    }

    fn time_derivative(&self, field: &Expr) -> Result<Expr, SdeError> {
        field_partial(field, &self.time)
    }

    fn discounted(mut self, rate: &Expr) -> Result<Self, SdeError> {
        symrs::check_cancelled()?;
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
            symrs::check_cancelled()?;
            let flux = Expr::mul([coefficient.clone(), field.clone()]);
            terms.push(negate_terms(&derivative(&flux, coordinate, None)?));
        }
        for (i, j, coefficient) in self.diffusion_terms() {
            symrs::check_cancelled()?;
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
            symrs::check_cancelled()?;
            terms.push(Expr::mul([coefficient, second_derivative(i, j)?]));
        }
        self.spatial_sum(terms)
    }

    pub(super) fn diffusion_terms(&self) -> impl Iterator<Item = (usize, usize, Expr)> + '_ {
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
            Ok(field_jet(value, [coordinate]))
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
