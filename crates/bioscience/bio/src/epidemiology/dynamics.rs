use std::collections::BTreeSet;

use symrs::math::RationalFunctionMatrix;
use symrs::real_geometry::formula::{RealFormula, RelationOp};
use symrs::{
    DomainCondition, Expr, ExprExt, RationalFunction, Symbol, SymbolicExprMatrix, differentiate,
    free_symbols,
};
use symrs_control::{routh::RouthTable, state_space::StateSpace};

use super::DynamicsError;

/// A candidate equilibrium, with exact conditions for feasibility and strict linear stability.
#[derive(Clone, Debug)]
pub struct Equilibrium {
    point: Vec<Expr>,
    jacobian: SymbolicExprMatrix,
    feasible: RealFormula,
}

impl Equilibrium {
    /// Coordinates in the order of the field.
    pub fn point(&self) -> &[Expr] {
        &self.point
    }

    /// The field Jacobian at the candidate, including its exact source domain.
    pub fn jacobian(&self) -> &SymbolicExprMatrix {
        &self.jacobian
    }

    /// Real parameter values for which the candidate is a feasible equilibrium.
    pub fn feasibility(&self) -> &RealFormula {
        &self.feasible
    }

    /// The Routh table of the full linearization, without feasibility constraints.
    ///
    /// # Errors
    /// Propagates exact matrix and control solver limits.
    pub fn routh(&self) -> Result<RouthTable, DynamicsError> {
        Ok(autonomous(&self.jacobian)?.routh()?)
    }

    /// Feasibility and strict Hurwitz stability, sufficient for local asymptotic stability.
    /// A false result does not diagnose nonlinear stability at nonhyperbolic points.
    ///
    /// # Errors
    /// Propagates exact matrix, control, and formula errors.
    pub fn strict_stability_region(&self) -> Result<RealFormula, DynamicsError> {
        Ok(self.feasible.clone() & self.routh()?.stability_region()?)
    }

    pub(super) fn at(
        field: &[Expr],
        states: &[Symbol],
        point: Vec<Expr>,
        feasible: RealFormula,
    ) -> Result<Self, DynamicsError> {
        validate_point(states, &point)?;
        let residuals = field
            .iter()
            .map(|value| at(value, states, &point))
            .collect::<Result<Vec<_>, _>>()?;
        let jacobian = jacobian_at(field, states, states, &point)?;
        let feasible = feasible
            & equilibrium_conditions(&residuals, &point)?
            & domain(jacobian.domain_conditions())?;
        Ok(Self {
            point,
            jacobian,
            feasible,
        })
    }
}

/// A family of interior equilibria parameterized by free state coordinates.
///
/// Each free coordinate appears as its state symbol in the point; every other
/// coordinate is expressed through those symbols.
#[derive(Clone, Debug)]
pub struct InteriorEquilibriumFamily {
    point: Vec<Expr>,
    parameters: Vec<Symbol>,
    feasible: RealFormula,
}

impl InteriorEquilibriumFamily {
    /// Coordinates in the order of the field; free coordinates are their state symbols.
    pub fn point(&self) -> &[Expr] {
        &self.point
    }

    /// Free state coordinates parameterizing the family, in state order.
    pub fn parameters(&self) -> &[Symbol] {
        &self.parameters
    }

    /// Real parameter values for which every coordinate is feasible and the field vanishes.
    pub fn feasibility(&self) -> &RealFormula {
        &self.feasible
    }

    pub(super) fn at(
        field: &[Expr],
        states: &[Symbol],
        parameters: Vec<Symbol>,
        point: Vec<Expr>,
        feasible: RealFormula,
    ) -> Result<Self, DynamicsError> {
        validate_parameterized_point(states, &point, &parameters)?;
        let residuals = field
            .iter()
            .map(|value| at(value, states, &point))
            .collect::<Result<Vec<_>, _>>()?;
        let feasible = feasible & equilibrium_conditions(&residuals, &point)?;
        Ok(Self {
            point,
            parameters,
            feasible,
        })
    }
}

pub(super) fn equilibrium_conditions(
    field: &[Expr],
    coordinates: &[Expr],
) -> Result<RealFormula, DynamicsError> {
    let tests = coordinates
        .iter()
        .map(|value| relation(value, RelationOp::Ge))
        .chain(field.iter().map(|value| relation(value, RelationOp::Eq)))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(RealFormula::and_all(tests))
}

pub(super) fn jacobian_at(
    field: &[Expr],
    columns: &[Symbol],
    states: &[Symbol],
    point: &[Expr],
) -> Result<SymbolicExprMatrix, DynamicsError> {
    let rows = field
        .iter()
        .map(|value| {
            columns
                .iter()
                .map(|state| at(&differentiate(value, state)?, states, point))
                .collect()
        })
        .collect::<Result<Vec<Vec<_>>, DynamicsError>>()?;
    Ok(SymbolicExprMatrix::from_rows(rows)?)
}

pub(super) fn validate_states(states: &[Symbol]) -> Result<(), DynamicsError> {
    if states.is_empty() {
        return Err(DynamicsError::Shape("state field"));
    }
    let mut seen = BTreeSet::new();
    for state in states {
        if !seen.insert(state) {
            return Err(DynamicsError::DuplicateCoordinate(state.clone()));
        }
    }
    Ok(())
}

pub(super) fn validate_point(states: &[Symbol], point: &[Expr]) -> Result<(), DynamicsError> {
    if states.len() != point.len() {
        return Err(DynamicsError::Shape("equilibrium point"));
    }
    independent_of(states, point)
}

/// Validates a point whose listed free state coordinates parameterize a family.
pub(super) fn validate_parameterized_point(
    states: &[Symbol],
    point: &[Expr],
    parameters: &[Symbol],
) -> Result<(), DynamicsError> {
    if states.len() != point.len() {
        return Err(DynamicsError::Shape("equilibrium point"));
    }
    for parameter in parameters {
        let Some(position) = states.iter().position(|state| state == parameter) else {
            return Err(DynamicsError::CoordinateDependency(parameter.clone()));
        };
        if point[position] != symbol(parameter) {
            return Err(DynamicsError::CoordinateDependency(parameter.clone()));
        }
    }
    for value in point {
        for free in free_symbols(value) {
            if states.contains(&free) && !parameters.contains(&free) {
                return Err(DynamicsError::CoordinateDependency(free));
            }
        }
    }
    Ok(())
}

pub(super) fn independent_of(states: &[Symbol], values: &[Expr]) -> Result<(), DynamicsError> {
    for value in values {
        let symbols = free_symbols(value);
        if let Some(state) = states.iter().find(|state| symbols.contains(*state)) {
            return Err(DynamicsError::CoordinateDependency(state.clone()));
        }
    }
    Ok(())
}

pub(super) fn at(value: &Expr, states: &[Symbol], point: &[Expr]) -> Result<Expr, DynamicsError> {
    Ok(value.subs(states.iter().map(symbol).zip(point.iter().cloned()))?)
}

pub(super) fn autonomous(matrix: &SymbolicExprMatrix) -> Result<StateSpace, DynamicsError> {
    let n = matrix.rows();
    Ok(StateSpace::new(
        matrix.clone(),
        SymbolicExprMatrix::zeros(n, 1)?,
        SymbolicExprMatrix::zeros(1, n)?,
        SymbolicExprMatrix::zeros(1, 1)?,
    )?)
}

/// Invert over the field and attach intrinsic entry poles, not pivot-chart guards.
pub(super) fn inverse_on_domain(
    matrix: &SymbolicExprMatrix,
) -> Result<SymbolicExprMatrix, DynamicsError> {
    let (n, m) = matrix.shape();
    let entries = (0..n)
        .flat_map(|i| (0..m).map(move |j| (i, j)))
        .map(|(i, j)| Ok(RationalFunction::from_expr_algebraic(&matrix.entry(i, j)?)?))
        .collect::<Result<Vec<_>, DynamicsError>>()?;
    let inverse = RationalFunctionMatrix::new(n, m, entries)?.inverse()?;
    let triplets = inverse
        .entries()
        .iter()
        .enumerate()
        .map(|(k, value)| Ok((k / n, k % n, value.to_expr()?)))
        .collect::<Result<Vec<_>, DynamicsError>>()?;
    let guard = Expr::integer(0).with_conditions(matrix.domain_conditions().iter().cloned());
    Ok(SymbolicExprMatrix::from_triplets(
        n,
        n,
        triplets.into_iter().chain([(0, 0, guard)]),
    )?)
}

pub(super) fn relation(value: &Expr, op: RelationOp) -> Result<RealFormula, DynamicsError> {
    Ok(domain(value.domain_conditions())?
        & field_relation(&RationalFunction::from_expr_algebraic(value)?, op)?)
}

pub(super) fn domain(guards: &[DomainCondition]) -> Result<RealFormula, DynamicsError> {
    let mut pending = guards.iter().collect::<Vec<_>>();
    let mut seen = Vec::new();
    let mut conditions = Vec::new();
    while let Some(guard) = pending.pop() {
        if seen.contains(&guard) {
            continue;
        }
        seen.push(guard);
        match guard {
            DomainCondition::NonZero(value) => {
                pending.extend(value.domain_conditions());
                conditions.push(field_relation(
                    &RationalFunction::from_expr_algebraic(value)?,
                    RelationOp::Ne,
                )?);
            }
            DomainCondition::Predicate { name, .. } => {
                return Err(DynamicsError::UnsupportedPredicate(name.to_string()));
            }
        }
    }
    Ok(RealFormula::and_all(conditions))
}

fn field_relation(value: &RationalFunction, op: RelationOp) -> Result<RealFormula, DynamicsError> {
    let denominator = value.denominator();
    // For inequalities multiply by denominator squared, not by denominator.
    let signed_numerator = if matches!(op, RelationOp::Eq | RelationOp::Ne) {
        value.numerator().clone()
    } else {
        value.numerator().mul(denominator)?
    };
    Ok(RealFormula::atom(denominator.clone(), RelationOp::Ne)
        & RealFormula::atom(signed_numerator, op))
}

pub(super) fn symbol(name: &Symbol) -> Expr {
    Expr::symbol(name.name())
}

pub(super) fn subtract(left: Expr, right: Expr) -> Expr {
    Expr::add([left, Expr::mul([Expr::integer(-1), right])])
}
