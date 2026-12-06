//! Exact linear stability at equilibria of autonomous real vector fields.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};

use symrs_core::substitute;
use thiserror::Error;

use crate::math::{
    Assumptions, DifferentiationError, Predicate, PredicateDecision, SymbolicExprMatrix,
    SymbolicMatrixError, complex_im, complex_re, differentiate, simplify_full,
};
use crate::{DomainCondition, Expr, ExprError, Symbol};

/// Stability of the linear system, not a nonlinear stability claim in center directions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LinearStability {
    /// All eigenvalues have strictly negative real part.
    Sink,
    /// All eigenvalues have strictly positive real part.
    Source,
    /// Both signs occur and no eigenvalue lies on the imaginary axis.
    Saddle,
    /// The spectrum is entirely nonzero, purely imaginary and semisimple.
    Center,
    /// The spectrum meets the imaginary axis and is not classified as a linear center.
    NonHyperbolic,
}

impl LinearStability {
    /// Whether all eigenvalues avoid the imaginary axis.
    #[must_use]
    pub const fn is_hyperbolic(self) -> bool {
        matches!(self, Self::Sink | Self::Source | Self::Saddle)
    }
}

/// Invalid equilibrium data or a failed exact stability decision.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum EquilibriumError {
    #[error(
        "expected a nonempty square system with distinct state symbols and a state-independent point"
    )]
    InvalidCoordinates,
    #[error("a coordinate that is varied cannot occur in the assumptions: {0}")]
    ActiveCoordinateAssumption(Symbol),
    #[error("the proposed equilibrium could not be verified in component {component}: {residual}")]
    UnverifiedEquilibrium { component: usize, residual: Expr },
    #[error("the point or matrix has an unverified domain condition: {0:?}")]
    DomainCondition(DomainCondition),
    #[error("cannot decide the sign of {0}")]
    UndecidableSign(Expr),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

/// Verifies `field(point) = 0` and returns the Jacobian evaluated at the equilibrium.
///
/// The coordinates and parameters are real. The vector field must be differentiable near
/// the point, and its retained domain conditions must hold there under `assumptions`.
pub fn linearize_equilibrium(
    field: &[Expr],
    state: &[Symbol],
    point: &[Expr],
    assumptions: Option<&Assumptions>,
) -> Result<SymbolicExprMatrix, EquilibriumError> {
    if field.len() != state.len() {
        return Err(EquilibriumError::InvalidCoordinates);
    }
    let default = Assumptions::new();
    let jet = JetPoint::new(state, point, assumptions.unwrap_or(&default))?;
    jet.jacobian(field, state)
}

/// Classifies a real square linearization using exact spectral signs.
///
/// In dimension two the trace and determinant decide the linear stability directly.
/// In higher dimension the exact symbolic matrix spectral limits apply, and a repeated
/// imaginary spectrum requires exact Jordan decomposition to certify a center.
pub fn classify_linearization(
    matrix: &SymbolicExprMatrix,
    assumptions: Option<&Assumptions>,
) -> Result<LinearStability, EquilibriumError> {
    let (rows, cols) = matrix.shape();
    if rows == 0 || rows != cols {
        return Err(EquilibriumError::InvalidCoordinates);
    }
    let default = Assumptions::new();
    let facts = assumptions.unwrap_or(&default);
    require_domain(matrix.domain_conditions(), facts)?;
    match rows {
        1 => Ok(match sign(matrix.entry(0, 0)?, facts)? {
            Ordering::Less => LinearStability::Sink,
            Ordering::Equal => LinearStability::NonHyperbolic,
            Ordering::Greater => LinearStability::Source,
        }),
        2 => classify_plane(matrix, facts),
        _ => classify_spectrum(matrix, facts),
    }
}

fn classify_plane(
    matrix: &SymbolicExprMatrix,
    facts: &Assumptions,
) -> Result<LinearStability, EquilibriumError> {
    let a = matrix.entry(0, 0)?;
    let b = matrix.entry(0, 1)?;
    let c = matrix.entry(1, 0)?;
    let d = matrix.entry(1, 1)?;
    let determinant = Expr::add([
        Expr::mul([a.clone(), d.clone()]),
        Expr::mul([Expr::integer(-1), b, c]),
    ]);
    match sign(determinant, facts)? {
        Ordering::Less => Ok(LinearStability::Saddle),
        Ordering::Equal => Ok(LinearStability::NonHyperbolic),
        Ordering::Greater => Ok(match sign(Expr::add([a, d]), facts)? {
            Ordering::Less => LinearStability::Sink,
            Ordering::Equal => LinearStability::Center,
            Ordering::Greater => LinearStability::Source,
        }),
    }
}

fn classify_spectrum(
    matrix: &SymbolicExprMatrix,
    facts: &Assumptions,
) -> Result<LinearStability, EquilibriumError> {
    let spectrum = matrix.eigenvalues(&spectral_symbol(matrix))?;
    let mut negative = false;
    let mut positive = false;
    let mut imaginary = false;
    for (root, _) in &spectrum {
        require_domain(root.domain_conditions(), facts)?;
        match sign(complex_re(root, Some(facts)), facts)? {
            Ordering::Less => negative = true,
            Ordering::Equal => imaginary = true,
            Ordering::Greater => positive = true,
        }
    }
    if !imaginary {
        return Ok(match (negative, positive) {
            (true, true) => LinearStability::Saddle,
            (false, true) => LinearStability::Source,
            _ => LinearStability::Sink,
        });
    }
    if negative
        || positive
        || spectrum.iter().any(|(root, _)| {
            nonzero(&complex_im(root, Some(facts)), facts) != PredicateDecision::True
        })
    {
        return Ok(LinearStability::NonHyperbolic);
    }
    if spectrum.iter().any(|(_, multiplicity)| *multiplicity > 1) {
        let (_, jordan) = matrix.jordan_form()?;
        require_domain(jordan.domain_conditions(), facts)?;
        if jordan.iter_stored().any(|(row, col, _)| row != col) {
            return Ok(LinearStability::NonHyperbolic);
        }
    }
    Ok(LinearStability::Center)
}

pub(super) fn spectral_symbol(matrix: &SymbolicExprMatrix) -> Symbol {
    let mut taken: BTreeSet<_> = matrix
        .iter_stored()
        .flat_map(|(_, _, entry)| entry.free_symbols_iter().cloned())
        .collect();
    for condition in matrix.domain_conditions() {
        let expressions = match condition {
            DomainCondition::NonZero(expr) => std::slice::from_ref(expr),
            DomainCondition::Predicate { args, .. } => args.as_ref(),
        };
        taken.extend(
            expressions
                .iter()
                .flat_map(|expr| expr.free_symbols_iter().cloned()),
        );
    }
    (0..=taken.len())
        .map(|index| Symbol::new(format!("__dynamics_lambda_{index}")))
        .find(|symbol| !taken.contains(symbol))
        .expect("one more candidate than taken symbols")
}

fn sign(value: Expr, facts: &Assumptions) -> Result<Ordering, EquilibriumError> {
    let value = simplify_full(&value, Some(facts));
    for (predicate, ordering) in [
        (Predicate::negative(value.clone()), Ordering::Less),
        (
            Predicate::equal(value.clone(), Expr::integer(0)),
            Ordering::Equal,
        ),
        (Predicate::positive(value.clone()), Ordering::Greater),
    ] {
        if facts.decide(&predicate) == PredicateDecision::True {
            return Ok(ordering);
        }
    }
    Err(EquilibriumError::UndecidableSign(value))
}

pub(super) fn nonzero(value: &Expr, facts: &Assumptions) -> PredicateDecision {
    facts.decide(&Predicate::not_equal(value.clone(), Expr::integer(0)))
}

fn require_domain(
    conditions: &[DomainCondition],
    facts: &Assumptions,
) -> Result<(), EquilibriumError> {
    if let Some(condition) = conditions
        .iter()
        .find(|condition| facts.decide_domain_condition(condition) != PredicateDecision::True)
    {
        return Err(EquilibriumError::DomainCondition(condition.clone()));
    }
    Ok(())
}

pub(super) struct JetPoint<'a> {
    replacements: HashMap<Symbol, Expr>,
    facts: &'a Assumptions,
}

impl<'a> JetPoint<'a> {
    pub(super) fn new(
        coordinates: &[Symbol],
        point: &[Expr],
        facts: &'a Assumptions,
    ) -> Result<Self, EquilibriumError> {
        if coordinates.is_empty()
            || coordinates.len() != point.len()
            || coordinates.iter().collect::<BTreeSet<_>>().len() != coordinates.len()
            || point
                .iter()
                .any(|entry| coordinates.iter().any(|x| entry.contains_symbol(x)))
        {
            return Err(EquilibriumError::InvalidCoordinates);
        }
        for (predicate, _) in facts.facts() {
            if let Some(coordinate) = coordinates.iter().find(|coordinate| {
                predicate
                    .operands()
                    .iter()
                    .any(|operand| operand.contains_symbol(coordinate))
            }) {
                return Err(EquilibriumError::ActiveCoordinateAssumption(
                    coordinate.clone(),
                ));
            }
        }
        for entry in point {
            require_domain(entry.domain_conditions(), facts)?;
        }
        Ok(Self {
            replacements: coordinates
                .iter()
                .cloned()
                .zip(point.iter().cloned())
                .collect(),
            facts,
        })
    }

    pub(super) fn jacobian(
        &self,
        field: &[Expr],
        state: &[Symbol],
    ) -> Result<SymbolicExprMatrix, EquilibriumError> {
        let rows = field
            .iter()
            .enumerate()
            .map(|(component, expression)| {
                let residual = self.eval(expression, &[])?;
                if nonzero(&residual, self.facts) != PredicateDecision::False {
                    return Err(EquilibriumError::UnverifiedEquilibrium {
                        component,
                        residual,
                    });
                }
                state
                    .iter()
                    .map(|variable| self.eval(expression, &[variable]))
                    .collect()
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(SymbolicExprMatrix::from_rows(rows)?)
    }

    pub(super) fn eval(
        &self,
        expr: &Expr,
        derivatives: &[&Symbol],
    ) -> Result<Expr, EquilibriumError> {
        let derivative = derivatives
            .iter()
            .try_fold(expr.clone(), |value, variable| {
                differentiate(&value, variable)
            })?;
        let result = evaluated(&derivative, &self.replacements, self.facts)?;
        require_domain(result.domain_conditions(), self.facts)?;
        Ok(result)
    }
}

pub(super) fn evaluated(
    expr: &Expr,
    map: &HashMap<Symbol, Expr>,
    facts: &Assumptions,
) -> Result<Expr, ExprError> {
    let value = substitute(
        expr,
        &map.iter()
            .map(|(name, value)| (Expr::from(name.clone()), value.clone()))
            .collect(),
    )?;
    Ok(simplify_full(&value, Some(facts)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linearizes_a_nonlinear_equilibrium_at_a_nonzero_point() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let field = [
            Expr::add([
                Expr::pow(Expr::from(x.clone()), 2).unwrap(),
                Expr::integer(-1),
            ]),
            Expr::mul([Expr::integer(-3), Expr::from(y.clone())]),
        ];
        let matrix = linearize_equilibrium(
            &field,
            &[x.clone(), y.clone()],
            &[Expr::integer(1), Expr::integer(0)],
            None,
        )
        .unwrap();
        assert_eq!(matrix[(0, 0)], Expr::integer(2));
        assert_eq!(matrix[(1, 1)], Expr::integer(-3));
        assert_eq!(
            classify_linearization(&matrix, None).unwrap(),
            LinearStability::Saddle
        );
        assert!(matches!(
            linearize_equilibrium(&field, &[x, y], &[Expr::integer(0), Expr::integer(0)], None),
            Err(EquilibriumError::UnverifiedEquilibrium { component: 0, .. })
        ));
    }

    #[test]
    fn distinguishes_planar_sinks_sources_centers_and_zero_eigenvalues() {
        for (coefficients, expected) in [
            ([[-1, -2], [2, -1]], LinearStability::Sink),
            ([[1, -2], [2, 1]], LinearStability::Source),
            ([[0, -2], [2, 0]], LinearStability::Center),
            ([[0, 1], [0, 0]], LinearStability::NonHyperbolic),
        ] {
            let matrix = SymbolicExprMatrix::from_rows(
                coefficients
                    .map(|row| row.map(Expr::integer).to_vec())
                    .to_vec(),
            )
            .unwrap();
            assert_eq!(classify_linearization(&matrix, None).unwrap(), expected);
        }
    }

    #[test]
    fn symbolic_trace_and_determinant_require_exact_signs() {
        let growth = Expr::symbol("a");
        let mut facts = Assumptions::new();
        facts
            .assume(Predicate::positive(growth.clone()), true)
            .unwrap();
        let matrix = SymbolicExprMatrix::from_rows(vec![
            vec![growth, Expr::integer(0)],
            vec![Expr::integer(0), Expr::integer(-1)],
        ])
        .unwrap();
        assert!(matches!(
            classify_linearization(&matrix, None),
            Err(EquilibriumError::UndecidableSign(_))
        ));
        assert_eq!(
            classify_linearization(&matrix, Some(&facts)).unwrap(),
            LinearStability::Saddle
        );
    }

    #[test]
    fn only_semisimple_repeated_imaginary_modes_are_a_linear_center() {
        for (coupling, expected) in [
            (0, LinearStability::Center),
            (1, LinearStability::NonHyperbolic),
        ] {
            let rows = [
                [0, -1, coupling, 0],
                [1, 0, 0, coupling],
                [0, 0, 0, -1],
                [0, 0, 1, 0],
            ];
            let matrix = SymbolicExprMatrix::from_rows(
                rows.map(|row| row.map(Expr::integer).to_vec()).to_vec(),
            )
            .unwrap();
            assert_eq!(classify_linearization(&matrix, None).unwrap(), expected);
        }
    }

    #[test]
    fn classifies_a_three_dimensional_system_with_an_imaginary_pair() {
        let coefficients = [[0, -1, 0], [1, 0, 0], [0, 0, -1]];
        let matrix = SymbolicExprMatrix::from_rows(
            coefficients
                .map(|row| row.map(Expr::integer).to_vec())
                .to_vec(),
        )
        .unwrap();
        assert_eq!(
            classify_linearization(&matrix, None).unwrap(),
            LinearStability::NonHyperbolic
        );
    }
}
