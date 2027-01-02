//! Exact input–output feedback linearization for continuous-time SISO systems.

use std::collections::HashMap;

use symrs::math::{PredicateDecision, is_exact_rational};
use symrs::{Assumptions, Expr, ExprView, Symbol, differentiate, simplify_elementary, substitute};
use thiserror::Error;

use super::ControlError;
use super::exact::{field, validate_states, vanishes_algebraically};

/// Failure to certify a feedback linearization.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum FeedbackLinearizationError {
    #[error("command symbol {0} already occurs in the plant or output")]
    CommandConflict(String),
    #[error("no finite relative degree was found through the state dimension")]
    NoRelativeDegree,
    #[error("cannot certify a nonzero decoupling coefficient at order {0}")]
    UndecidableRelativeDegree(usize),
    #[error("the closed-loop derivative could not be certified equal to the command")]
    ClosedLoopCertificate,
    #[error(transparent)]
    Control(#[from] ControlError),
}

/// Certified local state feedback for `x′ = f(x) + g(x)u`, `y = h(x)`.
/// Its expressions are valid on their stored real domains, in particular where
/// the decoupling coefficient is nonzero. No claim is made about zero dynamics.
#[derive(Clone, Debug)]
pub struct FeedbackLinearization {
    drift_lie_derivatives: Vec<Expr>,
    decoupling_coefficient: Expr,
    control_law: Expr,
    command: Expr,
}

impl FeedbackLinearization {
    /// The smallest r with a nonzero `L_g L_f^(r−1) h` on the regular domain.
    pub fn relative_degree(&self) -> usize {
        self.drift_lie_derivatives.len() - 1
    }

    /// The sequence `h, L_f h, …, L_f^r h`.
    pub fn drift_lie_derivatives(&self) -> &[Expr] {
        &self.drift_lie_derivatives
    }

    /// `L_g L_f^(r−1) h`.
    pub fn decoupling_coefficient(&self) -> &Expr {
        &self.decoupling_coefficient
    }

    /// The symbolic law `u = (v − L_f^r h) / (L_g L_f^(r−1) h)`.
    pub fn control_law(&self) -> &Expr {
        &self.control_law
    }

    /// The reduced symbolic residual `y^(r) − v` under the supplied feedback.
    /// Exact zero certifies the feedback on the stored domain; a nonzero-looking
    /// expression is not by itself a nonidentity proof outside rational algebra.
    pub fn closed_loop_residual(&self, feedback: &Expr) -> Result<Expr, ControlError> {
        reduced(Expr::add([
            self.drift_lie_derivatives[self.relative_degree()].clone(),
            Expr::mul([self.decoupling_coefficient.clone(), feedback.clone()]),
            negate(&self.command),
        ]))
    }
}

/// Computes `L_vector output = ∑ᵢ vectorᵢ ∂output/∂stateᵢ` exactly.
pub fn lie_derivative(
    output: &Expr,
    vector: &[Expr],
    states: &[Symbol],
) -> Result<Expr, ControlError> {
    validate_states(states, vector.len())?;
    lie(output, vector, states)
}

/// Finds the relative degree and constructs and verifies the linearizing law.
/// Zero identities are checked algebraically; a nonzero decoupling coefficient
/// must be certified in the rational-function field. Unsupported identities
/// fail closed rather than treating an unevaluated expression as nonzero.
pub fn feedback_linearize(
    states: &[Symbol],
    drift: &[Expr],
    input: &[Expr],
    output: &Expr,
    command: &Symbol,
) -> Result<FeedbackLinearization, FeedbackLinearizationError> {
    validate_states(states, drift.len())?;
    if input.len() != states.len() {
        return Err(ControlError::Shape("input vector").into());
    }
    if states.contains(command)
        || drift
            .iter()
            .chain(input)
            .chain([output])
            .any(|expr| expr.contains_symbol(command))
    {
        return Err(FeedbackLinearizationError::CommandConflict(
            command.name().to_owned(),
        ));
    }

    let mut derivatives = vec![output.clone()];
    let mut domain = drift
        .iter()
        .chain(input)
        .chain([output])
        .flat_map(|expr| expr.domain_conditions().iter().cloned())
        .collect::<Vec<_>>();
    for order in 1..=states.len() {
        let previous = &derivatives[order - 1];
        let decoupling = lie(previous, input, states)?;
        let next = lie(previous, drift, states)?;
        domain.extend(decoupling.domain_conditions().iter().cloned());
        domain.extend(next.domain_conditions().iter().cloned());
        derivatives.push(next);
        if decoupling.is_zero() {
            continue;
        }
        match field(&decoupling) {
            Ok(_) => {}
            Err(ControlError::UnsupportedScalar)
                if certifies_nonzero_at_origin(&decoupling, states)? => {}
            Err(ControlError::UnsupportedScalar) => {
                return Err(FeedbackLinearizationError::UndecidableRelativeDegree(order));
            }
            Err(error) => return Err(error.into()),
        }

        let command = Expr::symbol(command.name());
        let control_law = Expr::mul([
            Expr::add([command.clone(), negate(&derivatives[order])]),
            Expr::pow(decoupling.clone(), -1).map_err(ControlError::from)?,
        ])
        .with_conditions(domain);
        let result = FeedbackLinearization {
            drift_lie_derivatives: derivatives,
            decoupling_coefficient: decoupling,
            control_law,
            command,
        };
        if !result.closed_loop_residual(result.control_law())?.is_zero() {
            return Err(FeedbackLinearizationError::ClosedLoopCertificate);
        }
        return Ok(result);
    }
    Err(FeedbackLinearizationError::NoRelativeDegree)
}

fn lie(output: &Expr, vector: &[Expr], states: &[Symbol]) -> Result<Expr, ControlError> {
    let terms = states
        .iter()
        .zip(vector)
        .map(|(state, component)| {
            Ok(Expr::mul([
                differentiate(output, state)?,
                component.clone(),
            ]))
        })
        .collect::<Result<Vec<_>, ControlError>>()?;
    reduced(Expr::add(terms))
}

#[allow(clippy::mutable_key_type)] // Expr keys only cache their derived hash.
/// Accepts a non-rational decoupling coefficient when its exact value at the
/// state origin is a nonzero rational and every stored domain guard holds
/// there. The analytic fragment is continuous, so it stays nonzero on an
/// open neighborhood; the law carries `nonzero(decoupling)` explicitly.
fn certifies_nonzero_at_origin(expression: &Expr, states: &[Symbol]) -> Result<bool, ControlError> {
    if !is_locally_analytic(expression) {
        return Ok(false);
    }
    let origin = states
        .iter()
        .map(|state| (Expr::symbol(state.name()), Expr::integer(0)))
        .collect::<HashMap<_, _>>();
    let Ok(value) = substitute(expression, &origin) else {
        return Ok(false);
    };
    let assumptions = Assumptions::default();
    if value
        .domain_conditions()
        .iter()
        .any(|condition| assumptions.decide_domain_condition(condition) != PredicateDecision::True)
    {
        return Ok(false);
    }
    let Ok(value) = simplify_elementary(&value) else {
        return Ok(false);
    };
    Ok(is_exact_rational(&value) == PredicateDecision::True && !value.is_zero())
}

/// Rational operations and `sin`/`cos`/`exp` are continuous wherever every
/// stored denominator guard holds; other heads fail closed.
fn is_locally_analytic(expression: &Expr) -> bool {
    match expression.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => true,
        ExprView::Add(terms) | ExprView::Mul(terms) => terms.iter().all(is_locally_analytic),
        ExprView::Pow { base, .. } => is_locally_analytic(base),
        ExprView::Function { function, args } => match (function.name(), args) {
            ("sin" | "Sin" | "cos" | "Cos" | "exp" | "Exp", [argument]) => {
                is_locally_analytic(argument)
            }
            _ => false,
        },
        ExprView::RationalPow { .. } => false,
    }
}

fn reduced(expression: Expr) -> Result<Expr, ControlError> {
    match field(&expression) {
        Ok(value) => Ok(value
            .to_expr()?
            .with_conditions(expression.domain_conditions().iter().cloned())),
        Err(ControlError::UnsupportedScalar) if vanishes_algebraically(&expression)? => {
            Ok(Expr::integer(0).with_conditions(expression.domain_conditions().iter().cloned()))
        }
        Err(ControlError::UnsupportedScalar) => Ok(expression),
        Err(error) => Err(error),
    }
}

fn negate(expression: &Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expression.clone()])
}
