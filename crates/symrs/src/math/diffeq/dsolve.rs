//! Equation-first dispatch for exact scalar linear ordinary differential equations.

use std::collections::HashMap;

use thiserror::Error;

use super::coefficients::{
    LinearDeCoefficients, LinearDeError, LinearDeLimits, linear_de_coefficients,
};
use super::higher_order_ode::{
    HigherOrderOdeError, NthOrderOdeSolution, fresh_constants, solve_nth_order_constant_ode,
};
use super::ode::{
    FirstOrderOde, OdeError, OdeResourceLimit, OdeSolution, OdeSolveOutcome, OdeUnsupported,
    exact_rational, solve_first_order_ode, solve_first_order_ode_with_initial_condition,
};
use super::second_order_ode::{
    SecondOrderConditions, SecondOrderOdeError, SecondOrderOdeSolution, solve_second_order_equation,
};
use crate::math::scoped_substitution::{differentiate_or_formal, scope_derivative_substitution};
use crate::{Expr, ExprView, Symbol};

/// The selected solver retains its own certificates, domain and basis information.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DsolveSolution {
    FirstOrder(OdeSolution),
    SecondOrder(SecondOrderOdeSolution),
    /// Includes forced constant-coefficient second-order equations without data.
    NthOrder(NthOrderOdeSolution),
}

impl DsolveSolution {
    /// Explicit solution, including any domain restrictions.
    pub fn expression(&self) -> &Expr {
        match self {
            Self::FirstOrder(s) => s.expression(),
            Self::SecondOrder(s) => s.expression(),
            Self::NthOrder(s) => s.expression(),
        }
    }

    pub fn as_first_order(&self) -> Option<&OdeSolution> {
        if let Self::FirstOrder(s) = self {
            Some(s)
        } else {
            None
        }
    }

    pub fn as_second_order(&self) -> Option<&SecondOrderOdeSolution> {
        if let Self::SecondOrder(s) = self {
            Some(s)
        } else {
            None
        }
    }

    pub fn as_nth_order(&self) -> Option<&NthOrderOdeSolution> {
        if let Self::NthOrder(s) = self {
            Some(s)
        } else {
            None
        }
    }
}

/// Malformed equations and data, unsupported families and solver failures.
#[derive(Clone, Debug, Eq, PartialEq, Error)]
pub enum DsolveError {
    #[error(transparent)]
    Equation(#[from] LinearDeError),
    #[error("dsolve expects a function of one independent symbol")]
    InvalidArity,
    #[error("dsolve requires at least one derivative of func")]
    MissingDerivative,
    #[error("dsolve constant is only supported for first-order equations")]
    UnsupportedConstant,
    #[error("integration constant must have a nonempty name")]
    EmptyConstant,
    #[error("initial conditions are not supported for this ODE family")]
    UnsupportedConditions,
    #[error("expected {0} initial condition(s)")]
    ConditionCount(usize),
    #[error("initial-condition key must use the dependent function")]
    InvalidKey,
    #[error("initial conditions must give a value of the dependent function")]
    MissingValue,
    #[error("a second-order IVP requires a first derivative at the same point")]
    MissingDerivativeValue,
    #[error("second-order data must be exact unguarded rationals")]
    InvalidData,
    #[error("unsupported first-order ODE: {0:?}")]
    Unsupported(OdeUnsupported),
    #[error("first-order ODE resource limit: {0:?}")]
    ResourceLimit(OdeResourceLimit),
    #[error(transparent)]
    FirstOrder(#[from] OdeError),
    #[error(transparent)]
    SecondOrder(#[from] SecondOrderOdeError),
    #[error(transparent)]
    NthOrder(#[from] HigherOrderOdeError),
}

/// Solve `equation = 0` for `dependent(independent)` using formal derivatives
/// produced by [`differentiate_or_formal`]. The first-order constant defaults to `C1`.
pub fn dsolve(
    equation: &Expr,
    dependent: &Symbol,
    independent: &Symbol,
) -> Result<DsolveSolution, DsolveError> {
    let function = Expr::apply(dependent.name(), [Expr::symbol(independent.name())]);
    solve_applied(equation, &function, None, None, LinearDeLimits::unbounded())
}

/// Solve with exact `(key, value)` pairs. Supply `y(x0)` at first order; at
/// second order add either `y(x1)` or the first derivative evaluated at `x0`
/// using [`scope_derivative_substitution`]. The pair order is immaterial.
pub fn dsolve_with_ics(
    equation: &Expr,
    dependent: &Symbol,
    independent: &Symbol,
    ics: &[(Expr, Expr)],
) -> Result<DsolveSolution, DsolveError> {
    let function = Expr::apply(dependent.name(), [Expr::symbol(independent.name())]);
    solve_applied(
        equation,
        &function,
        Some(ics),
        None,
        LinearDeLimits::unbounded(),
    )
}

/// Solve for an already applied function, optionally naming the first-order
/// integration constant and bounding structural coefficient extraction.
pub fn solve_applied(
    equation: &Expr,
    function: &Expr,
    ics: Option<&[(Expr, Expr)]>,
    constant: Option<&Symbol>,
    limits: LinearDeLimits,
) -> Result<DsolveSolution, DsolveError> {
    let form = linear_de_coefficients(equation, function, limits)?;
    let ExprView::Function {
        function: head,
        args: [x],
    } = function.view()
    else {
        return Err(DsolveError::InvalidArity);
    };
    let var = x.as_symbol().ok_or(LinearDeError::InvalidArguments)?;
    let dependent = Symbol::new(head.name());
    let Some((&(_, order), _)) = form.derivatives.last_key_value() else {
        return Err(DsolveError::MissingDerivative);
    };
    if order != 1 && constant.is_some() {
        return Err(DsolveError::UnsupportedConstant);
    }
    if let Some(data) = ics {
        if order > 2 {
            return Err(DsolveError::UnsupportedConditions);
        }
        if data.len() != order {
            return Err(DsolveError::ConditionCount(order));
        }
    }
    if order == 1 {
        let constant = constant.cloned().unwrap_or_else(|| Symbol::new("C1"));
        if constant.name().is_empty() {
            return Err(DsolveError::EmptyConstant);
        }
        let ode = first_order_equation(form, dependent, var, &constant);
        let outcome = match ics {
            Some(data) => {
                let (key, value) = &data[0];
                let point = value_point(key, head.name()).ok_or(DsolveError::InvalidKey)?;
                solve_first_order_ode_with_initial_condition(&ode, &constant, point, value)?
            }
            None => solve_first_order_ode(&ode, &constant)?,
        };
        return match outcome {
            OdeSolveOutcome::Solved(solution) => Ok(DsolveSolution::FirstOrder(solution)),
            OdeSolveOutcome::Unsupported(reason) => Err(DsolveError::Unsupported(reason)),
            OdeSolveOutcome::ResourceLimit(limit) => Err(DsolveError::ResourceLimit(limit)),
        };
    }

    let (coefficients, forcing) = dense_operator(form, order)?;
    // The general constant-coefficient solver exposes a basis and supports
    // non-polynomial forcing beyond the specialized second-order solver.
    if let Ok(operator) = <&[Expr; 3]>::try_from(coefficients.as_slice())
        && (ics.is_some()
            || forcing.is_zero()
            || coefficients.iter().any(|e| e.as_rational().is_none()))
    {
        let data = match ics {
            Some(data) => second_order_data(data, function, &dependent, var)?,
            None => SecondOrderConditions::General,
        };
        let mut constants = fresh_constants(&dependent, var);
        let [first, second] = std::array::from_fn(|_| constants.next().expect("fresh constant"));
        let solution =
            solve_second_order_equation(operator, &forcing, var.clone(), data, [&first, &second])?;
        return Ok(DsolveSolution::SecondOrder(solution));
    }
    Ok(DsolveSolution::NthOrder(solve_nth_order_constant_ode(
        &coefficients,
        &forcing,
        &dependent,
        var,
    )?))
}

fn first_order_equation(
    mut form: LinearDeCoefficients,
    mut placeholder: Symbol,
    var: &Symbol,
    constant: &Symbol,
) -> FirstOrderOde {
    let (_, mut coefficient) = form.derivatives.pop_last().expect("first derivative");
    while &placeholder == constant
        || &placeholder == var
        || [&form.dependent, &form.independent, &coefficient]
            .iter()
            .any(|e| e.contains_symbol(&placeholder))
    {
        placeholder = Symbol::new(format!("_{placeholder}"));
    }
    let mut remainder = form.dependent * Expr::symbol(placeholder.name()) + form.independent;
    let scale = match coefficient.view() {
        ExprView::Rational(r) => Some(r),
        ExprView::Mul([a, b]) if a.as_symbol() == Some(var) => b.as_rational(),
        ExprView::Mul([a, b]) if b.as_symbol() == Some(var) => a.as_rational(),
        _ => None,
    };
    if let Some(scale) = scale {
        let inverse = Expr::from_normalized_rational(scale.recip());
        coefficient *= &inverse;
        remainder *= inverse;
    }
    FirstOrderOde::new(var.clone(), placeholder, coefficient, remainder)
}

fn dense_operator(
    form: LinearDeCoefficients,
    order: usize,
) -> Result<(Vec<Expr>, Expr), DsolveError> {
    let limit = HigherOrderOdeError::ResourceLimit("dense operator");
    let len = order.checked_add(1).ok_or_else(|| limit.clone())?;
    let mut coefficients = Vec::new();
    coefficients.try_reserve_exact(len).map_err(|_| limit)?;
    coefficients.push(form.dependent);
    coefficients.resize(len, Expr::integer(0));
    for ((_, k), coefficient) in form.derivatives {
        coefficients[k] = coefficient;
    }
    Ok((coefficients, -form.independent))
}

fn value_point<'a>(key: &'a Expr, name: &str) -> Option<&'a Expr> {
    match key.view() {
        ExprView::Function {
            function,
            args: [point],
        } if function.name() == name => Some(point),
        _ => None,
    }
}

fn second_order_data(
    data: &[(Expr, Expr)],
    function: &Expr,
    dependent: &Symbol,
    var: &Symbol,
) -> Result<SecondOrderConditions, DsolveError> {
    let points = |i: usize| value_point(&data[i].0, dependent.name());
    let rational = |expr| exact_rational(expr).ok_or(DsolveError::InvalidData);
    let (point, value, other) = match (points(0), points(1)) {
        (Some(a), Some(b)) => {
            return Ok(SecondOrderConditions::Dirichlet([
                (rational(a)?, rational(&data[0].1)?),
                (rational(b)?, rational(&data[1].1)?),
            ]));
        }
        (Some(point), None) => (point, &data[0].1, &data[1]),
        (None, Some(point)) => (point, &data[1].1, &data[0]),
        (None, None) => return Err(DsolveError::MissingValue),
    };
    let derivative = differentiate_or_formal(function, var).map_err(OdeError::from)?;
    let key = scope_derivative_substitution(
        &derivative,
        &HashMap::from([(Expr::symbol(var.name()), point.clone())]),
    );
    if key.as_ref() != Some(&other.0) {
        return Err(DsolveError::MissingDerivativeValue);
    }
    Ok(SecondOrderConditions::Initial {
        point: rational(point)?,
        value: rational(value)?,
        derivative: rational(&other.1)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::differentiate;

    fn derivative(order: usize) -> Expr {
        let x = Symbol::new("x");
        let mut expr = Expr::apply("y", [Expr::symbol("x")]);
        for _ in 0..order {
            expr = differentiate_or_formal(&expr, &x).unwrap();
        }
        expr
    }

    fn at(point: i32) -> Expr {
        Expr::apply("y", [Expr::integer(point)])
    }

    #[test]
    fn normalizes_scaled_first_order_and_preserves_a_fresh_placeholder() {
        let equation = 2 * (derivative(1) + derivative(0));
        let solution = dsolve(&equation, &Symbol::new("y"), &Symbol::new("x")).unwrap();
        let exp = Expr::apply("exp", [-Expr::symbol("x")]);
        assert_eq!(solution.expression(), &(Expr::symbol("C1") * &exp));
        let first = solution.as_first_order().unwrap();
        assert!(first.verification_residual().is_zero());
        assert!(solution.as_second_order().is_none());
        assert!(solution.as_nth_order().is_none());

        let named = solve_applied(
            &equation,
            &derivative(0),
            None,
            Some(&Symbol::new("y")),
            LinearDeLimits::default(),
        )
        .unwrap();
        assert_eq!(named.expression(), &(Expr::symbol("y") * exp));
        assert_eq!(
            named
                .as_first_order()
                .unwrap()
                .equation()
                .dependent_variable()
                .name(),
            "_y"
        );
    }

    #[test]
    fn scales_euler_equations_without_losing_the_singular_point() {
        let equation = 2 * Expr::symbol("x") * derivative(1) + 4 * derivative(0);
        let solution = dsolve_with_ics(
            &equation,
            &Symbol::new("y"),
            &Symbol::new("x"),
            &[(at(2), Expr::integer(3))],
        )
        .unwrap();
        let first = solution.as_first_order().unwrap();
        assert_eq!(first.singular_points(), &[Expr::integer(0)]);
        assert_eq!(
            first.initial_condition().unwrap().value(),
            &Expr::integer(3)
        );
        assert!(!first.domain_conditions().is_empty());
        assert!(first.verification_residual().is_zero());
    }

    #[test]
    fn distinguishes_homogeneous_and_forced_second_order_solutions() {
        let (y, x) = (Symbol::new("y"), Symbol::new("x"));
        let equation = derivative(2) + derivative(0);
        let homogeneous = dsolve(&equation, &y, &x).unwrap();
        let second = homogeneous.as_second_order().unwrap();
        assert!(second.verification_residual().is_zero());
        assert!(second.initial_residuals().is_none());
        assert_eq!(homogeneous.expression(), second.expression());
        let forced = dsolve(&(equation - 1), &y, &x).unwrap();
        let nth = forced.as_nth_order().unwrap();
        assert_eq!(nth.particular_solution(), &Expr::integer(1));
        assert_eq!(nth.homogeneous_basis().len(), 2);
    }

    #[test]
    fn fits_a_forced_second_order_ivp_in_either_key_order() {
        let (y, x) = (Symbol::new("y"), Symbol::new("x"));
        let equation = derivative(2) + derivative(0) - 1;
        let t = Expr::symbol("x");
        let velocity = scope_derivative_substitution(
            &derivative(1),
            &HashMap::from([(t.clone(), Expr::integer(0))]),
        )
        .unwrap();
        let mut data = [(velocity, Expr::integer(0)), (at(0), Expr::integer(0))];
        let solution = dsolve_with_ics(&equation, &y, &x, &data).unwrap();
        assert_eq!(
            solution.expression(),
            &(Expr::integer(1) - Expr::apply("cos", [t]))
        );
        let second = solution.as_second_order().unwrap();
        assert!(
            second
                .initial_residuals()
                .unwrap()
                .iter()
                .all(Expr::is_zero)
        );
        data.reverse();
        assert_eq!(dsolve_with_ics(&equation, &y, &x, &data).unwrap(), solution);
        data[0].0 = at(1);
        assert_eq!(
            dsolve_with_ics(&equation, &y, &x, &data),
            Err(DsolveError::MissingDerivativeValue)
        );
    }

    #[test]
    fn fits_two_dirichlet_values() {
        let data = [(at(0), Expr::integer(0)), (at(1), Expr::integer(1))];
        let solution =
            dsolve_with_ics(&derivative(2), &Symbol::new("y"), &Symbol::new("x"), &data).unwrap();
        assert_eq!(solution.expression(), &Expr::symbol("x"));
        assert!(
            solution
                .as_second_order()
                .unwrap()
                .initial_residuals()
                .unwrap()
                .iter()
                .all(Expr::is_zero)
        );
    }

    #[test]
    fn fills_missing_orders_and_solves_the_original_forced_equation() {
        let x = Symbol::new("x");
        let solution = dsolve(&(derivative(3) - 6), &Symbol::new("y"), &x).unwrap();
        let nth = solution.as_nth_order().unwrap();
        assert_eq!(nth.homogeneous_basis().len(), 3);
        assert_eq!(nth.integration_constants().len(), 3);
        let mut expr = solution.expression().clone();
        for _ in 0..3 {
            expr = differentiate(&expr, &x).unwrap();
        }
        assert_eq!(expr, Expr::integer(6));
    }

    #[test]
    fn rejects_invalid_orders_conditions_and_nonlinear_equations() {
        let (y, x) = (Symbol::new("y"), Symbol::new("x"));
        assert_eq!(
            dsolve(&derivative(0), &y, &x),
            Err(DsolveError::MissingDerivative)
        );
        let nonlinear = derivative(1) + Expr::pow(derivative(0), 2).unwrap();
        assert_eq!(
            dsolve(&nonlinear, &y, &x),
            Err(DsolveError::Equation(LinearDeError::Nonlinear))
        );
        let data = [(at(0), Expr::integer(0))];
        assert_eq!(
            dsolve_with_ics(&derivative(2), &y, &x, &data),
            Err(DsolveError::ConditionCount(2))
        );
        assert_eq!(
            dsolve_with_ics(&derivative(3), &y, &x, &data),
            Err(DsolveError::UnsupportedConditions)
        );
        let huge = Expr::apply(
            crate::math::scoped_substitution::FORMAL_DERIVATIVE_HEAD,
            [derivative(0), Expr::symbol("x"), Expr::integer(usize::MAX)],
        );
        assert!(matches!(
            dsolve(&huge, &y, &x),
            Err(DsolveError::NthOrder(HigherOrderOdeError::ResourceLimit(_)))
        ));
    }
}
