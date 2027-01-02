//! Structural linear coefficient extraction for ordinary and partial differential equations.

use std::collections::{BTreeMap, BTreeSet};

use num_traits::ToPrimitive;
use symrs_core::{TryFold, check_cancelled};
use thiserror::Error;

use crate::math::scoped_substitution::FORMAL_DERIVATIVE_HEAD;
use crate::{DomainCondition, Expr, ExprView};

/// Optional linear form traversal and derivative order bounds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinearDeLimits {
    max_depth: usize,
    max_visits: usize,
    max_order: usize,
}

impl Default for LinearDeLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl LinearDeLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_depth: usize::MAX,
            max_visits: usize::MAX,
            max_order: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    #[must_use]
    pub const fn with_max_visits(mut self, max_visits: usize) -> Self {
        self.max_visits = max_visits;
        self
    }

    #[must_use]
    pub const fn with_max_order(mut self, max_order: usize) -> Self {
        self.max_order = max_order;
        self
    }
}

/// Failures while identifying a linear equation in one applied function.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
pub enum LinearDeError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("differential equation expression limit")]
    ExpressionLimit,
    #[error("func must be an applied function")]
    NotApplied,
    #[error("func must be applied to independent symbols")]
    InvalidArguments,
    #[error("the dependent function and independent symbols must be distinct")]
    RepeatedSymbol,
    #[error(
        "equation-first differential solvers do not support source domain conditions for this form"
    )]
    UnsupportedDomain,
    #[error("derivatives must use the arguments of func")]
    UnknownVariable,
    #[error("derivative order must be a positive integer no greater than {0}")]
    InvalidOrder(usize),
    #[error("equation must be linear in func and its derivatives at the given arguments")]
    Nonlinear,
}

/// Coefficients of an equation in zero-residual form.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LinearDeCoefficients {
    pub dependent: Expr,
    /// Sparse coefficients indexed by (zero-based argument position, derivative order).
    pub derivatives: BTreeMap<(usize, usize), Expr>,
    pub independent: Expr,
}

/// Split a residual into terms linear in `function` and its formal derivatives.
/// Source guards are rejected except for the nonzero independent variable of
/// a homogeneous Euler equation, whose solver restores that restriction.
pub fn linear_de_coefficients(
    residual: &Expr,
    function: &Expr,
    limits: LinearDeLimits,
) -> Result<LinearDeCoefficients, LinearDeError> {
    let mut dependent = DependentFunction::new(function, limits)?;
    let mut coefficients = match (dependent.variables, residual.domain_conditions()) {
        (_, []) => dependent.try_fold(residual)?.terms,
        ([x], [DomainCondition::NonZero(denominator)]) if x == denominator => {
            let form = dependent.try_fold(&residual.without_conditions())?.terms;
            clear_euler_denominator(form, x).ok_or(LinearDeError::UnsupportedDomain)?
        }
        _ => return Err(LinearDeError::UnsupportedDomain),
    };
    let independent = coefficients
        .remove(&Coefficient::Independent)
        .unwrap_or_else(|| Expr::integer(0));
    let dependent = coefficients
        .remove(&Coefficient::Dependent)
        .unwrap_or_else(|| Expr::integer(0));
    let mut derivatives = BTreeMap::new();
    for (key, value) in coefficients {
        check_cancelled()?;
        let Coefficient::Derivative { argument, order } = key else {
            unreachable!("only derivative coefficients remain");
        };
        derivatives.insert((argument, order), value);
    }
    Ok(LinearDeCoefficients {
        dependent,
        derivatives,
        independent,
    })
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum Coefficient {
    Independent,
    Dependent,
    Derivative { argument: usize, order: usize },
}

struct DependentFunction<'a> {
    application: &'a Expr,
    name: &'a str,
    variables: &'a [Expr],
    limits: LinearDeLimits,
}

// Absent coefficients are exact zeros.
type LinearForm = BTreeMap<Coefficient, Expr>;

fn clear_euler_denominator(mut coefficients: LinearForm, x: &Expr) -> Option<LinearForm> {
    let derivative = Coefficient::Derivative {
        argument: 0,
        order: 1,
    };
    let a = coefficients.remove(&derivative)?;
    let b_over_x = coefficients.remove(&Coefficient::Dependent)?;
    a.as_rational()?;
    if a.is_zero() || !coefficients.is_empty() || b_over_x.as_rational().is_some() {
        return None;
    }
    let b = Expr::mul([b_over_x, x.clone()]).without_conditions();
    b.as_rational()?;
    // The homogeneous Euler solver restores x != 0, including for nonnegative powers.
    Some(LinearForm::from([
        (derivative, Expr::mul([a, x.clone()])),
        (Coefficient::Dependent, b),
    ]))
}

impl<'a> DependentFunction<'a> {
    fn new(application: &'a Expr, limits: LinearDeLimits) -> Result<Self, LinearDeError> {
        let ExprView::Function { function, args } = application.view() else {
            return Err(LinearDeError::NotApplied);
        };
        if args.is_empty() || args.iter().any(|arg| arg.as_symbol().is_none()) {
            return Err(LinearDeError::InvalidArguments);
        }
        let name = function.name();
        let mut distinct = BTreeSet::new();
        for arg in args {
            check_cancelled()?;
            if arg.as_symbol().is_some_and(|symbol| symbol.name() == name) || !distinct.insert(arg)
            {
                return Err(LinearDeError::RepeatedSymbol);
            }
        }
        if !application.domain_conditions().is_empty() {
            return Err(LinearDeError::UnsupportedDomain);
        }
        Ok(Self {
            application,
            name,
            variables: args,
            limits,
        })
    }

    fn atom(&self, node: &Expr) -> Result<(Coefficient, Expr), LinearDeError> {
        if let ExprView::Function {
            function,
            args: [application, variable, order],
        } = node.view()
            && function.name() == FORMAL_DERIVATIVE_HEAD
            && application == self.application
        {
            let argument = self
                .variables
                .iter()
                .position(|arg| arg == variable)
                .ok_or(LinearDeError::UnknownVariable)?;
            let max_order = self.limits.max_order;
            let order = order
                .as_rational()
                .filter(|value| value.is_integer())
                .and_then(|value| value.numer().to_usize())
                .filter(|order| (1..=max_order).contains(order))
                .ok_or(LinearDeError::InvalidOrder(max_order))?;
            return Ok((
                Coefficient::Derivative { argument, order },
                Expr::integer(1),
            ));
        }
        if node == self.application && self.name != FORMAL_DERIVATIVE_HEAD {
            return Ok((Coefficient::Dependent, Expr::integer(1)));
        }
        for part in node.subexprs() {
            check_cancelled()?;
            if matches!(part.view(), ExprView::Function { function, .. } if function.name() == self.name)
            {
                return Err(LinearDeError::Nonlinear);
            }
        }
        Ok((Coefficient::Independent, node.clone()))
    }
}

#[derive(Clone)]
struct FoldedForm {
    terms: LinearForm,
    depth: usize,
    visits: usize,
}

impl TryFold for DependentFunction<'_> {
    type Output = FoldedForm;
    type Error = LinearDeError;

    fn shortcut(&mut self, node: &Expr) -> Result<Option<FoldedForm>, LinearDeError> {
        if self.limits.max_depth == 0 || self.limits.max_visits == 0 {
            return Err(LinearDeError::ExpressionLimit);
        }
        if matches!(node.view(), ExprView::Add(_) | ExprView::Mul(_)) {
            return Ok(None);
        }
        Ok(Some(FoldedForm {
            terms: LinearForm::from([self.atom(node)?]),
            depth: 1,
            visits: 1,
        }))
    }

    fn fold(
        &mut self,
        node: &Expr,
        children: Vec<FoldedForm>,
    ) -> Result<FoldedForm, LinearDeError> {
        // Shared subtrees contribute once per edge to a caller’s expression budget,
        // even though the DAG fold computes their coefficients only once.
        let mut depth = 1;
        let mut visits = 1usize;
        for child in &children {
            check_cancelled()?;
            depth = depth.max(child.depth.saturating_add(1));
            visits = visits.saturating_add(child.visits);
            if depth > self.limits.max_depth || visits > self.limits.max_visits {
                return Err(LinearDeError::ExpressionLimit);
            }
        }
        let forms = children.into_iter().map(|child| child.terms);
        let terms = match node.view() {
            ExprView::Add(_) => add_forms(forms)?,
            ExprView::Mul(_) => multiply_forms(forms)?,
            _ => unreachable!("atomic terms resolved before descent"),
        };
        Ok(FoldedForm {
            terms,
            depth,
            visits,
        })
    }
}

fn add_forms(forms: impl Iterator<Item = LinearForm>) -> Result<LinearForm, LinearDeError> {
    let mut coefficients = LinearForm::new();
    for (key, value) in forms.flatten() {
        check_cancelled()?;
        coefficients
            .entry(key)
            .and_modify(|previous| {
                *previous = Expr::add([previous.clone(), value.clone()]);
            })
            .or_insert(value);
    }
    coefficients.retain(|_, value| !value.is_zero());
    Ok(coefficients)
}

fn multiply_forms(forms: impl Iterator<Item = LinearForm>) -> Result<LinearForm, LinearDeError> {
    let mut linear = None;
    let mut constants = Vec::new();
    for mut coefficients in forms {
        check_cancelled()?;
        if coefficients
            .keys()
            .all(|key| *key == Coefficient::Independent)
        {
            constants.push(
                coefficients
                    .remove(&Coefficient::Independent)
                    .unwrap_or_else(|| Expr::integer(0)),
            );
        } else if linear.replace(coefficients).is_some() {
            return Err(LinearDeError::Nonlinear);
        }
    }
    let scale = Expr::mul(constants);
    let Some(mut coefficients) = linear else {
        return Ok(LinearForm::from([(Coefficient::Independent, scale)]));
    };
    for value in coefficients.values_mut() {
        check_cancelled()?;
        *value = Expr::mul([scale.clone(), value.clone()]);
    }
    coefficients.retain(|_, value| !value.is_zero());
    Ok(coefficients)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_only_a_genuine_homogeneous_euler_denominator() {
        let x = Expr::symbol("x");
        let derivative = Coefficient::Derivative {
            argument: 0,
            order: 1,
        };
        let terms = |coefficient| {
            LinearForm::from([
                (derivative, Expr::integer(2)),
                (Coefficient::Dependent, coefficient),
            ])
        };
        let normalized = clear_euler_denominator(
            terms(Expr::mul([
                Expr::integer(4),
                Expr::pow(x.clone(), -1).unwrap(),
            ])),
            &x,
        )
        .unwrap();
        assert_eq!(
            normalized[&derivative],
            Expr::mul([Expr::integer(2), x.clone()])
        );
        assert_eq!(normalized[&Coefficient::Dependent], Expr::integer(4));
        assert!(clear_euler_denominator(terms(Expr::integer(4)), &x).is_none());
        assert!(clear_euler_denominator(terms(Expr::pow(x.clone(), -2).unwrap()), &x).is_none());
    }

    #[test]
    fn extracts_partial_derivatives_by_argument_and_order() {
        let x = Expr::symbol("x");
        let t = Expr::symbol("t");
        let u = Expr::apply("u", [x.clone(), t.clone()]);
        let derivative = |arg, order: i32| {
            Expr::apply(
                FORMAL_DERIVATIVE_HEAD,
                [u.clone(), arg, Expr::integer(order)],
            )
        };
        let equation = Expr::add([
            derivative(t, 1),
            Expr::mul([Expr::integer(3), derivative(x, 2)]),
            u.clone(),
            Expr::integer(-7),
        ]);
        let result = linear_de_coefficients(&equation, &u, LinearDeLimits::default()).unwrap();
        assert_eq!(result.dependent, Expr::integer(1));
        assert_eq!(result.independent, Expr::integer(-7));
        assert_eq!(
            result.derivatives,
            BTreeMap::from([((0, 2), Expr::integer(3)), ((1, 1), Expr::integer(1))])
        );
        let first = LinearDeLimits::default().with_max_order(1);
        assert_eq!(
            linear_de_coefficients(&equation, &u, first),
            Err(LinearDeError::InvalidOrder(1))
        );
    }

    #[test]
    fn expression_budget_counts_only_terms_of_the_linear_form() {
        let y = Expr::apply("y", [Expr::symbol("x")]);
        let residual = Expr::add([y.clone(), Expr::integer(1)]);
        let limits = LinearDeLimits::unbounded()
            .with_max_depth(2)
            .with_max_visits(3);
        assert!(linear_de_coefficients(&residual, &y, limits).is_ok());
        for restricted in [limits.with_max_depth(1), limits.with_max_visits(2)] {
            assert_eq!(
                linear_de_coefficients(&residual, &y, restricted),
                Err(LinearDeError::ExpressionLimit)
            );
        }
    }

    #[test]
    fn deep_linear_residuals_are_iterative_and_cancellable() {
        let y = Expr::apply("y", [Expr::symbol("x")]);
        let mut residual = y.clone();
        for _ in 0..130 {
            residual = Expr::mul([Expr::integer(2), Expr::add([residual, Expr::integer(1)])]);
        }
        let limits = LinearDeLimits::default();
        let result = linear_de_coefficients(&residual, &y, limits).unwrap();
        assert_eq!(result.dependent, Expr::pow(Expr::integer(2), 130).unwrap());
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let result =
            symrs_core::with_cancellation(&token, || linear_de_coefficients(&residual, &y, limits));
        assert!(matches!(result, Err(LinearDeError::Cancelled(_))));
    }
}
