//! Structural coefficient extraction for equation-first differential solvers.

use std::collections::BTreeMap;

use num_traits::ToPrimitive;
use pyo3::exceptions::{PyNotImplementedError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs::{DomainCondition, Expr, ExprView};
use symrs_algebra::FactorizationLimits;

use crate::core::PyExpr;
use crate::core::programming::FORMAL_DERIVATIVE_HEAD;

const MAX_EXPRESSION_DEPTH: usize = 128;
const MAX_EXPRESSION_VISITS: usize = 16_384;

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
}

// Absent coefficients are exact zeros.
type LinearForm = BTreeMap<Coefficient, Expr>;
type PythonCoefficients = (PyExpr, BTreeMap<(usize, usize), PyExpr>, PyExpr);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_linear_de_coefficients, module)?)
}

#[pyfunction]
fn _linear_de_coefficients(
    py: Python<'_>,
    residual: &PyExpr,
    function: &PyExpr,
) -> PyResult<PythonCoefficients> {
    let ExprView::Function {
        function: head,
        args,
    } = function.inner.view()
    else {
        return Err(PyTypeError::new_err("func must be an applied function"));
    };
    if args.is_empty() || args.iter().any(|arg| arg.as_symbol().is_none()) {
        return Err(PyValueError::new_err(
            "func must be applied to independent symbols",
        ));
    }
    let name = head.name();
    if args.iter().enumerate().any(|(i, arg)| {
        arg.as_symbol().is_some_and(|symbol| symbol.name() == name) || args[..i].contains(arg)
    }) {
        return Err(PyValueError::new_err(
            "the dependent function and independent symbols must be distinct",
        ));
    }
    if !function.inner.domain_conditions().is_empty() {
        return Err(unsupported_domain());
    }
    let dependent = DependentFunction {
        application: &function.inner,
        name,
        variables: args,
    };
    let mut coefficients = py.detach(|| {
        let mut remaining = MAX_EXPRESSION_VISITS;
        let guards = residual.inner.domain_conditions();
        if guards.is_empty() {
            return dependent.linear_form(&residual.inner, 0, &mut remaining);
        }
        let ([x], [DomainCondition::NonZero(denominator)]) = (args, guards) else {
            return Err(unsupported_domain());
        };
        if x != denominator {
            return Err(unsupported_domain());
        }
        let coefficients =
            dependent.linear_form(&residual.inner.without_conditions(), 0, &mut remaining)?;
        clear_euler_denominator(coefficients, x).ok_or_else(unsupported_domain)
    })?;
    let mut take = |key| {
        PyExpr::from_expr(
            coefficients
                .remove(&key)
                .unwrap_or_else(|| Expr::integer(0)),
        )
    };
    let independent = take(Coefficient::Independent);
    let dependent = take(Coefficient::Dependent);
    let derivatives = coefficients
        .into_iter()
        .map(|(key, value)| {
            let Coefficient::Derivative { argument, order } = key else {
                unreachable!("only derivative coefficients remain");
            };
            ((argument, order), PyExpr::from_expr(value))
        })
        .collect();
    Ok((dependent, derivatives, independent))
}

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

fn unsupported_domain() -> PyErr {
    PyNotImplementedError::new_err(
        "equation-first differential solvers do not support source domain conditions for this form",
    )
}

impl DependentFunction<'_> {
    fn linear_form(
        &self,
        node: &Expr,
        depth: usize,
        remaining: &mut usize,
    ) -> PyResult<LinearForm> {
        if depth == MAX_EXPRESSION_DEPTH || *remaining == 0 {
            return Err(PyOverflowError::new_err(
                "differential equation expression limit",
            ));
        }
        *remaining -= 1;
        match node.view() {
            ExprView::Add(terms) => {
                let mut coefficients = LinearForm::new();
                for term in terms {
                    for (key, value) in self.linear_form(term, depth + 1, remaining)? {
                        coefficients
                            .entry(key)
                            .and_modify(|previous| {
                                *previous = Expr::add([previous.clone(), value.clone()]);
                            })
                            .or_insert(value);
                    }
                }
                coefficients.retain(|_, value| !value.is_zero());
                Ok(coefficients)
            }
            ExprView::Mul(factors) => {
                let mut linear = None;
                let mut constants = Vec::new();
                for factor in factors {
                    let mut coefficients = self.linear_form(factor, depth + 1, remaining)?;
                    let constant = coefficients.remove(&Coefficient::Independent);
                    if coefficients.is_empty() {
                        constants.push(constant.unwrap_or_else(|| Expr::integer(0)));
                    } else {
                        if linear.is_some() {
                            return Err(nonlinear_equation());
                        }
                        coefficients
                            .extend(constant.map(|value| (Coefficient::Independent, value)));
                        linear = Some(coefficients);
                    }
                }
                let scale = Expr::mul(constants);
                let Some(mut coefficients) = linear else {
                    return Ok(LinearForm::from([(Coefficient::Independent, scale)]));
                };
                for value in coefficients.values_mut() {
                    *value = Expr::mul([scale.clone(), value.clone()]);
                }
                coefficients.retain(|_, value| !value.is_zero());
                Ok(coefficients)
            }
            ExprView::Function { function, args } if function.name() == FORMAL_DERIVATIVE_HEAD => {
                if let [application, variable, order] = args
                    && application == self.application
                {
                    let argument = self
                        .variables
                        .iter()
                        .position(|arg| arg == variable)
                        .ok_or_else(|| {
                            PyNotImplementedError::new_err(
                                "derivatives must use the arguments of func",
                            )
                        })?;
                    let max_order = FactorizationLimits::default().max_degree;
                    let order = order
                        .as_rational()
                        .filter(|value| value.is_integer())
                        .and_then(|value| value.numer().to_usize())
                        .filter(|order| (1..=max_order).contains(order))
                        .ok_or_else(|| {
                            PyNotImplementedError::new_err(format!(
                                "derivative order must be a positive integer no greater than {max_order}",
                            ))
                        })?;
                    Ok(LinearForm::from([(
                        Coefficient::Derivative { argument, order },
                        Expr::integer(1),
                    )]))
                } else {
                    self.independent_term(node)
                }
            }
            _ if node == self.application => Ok(LinearForm::from([(
                Coefficient::Dependent,
                Expr::integer(1),
            )])),
            _ => self.independent_term(node),
        }
    }

    fn independent_term(&self, node: &Expr) -> PyResult<LinearForm> {
        let mut dependent = false;
        node.visit_unique(|part| {
            dependent |= matches!(part.view(), ExprView::Function { function, .. } if function.name() == self.name);
        });
        if dependent {
            Err(nonlinear_equation())
        } else {
            Ok(LinearForm::from([(Coefficient::Independent, node.clone())]))
        }
    }
}

fn nonlinear_equation() -> PyErr {
    PyNotImplementedError::new_err(
        "equation must be linear in func and its derivatives at the given arguments",
    )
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
}
