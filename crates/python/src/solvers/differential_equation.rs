//! Structural coefficient extraction for equation-first differential solvers.

use std::collections::BTreeMap;

use num_traits::ToPrimitive;
use pyo3::exceptions::{PyNotImplementedError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs::{Expr, ExprView};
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
    if !residual.inner.domain_conditions().is_empty()
        || !function.inner.domain_conditions().is_empty()
    {
        return Err(PyNotImplementedError::new_err(
            "equation-first differential solvers do not support source domain conditions",
        ));
    }
    let dependent = DependentFunction {
        application: &function.inner,
        name,
        variables: args,
    };
    let mut coefficients = py.detach(|| {
        let mut remaining = MAX_EXPRESSION_VISITS;
        dependent.linear_form(&residual.inner, 0, &mut remaining)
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
