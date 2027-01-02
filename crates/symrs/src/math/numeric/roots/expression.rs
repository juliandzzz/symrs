//! Inspect the guarded expression DAG once before expanding the polynomial.

use std::collections::HashMap;

use num_traits::ToPrimitive;

use crate::{DomainCondition, Expr, ExprView, Symbol};

use super::{
    MAX_NUMERICAL_ROOT_DEGREE, MAX_NUMERICAL_ROOT_EXPRESSION_DEPTH,
    MAX_NUMERICAL_ROOT_EXPRESSION_NODES, NumericalRootError, NumericalRootResource,
};

pub(super) fn inspect_expression(
    expression: &Expr,
    variable: &Symbol,
) -> Result<(), NumericalRootError> {
    let mut inspection = Inspection {
        variable,
        degrees: HashMap::new(),
        polynomial: expression.is_unguarded_polynomial(),
    };
    inspection.visit(expression, 0)?;
    Ok(())
}

struct Inspection<'a> {
    variable: &'a Symbol,
    degrees: HashMap<usize, usize>,
    polynomial: bool,
}

impl Inspection<'_> {
    fn visit(&mut self, node: &Expr, depth: usize) -> Result<usize, NumericalRootError> {
        crate::check_cancelled()?;
        if depth > MAX_NUMERICAL_ROOT_EXPRESSION_DEPTH {
            return Err(NumericalRootError::ResourceLimit {
                resource: NumericalRootResource::ExpressionDepth,
                limit: MAX_NUMERICAL_ROOT_EXPRESSION_DEPTH,
            });
        }
        let id = node.value_node_id();
        if let Some(&degree) = self.degrees.get(&id) {
            return Ok(degree);
        }
        let child_depth = depth + 1;
        for condition in node.domain_conditions() {
            let args = match condition {
                DomainCondition::NonZero(arg) => std::slice::from_ref(arg),
                DomainCondition::Predicate { args, .. } => args.as_ref(),
            };
            for arg in args {
                self.visit(arg, child_depth)?;
            }
        }
        let degree = match node.view() {
            ExprView::Rational(_) => 0,
            ExprView::Symbol(symbol) if symbol == self.variable => 1,
            ExprView::Symbol(symbol) => {
                return Err(NumericalRootError::OtherVariable {
                    name: symbol.name().to_owned(),
                });
            }
            ExprView::Mul(factors) if self.polynomial => {
                let mut degree = 0usize;
                for factor in factors {
                    degree = degree
                        .checked_add(self.visit(factor, child_depth)?)
                        .ok_or(DEGREE_LIMIT)?;
                }
                degree
            }
            ExprView::Pow { base, exponent } if self.polynomial => {
                let degree = self.visit(base, child_depth)?;
                degree
                    .checked_mul(exponent.to_usize().ok_or(DEGREE_LIMIT)?)
                    .ok_or(DEGREE_LIMIT)?
            }
            _ => {
                let mut degree = 0;
                for child in node.children() {
                    degree = degree.max(self.visit(child, child_depth)?);
                }
                degree
            }
        };
        if degree > MAX_NUMERICAL_ROOT_DEGREE {
            return Err(DEGREE_LIMIT);
        }
        if self.degrees.len() == MAX_NUMERICAL_ROOT_EXPRESSION_NODES {
            return Err(NumericalRootError::ResourceLimit {
                resource: NumericalRootResource::ExpressionNodes,
                limit: MAX_NUMERICAL_ROOT_EXPRESSION_NODES,
            });
        }
        self.degrees.insert(id, degree);
        Ok(degree)
    }
}

const DEGREE_LIMIT: NumericalRootError = NumericalRootError::ResourceLimit {
    resource: NumericalRootResource::PolynomialDegree,
    limit: MAX_NUMERICAL_ROOT_DEGREE,
};
