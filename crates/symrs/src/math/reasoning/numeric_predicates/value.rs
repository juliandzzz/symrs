use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::ToPrimitive;
use symrs_algebra::GaussianRational;

use crate::math::rational_function::RationalFunction;
use crate::{Expr, ExprView};

use super::estimate::{estimate_difference, estimate_expression};
use super::{MAX_COEFFICIENT_BITS, MAX_EXPRESSION_DEPTH, MAX_EXPRESSION_NODES, MAX_INTEGER_POWER};

pub(super) fn exact_rational_value(expression: &Expr) -> Option<BigRational> {
    if let Some(value) = expression.as_rational() {
        return Some(value.clone());
    }
    let _estimate = estimate_expression(expression)?;
    RationalFunction::from_expr_algebraic(expression)
        .ok()?
        .as_rational()
}

pub(super) fn exact_gaussian_rational_value(expression: &Expr) -> Option<GaussianRational> {
    // Per-expression proof limits are stricter than the field evaluator’s arithmetic budget.
    let mut depths = HashMap::new();
    let mut pending = vec![(expression, 0)];
    while let Some((node, depth)) = pending.pop() {
        if depth > MAX_EXPRESSION_DEPTH || !node.domain_conditions().is_empty() {
            return None;
        }
        let id = node.value_node_id();
        if depths.get(&id).is_some_and(|&seen| seen >= depth) {
            continue;
        }
        depths.insert(id, depth);
        if depths.len() > MAX_EXPRESSION_NODES {
            return None;
        }
        if let ExprView::Pow { exponent, .. } = node.view()
            && exponent.magnitude().to_usize()? > MAX_INTEGER_POWER
        {
            return None;
        }
        pending.extend(node.children().iter().map(|child| (child, depth + 1)));
    }
    GaussianRational::from_expr_with_total_bit_budget(expression, MAX_COEFFICIENT_BITS).ok()
}

pub(super) fn exact_difference_value(left: &Expr, right: &Expr) -> Option<BigRational> {
    if let (Some(left), Some(right)) = (exact_rational_value(left), exact_rational_value(right)) {
        return Some(left - right);
    }
    let _estimate = estimate_difference(left, right)?;
    let left = RationalFunction::from_expr_algebraic(left).ok()?;
    let right = RationalFunction::from_expr_algebraic(right).ok()?;
    left.sub(&right).ok()?.as_rational()
}

pub(super) fn same_rational_function_value(left: &Expr, right: &Expr) -> Option<bool> {
    if left == right {
        return Some(true);
    }
    let _estimate = estimate_difference(left, right)?;
    let left = RationalFunction::from_expr_algebraic(left).ok()?;
    let right = RationalFunction::from_expr_algebraic(right).ok()?;
    Some(left == right)
}
