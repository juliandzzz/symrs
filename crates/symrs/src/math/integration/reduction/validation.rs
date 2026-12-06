use std::collections::{HashMap, HashSet};

use num_traits::{Signed, ToPrimitive};

use crate::math::{DifferentiationError, IntegrationError};
use crate::{Expr, ExprView};

use super::conditions::condition_arguments;
use super::normalizer::is_supported_constant_rational_power;
use super::{IntegrationReductionLimits, IntegrationReductionResource, ReductionCheckError};

pub(super) fn validate_expression_size(
    expression: &Expr,
    limits: IntegrationReductionLimits,
) -> Result<(), ReductionCheckError> {
    let mut pending = vec![(expression.clone(), 1usize)];
    let mut depths = HashMap::<Expr, usize>::new();
    while let Some((node, depth)) = pending.pop() {
        if depth > limits.max_expression_depth {
            return Err(ReductionCheckError::ResourceExhausted(
                IntegrationReductionResource::ExpressionDepth,
            ));
        }
        if depths.get(&node).is_some_and(|previous| *previous >= depth) {
            continue;
        }
        depths.insert(node.clone(), depth);
        if depths.len() > limits.max_expression_nodes {
            return Err(ReductionCheckError::ResourceExhausted(
                IntegrationReductionResource::ExpressionNodes,
            ));
        }
        if let ExprView::Pow { exponent, .. } = node.view()
            && exponent
                .abs()
                .to_u32()
                .is_none_or(|power| power > limits.max_integer_power)
        {
            return Err(ReductionCheckError::ResourceExhausted(
                IntegrationReductionResource::IntegerPower,
            ));
        }
        if let ExprView::RationalPow { base, exponent } = node.view()
            && !is_supported_constant_rational_power(base, exponent)
        {
            return Err(ReductionCheckError::UnsupportedVerification);
        }
        pending.extend(
            node.children()
                .iter()
                .cloned()
                .map(|child| (child, depth + 1)),
        );
        for condition in node.domain_conditions() {
            pending.extend(
                condition_arguments(std::slice::from_ref(condition))
                    .into_iter()
                    .map(|child| (child, depth + 1)),
            );
        }
    }
    Ok(())
}

pub(super) fn estimate_differentiation_work(
    expression: &Expr,
    limits: IntegrationReductionLimits,
) -> Result<usize, ReductionCheckError> {
    let mut pending = vec![expression.clone()];
    let mut visited = HashSet::new();
    let mut work = 0usize;
    while let Some(node) = pending.pop() {
        if !visited.insert(node.clone()) {
            continue;
        }
        let node_work = match node.view() {
            ExprView::Add(terms) => terms.len(),
            ExprView::Mul(factors) => factors.len().saturating_mul(factors.len()),
            _ => 1,
        };
        work = work.saturating_add(node_work);
        if work > limits.max_work {
            return Err(ReductionCheckError::ResourceExhausted(
                IntegrationReductionResource::Work,
            ));
        }
        pending.extend(node.children().iter().cloned());
    }
    Ok(work)
}

pub(super) fn map_differentiation_error(error: DifferentiationError) -> ReductionCheckError {
    match error {
        DifferentiationError::UnsupportedFunction { .. }
        | DifferentiationError::UnsupportedFunctionArity { .. }
        | DifferentiationError::Expression(_)
        | DifferentiationError::RationalPower(_) => ReductionCheckError::UnsupportedVerification,
    }
}

pub(super) fn backend_error_is_resource(error: &IntegrationError) -> bool {
    matches!(
        error,
        IntegrationError::ResourceLimit { .. } | IntegrationError::InvalidLimits
    )
}
