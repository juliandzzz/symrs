//! Exact asymptotic comparison in real exponential, power, and logarithmic scales.

use crate::transform::{TransformError, TransformLimits, preflight_endpoint};
use crate::{Assumptions, DomainCondition, Expr, ExprView, RationalFunction, Symbol};
use num_traits::Signed;

mod proof;

pub(super) use super::super::transseries::Failure;
use super::super::transseries::{Result, coefficient::Coefficients, evaluator::Evaluator};

pub(super) enum Proof {
    Limit {
        value: Value,
        leading_term: Option<Expr>,
        remainder_order: Option<Expr>,
        expanded_through: usize,
        checked_domain_conditions: Vec<DomainCondition>,
        used_asymptotic_path: bool,
        exponential_argument: bool,
    },
    NoApproach(DomainCondition),
}

pub(super) enum Value {
    Finite(Expr),
    PositiveInfinity,
    NegativeInfinity,
}

pub(super) fn analyze(
    expression: &Expr,
    variable: &Symbol,
    local_sign: i8,
    max_order: usize,
    work: usize,
    conditions: &[DomainCondition],
    assumptions: &Assumptions,
) -> Result<Proof> {
    let mut has_supported_head = false;
    expression.visit_unique(|node| match node.view() {
        ExprView::RationalPow { .. } => has_supported_head = true,
        ExprView::Function { function, .. } => {
            has_supported_head |= matches!(
                function.name(),
                "exp"
                    | "log"
                    | "real_power"
                    | "sqrt"
                    | "Sqrt"
                    | "sin"
                    | "cos"
                    | "erf"
                    | "Erf"
                    | "gamma"
                    | "Gamma"
                    | "ln_gamma"
                    | "log_gamma"
                    | "loggamma"
                    | "LogGamma"
                    | "Ei"
                    | "ExpIntegralEi"
                    | "erfc"
                    | "Erfc"
                    | "abs"
                    | "Abs"
                    | "atan"
                    | "arctan"
                    | "ArcTan"
                    | "tanh"
                    | "Tanh"
                    | "SinIntegral"
            );
        }
        _ => {}
    });
    let has_parameters = expression
        .free_symbols_iter()
        .any(|symbol| symbol != variable);
    if !has_supported_head && !has_parameters {
        return Err(Failure::Unsupported);
    }

    let normalized = if has_parameters {
        normalize_rational_value(expression, work)?
    } else {
        None
    };
    let expression = normalized.as_ref().unwrap_or(expression);
    let coefficients = match Coefficients::new(variable, assumptions, conditions)? {
        Ok(coefficients) => coefficients,
        Err(condition) => return Ok(Proof::NoApproach(condition)),
    };
    let mut evaluator = Evaluator::new(variable, local_sign, work, has_parameters, &coefficients);
    loop {
        crate::check_cancelled().map_err(|_| Failure::ResourceLimit)?;
        match proof::prove(
            &mut evaluator,
            &coefficients,
            expression,
            variable,
            conditions,
        ) {
            Err(Failure::NeedMoreTerms) if evaluator.refine(max_order) => {}
            result => return result,
        }
    }
}

fn normalize_rational_value(expression: &Expr, work: usize) -> Result<Option<Expr>> {
    let defaults = TransformLimits::default();
    let limits = TransformLimits {
        max_expression_nodes: work,
        ..defaults
    };
    let value = expression.without_conditions();
    // Preflight the field computation on its syntactic domain; the limit proof
    // independently checks the original source domain.
    let mut denominators = Vec::new();
    value.visit_unique(|node| {
        if let ExprView::Pow { base, exponent } = node.view()
            && exponent.is_negative()
        {
            denominators.extend(DomainCondition::canonical_nonzero(base));
        }
    });
    match preflight_endpoint(&value, &denominators, limits) {
        Ok(()) => {}
        Err(TransformError::Unsupported(_)) => return Ok(None),
        Err(TransformError::ResourceLimited(_)) => return Err(Failure::ResourceLimit),
        Err(_) => return Err(Failure::Unknown),
    }
    let normalized = RationalFunction::from_expr_algebraic(&value)
        .and_then(|value| value.to_expr())
        .map_err(|_| Failure::Unknown)?;
    if normalized.node_count() > work {
        return Err(Failure::ResourceLimit);
    }
    Ok(Some(normalized))
}
