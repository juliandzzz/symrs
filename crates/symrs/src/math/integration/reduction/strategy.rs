use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;

use crate::math::{certify_factored_logarithmic_ratio, differentiate, remove_redundant_conditions};
use crate::{Expr, ExprView, RationalFunction, Symbol};

use super::conditions::{
    collect_expression_conditions, expression_is_one_plus_square, normalize_conditions,
};
use super::normalizer::{RadicalContext, normalize_expression, rational_divide};
use super::validation::{
    estimate_differentiation_work, map_differentiation_error, validate_expression_size,
};
use super::{
    IntegrationReductionLimits, NativeIntegrationFailure, NativeIntegrationStrategy,
    ReductionCandidate, ReductionCheckError, ResidualIntegral,
};

pub(super) fn select_strategy(
    integrand: &Expr,
    variable: &Symbol,
    limits: IntegrationReductionLimits,
    allow_rational_backend_residual: bool,
) -> Result<Option<(NativeIntegrationStrategy, ReductionCandidate)>, NativeIntegrationFailure> {
    if let Some(candidate) = logarithmic_by_parts_candidate(integrand, variable, limits)? {
        return Ok(Some((
            NativeIntegrationStrategy::LogarithmicByParts,
            candidate,
        )));
    }
    if let Some(candidate) = logarithmic_derivative_candidate(integrand, variable, limits)? {
        return Ok(Some((
            NativeIntegrationStrategy::LogarithmicDerivative,
            candidate,
        )));
    }
    if let Some(candidate) = factored_log_ratio_residual_candidate(integrand, variable, limits)? {
        return Ok(Some((
            NativeIntegrationStrategy::FactoredLogRatioResidual,
            candidate,
        )));
    }
    if allow_rational_backend_residual && bounded_rational_function(integrand, limits)?.is_some() {
        let candidate = candidate_with_inferred_conditions(
            integrand,
            Expr::integer(0),
            vec![ResidualIntegral::new(BigRational::one(), integrand.clone())],
            variable,
            limits,
        )?;
        return Ok(Some((
            NativeIntegrationStrategy::RationalBackendResidual,
            candidate,
        )));
    }
    if let Some(candidate) = additive_decomposition_candidate(integrand, variable, limits)? {
        return Ok(Some((
            NativeIntegrationStrategy::AdditiveDecomposition,
            candidate,
        )));
    }
    Ok(None)
}

fn additive_decomposition_candidate(
    integrand: &Expr,
    variable: &Symbol,
    limits: IntegrationReductionLimits,
) -> Result<Option<ReductionCandidate>, ReductionCheckError> {
    let ExprView::Add(terms) = integrand.view() else {
        return Ok(None);
    };
    if terms.len() < 2 || terms.len() > limits.max_residuals {
        return Ok(None);
    }
    let residuals = terms
        .iter()
        .cloned()
        .map(|term| ResidualIntegral::new(BigRational::one(), term))
        .collect();
    Ok(Some(candidate_with_inferred_conditions(
        integrand,
        Expr::integer(0),
        residuals,
        variable,
        limits,
    )?))
}

fn logarithmic_by_parts_candidate(
    integrand: &Expr,
    variable: &Symbol,
    limits: IntegrationReductionLimits,
) -> Result<Option<ReductionCandidate>, ReductionCheckError> {
    let Some(power) = logarithmic_monomial_power(integrand, variable) else {
        return Ok(None);
    };
    let x = Expr::symbol(variable.name());
    let log_x = Expr::apply("log", [x.clone()]);
    let x_squared = Expr::pow(x.clone(), BigInt::from(2))
        .map_err(|_| ReductionCheckError::UnsupportedVerification)?;
    let log_power = if power == 1 {
        log_x.clone()
    } else {
        Expr::pow(log_x.clone(), BigInt::from(power))
            .map_err(|_| ReductionCheckError::UnsupportedVerification)?
    };
    let half = Expr::rational(1, 2).map_err(|_| ReductionCheckError::UnsupportedVerification)?;
    let explicit = Expr::mul([half, x_squared, log_power]);
    let residual_integrand = if power == 1 { x } else { Expr::mul([x, log_x]) };
    let residual = ResidualIntegral::new(
        BigRational::new(-BigInt::from(power), BigInt::from(2)),
        residual_integrand,
    );
    Ok(Some(candidate_with_inferred_conditions(
        integrand,
        explicit,
        vec![residual],
        variable,
        limits,
    )?))
}

fn logarithmic_monomial_power(integrand: &Expr, variable: &Symbol) -> Option<u32> {
    let ExprView::Mul(factors) = integrand.view() else {
        return None;
    };
    if factors.len() != 2 {
        return None;
    }
    let variable_count = factors
        .iter()
        .filter(|factor| factor.as_symbol() == Some(variable))
        .count();
    if variable_count != 1 {
        return None;
    }
    let logarithm = factors
        .iter()
        .find(|factor| factor.as_symbol() != Some(variable))?;
    let (base, exponent) = match logarithm.view() {
        ExprView::Function { function, args } if function.name() == "log" && args.len() == 1 => {
            (logarithm, 1)
        }
        ExprView::Pow { base, exponent }
            if exponent == &BigInt::from(2)
                && matches!(base.view(), ExprView::Function { function, args } if function.name() == "log" && args.len() == 1) =>
        {
            (base, 2)
        }
        _ => return None,
    };
    let ExprView::Function { args, .. } = base.view() else {
        return None;
    };
    (args[0].as_symbol() == Some(variable)).then_some(exponent)
}

fn logarithmic_derivative_candidate(
    integrand: &Expr,
    variable: &Symbol,
    limits: IntegrationReductionLimits,
) -> Result<Option<ReductionCandidate>, ReductionCheckError> {
    let Some(function) = bounded_rational_function(integrand, limits)? else {
        return Ok(None);
    };
    let denominator = function.denominator();
    let argument = denominator.to_expr();
    let argument_rf = RationalFunction::from_polynomial(denominator.clone());
    validate_expression_size(&argument, limits)?;
    let differentiation_work = estimate_differentiation_work(&argument, limits)?;
    let derivative = match differentiate(&argument, variable) {
        Ok(derivative) => derivative,
        Err(_) => return Ok(None),
    };
    let Some(derivative_rf) = bounded_rational_function(&derivative, limits)? else {
        return Ok(None);
    };
    let mut budget = symrs_core::WorkGuard::with_limit(Some(limits.max_work));
    budget.charge(differentiation_work)?;
    let quotient = match rational_divide(&derivative_rf, &argument_rf, limits, &mut budget) {
        Ok(quotient) => quotient,
        Err(error @ ReductionCheckError::Cancelled(_)) => return Err(error),
        Err(ReductionCheckError::ResourceExhausted(resource)) => {
            return Err(ReductionCheckError::ResourceExhausted(resource));
        }
        Err(_) => return Ok(None),
    };
    if quotient.is_zero() {
        return Ok(None);
    }
    let scale = match rational_divide(&function, &quotient, limits, &mut budget) {
        Ok(scale) => scale.as_rational(),
        Err(error @ ReductionCheckError::Cancelled(_)) => return Err(error),
        Err(ReductionCheckError::ResourceExhausted(resource)) => {
            return Err(ReductionCheckError::ResourceExhausted(resource));
        }
        Err(_) => None,
    };
    let Some(scale) = scale else {
        return Ok(None);
    };
    let logarithm = if expression_is_one_plus_square(&argument, variable) {
        Expr::apply("log", [argument.clone()])
    } else {
        Expr::log_abs(argument.clone())
    };
    let explicit = if scale.is_one() {
        logarithm
    } else {
        Expr::mul([
            Expr::from_rational(scale).map_err(|_| ReductionCheckError::UnsupportedVerification)?,
            logarithm,
        ])
    };
    Ok(Some(candidate_with_inferred_conditions(
        integrand,
        explicit,
        Vec::new(),
        variable,
        limits,
    )?))
}

fn factored_log_ratio_residual_candidate(
    integrand: &Expr,
    variable: &Symbol,
    limits: IntegrationReductionLimits,
) -> Result<Option<ReductionCandidate>, ReductionCheckError> {
    let Ok(certificate) = certify_factored_logarithmic_ratio(integrand, variable) else {
        return Ok(None);
    };
    let ExprView::Add(terms) = certificate.target().view() else {
        return Ok(None);
    };
    let [explicit_contribution, _] = terms else {
        return Ok(None);
    };
    let explicit_contribution = explicit_contribution.clone();
    let explicit_derivative =
        differentiate(&explicit_contribution, variable).map_err(map_differentiation_error)?;
    let residual_integrand = Expr::add([
        integrand.clone(),
        Expr::mul([Expr::integer(-1), explicit_derivative]),
    ]);
    let mut candidate = candidate_with_inferred_conditions(
        integrand,
        explicit_contribution,
        vec![ResidualIntegral::new(
            BigRational::one(),
            residual_integrand,
        )],
        variable,
        limits,
    )?;
    candidate
        .required_conditions
        .extend(certificate.target().domain_conditions().iter().cloned());
    Ok(Some(candidate))
}

pub(super) fn bounded_rational_function(
    expression: &Expr,
    limits: IntegrationReductionLimits,
) -> Result<Option<RationalFunction>, ReductionCheckError> {
    if expression_contains_rational_power(expression) {
        return Ok(None);
    }
    validate_expression_size(expression, limits)?;
    let mut budget = symrs_core::WorkGuard::with_limit(Some(limits.max_work));
    let mut radical_context =
        RadicalContext::from_expressions(std::slice::from_ref(expression), expression);
    let normalized =
        match normalize_expression(expression, 0, limits, &mut budget, &mut radical_context) {
            Ok(normalized) => normalized,
            Err(ReductionCheckError::UnsupportedVerification) => return Ok(None),
            Err(error) => return Err(error),
        };
    Ok(normalized.rational_part().cloned())
}

fn expression_contains_rational_power(expression: &Expr) -> bool {
    let mut contains = false;
    expression.visit_unique(|node| {
        contains |= matches!(node.view(), ExprView::RationalPow { .. });
    });
    contains
}

pub(super) fn candidate_with_inferred_conditions(
    source: &Expr,
    explicit: Expr,
    residuals: Vec<ResidualIntegral>,
    variable: &Symbol,
    limits: IntegrationReductionLimits,
) -> Result<ReductionCandidate, ReductionCheckError> {
    let source_conditions = collect_expression_conditions(source, limits)?;
    let mut conditions = source_conditions.clone();
    conditions.extend(collect_expression_conditions(&explicit, limits)?);
    for residual in &residuals {
        conditions.extend(collect_expression_conditions(&residual.integrand, limits)?);
    }
    let normalized = normalize_conditions(conditions.into_iter().collect(), variable);
    let protected_source_conditions = normalized
        .iter()
        .filter(|condition| source_conditions.contains(*condition))
        .cloned()
        .collect::<Vec<_>>();
    let mut inferred_conditions = remove_redundant_conditions(&normalized);
    inferred_conditions.extend(protected_source_conditions);
    inferred_conditions.sort_unstable();
    inferred_conditions.dedup();
    Ok(ReductionCandidate::new(
        explicit,
        residuals,
        inferred_conditions,
    ))
}
