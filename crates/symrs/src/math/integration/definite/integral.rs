use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::math::{
    IntegrationResource, RationalFunctionError,
    cert::{
        AnalyticError, AnalyticPrimitive, FormalPrimitive, ObstructionWitness, integrate_formal,
    },
    differentiate, integrate_native_with_limits, integrate_rational_with_limits,
};
use crate::{DomainCondition, Expr, ExprView, Polynomial, RationalFunction, Symbol};

use super::domain::{
    canonicalize_conditions, check_conditions_on_interval, denominator_divergence,
    map_real_algebraic_error,
};
use super::evaluation::{endpoint_difference, evaluate_rational_at};
use super::work::{
    Calculation, ComputationFailure, WorkMeter, check_degree, check_endpoint_bits,
    check_expression_bounds, check_expression_variables, check_rational_function,
    estimate_rational_degree, map_integration_error, map_native_failure, rational_resource,
};
use super::{
    DefiniteIntegralCertificate, DefiniteIntegralLimits, DefiniteIntegralMethod,
    DefiniteIntegralUnsupported, FiniteDefiniteIntegral,
};

pub(super) fn definite_integral_inner(
    integrand: &Expr,
    variable: &Symbol,
    lower: &BigRational,
    upper: &BigRational,
    limits: DefiniteIntegralLimits,
) -> Calculation<FiniteDefiniteIntegral> {
    if lower >= upper {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::InvalidInterval,
        ));
    }
    let mut meter = WorkMeter::new(limits.integration.max_work);
    check_expression_bounds(integrand, limits, &mut meter)?;
    check_endpoint_bits(lower, limits)?;
    check_endpoint_bits(upper, limits)?;
    if check_expression_variables(integrand, variable).is_err() {
        return parametric_rational_definite_integral(
            integrand, variable, lower, upper, limits, &mut meter,
        );
    }

    if let Some((numerator_degree, denominator_degree)) =
        estimate_rational_degree(integrand, limits, &mut meter)?
    {
        check_degree(numerator_degree, limits)?;
        check_degree(denominator_degree, limits)?;
    }

    let rational = match RationalFunction::from_expr_algebraic(integrand) {
        Ok(function) => Some(function),
        Err(RationalFunctionError::UnsupportedExpression(_)) => None,
        Err(RationalFunctionError::ExponentOverflow) => {
            return Err(ComputationFailure::ResourceLimit(rational_resource(
                IntegrationResource::Degree,
                limits.integration.rational_integration.max_degree,
            )));
        }
        Err(_) => None,
    };

    if let Some(function) = rational {
        check_rational_function(&function, variable, limits)?;
        if let Some(reason) = denominator_divergence(&function, lower, upper, limits, &mut meter)? {
            return Err(ComputationFailure::Divergent(reason));
        }
        let source_conditions =
            filter_removable_rational_conditions(integrand.domain_conditions(), variable)?;
        check_conditions_on_interval(
            &source_conditions,
            variable,
            lower,
            upper,
            limits,
            &mut meter,
        )?;

        if is_arctangent_family(&function, variable) {
            return arctangent_integral(
                &function,
                variable,
                lower,
                upper,
                source_conditions,
                limits,
                &mut meter,
            );
        }

        let integral = integrate_rational_with_limits(
            &function,
            variable,
            limits.integration.rational_integration,
        )
        .map_err(map_integration_error)?;
        // Use the reduced source only after the original nonremovable poles and
        // guards have been checked. The public formal conversion remains strict.
        let source = function
            .to_expr()
            .map_err(|_| DefiniteIntegralUnsupported::Integrand)?
            .with_conditions(source_conditions);
        let formal = FormalPrimitive::from_rational(&source, variable, integral)
            .map_err(map_formal_error)?;
        return finish_primitive(
            formal,
            lower,
            upper,
            DefiniteIntegralMethod::RationalBackend,
            limits,
            &mut meter,
        );
    }

    if let Some(sifted) =
        try_dirac_delta_sifting(integrand, variable, lower, upper, limits, &mut meter)?
    {
        return Ok(sifted);
    }

    let formal = if limits.integration == crate::math::IntegrationReductionLimits::unbounded() {
        integrate_formal(integrand, variable).map_err(map_formal_error)?
    } else {
        let execution = integrate_native_with_limits(integrand, variable, limits.integration);
        let certificate = execution.outcome().as_ref().map_err(map_native_failure)?;
        let expression = certificate
            .expression()
            .with_conditions(certificate.validity_conditions().iter().cloned());
        FormalPrimitive::certify(integrand, variable, expression).map_err(map_formal_error)?
    };
    finish_primitive(
        formal,
        lower,
        upper,
        DefiniteIntegralMethod::NativeAntiderivative,
        limits,
        &mut meter,
    )
}

fn finish_primitive(
    formal: FormalPrimitive,
    lower: &BigRational,
    upper: &BigRational,
    method: DefiniteIntegralMethod,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<FiniteDefiniteIntegral> {
    check_expression_bounds(formal.expression(), limits, meter)?;
    let validity_conditions = formal.validity_conditions().to_vec();
    if !formal.expression().subexprs().any(|node| {
        matches!(
            node.view(),
            ExprView::Function { .. } | ExprView::RationalPow { .. }
        )
    }) {
        check_conditions_on_interval(
            &validity_conditions,
            formal.variable(),
            lower,
            upper,
            limits,
            meter,
        )?;
        let value = endpoint_difference(
            formal.expression(),
            formal.variable(),
            lower,
            upper,
            limits,
            meter,
        )?;
        return Ok(make_finite(
            value,
            formal.into_expression(),
            lower,
            upper,
            method,
            validity_conditions,
        ));
    }
    let continuation = AnalyticPrimitive::on_real_interval_with_limits(
        &formal,
        lower.clone(),
        upper.clone(),
        limits.real_algebraic,
    )
    .map_err(map_analytic_error)?;
    let value = continuation
        .definite_integral()
        .map_err(map_analytic_error)?;
    check_expression_bounds(&value, limits, meter)?;
    let mut result = make_finite(
        value,
        formal.into_expression(),
        lower,
        upper,
        method,
        validity_conditions,
    );
    result.certificate.branch_jumps = continuation
        .branch_jumps()
        .iter()
        .map(|jump| (jump.point().to_root_of(), jump.correction().clone()))
        .collect();
    Ok(result)
}

fn map_analytic_error(error: AnalyticError) -> ComputationFailure {
    match error {
        AnalyticError::Algebraic(error) => map_real_algebraic_error(error),
        AnalyticError::InvalidCertificate => {
            DefiniteIntegralUnsupported::CertificateMismatch.into()
        }
        AnalyticError::Cancelled(error)
        | AnalyticError::Enclosure(symrs_algebra::ball::Error::Cancelled(error)) => error.into(),
        _ => DefiniteIntegralUnsupported::UncertifiedDomain.into(),
    }
}

pub(super) fn map_formal_error(error: ObstructionWitness) -> ComputationFailure {
    match error {
        ObstructionWitness::Integration(error) => map_integration_error(error),
        ObstructionWitness::Cancelled(error) => error.into(),
        ObstructionWitness::UnverifiedDerivative => {
            DefiniteIntegralUnsupported::CertificateMismatch.into()
        }
        _ => DefiniteIntegralUnsupported::Integrand.into(),
    }
}

fn try_dirac_delta_sifting(
    integrand: &Expr,
    variable: &Symbol,
    lower: &BigRational,
    upper: &BigRational,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<Option<FiniteDefiniteIntegral>> {
    let bare = integrand.without_conditions();
    let factors: &[Expr] = match bare.view() {
        ExprView::Mul(items) => items,
        _ => std::slice::from_ref(&bare),
    };
    let mut delta_arg: Option<&Expr> = None;
    let mut weight_factors = Vec::new();
    for factor in factors {
        if let ExprView::Function { function, args } = factor.view()
            && function.name() == "DiracDelta"
        {
            if delta_arg.is_some() || args.len() != 1 {
                return Err(ComputationFailure::Unsupported(
                    DefiniteIntegralUnsupported::Integrand,
                ));
            }
            delta_arg = Some(&args[0]);
        } else {
            weight_factors.push(factor.clone());
        }
    }
    let Some(delta_arg) = delta_arg else {
        return Ok(None);
    };
    if weight_factors.iter().any(|factor| {
        factor.subexprs().any(|node| {
            matches!(node.view(), ExprView::Function { function, .. } if function.name() == "DiracDelta")
        })
    }) {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::Integrand,
        ));
    }
    let mut validity_conditions = integrand.domain_conditions().to_vec();
    canonicalize_conditions(&mut validity_conditions);
    check_conditions_on_interval(&validity_conditions, variable, lower, upper, limits, meter)?;
    let arg_poly = Polynomial::from_expr(delta_arg)
        .map_err(|_| ComputationFailure::Unsupported(DefiniteIntegralUnsupported::Integrand))?;
    if arg_poly.variables() != [variable.clone()]
        || arg_poly.terms().map(|(e, _)| e[0]).max().unwrap_or(0) != 1
    {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::Integrand,
        ));
    }
    let mut slope = BigRational::zero();
    let mut constant = BigRational::zero();
    for (exps, coeff) in arg_poly.terms() {
        match exps[0] {
            0 => constant = coeff.clone(),
            1 => slope = coeff.clone(),
            _ => {
                return Err(ComputationFailure::Unsupported(
                    DefiniteIntegralUnsupported::Integrand,
                ));
            }
        }
    }
    if slope.is_zero() {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::Integrand,
        ));
    }
    let weight_expr = if weight_factors.is_empty() {
        Expr::integer(1)
    } else {
        Expr::mul(weight_factors)
    };
    let weight_poly = Polynomial::from_expr(&weight_expr)
        .map_err(|_| ComputationFailure::Unsupported(DefiniteIntegralUnsupported::Integrand))?;
    if weight_poly.variables().len() > 1
        || (weight_poly.variables().len() == 1 && &weight_poly.variables()[0] != variable)
    {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::OtherVariables,
        ));
    }
    let weight_degree = weight_poly
        .terms()
        .map(|(e, _)| e.first().copied().unwrap_or(0) as usize)
        .max()
        .unwrap_or(0);
    check_degree(weight_degree, limits)?;
    let root = -&constant / &slope;
    if &root == lower || &root == upper {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::Integrand,
        ));
    }
    let value = if &root < lower || &root > upper {
        Expr::integer(0)
    } else {
        let sampled = evaluate_rational_at(
            &RationalFunction::from_polynomial(weight_poly),
            variable,
            &root,
            limits,
            meter,
        )?;
        Expr::from_normalized_rational(sampled / slope.abs())
    };
    Ok(Some(make_finite(
        value,
        Expr::integer(0),
        lower,
        upper,
        DefiniteIntegralMethod::DiracDeltaSifting,
        validity_conditions,
    )))
}

fn make_finite(
    value: Expr,
    antiderivative: Expr,
    lower: &BigRational,
    upper: &BigRational,
    method: DefiniteIntegralMethod,
    validity_conditions: Vec<DomainCondition>,
) -> FiniteDefiniteIntegral {
    FiniteDefiniteIntegral {
        value,
        certificate: DefiniteIntegralCertificate {
            antiderivative,
            lower: lower.clone(),
            upper: upper.clone(),
            method,
            validity_conditions,
            branch_jumps: Vec::new(),
        },
    }
}

fn arctangent_integral(
    function: &RationalFunction,
    variable: &Symbol,
    lower: &BigRational,
    upper: &BigRational,
    source_conditions: Vec<DomainCondition>,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<FiniteDefiniteIntegral> {
    let antiderivative = arctangent_primitive(function, variable)?;
    let mut conditions = source_conditions;
    conditions.extend(antiderivative.domain_conditions().iter().cloned());
    canonicalize_conditions(&mut conditions);
    check_conditions_on_interval(&conditions, variable, lower, upper, limits, meter)?;
    let value = endpoint_difference(&antiderivative, variable, lower, upper, limits, meter)?;
    Ok(make_finite(
        value,
        antiderivative,
        lower,
        upper,
        DefiniteIntegralMethod::ArctangentFamily,
        conditions,
    ))
}

pub(super) fn arctangent_primitive(
    function: &RationalFunction,
    variable: &Symbol,
) -> Calculation<Expr> {
    let antiderivative = Expr::arctan(Expr::symbol(variable.name()));
    let derivative = differentiate(&antiderivative, variable).map_err(|_| {
        ComputationFailure::Unsupported(DefiniteIntegralUnsupported::CertificateMismatch)
    })?;
    let derivative = RationalFunction::from_expr_algebraic(&derivative).map_err(|_| {
        ComputationFailure::Unsupported(DefiniteIntegralUnsupported::CertificateMismatch)
    })?;
    if derivative != *function {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::CertificateMismatch,
        ));
    }
    Ok(antiderivative)
}

pub(super) fn is_arctangent_family(function: &RationalFunction, variable: &Symbol) -> bool {
    if function.numerator() != &Polynomial::one() {
        return false;
    }
    let denominator = function.denominator();
    if denominator.variables() != [variable.clone()] || denominator.term_count() != 2 {
        return false;
    }
    let mut constant = false;
    let mut square = false;
    for (exponents, coefficient) in denominator.terms() {
        match exponents {
            [0] if coefficient.is_one() => constant = true,
            [2] if coefficient.is_one() => square = true,
            _ => return false,
        }
    }
    constant && square
}

pub(super) fn filter_removable_rational_conditions(
    conditions: &[DomainCondition],
    variable: &Symbol,
) -> Calculation<Vec<DomainCondition>> {
    let mut kept = Vec::new();
    for condition in conditions {
        match condition {
            DomainCondition::NonZero(argument) => {
                if let Ok(rational) = RationalFunction::from_expr_algebraic(argument) {
                    if rational.numerator().is_zero() {
                        return Err(ComputationFailure::Unsupported(
                            DefiniteIntegralUnsupported::UncertifiedDomain,
                        ));
                    }
                    let depends_only_on_var = rational
                        .numerator()
                        .variables()
                        .iter()
                        .chain(rational.denominator().variables())
                        .all(|symbol| symbol == variable);
                    if depends_only_on_var {
                        // Nonzero univariate rational factors vanish only on a finite set.
                        continue;
                    }
                }
                kept.push(condition.clone());
            }
            _ => kept.push(condition.clone()),
        }
    }
    Ok(kept)
}

fn parametric_rational_definite_integral(
    integrand: &Expr,
    variable: &Symbol,
    lower: &BigRational,
    upper: &BigRational,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<FiniteDefiniteIntegral> {
    let function = match RationalFunction::from_expr_algebraic(integrand) {
        Ok(function) => function,
        Err(RationalFunctionError::ExponentOverflow) => {
            return Err(ComputationFailure::ResourceLimit(rational_resource(
                IntegrationResource::Degree,
                limits.integration.rational_integration.max_degree,
            )));
        }
        Err(_) => {
            return Err(ComputationFailure::Unsupported(
                DefiniteIntegralUnsupported::OtherVariables,
            ));
        }
    };
    let max_degree = limits.integration.rational_integration.max_degree;
    let degree_in_var = |poly: &Polynomial| -> usize {
        poly.variables()
            .iter()
            .position(|symbol| symbol == variable)
            .and_then(|idx| poly.terms().filter_map(|(e, _)| e.get(idx).copied()).max())
            .unwrap_or(0) as usize
    };
    let num_deg = degree_in_var(function.numerator());
    let den_deg = degree_in_var(function.denominator());
    check_degree(num_deg.min(max_degree.saturating_add(1)), limits)?;
    check_degree(den_deg.min(max_degree.saturating_add(1)), limits)?;

    let retained_conditions =
        filter_removable_rational_conditions(integrand.domain_conditions(), variable)?;
    let mut param_conditions = Vec::new();
    for condition in retained_conditions {
        let involves_var = match &condition {
            DomainCondition::NonZero(arg) => arg.contains_symbol(variable),
            DomainCondition::Predicate { args, .. } => {
                args.iter().any(|arg| arg.contains_symbol(variable))
            }
        };
        if involves_var {
            return Err(ComputationFailure::Unsupported(
                DefiniteIntegralUnsupported::UncertifiedDomain,
            ));
        }
        param_conditions.push(condition);
    }

    let denominator = function.denominator();
    if !denominator.variables().contains(variable) {
        return parametric_polynomial_over_param_denominator(
            &function,
            variable,
            lower,
            upper,
            param_conditions,
            meter,
        );
    }
    if denominator.variables() == [variable.clone()] {
        return parametric_univariate_denominator(
            &function,
            variable,
            lower,
            upper,
            param_conditions,
            limits,
            meter,
        );
    }
    Err(ComputationFailure::Unsupported(
        DefiniteIntegralUnsupported::OtherVariables,
    ))
}

fn pow_big_rational(base: &BigRational, exponent: u32) -> BigRational {
    let mut result = BigRational::one();
    let mut factor = base.clone();
    let mut power = exponent;
    while power > 0 {
        if power & 1 == 1 {
            result *= &factor;
        }
        power >>= 1;
        if power > 0 {
            factor = &factor * &factor;
        }
    }
    result
}

fn parametric_polynomial_over_param_denominator(
    function: &RationalFunction,
    variable: &Symbol,
    lower: &BigRational,
    upper: &BigRational,
    mut param_conditions: Vec<DomainCondition>,
    meter: &mut WorkMeter,
) -> Calculation<FiniteDefiniteIntegral> {
    let numerator = function.numerator();
    let denominator = function.denominator();
    let vars = numerator.variables();
    let var_index = vars.iter().position(|symbol| symbol == variable);
    let mut value_terms = Vec::new();
    let mut anti_terms = Vec::new();
    let var_expr = Expr::symbol(variable.name());
    for (exponents, coeff) in numerator.terms() {
        meter.step()?;
        let power = var_index
            .and_then(|idx| exponents.get(idx).copied())
            .unwrap_or(0);
        let next_power = power.checked_add(1).ok_or(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::EndpointValue,
        ))?;
        let mut param_factors = Vec::new();
        for (idx, &exp) in exponents.iter().enumerate() {
            if Some(idx) == var_index || exp == 0 {
                continue;
            }
            let factor = Expr::pow(Expr::symbol(vars[idx].name()), exp).map_err(|_| {
                ComputationFailure::Unsupported(DefiniteIntegralUnsupported::EndpointValue)
            })?;
            param_factors.push(factor);
        }
        let denom_int = BigRational::from_integer(BigInt::from(next_power));
        let weight = (pow_big_rational(upper, next_power) - pow_big_rational(lower, next_power))
            / &denom_int;
        if !weight.is_zero() {
            let coefficient = Expr::from_normalized_rational(coeff * &weight);
            value_terms.push(Expr::mul(
                std::iter::once(coefficient).chain(param_factors.iter().cloned()),
            ));
        }
        let anti_coefficient = Expr::from_normalized_rational(coeff / denom_int);
        let var_pow = Expr::pow(var_expr.clone(), next_power).map_err(|_| {
            ComputationFailure::Unsupported(DefiniteIntegralUnsupported::EndpointValue)
        })?;
        anti_terms.push(Expr::mul(
            std::iter::once(anti_coefficient)
                .chain(param_factors)
                .chain([var_pow]),
        ));
    }
    let value_poly = Polynomial::from_expr(&Expr::add(value_terms))
        .map_err(|_| ComputationFailure::Unsupported(DefiniteIntegralUnsupported::EndpointValue))?;
    let anti_poly = Polynomial::from_expr(&Expr::add(anti_terms))
        .map_err(|_| ComputationFailure::Unsupported(DefiniteIntegralUnsupported::EndpointValue))?;
    let value_rf = RationalFunction::new(value_poly, denominator.clone())
        .map_err(|_| ComputationFailure::Unsupported(DefiniteIntegralUnsupported::EndpointValue))?;
    let anti_rf = RationalFunction::new(anti_poly, denominator.clone())
        .map_err(|_| ComputationFailure::Unsupported(DefiniteIntegralUnsupported::EndpointValue))?;
    let mut value = value_rf
        .to_expr()
        .map_err(|_| ComputationFailure::Unsupported(DefiniteIntegralUnsupported::EndpointValue))?;
    let antiderivative = anti_rf
        .to_expr()
        .map_err(|_| ComputationFailure::Unsupported(DefiniteIntegralUnsupported::EndpointValue))?;
    if !denominator.variables().is_empty() {
        param_conditions.push(DomainCondition::NonZero(denominator.to_expr()));
    }
    canonicalize_conditions(&mut param_conditions);
    if !param_conditions.is_empty() {
        value = value.with_conditions(param_conditions.iter().cloned());
    }
    Ok(make_finite(
        value,
        antiderivative,
        lower,
        upper,
        DefiniteIntegralMethod::RationalBackend,
        param_conditions,
    ))
}

fn parametric_univariate_denominator(
    function: &RationalFunction,
    variable: &Symbol,
    lower: &BigRational,
    upper: &BigRational,
    mut param_conditions: Vec<DomainCondition>,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<FiniteDefiniteIntegral> {
    if let Some(reason) = denominator_divergence(function, lower, upper, limits, meter)? {
        return Err(ComputationFailure::Divergent(reason));
    }
    let numerator = function.numerator();
    let denominator = function.denominator();
    let vars = numerator.variables();
    let var_index = vars.iter().position(|symbol| symbol == variable);
    let var_expr = Expr::symbol(variable.name());
    let mut grouped: BTreeMap<Vec<(usize, u32)>, Vec<Expr>> = BTreeMap::new();
    for (exponents, coeff) in numerator.terms() {
        meter.step()?;
        let power = var_index
            .and_then(|idx| exponents.get(idx).copied())
            .unwrap_or(0);
        let key = exponents
            .iter()
            .enumerate()
            .filter_map(|(idx, &exp)| {
                if Some(idx) == var_index || exp == 0 {
                    None
                } else {
                    Some((idx, exp))
                }
            })
            .collect::<Vec<_>>();
        let term = if power == 0 {
            Expr::from_normalized_rational(coeff.clone())
        } else {
            let vp = Expr::pow(var_expr.clone(), power).map_err(|_| {
                ComputationFailure::Unsupported(DefiniteIntegralUnsupported::EndpointValue)
            })?;
            Expr::mul([Expr::from_normalized_rational(coeff.clone()), vp])
        };
        grouped.entry(key).or_default().push(term);
    }
    let mut value_terms = Vec::new();
    let mut anti_terms = Vec::new();
    for (key, var_terms) in grouped {
        let num_poly = Polynomial::from_expr(&Expr::add(var_terms)).map_err(|_| {
            ComputationFailure::Unsupported(DefiniteIntegralUnsupported::EndpointValue)
        })?;
        let piece_rf = RationalFunction::new(num_poly, denominator.clone()).map_err(|_| {
            ComputationFailure::Unsupported(DefiniteIntegralUnsupported::EndpointValue)
        })?;
        let piece_expr = piece_rf.to_expr().map_err(|_| {
            ComputationFailure::Unsupported(DefiniteIntegralUnsupported::EndpointValue)
        })?;
        let piece = definite_integral_inner(&piece_expr, variable, lower, upper, limits)?;
        let mut param_factors = Vec::with_capacity(key.len());
        for (idx, exp) in key {
            let factor = Expr::pow(Expr::symbol(vars[idx].name()), exp).map_err(|_| {
                ComputationFailure::Unsupported(DefiniteIntegralUnsupported::EndpointValue)
            })?;
            param_factors.push(factor);
        }
        value_terms.push(Expr::mul(
            std::iter::once(piece.value().clone()).chain(param_factors.iter().cloned()),
        ));
        anti_terms.push(Expr::mul(
            std::iter::once(piece.certificate().antiderivative().clone()).chain(param_factors),
        ));
        param_conditions.extend(piece.certificate().validity_conditions().iter().cloned());
    }
    canonicalize_conditions(&mut param_conditions);
    let mut value = Expr::add(value_terms);
    if !param_conditions.is_empty() {
        value = value.with_conditions(param_conditions.iter().cloned());
    }
    Ok(make_finite(
        value,
        Expr::add(anti_terms),
        lower,
        upper,
        DefiniteIntegralMethod::RationalBackend,
        param_conditions,
    ))
}
