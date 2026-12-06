#![allow(clippy::mutable_key_type)] // Expr keys only use a derived hash cache.

//! Definite integration combining exact kernel certification with rule-based Newton-Leibniz.

use std::collections::{BTreeMap, HashMap};

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::{
    Assumptions, DefiniteIntegralBound, DefiniteIntegralDivergence, DefiniteIntegralEndpoint,
    DefiniteIntegralError, DefiniteIntegralUnsupported, GeneralLimitOutcome, LimitDirection,
    LimitLimits, LimitTarget, LimitValue, Predicate, PredicateDecision,
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_NONNEGATIVE_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE, REAL_POWER_DOMAIN_PREDICATE, definite_integral_with_bounds,
    differentiate, limit_at_with_assumptions, simplify_full,
};
use symrs::{
    BinaryPrecision, Polynomial,
    ball::{BallEvalLimits, RealBall, enclose_expr, evaluate_expr},
};
use symrs_core::{DomainCondition, Expr, ExprView, Symbol, substitute};

use crate::verification::proves_exact_zero;
use crate::{IntegrateOptions, IntegrateOutcome, integrate};

/// Evaluates an exact definite integral over finite or infinite real bounds.
///
/// First delegates to [`definite_integral_with_bounds`]. When the integrand lies
/// outside the kernel's built-in primitive class, falls back to rule-based
/// antiderivative discovery with symbolic derivative verification, interior
/// continuity certification, and exact endpoint substitution or limits.
pub fn definite_integrate(
    integrand: &Expr,
    variable: &Symbol,
    lower: DefiniteIntegralBound<'_>,
    upper: DefiniteIntegralBound<'_>,
    assumptions: &Assumptions,
) -> Result<Expr, DefiniteIntegralError> {
    if let Some(result) = try_abs_split(integrand, variable, lower, upper, assumptions) {
        return result;
    }
    if let Some(result) = try_frullani(integrand, variable, lower, upper) {
        return result;
    }
    match definite_integral_with_bounds(integrand, variable, lower, upper, assumptions) {
        Ok(value) => Ok(value),
        Err(DefiniteIntegralError::Unsupported(
            DefiniteIntegralUnsupported::Integrand
            | DefiniteIntegralUnsupported::RationalDenominator
            | DefiniteIntegralUnsupported::UncertifiedDomain
            | DefiniteIntegralUnsupported::EndpointValue,
        )) => rule_newton_leibniz(integrand, variable, lower, upper, assumptions),
        Err(error) => Err(error),
    }
}

/// Splits a finite interval at the sign change of an affine absolute value.
fn try_abs_split(
    integrand: &Expr,
    variable: &Symbol,
    lower: DefiniteIntegralBound<'_>,
    upper: DefiniteIntegralBound<'_>,
    assumptions: &Assumptions,
) -> Option<Result<Expr, DefiniteIntegralError>> {
    let (lo, hi) = match (lower, upper) {
        (DefiniteIntegralBound::Finite(lo), DefiniteIntegralBound::Finite(hi)) => {
            (lo.without_conditions(), hi.without_conditions())
        }
        _ => return None,
    };
    let lo = lo.as_rational()?;
    let hi = hi.as_rational()?;
    let absolute = integrand.subexprs().find_map(|node| {
        let ExprView::Function { function, args } = node.view() else {
            return None;
        };
        (matches!(function.name(), "Abs" | "abs") && args.len() == 1)
            .then(|| (node.clone(), args[0].clone()))
    })?;
    let (node, argument) = absolute;
    let (slope, offset) = affine_rational(&argument, variable)?;
    if slope.is_zero() {
        return None;
    }
    let root = -offset / &slope;
    let replacement = if &root > lo && &root < hi {
        let sign = if slope.is_positive() {
            Expr::integer(-1)
        } else {
            Expr::integer(1)
        };
        let left = substitute(
            integrand,
            &HashMap::from([(node.clone(), Expr::mul([sign, argument.clone()]))]),
        )
        .ok()?;
        let right = substitute(
            integrand,
            &HashMap::from([(
                node,
                Expr::mul([
                    if slope.is_positive() {
                        Expr::integer(1)
                    } else {
                        Expr::integer(-1)
                    },
                    argument,
                ]),
            )]),
        )
        .ok()?;
        let split = DefiniteIntegralBound::Finite(&Expr::from_normalized_rational(root));
        let left_value = definite_integrate(
            &left,
            variable,
            DefiniteIntegralBound::Finite(&Expr::from_normalized_rational(lo.clone())),
            split,
            assumptions,
        );
        let right_value = definite_integrate(
            &right,
            variable,
            split,
            DefiniteIntegralBound::Finite(&Expr::from_normalized_rational(hi.clone())),
            assumptions,
        );
        return Some(match (left_value, right_value) {
            (Ok(left_value), Ok(right_value)) => Ok(Expr::add([left_value, right_value])),
            (Err(error), _) | (_, Err(error)) => Err(error),
        });
    } else {
        let positive = if slope.is_positive() {
            &root < lo
        } else {
            &root > hi
        };
        let sign = if positive {
            Expr::integer(1)
        } else {
            Expr::integer(-1)
        };
        Expr::mul([sign, argument])
    };
    let rewritten = substitute(integrand, &HashMap::from([(node, replacement)])).ok()?;
    Some(definite_integrate(
        &rewritten,
        variable,
        lower,
        upper,
        assumptions,
    ))
}

fn affine_rational(expression: &Expr, variable: &Symbol) -> Option<(BigRational, BigRational)> {
    let polynomial = Polynomial::from_expr(expression).ok()?;
    let mut slope = BigRational::zero();
    let mut offset = BigRational::zero();
    for (exponents, coefficient) in polynomial.terms() {
        match exponents {
            [] => offset = coefficient.clone(),
            [1] => slope = coefficient.clone(),
            _ => return None,
        }
    }
    match polynomial.variables() {
        [] => {}
        [symbol] if symbol == variable => {}
        _ => return None,
    }
    Some((slope, offset))
}

/// Evaluates a convergent Frullani integral of exponential differences over `[0, oo)`.
fn try_frullani(
    integrand: &Expr,
    variable: &Symbol,
    lower: DefiniteIntegralBound<'_>,
    upper: DefiniteIntegralBound<'_>,
) -> Option<Result<Expr, DefiniteIntegralError>> {
    if !matches!(upper, DefiniteIntegralBound::PositiveInfinity) {
        return None;
    }
    let DefiniteIntegralBound::Finite(lower) = lower else {
        return None;
    };
    if !lower.without_conditions().is_zero() {
        return None;
    }
    let plain = integrand.without_conditions();
    let ExprView::Mul(factors) = plain.view() else {
        return None;
    };
    let mut numerator = Vec::new();
    let mut has_reciprocal = false;
    for factor in factors {
        if is_reciprocal_variable(factor, variable) {
            if has_reciprocal {
                return None;
            }
            has_reciprocal = true;
        } else {
            numerator.push(factor.clone());
        }
    }
    if !has_reciprocal {
        return None;
    }
    let numerator = Expr::mul(numerator);
    let ExprView::Add(terms) = numerator.view() else {
        return None;
    };
    let mut total = BigRational::zero();
    let mut contributions = Vec::new();
    for term in terms {
        let (coefficient, rate) = exponential_decay_term(term, variable)?;
        total += &coefficient;
        contributions.push((coefficient, rate));
    }
    if !total.is_zero() {
        return None;
    }
    let mut value_terms = Vec::new();
    for (coefficient, rate) in contributions {
        let logarithm = Expr::apply("log", [Expr::from_normalized_rational(rate)]);
        value_terms.push(Expr::mul([
            Expr::integer(-1),
            Expr::from_normalized_rational(coefficient),
            logarithm,
        ]));
    }
    let value = simplify_full(&Expr::add(value_terms), Some(&Assumptions::new()));
    Some(Ok(value.without_conditions()))
}

fn is_reciprocal_variable(factor: &Expr, variable: &Symbol) -> bool {
    Expr::pow(Expr::symbol(variable.name()), -1)
        .ok()
        .is_some_and(|reciprocal| factor == &reciprocal.without_conditions())
}

fn exponential_decay_term(term: &Expr, variable: &Symbol) -> Option<(BigRational, BigRational)> {
    let factors = match term.view() {
        ExprView::Mul(factors) => factors.to_vec(),
        _ => vec![term.clone()],
    };
    let mut coefficient = BigRational::one();
    let mut rate = None;
    for factor in factors {
        if let ExprView::Function { function, args } = factor.view()
            && function.name() == "exp"
            && let [argument] = args
        {
            if rate.is_some() {
                return None;
            }
            let (slope, offset) = affine_rational(argument, variable)?;
            if !offset.is_zero() || !slope.is_negative() {
                return None;
            }
            rate = Some(-slope);
        } else {
            coefficient *= factor.without_conditions().as_rational()?;
        }
    }
    Some((coefficient, rate?))
}

fn rule_newton_leibniz(
    integrand: &Expr,
    variable: &Symbol,
    lower: DefiniteIntegralBound<'_>,
    upper: DefiniteIntegralBound<'_>,
    assumptions: &Assumptions,
) -> Result<Expr, DefiniteIntegralError> {
    let (var_conditions, mut guards): (Vec<_>, Vec<_>) = integrand
        .domain_conditions()
        .iter()
        .cloned()
        .partition(|condition| condition_depends_on(condition, variable));
    for bound in [lower, upper] {
        if let DefiniteIntegralBound::Finite(expr) = bound {
            if expr.contains_symbol(variable) {
                return Err(DefiniteIntegralUnsupported::VariableInBound.into());
            }
            guards.extend(expr.domain_conditions().iter().cloned());
        }
    }

    let facts = parameter_assumptions(assumptions, &guards)?;
    validate_bound_ordering(lower, upper, &facts)?;

    let body = integrand.without_conditions();
    let primitive = certified_rule_primitive(&body, variable, &facts)?;
    let interval_facts = open_interval_assumptions(variable, lower, upper, &facts)?;
    let proof = DomainProof::on_interval(&interval_facts, variable, lower, upper);
    verify_variable_conditions(&var_conditions, &proof)?;
    verify_continuous_on_interval(&body, variable, &proof)?;
    verify_continuous_on_interval(&primitive, variable, &proof)?;
    let primitive = resolve_interval_log_abs(&primitive, &proof);

    let upper_value = evaluate_endpoint(
        &primitive,
        variable,
        upper,
        DefiniteIntegralEndpoint::Upper,
        &facts,
    )?;
    let lower_value = evaluate_endpoint(
        &primitive,
        variable,
        lower,
        DefiniteIntegralEndpoint::Lower,
        &facts,
    )?;
    let difference = Expr::add([upper_value, Expr::mul([Expr::integer(-1), lower_value])]);
    let simplified = simplify_full(&difference, Some(&facts));
    let result_guards = simplified
        .domain_conditions()
        .iter()
        .filter(|condition| !condition_depends_on(condition, variable))
        .cloned()
        .chain(guards);
    Ok(simplified
        .without_conditions()
        .with_conditions(result_guards))
}

fn parameter_assumptions(
    assumptions: &Assumptions,
    guards: &[DomainCondition],
) -> Result<Assumptions, DefiniteIntegralError> {
    let mut facts = Assumptions::new();
    for (predicate, truth) in assumptions.facts() {
        facts.assume(predicate.clone(), truth)?;
    }
    for guard in guards {
        if let Some(predicate) = condition_to_predicate(guard) {
            facts.assume(predicate, true)?;
        }
    }
    Ok(facts)
}

fn validate_bound_ordering(
    lower: DefiniteIntegralBound<'_>,
    upper: DefiniteIntegralBound<'_>,
    facts: &Assumptions,
) -> Result<(), DefiniteIntegralError> {
    match (lower, upper) {
        (DefiniteIntegralBound::PositiveInfinity, _)
        | (_, DefiniteIntegralBound::NegativeInfinity) => {
            return Err(DefiniteIntegralUnsupported::InvalidInterval.into());
        }
        (DefiniteIntegralBound::Finite(lo), DefiniteIntegralBound::Finite(hi)) => {
            let lo = lo.without_conditions();
            let hi = hi.without_conditions();
            if lo == hi {
                return Err(DefiniteIntegralUnsupported::InvalidInterval.into());
            }
            if let (Some(a), Some(b)) = (lo.as_rational(), hi.as_rational())
                && a >= b
            {
                return Err(DefiniteIntegralUnsupported::InvalidInterval.into());
            }
            let gap = Expr::add([hi, Expr::mul([Expr::integer(-1), lo])]);
            if facts.decide(&Predicate::positive(gap)) == PredicateDecision::False {
                return Err(DefiniteIntegralUnsupported::InvalidInterval.into());
            }
        }
        _ => {}
    }
    Ok(())
}

fn certified_rule_primitive(
    body: &Expr,
    variable: &Symbol,
    facts: &Assumptions,
) -> Result<Expr, DefiniteIntegralError> {
    let result = integrate(body, variable, &IntegrateOptions::default())
        .map_err(|_| DefiniteIntegralError::Unsupported(DefiniteIntegralUnsupported::Integrand))?;
    let IntegrateOutcome::Solved(raw) = result.outcome() else {
        return Err(DefiniteIntegralUnsupported::Integrand.into());
    };
    let primitive = simplify_full(raw, Some(facts)).without_conditions();
    let derivative = differentiate(&primitive, variable).map_err(|_| {
        DefiniteIntegralError::Unsupported(DefiniteIntegralUnsupported::CertificateMismatch)
    })?;
    let residual = Expr::add([
        derivative.without_conditions(),
        Expr::mul([Expr::integer(-1), body.clone()]),
    ]);
    let simplified = simplify_full(&residual, Some(facts)).without_conditions();
    if !simplified.is_zero()
        && !proves_exact_zero(&residual)
        && (simplified == residual || !proves_exact_zero(&simplified))
    {
        return Err(DefiniteIntegralUnsupported::CertificateMismatch.into());
    }
    Ok(primitive)
}

fn open_interval_assumptions(
    variable: &Symbol,
    lower: DefiniteIntegralBound<'_>,
    upper: DefiniteIntegralBound<'_>,
    facts: &Assumptions,
) -> Result<Assumptions, DefiniteIntegralError> {
    let mut interval_facts = Assumptions::new();
    for (predicate, truth) in facts.facts() {
        if !predicate_contains_symbol(predicate, variable) {
            interval_facts.assume(predicate.clone(), truth)?;
        }
    }
    let var_expr = Expr::symbol(variable.name());
    let lower_nonneg = match lower {
        DefiniteIntegralBound::Finite(lo) => certifies_nonnegative(&lo.without_conditions(), facts),
        DefiniteIntegralBound::PositiveInfinity => true,
        DefiniteIntegralBound::NegativeInfinity => false,
    };
    let upper_nonneg = match upper {
        DefiniteIntegralBound::Finite(hi) => certifies_nonnegative(&hi.without_conditions(), facts),
        DefiniteIntegralBound::PositiveInfinity => true,
        DefiniteIntegralBound::NegativeInfinity => false,
    };
    if lower_nonneg && upper_nonneg {
        interval_facts.assume(Predicate::positive(var_expr.clone()), true)?;
    }
    let lower_nonpos = match lower {
        DefiniteIntegralBound::Finite(lo) => certifies_nonpositive(&lo.without_conditions(), facts),
        DefiniteIntegralBound::NegativeInfinity => true,
        DefiniteIntegralBound::PositiveInfinity => false,
    };
    let upper_nonpos = match upper {
        DefiniteIntegralBound::Finite(hi) => certifies_nonpositive(&hi.without_conditions(), facts),
        DefiniteIntegralBound::NegativeInfinity => true,
        DefiniteIntegralBound::PositiveInfinity => false,
    };
    if lower_nonpos && upper_nonpos {
        interval_facts.assume(Predicate::negative(var_expr), true)?;
    }
    Ok(interval_facts)
}

struct DomainProof<'a> {
    facts: &'a Assumptions,
    bindings: BTreeMap<Symbol, RealBall>,
    precision: BinaryPrecision,
}

impl<'a> DomainProof<'a> {
    fn new(facts: &'a Assumptions) -> Self {
        Self {
            facts,
            bindings: BTreeMap::new(),
            precision: BinaryPrecision::new(64).expect("valid domain enclosure precision"),
        }
    }

    fn on_interval(
        facts: &'a Assumptions,
        variable: &Symbol,
        lower: DefiniteIntegralBound<'_>,
        upper: DefiniteIntegralBound<'_>,
    ) -> Self {
        let mut proof = Self::new(facts);
        if let (DefiniteIntegralBound::Finite(lower), DefiniteIntegralBound::Finite(upper)) =
            (lower, upper)
            && let (Ok(lo), Ok(hi)) = (
                enclose_expr(&lower.without_conditions(), proof.precision),
                enclose_expr(&upper.without_conditions(), proof.precision),
            )
            && let Ok(range) = RealBall::from_bounds(lo.lower(), hi.upper(), proof.precision)
        {
            proof.bindings.insert(variable.clone(), range);
        }
        proof
    }

    fn positive(&self, expr: &Expr) -> bool {
        certifies_positive(expr, self.facts)
            || self.certify_range(expr, |range| range.lower().is_positive())
    }

    fn nonnegative(&self, expr: &Expr) -> bool {
        certifies_nonnegative(expr, self.facts)
            || self.certify_range(expr, |range| !range.lower().is_negative())
    }

    fn negative(&self, expr: &Expr) -> bool {
        certifies_negative(expr, self.facts)
            || self.certify_range(expr, |range| range.upper().is_negative())
    }

    fn nonpositive(&self, expr: &Expr) -> bool {
        certifies_nonpositive(expr, self.facts)
            || self.certify_range(expr, |range| !range.upper().is_positive())
    }

    fn nonzero(&self, expr: &Expr) -> bool {
        certifies_nonzero(expr, self.facts)
            || self.certify_range(expr, |range| !range.contains_zero())
    }

    fn closed_unit_interval(&self, expr: &Expr) -> bool {
        let neg_one = -BigRational::one();
        let one = BigRational::one();
        self.certify_range(expr, |range| {
            range.lower() >= neg_one && range.upper() <= one
        })
    }

    fn open_unit_interval(&self, expr: &Expr) -> bool {
        let neg_one = -BigRational::one();
        let one = BigRational::one();
        self.certify_range(expr, |range| range.lower() > neg_one && range.upper() < one)
    }

    fn at_least_one(&self, expr: &Expr) -> bool {
        let one = BigRational::one();
        self.certify_range(expr, |range| range.lower() >= one)
    }

    fn outside_closed_unit_interval(&self, expr: &Expr) -> bool {
        let neg_one = -BigRational::one();
        let one = BigRational::one();
        self.certify_range(expr, |range| range.lower() > one || range.upper() < neg_one)
    }

    // Outward rational enclosures prove sign/domain properties across the entire
    // interval; bounded bisection eliminates interval dependency overestimation
    // without ever relaxing soundness.
    fn certify_range(&self, expr: &Expr, holds: impl Fn(&RealBall) -> bool) -> bool {
        const MAX_SUBDIVISIONS: usize = 32;
        let plain = expr.without_conditions();
        let eval = |bindings: &BTreeMap<Symbol, RealBall>| {
            evaluate_expr(&plain, self.precision, bindings, BallEvalLimits::default()).ok()
        };
        if eval(&self.bindings).is_some_and(|range| holds(&range)) {
            return true;
        }
        if self.bindings.len() != 1 {
            return false;
        }
        let (variable, initial) = self
            .bindings
            .iter()
            .next()
            .expect("single interval binding");
        let two = BigRational::from_integer(2.into());
        let mut pending = vec![(initial.lower(), initial.upper())];
        let mut evaluated = 1usize;
        while let Some((lo, hi)) = pending.pop() {
            if lo == hi {
                return false;
            }
            if evaluated >= MAX_SUBDIVISIONS {
                return false;
            }
            let mid = (&lo + &hi) / &two;
            for (sub_lo, sub_hi) in [(lo, mid.clone()), (mid, hi)] {
                let Ok(ball) =
                    RealBall::from_bounds(sub_lo.clone(), sub_hi.clone(), self.precision)
                else {
                    return false;
                };
                let mut sub_bindings = BTreeMap::new();
                sub_bindings.insert(variable.clone(), ball);
                evaluated += 1;
                if !eval(&sub_bindings).is_some_and(|range| holds(&range)) {
                    pending.push((sub_lo, sub_hi));
                }
            }
        }
        true
    }
}

fn trigonometric_denominator(name: &str, argument: &Expr) -> Option<Expr> {
    let denominator = match name {
        "tan" | "Tan" | "sec" | "Sec" => "cos",
        "cot" | "Cot" | "csc" | "Csc" => "sin",
        _ => return None,
    };
    Some(Expr::apply(denominator, [argument.clone()]))
}

fn verify_variable_conditions(
    conditions: &[DomainCondition],
    proof: &DomainProof<'_>,
) -> Result<(), DefiniteIntegralError> {
    for condition in conditions {
        let certified = match condition {
            DomainCondition::NonZero(expr) => proof.nonzero(expr),
            DomainCondition::Predicate { name, args } if args.len() == 1 => match name.as_ref() {
                REAL_POSITIVE_DOMAIN_PREDICATE | "positive" => proof.positive(&args[0]),
                REAL_NONNEGATIVE_DOMAIN_PREDICATE
                | RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE
                | "nonnegative" => proof.nonnegative(&args[0]),
                "real.negative" | "negative" => proof.negative(&args[0]),
                "real.nonpositive" | "nonpositive" => proof.nonpositive(&args[0]),
                _ => false,
            },
            DomainCondition::Predicate { name, args }
                if name.as_ref() == REAL_POWER_DOMAIN_PREDICATE && args.len() == 2 =>
            {
                proof.positive(&args[0])
            }
            DomainCondition::Predicate { name, args }
                if name.as_ref() == "symrs::math::real_rational_power_domain"
                    && args.len() == 2 =>
            {
                match args[1].as_rational() {
                    Some(exp) if !exp.denom().bit(0) && !exp.is_positive() => {
                        proof.positive(&args[0])
                    }
                    Some(exp) if !exp.denom().bit(0) => proof.nonnegative(&args[0]),
                    Some(exp) if !exp.is_positive() => proof.nonzero(&args[0]),
                    Some(_) => true,
                    None => proof.positive(&args[0]),
                }
            }
            _ => false,
        };
        if !certified {
            return Err(DefiniteIntegralUnsupported::UncertifiedDomain.into());
        }
    }
    Ok(())
}

fn verify_continuous_on_interval(
    expr: &Expr,
    variable: &Symbol,
    proof: &DomainProof<'_>,
) -> Result<(), DefiniteIntegralError> {
    if !expr.contains_symbol(variable) {
        return Ok(());
    }
    match expr.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => Ok(()),
        ExprView::Add(terms) | ExprView::Mul(terms) => {
            for term in terms {
                verify_continuous_on_interval(term, variable, proof)?;
            }
            Ok(())
        }
        ExprView::Pow { base, exponent } => {
            verify_continuous_on_interval(base, variable, proof)?;
            if !exponent.is_positive() && !proof.nonzero(base) {
                return Err(DefiniteIntegralUnsupported::UncertifiedDomain.into());
            }
            Ok(())
        }
        ExprView::RationalPow { base, exponent } => {
            verify_continuous_on_interval(base, variable, proof)?;
            let even_denom = !exponent.denom().bit(0);
            if (!exponent.is_positive() || even_denom) && !proof.positive(base) {
                return Err(DefiniteIntegralUnsupported::UncertifiedDomain.into());
            }
            Ok(())
        }
        ExprView::Function { function, args } => {
            if let [argument] = args
                && let Some(denominator) = trigonometric_denominator(function.name(), argument)
            {
                verify_continuous_on_interval(argument, variable, proof)?;
                return if proof.nonzero(&denominator) {
                    Ok(())
                } else {
                    Err(DefiniteIntegralUnsupported::UncertifiedDomain.into())
                };
            }
            match (function.name(), args) {
                (
                    "sin" | "Sin" | "cos" | "Cos" | "exp" | "Exp" | "sinh" | "Sinh" | "cosh"
                    | "Cosh" | "tanh" | "Tanh" | "arctan" | "atan" | "ArcTan" | "arcsinh" | "asinh"
                    | "ArcSinh" | "erf" | "Erf" | "erfc" | "Erfc" | "erfi" | "Erfi" | "SinIntegral"
                    | "SinhIntegral" | "FresnelS" | "FresnelC",
                    [arg],
                ) => verify_continuous_on_interval(arg, variable, proof),
                ("sqrt" | "Sqrt" | "log" | "Log" | "ln", [arg]) => {
                    verify_continuous_on_interval(arg, variable, proof)?;
                    if !proof.positive(arg) {
                        return Err(DefiniteIntegralUnsupported::UncertifiedDomain.into());
                    }
                    Ok(())
                }
                ("log_abs", [arg]) => {
                    verify_continuous_on_interval(arg, variable, proof)?;
                    if !proof.nonzero(arg) {
                        return Err(DefiniteIntegralUnsupported::UncertifiedDomain.into());
                    }
                    Ok(())
                }
                ("asin" | "arcsin" | "ArcSin" | "acos" | "arccos" | "ArcCos", [arg]) => {
                    verify_continuous_on_interval(arg, variable, proof)?;
                    if !proof.closed_unit_interval(arg) {
                        return Err(DefiniteIntegralUnsupported::UncertifiedDomain.into());
                    }
                    Ok(())
                }
                ("atanh" | "arctanh" | "ArcTanh", [arg]) => {
                    verify_continuous_on_interval(arg, variable, proof)?;
                    if !proof.open_unit_interval(arg) {
                        return Err(DefiniteIntegralUnsupported::UncertifiedDomain.into());
                    }
                    Ok(())
                }
                ("acosh" | "arccosh" | "ArcCosh", [arg]) => {
                    verify_continuous_on_interval(arg, variable, proof)?;
                    if !proof.at_least_one(arg) {
                        return Err(DefiniteIntegralUnsupported::UncertifiedDomain.into());
                    }
                    Ok(())
                }
                ("acoth" | "arccoth" | "ArcCoth", [arg]) => {
                    verify_continuous_on_interval(arg, variable, proof)?;
                    if !proof.outside_closed_unit_interval(arg) {
                        return Err(DefiniteIntegralUnsupported::UncertifiedDomain.into());
                    }
                    Ok(())
                }
                ("real_power", [base, exponent]) => {
                    verify_continuous_on_interval(base, variable, proof)?;
                    verify_continuous_on_interval(exponent, variable, proof)?;
                    if !proof.positive(base) {
                        return Err(DefiniteIntegralUnsupported::UncertifiedDomain.into());
                    }
                    Ok(())
                }
                _ => Err(DefiniteIntegralUnsupported::UncertifiedDomain.into()),
            }
        }
    }
}

fn evaluate_endpoint(
    primitive: &Expr,
    variable: &Symbol,
    bound: DefiniteIntegralBound<'_>,
    endpoint: DefiniteIntegralEndpoint,
    facts: &Assumptions,
) -> Result<Expr, DefiniteIntegralError> {
    match bound {
        DefiniteIntegralBound::Finite(point) => {
            let point = point.without_conditions();
            if let Some(direct) = try_direct_endpoint(primitive, variable, &point, facts) {
                return Ok(direct);
            }
            let direction = match endpoint {
                DefiniteIntegralEndpoint::Lower => LimitDirection::Right,
                DefiniteIntegralEndpoint::Upper => LimitDirection::Left,
            };
            let target = match point.as_rational() {
                Some(rational) => LimitTarget::AtRational {
                    point: rational.clone(),
                    direction,
                },
                None => LimitTarget::AtExpression { point, direction },
            };
            evaluate_limit_endpoint(primitive, variable, target, endpoint, false, facts)
        }
        DefiniteIntegralBound::PositiveInfinity => evaluate_limit_endpoint(
            primitive,
            variable,
            LimitTarget::PositiveInfinity,
            endpoint,
            true,
            facts,
        ),
        DefiniteIntegralBound::NegativeInfinity => evaluate_limit_endpoint(
            primitive,
            variable,
            LimitTarget::NegativeInfinity,
            endpoint,
            true,
            facts,
        ),
    }
}

fn try_direct_endpoint(
    primitive: &Expr,
    variable: &Symbol,
    point: &Expr,
    facts: &Assumptions,
) -> Option<Expr> {
    let map = HashMap::from([(Expr::symbol(variable.name()), point.clone())]);
    let substituted = substitute(primitive, &map).ok()?;
    if !verify_defined_at_point(&substituted, &DomainProof::new(facts)) {
        return None;
    }
    let substituted = rewrite_known_endpoint_values(substituted.without_conditions());
    Some(simplify_full(&substituted, Some(facts)))
}

fn rewrite_known_endpoint_values(expression: Expr) -> Expr {
    let mut replacements = HashMap::new();
    for node in expression.subexprs() {
        let ExprView::Function { function, args } = node.view() else {
            continue;
        };
        let [argument] = args else {
            continue;
        };
        if !argument.without_conditions().is_zero() {
            continue;
        }
        let value = match function.name() {
            "erf" | "Erf" | "erfi" | "Erfi" | "SinIntegral" | "SinhIntegral" | "FresnelS"
            | "FresnelC" => Expr::integer(0),
            "erfc" | "Erfc" => Expr::integer(1),
            _ => continue,
        };
        replacements.insert(node.clone(), value);
    }
    if replacements.is_empty() {
        expression
    } else {
        substitute(&expression, &replacements).unwrap_or(expression)
    }
}

fn verify_defined_at_point(expr: &Expr, proof: &DomainProof<'_>) -> bool {
    match expr.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => true,
        ExprView::Add(terms) | ExprView::Mul(terms) => terms
            .iter()
            .all(|term| verify_defined_at_point(term, proof)),
        ExprView::Pow { base, exponent } => {
            verify_defined_at_point(base, proof) && (exponent.is_positive() || proof.nonzero(base))
        }
        ExprView::RationalPow { base, exponent } => {
            if !verify_defined_at_point(base, proof) {
                return false;
            }
            let even_denom = !exponent.denom().bit(0);
            if !exponent.is_positive() {
                proof.positive(base)
            } else if even_denom {
                proof.nonnegative(base)
            } else {
                true
            }
        }
        ExprView::Function { function, args } => {
            if let [argument] = args
                && let Some(denominator) = trigonometric_denominator(function.name(), argument)
            {
                return verify_defined_at_point(argument, proof) && proof.nonzero(&denominator);
            }
            match (function.name(), args) {
                ("log" | "Log" | "ln", [arg]) => {
                    verify_defined_at_point(arg, proof) && proof.positive(arg)
                }
                ("log_abs", [arg]) => verify_defined_at_point(arg, proof) && proof.nonzero(arg),
                ("sqrt" | "Sqrt", [arg]) => {
                    verify_defined_at_point(arg, proof) && proof.nonnegative(arg)
                }
                ("asin" | "arcsin" | "ArcSin" | "acos" | "arccos" | "ArcCos", [arg]) => {
                    verify_defined_at_point(arg, proof) && proof.closed_unit_interval(arg)
                }
                ("atanh" | "arctanh" | "ArcTanh", [arg]) => {
                    verify_defined_at_point(arg, proof) && proof.open_unit_interval(arg)
                }
                ("acosh" | "arccosh" | "ArcCosh", [arg]) => {
                    verify_defined_at_point(arg, proof) && proof.at_least_one(arg)
                }
                ("acoth" | "arccoth" | "ArcCoth", [arg]) => {
                    verify_defined_at_point(arg, proof) && proof.outside_closed_unit_interval(arg)
                }
                ("real_power", [base, exponent]) => {
                    verify_defined_at_point(base, proof)
                        && verify_defined_at_point(exponent, proof)
                        && proof.positive(base)
                }
                _ => args.iter().all(|arg| verify_defined_at_point(arg, proof)),
            }
        }
    }
}

fn evaluate_limit_endpoint(
    primitive: &Expr,
    variable: &Symbol,
    target: LimitTarget,
    endpoint: DefiniteIntegralEndpoint,
    infinite: bool,
    facts: &Assumptions,
) -> Result<Expr, DefiniteIntegralError> {
    let outcome =
        limit_at_with_assumptions(primitive, variable, target, LimitLimits::default(), facts)?;
    match outcome {
        GeneralLimitOutcome::Certified(certified) => match &certified.value {
            LimitValue::Finite(value) => Ok(value.clone()),
            LimitValue::Infinite(_) | LimitValue::Divergent => Err(if infinite {
                DefiniteIntegralDivergence::InfiniteEndpoint { endpoint }.into()
            } else {
                DefiniteIntegralDivergence::EndpointBlowup { endpoint }.into()
            }),
        },
        _ => Err(DefiniteIntegralUnsupported::EndpointLimit { endpoint }.into()),
    }
}

fn certifies_positive(expr: &Expr, facts: &Assumptions) -> bool {
    let plain = expr.without_conditions();
    if let Some(value) = plain.as_rational() {
        return value.is_positive();
    }
    if facts.decide(&Predicate::positive(plain.clone())) == PredicateDecision::True {
        return true;
    }
    match plain.view() {
        ExprView::Pow { base, exponent } => {
            if certifies_positive(base, facts) {
                true
            } else if !exponent.is_zero() && (exponent % 2u8).is_zero() {
                certifies_nonzero(base, facts)
            } else {
                false
            }
        }
        ExprView::RationalPow { base, .. } => certifies_positive(base, facts),
        ExprView::Mul(factors) => factors.iter().all(|f| certifies_positive(f, facts)),
        ExprView::Add(terms) => {
            let mut has_pos = false;
            let mut all_nonneg = true;
            for term in terms {
                if certifies_positive(term, facts) {
                    has_pos = true;
                } else if !certifies_nonnegative(term, facts) {
                    all_nonneg = false;
                    break;
                }
            }
            (all_nonneg && has_pos) || certifies_radical_gap_positive(terms, facts)
        }
        ExprView::Function { function, args } => match (function.name(), args) {
            ("exp" | "Exp" | "cosh" | "Cosh", [_]) => true,
            ("sqrt" | "Sqrt", [arg]) => certifies_positive(arg, facts),
            ("real_power", [base, _]) => certifies_positive(base, facts),
            _ => false,
        },
        _ => false,
    }
}

fn positive_radical(expr: &Expr, facts: &Assumptions) -> Option<(Expr, i32, i32)> {
    match expr.view() {
        ExprView::RationalPow { base, exponent } if exponent.is_positive() => {
            let num = i32::try_from(exponent.numer()).ok()?;
            let den = i32::try_from(exponent.denom()).ok()?;
            (num <= 4 && (2..=4).contains(&den) && certifies_nonnegative(base, facts))
                .then(|| (base.clone(), num, den))
        }
        ExprView::Function {
            function,
            args: [base],
        } if matches!(function.name(), "sqrt" | "Sqrt") && certifies_nonnegative(base, facts) => {
            Some((base.clone(), 1, 2))
        }
        _ => None,
    }
}

fn certifies_radical_gap_positive(terms: &[Expr], facts: &Assumptions) -> bool {
    let [left, right] = terms else {
        return false;
    };
    let check_pair = |positive_term: &Expr, negative_term: &Expr| -> bool {
        let magnitude = Expr::mul([Expr::integer(-1), negative_term.clone()]);
        if let Some((base, p, q)) = positive_radical(positive_term, facts)
            && certifies_positive(&magnitude, facts)
            && let (Ok(lhs), Ok(rhs)) = (Expr::pow(base, p), Expr::pow(magnitude.clone(), q))
        {
            let diff = Expr::add([lhs, Expr::mul([Expr::integer(-1), rhs])]);
            return certifies_positive(&diff, facts);
        }
        if certifies_positive(positive_term, facts)
            && let Some((base, p, q)) = positive_radical(&magnitude, facts)
            && let (Ok(lhs), Ok(rhs)) = (Expr::pow(positive_term.clone(), q), Expr::pow(base, p))
        {
            let diff = Expr::add([lhs, Expr::mul([Expr::integer(-1), rhs])]);
            return certifies_positive(&diff, facts);
        }
        false
    };
    check_pair(left, right) || check_pair(right, left)
}

fn resolve_interval_log_abs(expr: &Expr, proof: &DomainProof<'_>) -> Expr {
    match expr.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => expr.clone(),
        ExprView::Add(terms) => Expr::add(
            terms
                .iter()
                .map(|term| resolve_interval_log_abs(term, proof)),
        ),
        ExprView::Mul(terms) => Expr::mul(
            terms
                .iter()
                .map(|term| resolve_interval_log_abs(term, proof)),
        ),
        ExprView::Pow { base, exponent } => {
            Expr::pow(resolve_interval_log_abs(base, proof), exponent.clone())
                .unwrap_or_else(|_| expr.clone())
        }
        ExprView::RationalPow { base, exponent } => {
            Expr::pow_rational(resolve_interval_log_abs(base, proof), exponent.clone())
                .unwrap_or_else(|_| expr.clone())
        }
        ExprView::Function { function, args } => {
            let resolved: Vec<Expr> = args
                .iter()
                .map(|arg| resolve_interval_log_abs(arg, proof))
                .collect();
            if function.name() == "log_abs" && resolved.len() == 1 {
                let arg = &resolved[0];
                if proof.positive(arg) {
                    return Expr::apply("log", [arg.clone()]);
                }
                if proof.negative(arg) {
                    return Expr::apply("log", [Expr::mul([Expr::integer(-1), arg.clone()])]);
                }
            }
            Expr::apply(function.name(), resolved)
        }
    }
}

fn certifies_nonnegative(expr: &Expr, facts: &Assumptions) -> bool {
    let plain = expr.without_conditions();
    if let Some(value) = plain.as_rational() {
        return !value.is_negative();
    }
    if certifies_positive(&plain, facts)
        || facts.decide(&Predicate::nonnegative(plain.clone())) == PredicateDecision::True
    {
        return true;
    }
    match plain.view() {
        ExprView::Pow { base, exponent } => {
            if exponent.is_positive() && (exponent % 2u8).is_zero() {
                true
            } else if !exponent.is_zero() && (exponent % 2u8).is_zero() {
                certifies_nonzero(base, facts)
            } else if exponent.is_positive() {
                certifies_nonnegative(base, facts)
            } else {
                certifies_positive(base, facts)
            }
        }
        ExprView::RationalPow { base, exponent } => {
            if exponent.is_positive() {
                certifies_nonnegative(base, facts)
            } else {
                certifies_positive(base, facts)
            }
        }
        ExprView::Mul(factors) => factors.iter().all(|f| certifies_nonnegative(f, facts)),
        ExprView::Add(terms) => terms.iter().all(|t| certifies_nonnegative(t, facts)),
        ExprView::Function { function, args } => match (function.name(), args) {
            ("sqrt" | "Sqrt", [arg]) => certifies_nonnegative(arg, facts),
            ("exp" | "Exp" | "cosh" | "Cosh", [_]) => true,
            ("real_power", [base, _]) => certifies_positive(base, facts),
            _ => false,
        },
        _ => false,
    }
}

fn certifies_negative(expr: &Expr, facts: &Assumptions) -> bool {
    let negated = Expr::mul([Expr::integer(-1), expr.without_conditions()]);
    certifies_positive(&negated, facts)
}

fn certifies_nonpositive(expr: &Expr, facts: &Assumptions) -> bool {
    let negated = Expr::mul([Expr::integer(-1), expr.without_conditions()]);
    certifies_nonnegative(&negated, facts)
}

fn certifies_nonzero(expr: &Expr, facts: &Assumptions) -> bool {
    let plain = expr.without_conditions();
    if let Some(value) = plain.as_rational() {
        return !value.is_zero();
    }
    certifies_positive(&plain, facts)
        || certifies_negative(&plain, facts)
        || facts.decide(&Predicate::not_equal(plain, Expr::integer(0))) == PredicateDecision::True
}

fn condition_depends_on(condition: &DomainCondition, variable: &Symbol) -> bool {
    match condition {
        DomainCondition::NonZero(expr) => expr.contains_symbol(variable),
        DomainCondition::Predicate { args, .. } => {
            args.iter().any(|expr| expr.contains_symbol(variable))
        }
    }
}

fn predicate_contains_symbol(predicate: &Predicate, variable: &Symbol) -> bool {
    match predicate {
        Predicate::Equal { left, right } | Predicate::NotEqual { left, right } => {
            left.contains_symbol(variable) || right.contains_symbol(variable)
        }
        Predicate::Positive(expr)
        | Predicate::NonNegative(expr)
        | Predicate::Negative(expr)
        | Predicate::NonPositive(expr) => expr.contains_symbol(variable),
        _ => true,
    }
}

fn condition_to_predicate(condition: &DomainCondition) -> Option<Predicate> {
    match condition {
        DomainCondition::NonZero(expr) => Some(Predicate::not_equal(
            expr.without_conditions(),
            Expr::integer(0),
        )),
        DomainCondition::Predicate { name, args } if args.len() == 1 => match name.as_ref() {
            REAL_POSITIVE_DOMAIN_PREDICATE | "positive" => {
                Some(Predicate::positive(args[0].without_conditions()))
            }
            REAL_NONNEGATIVE_DOMAIN_PREDICATE
            | RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE
            | "nonnegative" => Some(Predicate::nonnegative(args[0].without_conditions())),
            "real.negative" | "negative" => Some(Predicate::negative(args[0].without_conditions())),
            "real.nonpositive" | "nonpositive" => {
                Some(Predicate::nonpositive(args[0].without_conditions()))
            }
            _ => None,
        },
        DomainCondition::Predicate { name, args }
            if name.as_ref() == REAL_POWER_DOMAIN_PREDICATE && args.len() == 2 =>
        {
            Some(Predicate::positive(args[0].without_conditions()))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_rational::BigRational;

    #[test]
    fn chebyshev_binomial_definite_integrals_evaluate_exactly() {
        let t = Symbol::new("t");
        let t_expr = Expr::symbol("t");
        let s_expr = Expr::symbol("s");
        let c_expr = Expr::symbol("c");
        let mut assumptions = Assumptions::new();
        for sym in [&s_expr, &c_expr] {
            assumptions
                .assume(Predicate::positive(sym.clone()), true)
                .unwrap();
        }
        let c2 = Expr::pow(c_expr.clone(), 2).unwrap();
        let t2 = Expr::pow(t_expr.clone(), 2).unwrap();
        let ratio = Expr::mul([t2.clone(), Expr::pow(c2.clone(), -1).unwrap()]);
        let base = Expr::add([Expr::integer(1), ratio]);
        let pow = Expr::pow_rational(base, BigRational::new((-5).into(), 2.into())).unwrap();
        let w = Expr::mul([
            Expr::integer(3),
            t_expr.clone(),
            Expr::pow(c2.clone(), -1).unwrap(),
            pow,
        ]);

        // I1: int_c^oo w_c(t) dt == 2^(-3/2)
        let i1 = definite_integrate(
            &w,
            &t,
            DefiniteIntegralBound::Finite(&c_expr),
            DefiniteIntegralBound::PositiveInfinity,
            &assumptions,
        )
        .unwrap();
        let expected_i1 =
            Expr::pow_rational(Expr::integer(2), BigRational::new((-3).into(), 2.into())).unwrap();
        assert_eq!(
            simplify_full(
                &Expr::add([
                    i1.without_conditions(),
                    Expr::mul([Expr::integer(-1), expected_i1])
                ]),
                Some(&assumptions)
            )
            .without_conditions(),
            Expr::integer(0)
        );

        // I2: int_0^s t * w_c(t) dt == s^3 / (c^2 * (1 + s^2/c^2)^(3/2))
        let tw = Expr::mul([t_expr.clone(), w]);
        let zero = Expr::integer(0);
        let i2 = definite_integrate(
            &tw,
            &t,
            DefiniteIntegralBound::Finite(&zero),
            DefiniteIntegralBound::Finite(&s_expr),
            &assumptions,
        )
        .unwrap();
        let s2 = Expr::pow(s_expr.clone(), 2).unwrap();
        let s3 = Expr::pow(s_expr.clone(), 3).unwrap();
        let expected_i2 = Expr::mul([
            s3,
            Expr::pow(c2.clone(), -1).unwrap(),
            Expr::pow_rational(
                Expr::add([
                    Expr::integer(1),
                    Expr::mul([s2, Expr::pow(c2, -1).unwrap()]),
                ]),
                BigRational::new((-3).into(), 2.into()),
            )
            .unwrap(),
        ]);
        assert_eq!(
            simplify_full(
                &Expr::add([
                    i2.without_conditions(),
                    Expr::mul([Expr::integer(-1), expected_i2])
                ]),
                Some(&assumptions)
            )
            .without_conditions(),
            Expr::integer(0)
        );

        // I3: int_0^oo 3*t*(1+t^2)^(-5/2) dt == 1
        let w1 = Expr::mul([
            Expr::integer(3),
            t_expr,
            Expr::pow_rational(
                Expr::add([Expr::integer(1), t2]),
                BigRational::new((-5).into(), 2.into()),
            )
            .unwrap(),
        ]);
        let i3 = definite_integrate(
            &w1,
            &t,
            DefiniteIntegralBound::Finite(&zero),
            DefiniteIntegralBound::PositiveInfinity,
            &Assumptions::new(),
        )
        .unwrap();
        assert_eq!(i3.without_conditions(), Expr::integer(1));
    }

    #[test]
    fn rejects_interior_singularity_in_rule_fallback() {
        let x = Symbol::new("x");
        let x_expr = Expr::symbol("x");
        let neg_one = Expr::integer(-1);
        let one = Expr::integer(1);
        // x^(-3/2) is undefined on (-1, 0]; must not apply naive F(1) - F(-1).
        let bad = Expr::pow_rational(x_expr, BigRational::new((-3).into(), 2.into())).unwrap();
        let result = definite_integrate(
            &bad,
            &x,
            DefiniteIntegralBound::Finite(&neg_one),
            DefiniteIntegralBound::Finite(&one),
            &Assumptions::new(),
        );
        assert!(result.is_err());
    }

    #[test]
    fn fractional_power_on_symbolic_positive_interval_evaluates() {
        let t = Symbol::new("t");
        let t_expr = Expr::symbol("t");
        let v_expr = Expr::symbol("v");
        let mut assumptions = Assumptions::new();
        assumptions
            .assume(Predicate::positive(v_expr.clone()), true)
            .unwrap();
        let b = BigRational::new(3.into(), 10.into());
        let integrand = Expr::mul([
            Expr::from_normalized_rational(b.clone()),
            Expr::pow_rational(t_expr, -b.clone()).unwrap(),
        ]);
        let one = Expr::integer(1);
        let inv_v = Expr::pow(v_expr.clone(), -1).unwrap();
        let value = definite_integrate(
            &integrand,
            &t,
            DefiniteIntegralBound::Finite(&one),
            DefiniteIntegralBound::Finite(&inv_v),
            &assumptions,
        )
        .unwrap();
        let expected = Expr::mul([
            Expr::from_normalized_rational(BigRational::new(3.into(), 7.into())),
            Expr::add([
                Expr::pow_rational(v_expr, BigRational::new((-7).into(), 10.into())).unwrap(),
                Expr::integer(-1),
            ]),
        ]);
        let residual = Expr::add([
            value.without_conditions(),
            Expr::mul([Expr::integer(-1), expected]),
        ]);
        use symrs::ExprExt;
        let expanded = residual.expand().unwrap_or(residual);
        assert_eq!(
            simplify_full(&expanded, Some(&assumptions)).without_conditions(),
            Expr::integer(0)
        );
    }
    #[test]
    fn gaussian_definite_integral_evaluates_through_error_function() {
        let x = Symbol::new("x");
        let x_expr = Expr::symbol("x");
        let exponent = Expr::mul([Expr::integer(-1), Expr::pow(x_expr, 2).unwrap()]);
        let integrand = Expr::apply("exp", [exponent]);
        let zero = Expr::integer(0);
        let one = Expr::integer(1);
        let value = definite_integrate(
            &integrand,
            &x,
            DefiniteIntegralBound::Finite(&zero),
            DefiniteIntegralBound::Finite(&one),
            &Assumptions::new(),
        )
        .unwrap();
        let expected = Expr::mul([
            Expr::rational(1, 2).unwrap(),
            Expr::pow_rational(
                Expr::exact_constant(symrs::ExactConstant::Pi),
                BigRational::new(1.into(), 2.into()),
            )
            .unwrap(),
            symrs::math::erf(Expr::integer(1)),
        ]);
        assert_eq!(value.without_conditions(), expected.without_conditions());
    }

    #[test]
    fn dirichlet_integral_converges_to_half_pi() {
        let x = Symbol::new("x");
        let x_expr = Expr::symbol("x");
        let integrand = Expr::mul([
            Expr::apply("sin", [x_expr.clone()]),
            Expr::pow(x_expr, -1).unwrap(),
        ]);
        let zero = Expr::integer(0);
        let value = definite_integrate(
            &integrand,
            &x,
            DefiniteIntegralBound::Finite(&zero),
            DefiniteIntegralBound::PositiveInfinity,
            &Assumptions::new(),
        )
        .unwrap();
        let expected = Expr::mul([
            Expr::rational(1, 2).unwrap(),
            Expr::exact_constant(symrs::ExactConstant::Pi),
        ]);
        assert_eq!(value.without_conditions(), expected);
    }

    #[test]
    fn frullani_exponential_difference_evaluates_to_log_ratio() {
        let x = Symbol::new("x");
        let x_expr = Expr::symbol("x");
        let minus_x = Expr::mul([Expr::integer(-1), x_expr.clone()]);
        let minus_two_x = Expr::mul([Expr::integer(-2), x_expr.clone()]);
        let difference = Expr::add([
            Expr::apply("exp", [minus_x]),
            Expr::mul([Expr::integer(-1), Expr::apply("exp", [minus_two_x])]),
        ]);
        let integrand = Expr::mul([difference, Expr::pow(x_expr, -1).unwrap()]);
        let zero = Expr::integer(0);
        let value = definite_integrate(
            &integrand,
            &x,
            DefiniteIntegralBound::Finite(&zero),
            DefiniteIntegralBound::PositiveInfinity,
            &Assumptions::new(),
        )
        .unwrap();
        assert_eq!(
            value.without_conditions(),
            Expr::apply("log", [Expr::integer(2)])
        );
    }

    #[test]
    fn absolute_value_splits_across_interior_sign_change() {
        let x = Symbol::new("x");
        let x_expr = Expr::symbol("x");
        let integrand = Expr::apply("Abs", [x_expr]);
        let lower = Expr::integer(-1);
        let upper = Expr::integer(2);
        let value = definite_integrate(
            &integrand,
            &x,
            DefiniteIntegralBound::Finite(&lower),
            DefiniteIntegralBound::Finite(&upper),
            &Assumptions::new(),
        )
        .unwrap();
        assert_eq!(value.without_conditions(), Expr::rational(5, 2).unwrap());
    }

    #[test]
    fn ssc_mixed_contraction_integral_converges_on_positive_tail() {
        let t = Symbol::new("t");
        let t_expr = Expr::symbol("t");
        let x_expr = Expr::symbol("x");
        let mut assumptions = Assumptions::new();
        assumptions
            .assume(Predicate::positive(x_expr.clone()), true)
            .unwrap();
        let integrand = Expr::mul([
            Expr::integer(3),
            Expr::pow(t_expr.clone(), -1).unwrap(),
            Expr::pow_rational(
                Expr::add([Expr::integer(1), Expr::pow(t_expr, 2).unwrap()]),
                BigRational::new((-5).into(), 2.into()),
            )
            .unwrap(),
        ]);
        let one = Expr::integer(1);
        let at_one = definite_integrate(
            &integrand,
            &t,
            DefiniteIntegralBound::Finite(&one),
            DefiniteIntegralBound::PositiveInfinity,
            &Assumptions::new(),
        )
        .unwrap();
        let at_x = definite_integrate(
            &integrand,
            &t,
            DefiniteIntegralBound::Finite(&x_expr),
            DefiniteIntegralBound::PositiveInfinity,
            &assumptions,
        )
        .unwrap();
        // Exact closed form at x = 1: 3 * (atanh(1/sqrt(2)) - 1/sqrt(2) - 1/(6*sqrt(2))) ≈ 0.16957168
        // Exact FTC derivative check: d/dx int_x^oo f(t) dt == -f(x).
        let deriv = differentiate(&at_x, &Symbol::new("x")).unwrap();
        let neg_integrand_x = Expr::mul([
            Expr::integer(-3),
            Expr::pow(x_expr.clone(), -1).unwrap(),
            Expr::pow_rational(
                Expr::add([Expr::integer(1), Expr::pow(x_expr.clone(), 2).unwrap()]),
                BigRational::new((-5).into(), 2.into()),
            )
            .unwrap(),
        ]);
        let ftc_residual = Expr::add([
            deriv.without_conditions(),
            Expr::mul([Expr::integer(-1), neg_integrand_x.without_conditions()]),
        ]);
        assert!(
            simplify_full(&ftc_residual, Some(&assumptions))
                .without_conditions()
                .is_zero()
        );
        // Exact symbolic match between specializing at_x at x = 1 and integrating from 1.
        let at_x_one = substitute(&at_x, &HashMap::from([(x_expr, Expr::integer(1))])).unwrap();
        let endpoint_diff = Expr::add([
            at_one.without_conditions(),
            Expr::mul([Expr::integer(-1), at_x_one.without_conditions()]),
        ]);
        assert!(
            simplify_full(&endpoint_diff, None)
                .without_conditions()
                .is_zero()
        );
        // Ensure no unresolved log_abs remains on the certified positive interval.
        assert!(!at_one.to_string().contains("log_abs"));
        assert!(!at_x.to_string().contains("log_abs"));
    }
}
