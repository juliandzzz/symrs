use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use crate::math::definite::{
    DefiniteIntegralLimits, LAPLACE_CONVERGENCE_DOMAIN_PREDICATE, LAPLACE_TIME_DOMAIN_PREDICATE,
    LaplaceTransformOutcome, inverse_laplace_transform, laplace_transform,
};
use crate::math::{
    FactorizationError, FactorizationOutcome, MAX_PARTIAL_FRACTION_DEGREE,
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
    factor_univariate_polynomial,
};
use crate::{
    DomainCondition, ExactConstant, Expr, ExprView, Polynomial, RationalFunction, Symbol,
    UniPolynomial, substitute,
};

use super::{affine, constant_factor, dirac_delta, dirac_delta_support, heaviside, unary_arg};

use super::laplace_pole_residues::{inverse_irreducible, pole_numerator};

enum Harmonic {
    Sin,
    Cos,
}

/// One-sided Laplace transform for rational polynomials times exponentials and harmonics,
/// affine impulse terms, and positively oriented delayed Heaviside terms.
/// Independent symbolic parameters in rates and frequencies are real; a convergence
/// predicate with rate `a` means `Re(s) > a`, even when `a` is symbolic. An impulse at the
/// origin has unit mass; an impulse supported strictly before the origin contributes zero.
/// Returns `None` outside the supported families or when a required bound cannot be checked.
#[must_use]
pub fn laplace_transform_extended(expr: &Expr, time: &Symbol, frequency: &Symbol) -> Option<Expr> {
    if time == frequency || !input_within_bounds(expr) || expr.contains_symbol(frequency) {
        return None;
    }
    if !time_domain_conditions_supported(expr, time) {
        return None;
    }
    let mut budget = DefiniteIntegralLimits::default()
        .integration
        .max_expression_nodes;
    forward(expr, time, frequency, &mut budget)
}

/// One-sided inverse of a proper rational function over Q, optionally multiplied by
/// `exp(-a*s)` for a nonnegative rational delay `a`. Linear and quadratic poles
/// give elementary terms; higher-degree irreducible poles give exact `RootSum`
/// terms, including at repeated poles. A constant quotient becomes an impulse.
/// The result is defined for nonnegative time. Returns `Ok(None)` outside this family
/// or when rational conversion or factorization reaches a resource limit.
///
/// # Errors
/// Returns an error on cancellation or a failed exact pole factorization.
pub fn inverse_laplace_transform_extended(
    expr: &Expr,
    frequency: &Symbol,
    time: &Symbol,
) -> Result<Option<Expr>, FactorizationError> {
    symrs_core::check_cancelled()?;
    if time == frequency || !input_within_bounds(expr) {
        return Ok(None);
    }
    if let Some(value) = inverse_linear_parameter(expr, frequency, time) {
        return Ok(Some(value));
    }
    if expr.free_symbols_iter().any(|symbol| symbol != frequency) {
        return Ok(None);
    }
    let Some((delay, rational_part)) = inverse_delay(expr, frequency) else {
        return Ok(None);
    };
    if delay.is_zero()
        && let Some(value) = inverse_sqrt_pair(&rational_part, frequency, time)
    {
        return Ok(Some(value));
    }
    let function = match RationalFunction::from_expr_algebraic(&rational_part) {
        Ok(function) => function,
        Err(crate::math::RationalFunctionError::Polynomial(crate::PolynomialError::Cancelled(
            error,
        ))) => {
            return Err(error.into());
        }
        Err(_) => return Ok(None),
    };
    let (Some(numerator), Some(denominator)) = (
        dense(function.numerator(), frequency),
        dense(function.denominator(), frequency),
    ) else {
        return Ok(None);
    };
    if numerator.degree() > denominator.degree()
        || !inverse_conditions_supported(expr, frequency, &denominator)
    {
        return Ok(None);
    }
    if delay.is_zero()
        && let LaplaceTransformOutcome::Exact(value) =
            inverse_laplace_transform(expr, frequency, time)
    {
        return Ok(Some(value.expression().clone()));
    }
    let dummy = ["r", "r0", "r1"]
        .into_iter()
        .find(|name| *name != time.name() && *name != frequency.name())
        .map(Symbol::new)
        .expect("at most two names are in use");
    let time = Expr::symbol(time.name());
    let shifted_time = Expr::add([time.clone(), rational(-&delay)]);
    let (constant, numerator) = numerator
        .div_rem(&denominator)
        .expect("nonzero rational denominator");
    let mut terms = Vec::new();
    if !numerator.is_zero() {
        let factorization = match factor_univariate_polynomial(function.denominator())? {
            FactorizationOutcome::Complete(factorization) => factorization,
            FactorizationOutcome::Unsupported(_) | FactorizationOutcome::ResourceExhausted(_) => {
                return Ok(None);
            }
            FactorizationOutcome::Zero => unreachable!("a rational denominator is nonzero"),
        };
        for pole in factorization.factors() {
            let base = dense(pole.polynomial(), frequency).expect("a factor has bounded degree");
            let multiplicity = pole.multiplicity() as usize;
            let residue = pole_numerator(&numerator, &denominator, &base, multiplicity)?;
            match base.degree() {
                Some(degree @ (1 | 2)) => {
                    let digits = pole_numerators(residue, &base, multiplicity);
                    terms.extend(if degree == 1 {
                        inverse_linear(&base, &digits, &shifted_time)
                    } else {
                        inverse_quadratic(&base, &digits, &shifted_time)
                    });
                }
                Some(3..) => terms.push(inverse_irreducible(
                    &base,
                    &residue,
                    multiplicity,
                    &shifted_time,
                    &dummy,
                )?),
                _ => unreachable!("irreducible factors have positive degree"),
            }
        }
    }
    let regular = Expr::add(terms);
    let regular = if delay.is_zero() || is_zero(&regular) {
        regular
    } else {
        Expr::mul([heaviside(shifted_time.clone()), regular])
    };
    let output = if constant.is_zero() {
        regular
    } else {
        let impulse = Expr::mul([rational(constant.coefficient(0)), dirac_delta(shifted_time)]);
        Expr::add([regular, impulse])
    };
    Ok(Some(output.with_domain_condition(
        DomainCondition::predicate(LAPLACE_TIME_DOMAIN_PREDICATE, [time]),
    )))
}

fn inverse_delay(expr: &Expr, frequency: &Symbol) -> Option<(BigRational, Expr)> {
    let mut delay = BigRational::zero();
    let mut rational_factors = Vec::new();
    for factor in factors_of(expr) {
        if let Some(arg) = unary_arg(factor, "exp") {
            let (slope, intercept) = affine(arg, frequency)?;
            let shift = -slope.as_rational()?;
            if shift.is_negative() || !is_zero(&intercept) {
                return None;
            }
            delay += shift;
        } else {
            rational_factors.push(factor.clone());
        }
    }
    Some((delay, Expr::mul(rational_factors)))
}

fn forward(expr: &Expr, time: &Symbol, frequency: &Symbol, budget: &mut usize) -> Option<Expr> {
    *budget = budget.checked_sub(1)?;
    if let ExprView::Add(terms) = expr.view() {
        return Some(Expr::add(
            terms
                .iter()
                .map(|term| forward(term, time, frequency, budget))
                .collect::<Option<Vec<_>>>()?,
        ));
    }
    let factors = factors_of(expr);
    if let Some((index, arg, is_impulse)) =
        factors.iter().enumerate().find_map(|(index, factor)| {
            unary_arg(factor, "DiracDelta")
                .map(|arg| (index, arg, true))
                .or_else(|| unary_arg(factor, "Heaviside").map(|arg| (index, arg, false)))
        })
    {
        let multiplier = Expr::mul(
            factors
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != index)
                .map(|(_, factor)| factor.clone()),
        );
        if contains_distribution(&multiplier) {
            return None;
        }
        return if is_impulse {
            forward_impulse(arg, &multiplier, time, frequency)
        } else {
            forward_step(arg, &multiplier, time, frequency, budget)
        };
    }
    if contains_distribution(expr) {
        return None;
    }
    let (constant, dependent) = constant_factor(expr, time);
    if let Some(transformed) = forward_regular(&dependent, time, frequency) {
        return Some(Expr::mul([constant, transformed]));
    }
    // Expand products of sums only when needed, with the same shared forward work bound.
    let (index, terms) = factors.iter().enumerate().find_map(|(i, factor)| {
        if let ExprView::Add(terms) = factor.view() {
            Some((i, terms))
        } else {
            None
        }
    })?;
    Some(Expr::add(
        terms
            .iter()
            .map(|term| {
                let expanded = Expr::mul(factors.iter().enumerate().map(|(i, factor)| {
                    if i == index {
                        term.clone()
                    } else {
                        factor.clone()
                    }
                }));
                forward(&expanded, time, frequency, budget)
            })
            .collect::<Option<Vec<_>>>()?,
    ))
}

fn forward_impulse(
    arg: &Expr,
    multiplier: &Expr,
    time: &Symbol,
    frequency: &Symbol,
) -> Option<Expr> {
    if !real_parameter(arg) {
        return None;
    }
    let (root, weight) = dirac_delta_support(arg, time)?;
    let root = root.as_rational()?;
    let (constant, dependent) = constant_factor(multiplier, time);
    let polynomial = time_polynomial(&dependent, time)?;
    if root.is_negative() {
        return Some(Expr::integer(0));
    }
    Some(Expr::mul([
        constant,
        weight,
        rational(polynomial.evaluate(root)),
        delay_factor(root, frequency),
    ]))
}

fn forward_step(
    arg: &Expr,
    multiplier: &Expr,
    time: &Symbol,
    frequency: &Symbol,
    budget: &mut usize,
) -> Option<Expr> {
    let (slope, intercept) = affine(arg, time)?;
    let slope = slope.as_rational()?;
    if !slope.is_positive() {
        return None;
    }
    let delay = -intercept.as_rational()? / slope;
    if !delay.is_positive() {
        return forward(multiplier, time, frequency, budget);
    }
    let time_expr = Expr::symbol(time.name());
    let shifted = substitute(
        multiplier,
        &[(
            time_expr.clone(),
            Expr::add([time_expr, rational(delay.clone())]),
        )]
        .into(),
    )
    .ok()?;
    Some(Expr::mul([
        delay_factor(&delay, frequency),
        forward(&shifted, time, frequency, budget)?,
    ]))
}

fn forward_regular(expr: &Expr, time: &Symbol, frequency: &Symbol) -> Option<Expr> {
    use LaplaceTransformOutcome::{Exact, ResourceLimit, Unsupported};
    match laplace_transform(expr, time, frequency) {
        Exact(value) => return Some(value.expression().clone()),
        ResourceLimit(_) => return None,
        Unsupported(_) => {}
    }
    if let Some(value) = half_power_image(expr, time, frequency) {
        return Some(value);
    }
    let mut polynomial_factors = Vec::new();
    let mut rates = Vec::new();
    let mut offsets = Vec::new();
    let mut harmonic = None;
    for factor in factors_of(expr) {
        if let Some(arg) = unary_arg(factor, "exp") {
            let (rate, offset) = affine(arg, time)?;
            if !real_parameter(&rate) || !real_parameter(&offset) {
                return None;
            }
            rates.push(rate);
            offsets.push(offset);
        } else if let Some((kind, arg)) = unary_arg(factor, "sin")
            .map(|arg| (Harmonic::Sin, arg))
            .or_else(|| unary_arg(factor, "cos").map(|arg| (Harmonic::Cos, arg)))
        {
            let (omega, phase) = affine(arg, time)?;
            if harmonic.is_some() || !real_parameter(&omega) || !real_parameter(&phase) {
                return None;
            }
            harmonic = Some((kind, omega, phase));
        } else {
            polynomial_factors.push(factor.clone());
        }
    }
    let polynomial = time_polynomial(&Expr::mul(polynomial_factors), time)?;
    let rate = Expr::add(rates);
    let amplitude = exponential(Expr::add(offsets));
    let s = Expr::symbol(frequency.name());
    let shifted_s = Expr::add([s.clone(), Expr::mul([Expr::integer(-1), rate.clone()])]);
    let harmonic = harmonic.map(|(kind, omega, phase)| {
        let (sin_phase, cos_phase) = if is_zero(&phase) {
            (Expr::integer(0), Expr::integer(1))
        } else {
            (
                Expr::apply("sin", [phase.clone()]),
                Expr::apply("cos", [phase]),
            )
        };
        let weights = match kind {
            Harmonic::Sin => [sin_phase, cos_phase],
            Harmonic::Cos => [cos_phase, Expr::mul([Expr::integer(-1), sin_phase])],
        };
        let quadratic = Expr::add([power(&shifted_s, 2), power(&omega, 2)]);
        (omega, weights, quadratic)
    });
    let Some(degree) = polynomial.degree() else {
        return Some(Expr::integer(0));
    };
    let terms = (0..=degree).filter_map(|degree| {
        let coefficient = polynomial.coefficient(degree);
        if coefficient.is_zero() {
            return None;
        }
        let n = degree as i64;
        let scale = rational(coefficient * factorial(degree));
        Some(match &harmonic {
            None => Expr::mul([scale, power(&shifted_s, -n - 1)]),
            Some((omega, weights, quadratic)) => Expr::mul([
                scale,
                harmonic_numerator(n + 1, &shifted_s, omega, weights),
                power(quadratic, -n - 1),
            ]),
        })
    });
    Some(
        Expr::mul([amplitude, Expr::add(terms)]).with_domain_condition(DomainCondition::predicate(
            LAPLACE_CONVERGENCE_DOMAIN_PREDICATE,
            [s, rate],
        )),
    )
}

fn harmonic_numerator(n: i64, shifted_s: &Expr, omega: &Expr, weights: &[Expr; 2]) -> Expr {
    // Select the real and imaginary parts of (s-a+iω)^n, without introducing complex nodes.
    let mut choose = BigInt::one();
    Expr::add((0..=n).map(|k| {
        let weight = &weights[(k % 2) as usize];
        let signed_choose = if k % 4 < 2 { choose.clone() } else { -&choose };
        choose = &choose * (n - k) / (k + 1);
        Expr::mul([
            Expr::integer(signed_choose),
            weight.clone(),
            power(omega, k),
            power(shifted_s, n - k),
        ])
    }))
}

fn inverse_conditions_supported(
    expr: &Expr,
    frequency: &Symbol,
    denominator: &UniPolynomial,
) -> bool {
    let s = Expr::symbol(frequency.name());
    expr.domain_conditions().iter().all(|condition| match condition {
        DomainCondition::NonZero(argument) => {
            let Some((numerator, divisor)) = RationalFunction::from_expr_algebraic(argument).ok()
                .and_then(|rf| Some((dense(rf.numerator(), frequency)?, dense(rf.denominator(), frequency)?)))
            else {
                return false;
            };
            excludes_only_poles(numerator, denominator) && excludes_only_poles(divisor, denominator)
        }
        DomainCondition::Predicate { name, args } => {
            matches!(args.as_ref(), [variable, rate] if name.as_ref() == LAPLACE_CONVERGENCE_DOMAIN_PREDICATE
                && *variable == s && rate.as_rational().is_some())
        }
    })
}

fn excludes_only_poles(mut condition: UniPolynomial, denominator: &UniPolynomial) -> bool {
    while let Some(degree) = condition.degree() {
        if degree == 0 {
            return true;
        }
        let common = condition.gcd(denominator);
        if common.degree() == Some(0) {
            return false;
        }
        condition = condition
            .exact_quotient(&common)
            .expect("a gcd divides its inputs");
    }
    false
}

fn pole_numerators(
    mut residue: UniPolynomial,
    base: &UniPolynomial,
    multiplicity: usize,
) -> Vec<UniPolynomial> {
    let mut coefficients = Vec::with_capacity(multiplicity);
    for _ in 0..multiplicity {
        let (quotient, digit) = residue.div_rem(base).expect("nonzero pole base");
        coefficients.push(digit);
        residue = quotient;
    }
    coefficients.reverse();
    coefficients
}

fn inverse_linear(base: &UniPolynomial, numerators: &[UniPolynomial], time: &Expr) -> Vec<Expr> {
    let growth = exponential(Expr::mul([rational(-base.coefficient(0)), time.clone()]));
    numerators
        .iter()
        .enumerate()
        .filter(|(_, numerator)| !numerator.is_zero())
        .map(|(degree, numerator)| {
            Expr::mul([
                rational(numerator.coefficient(0) / factorial(degree)),
                power(time, degree as i64),
                growth.clone(),
            ])
        })
        .collect()
}

fn inverse_quadratic(base: &UniPolynomial, numerators: &[UniPolynomial], time: &Expr) -> Vec<Expr> {
    let rate = -base.coefficient(1) / BigInt::from(2);
    let delta = base.coefficient(0) - &rate * &rate;
    let omega = Expr::pow_rational(rational(delta.abs()), BigRational::new(1.into(), 2.into()))
        .expect("a completed irreducible quadratic has nonzero square-root magnitude");
    let argument = Expr::mul([omega.clone(), time.clone()]);
    let (sine, cosine) = if delta.is_positive() {
        ("sin", "cos")
    } else {
        ("sinh", "cosh")
    };
    let mut scalar = Expr::mul([
        rational(delta.abs().recip()),
        omega,
        Expr::apply(sine, [argument.clone()]),
    ]);
    let mut linear = Expr::apply(cosine, [argument]);
    let growth = exponential(Expr::mul([rational(rate.clone()), time.clone()]));
    let mut terms = Vec::new();
    for (index, numerator) in numerators.iter().enumerate() {
        // In the shifted frequency x=s-rate, F_k=1/(x²+δ)^k and G_k=x F_k.
        // Differentiate F_(k-1) and G_(k-1) with respect to x to get both next time terms.
        if index != 0 {
            let twice = BigInt::from(2 * index);
            let scaled_scalar = Expr::mul([Expr::integer(&twice - 1), scalar.clone()]);
            let scaled_linear = Expr::mul([Expr::integer(-1), time.clone(), linear]);
            let next_linear = Expr::mul([
                rational(BigRational::new(1.into(), twice.clone())),
                time.clone(),
                scalar,
            ]);
            scalar = Expr::mul([
                rational((&delta * twice).recip()),
                Expr::add([scaled_scalar, scaled_linear]),
            ]);
            linear = next_linear;
        }
        if !numerator.is_zero() {
            let slope = numerator.coefficient(1);
            let offset = numerator.coefficient(0) + &slope * &rate;
            terms.push(Expr::mul([
                growth.clone(),
                Expr::add([
                    Expr::mul([rational(offset), scalar.clone()]),
                    Expr::mul([rational(slope), linear.clone()]),
                ]),
            ]));
        }
    }
    terms
}

fn time_polynomial(expr: &Expr, time: &Symbol) -> Option<UniPolynomial> {
    if expr.free_symbols_iter().any(|symbol| symbol != time) {
        return None;
    }
    dense(&Polynomial::from_expr(expr).ok()?, time)
}

fn dense(polynomial: &Polynomial, variable: &Symbol) -> Option<UniPolynomial> {
    UniPolynomial::from_polynomial(polynomial, variable, MAX_PARTIAL_FRACTION_DEGREE).ok()
}

fn input_within_bounds(expr: &Expr) -> bool {
    let limits = DefiniteIntegralLimits::default().integration;
    let mut nodes_left = limits.max_expression_nodes;
    let mut pending = vec![expr];
    for condition in expr.domain_conditions() {
        match condition {
            DomainCondition::NonZero(argument) => pending.push(argument),
            DomainCondition::Predicate { args, .. } => pending.extend(args),
        }
    }
    pending.into_iter().all(|expr| {
        input_degree(
            expr,
            limits.max_expression_depth,
            &mut nodes_left,
            limits.rational_integration.max_coefficient_bits,
        )
        .is_some()
    })
}

fn input_degree(
    expr: &Expr,
    depth_left: usize,
    nodes_left: &mut usize,
    coefficient_bits: u64,
) -> Option<usize> {
    // Bound degree before the expression-to-polynomial conversion can expand nested powers.
    let depth_left = depth_left.checked_sub(1)?;
    *nodes_left = nodes_left.checked_sub(1)?;
    let degree = match expr.view() {
        ExprView::Rational(value) => {
            if value.numer().bits().max(value.denom().bits()) > coefficient_bits {
                return None;
            }
            0
        }
        ExprView::Symbol(_) => 1,
        ExprView::Pow { base, exponent } => {
            let power = exponent.abs().to_usize()?;
            if power > MAX_PARTIAL_FRACTION_DEGREE {
                return None;
            }
            input_degree(base, depth_left, nodes_left, coefficient_bits)? * power
        }
        _ => expr.children().iter().try_fold(0, |degree, child| {
            Some(degree + input_degree(child, depth_left, nodes_left, coefficient_bits)?)
        })?,
    };
    (degree <= 2 * MAX_PARTIAL_FRACTION_DEGREE).then_some(degree)
}

fn real_parameter(expr: &Expr) -> bool {
    match expr.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => true,
        ExprView::Add(children) | ExprView::Mul(children) => children.iter().all(real_parameter),
        ExprView::Pow { base, exponent } if !exponent.is_negative() => real_parameter(base),
        ExprView::RationalPow { base, .. } => base.as_rational().is_some_and(Signed::is_positive),
        ExprView::Function { function, args: [] } => matches!(function.name(), "E" | "Pi"),
        _ => false,
    }
}

fn factors_of(expr: &Expr) -> &[Expr] {
    match expr.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(expr),
    }
}

fn contains_distribution(expr: &Expr) -> bool {
    let mut found = false;
    expr.visit_unique(|node| {
        found |= matches!(node.view(), ExprView::Function { function, .. }
            if matches!(function.name(), "DiracDelta" | "Heaviside"));
    });
    found
}

fn delay_factor(delay: &BigRational, frequency: &Symbol) -> Expr {
    exponential(Expr::mul([
        rational(-delay),
        Expr::symbol(frequency.name()),
    ]))
}

fn exponential(argument: Expr) -> Expr {
    if is_zero(&argument) {
        Expr::integer(1)
    } else {
        Expr::apply("exp", [argument])
    }
}

fn is_zero(expr: &Expr) -> bool {
    expr.as_rational().is_some_and(Zero::is_zero)
}

fn rational(value: BigRational) -> Expr {
    Expr::from_normalized_rational(value)
}

fn factorial(n: usize) -> BigInt {
    (2..=n).map(BigInt::from).product()
}

fn power(base: &Expr, exponent: i64) -> Expr {
    if exponent == 0 {
        // A degree-zero monomial is the constant 1, including at a zero of its base.
        Expr::integer(1)
    } else {
        Expr::pow(base.clone(), exponent)
            .expect("constructed powers with negative exponent have nonzero bases")
    }
}

fn time_domain_conditions_supported(expr: &Expr, time: &Symbol) -> bool {
    let time_expr = Expr::symbol(time.name());
    expr.domain_conditions()
        .iter()
        .all(|condition| match condition {
            DomainCondition::NonZero(argument) => argument == &time_expr,
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                (LAPLACE_TIME_DOMAIN_PREDICATE, [argument]) => argument == &time_expr,
                (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                    base == &time_expr && !exponent.contains_symbol(time)
                }
                (RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [base]) => base == &time_expr,
                _ => false,
            },
        })
}

fn half_power_image(expr: &Expr, time: &Symbol, frequency: &Symbol) -> Option<Expr> {
    let ExprView::RationalPow { base, exponent } = expr.view() else {
        return None;
    };
    if base.as_symbol() != Some(time)
        || exponent.numer() != &BigInt::from(-1)
        || exponent.denom() != &BigInt::from(2)
    {
        return None;
    }
    let half = BigRational::new(1.into(), 2.into());
    let frequency = Expr::symbol(frequency.name());
    Some(
        Expr::mul([
            Expr::pow_rational(Expr::exact_constant(ExactConstant::Pi), half.clone()).ok()?,
            Expr::pow_rational(frequency.clone(), -half).ok()?,
        ])
        .with_domain_condition(DomainCondition::predicate(
            LAPLACE_CONVERGENCE_DOMAIN_PREDICATE,
            [frequency, Expr::integer(0)],
        )),
    )
}

fn inverse_linear_parameter(expr: &Expr, frequency: &Symbol, time: &Symbol) -> Option<Expr> {
    if expr.contains_symbol(time) {
        return None;
    }
    let mut denominator = None;
    let mut numerator = Vec::new();
    for factor in factors_of(expr) {
        if let ExprView::Pow { base, exponent } = factor.view()
            && exponent == &BigInt::from(-1)
        {
            if denominator.replace(base).is_some() {
                return None;
            }
        } else {
            numerator.push(factor.clone());
        }
    }
    let denominator = denominator?;
    let (slope, intercept) = affine(denominator, frequency)?;
    if !real_parameter(&slope) || !real_parameter(&intercept) {
        return None;
    }
    let numerator = Expr::mul(numerator);
    if numerator.contains_symbol(frequency) {
        return None;
    }
    let denominator = denominator.without_conditions();
    if expr.domain_conditions().iter().any(|condition| {
        !matches!(condition, DomainCondition::NonZero(argument) if argument == &denominator)
    }) {
        return None;
    }
    let inverse_slope = Expr::pow(slope, -1).ok()?;
    let exponent = Expr::mul([Expr::integer(-1), intercept, inverse_slope.clone()]);
    let time = Expr::symbol(time.name());
    Some(
        Expr::mul([
            numerator,
            inverse_slope,
            exponential(Expr::mul([exponent, time.clone()])),
        ])
        .with_domain_condition(DomainCondition::predicate(
            LAPLACE_TIME_DOMAIN_PREDICATE,
            [time],
        )),
    )
}

fn inverse_sqrt_pair(expr: &Expr, frequency: &Symbol, time: &Symbol) -> Option<Expr> {
    let mut coefficient = Vec::new();
    let mut root = false;
    for factor in factors_of(expr) {
        if inverse_sqrt_factor(factor, frequency) {
            if root {
                return None;
            }
            root = true;
        } else if factor.contains_symbol(frequency) {
            return None;
        } else {
            coefficient.push(factor.clone());
        }
    }
    if !root {
        return None;
    }
    let half = BigRational::new(1.into(), 2.into());
    let pi_root = Expr::pow_rational(Expr::exact_constant(ExactConstant::Pi), half.clone()).ok()?;
    let scale = cancel_pi_root(Expr::mul(coefficient), &pi_root).unwrap_or_else(|| {
        Expr::pow_rational(Expr::exact_constant(ExactConstant::Pi), -half.clone())
            .expect("the square root of Pi is a defined positive real power")
    });
    let time = Expr::symbol(time.name());
    Some(
        Expr::mul([scale, Expr::pow_rational(time.clone(), -half).ok()?]).with_domain_condition(
            DomainCondition::predicate(LAPLACE_TIME_DOMAIN_PREDICATE, [time]),
        ),
    )
}

fn cancel_pi_root(coefficient: Expr, root: &Expr) -> Option<Expr> {
    let factors = match coefficient.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(&coefficient),
    };
    let root = root.without_conditions();
    let mut remaining = Vec::new();
    let mut cancelled = false;
    for factor in factors {
        if !cancelled && factor.without_conditions() == root {
            cancelled = true;
        } else {
            remaining.push(factor.clone());
        }
    }
    cancelled.then(|| Expr::mul(remaining))
}

fn inverse_sqrt_factor(factor: &Expr, frequency: &Symbol) -> bool {
    let half = BigRational::new(1.into(), 2.into());
    match factor.view() {
        ExprView::RationalPow { base, exponent } => {
            base.as_symbol() == Some(frequency) && exponent == &(-half)
        }
        ExprView::Pow { base, exponent } if exponent == &BigInt::from(-1) => {
            matches!(base.view(), ExprView::RationalPow { base, exponent }
                if base.as_symbol() == Some(frequency) && exponent == &half)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::super::assert_formula;
    use super::*;

    #[test]
    fn symbolic_cosine_polynomial_exponential_preserves_exact_coefficients() {
        let (t, s) = (Symbol::new("t"), Symbol::new("s"));
        let (time, frequency) = (Expr::symbol("t"), Expr::symbol("s"));
        let (rate, omega) = (Expr::symbol("a"), Expr::symbol("omega"));
        let exponent = Expr::apply("exp", [Expr::mul([rate.clone(), time.clone()])]);
        let cosine = Expr::apply("cos", [Expr::mul([omega.clone(), time.clone()])]);
        let signal = Expr::mul([power(&time, 2), exponent, cosine]);
        let actual = laplace_transform_extended(&signal, &t, &s).unwrap();

        let x = Expr::add([
            frequency.clone(),
            Expr::mul([Expr::integer(-1), rate.clone()]),
        ]);
        let x2 = power(&x, 2);
        let omega2 = power(&omega, 2);
        let expected = Expr::mul([
            Expr::integer(2),
            x,
            Expr::add([x2.clone(), Expr::mul([Expr::integer(-3), omega2.clone()])]),
            power(&Expr::add([x2, omega2]), -3),
        ]);
        assert_eq!(
            RationalFunction::from_expr_algebraic(&actual).unwrap(),
            RationalFunction::from_expr_algebraic(&expected).unwrap(),
        );
        assert!(
            actual
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    LAPLACE_CONVERGENCE_DOMAIN_PREDICATE,
                    [frequency, rate],
                ))
        );
    }

    #[test]
    fn cancelled_inverse_is_not_an_unsupported_transform() {
        let (t, s) = (Symbol::new("t"), Symbol::new("s"));
        let input = crate::parse_expr("(s^3+s+1)^-2").unwrap();
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let result = symrs_core::with_cancellation(&token, || {
            inverse_laplace_transform_extended(&input, &s, &t)
        });
        assert_eq!(
            result,
            Err(FactorizationError::Cancelled(
                symrs_core::Cancelled::requested()
            ))
        );
    }

    #[test]
    fn inverse_splits_mixed_square_free_poles() {
        let (t, s) = (Symbol::new("t"), Symbol::new("s"));
        let (time, frequency) = (Expr::symbol("t"), Expr::symbol("s"));
        let input = power(
            &Expr::mul([
                Expr::add([frequency.clone(), Expr::integer(1)]),
                Expr::add([power(&frequency, 2), Expr::integer(1)]),
            ]),
            -1,
        );
        let half = rational(BigRational::new(1.into(), 2.into()));
        let expected = Expr::add([
            Expr::mul([
                half.clone(),
                exponential(Expr::mul([Expr::integer(-1), time.clone()])),
            ]),
            Expr::mul([half.clone(), Expr::apply("sin", [time.clone()])]),
            Expr::mul([Expr::integer(-1), half, Expr::apply("cos", [time.clone()])]),
        ])
        .with_domain_condition(DomainCondition::predicate(
            LAPLACE_TIME_DOMAIN_PREDICATE,
            [time],
        ));
        assert_eq!(
            inverse_laplace_transform_extended(&input, &s, &t).unwrap(),
            Some(expected)
        );
    }

    #[test]
    fn inverse_handles_repeated_quadratic_with_linear_numerator() {
        let (t, s) = (Symbol::new("t"), Symbol::new("s"));
        let (time, frequency) = (Expr::symbol("t"), Expr::symbol("s"));
        let shifted = Expr::add([frequency, Expr::integer(1)]);
        let quadratic = Expr::add([power(&shifted, 2), Expr::integer(4)]);
        let input = Expr::mul([shifted, power(&quadratic, -2)]);
        let expected = Expr::mul([
            rational(BigRational::new(1.into(), 4.into())),
            time.clone(),
            exponential(Expr::mul([Expr::integer(-1), time.clone()])),
            Expr::apply("sin", [Expr::mul([Expr::integer(2), time.clone()])]),
        ])
        .with_domain_condition(DomainCondition::predicate(
            LAPLACE_TIME_DOMAIN_PREDICATE,
            [time],
        ));
        assert_eq!(
            inverse_laplace_transform_extended(&input, &s, &t).unwrap(),
            Some(expected)
        );
    }

    #[test]
    fn inverse_rejects_an_unrelated_removable_hole() {
        let (t, s) = (Symbol::new("t"), Symbol::new("s"));
        let frequency = Expr::symbol("s");
        let input = power(&Expr::add([frequency.clone(), Expr::integer(1)]), -1)
            .with_domain_condition(DomainCondition::NonZero(frequency));
        assert_eq!(
            inverse_laplace_transform_extended(&input, &s, &t).unwrap(),
            None
        );
    }

    #[test]
    fn inverse_constant_feedthrough_is_an_origin_impulse() {
        let (t, s) = (Symbol::new("t"), Symbol::new("s"));
        let (time, frequency) = (Expr::symbol("t"), Expr::symbol("s"));
        let pole = Expr::add([frequency.clone(), Expr::integer(1)]);
        let input = Expr::mul([Expr::add([frequency, Expr::integer(2)]), power(&pole, -1)]);
        let expected = Expr::add([
            dirac_delta(time.clone()),
            exponential(Expr::mul([Expr::integer(-1), time.clone()])),
        ])
        .with_domain_condition(DomainCondition::predicate(
            LAPLACE_TIME_DOMAIN_PREDICATE,
            [time],
        ));
        assert_eq!(
            inverse_laplace_transform_extended(&input, &s, &t).unwrap(),
            Some(expected)
        );
    }

    #[test]
    fn inverse_real_irrational_poles_stay_exact() {
        let (t, s) = (Symbol::new("t"), Symbol::new("s"));
        let (time, frequency) = (Expr::symbol("t"), Expr::symbol("s"));
        let input = power(&Expr::add([power(&frequency, 2), Expr::integer(-2)]), -1);
        let root =
            Expr::pow_rational(Expr::integer(2), BigRational::new(1.into(), 2.into())).unwrap();
        let expected = Expr::mul([
            rational(BigRational::new(1.into(), 2.into())),
            root.clone(),
            Expr::apply("sinh", [Expr::mul([root, time.clone()])]),
        ])
        .with_domain_condition(DomainCondition::predicate(
            LAPLACE_TIME_DOMAIN_PREDICATE,
            [time],
        ));
        assert_eq!(
            inverse_laplace_transform_extended(&input, &s, &t).unwrap(),
            Some(expected)
        );
    }
    #[test]
    fn inverse_square_root_singularity_round_trips() {
        let (t, s) = (Symbol::new("t"), Symbol::new("s"));
        let half = BigRational::new(1.into(), 2.into());
        let input = Expr::pow_rational(Expr::symbol("t"), -half.clone()).unwrap();
        let image = Expr::mul([
            Expr::pow_rational(Expr::exact_constant(ExactConstant::Pi), half.clone()).unwrap(),
            Expr::pow_rational(Expr::symbol("s"), -half).unwrap(),
        ]);
        assert_formula(&laplace_transform_extended(&input, &t, &s).unwrap(), &image);
        assert_formula(
            &inverse_laplace_transform_extended(&image, &s, &t)
                .unwrap()
                .unwrap(),
            &input,
        );
    }

    #[test]
    fn inverse_symbolic_linear_pole_is_causal_exponential() {
        let (t, s) = (Symbol::new("t"), Symbol::new("s"));
        let input = Expr::pow(Expr::add([Expr::symbol("s"), Expr::symbol("a")]), -1).unwrap();
        let inverse = inverse_laplace_transform_extended(&input, &s, &t)
            .unwrap()
            .unwrap();
        assert_formula(&inverse, &crate::parse_expr("exp(-a*t)").unwrap());
    }
}
