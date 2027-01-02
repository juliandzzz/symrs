//! Exact interval integration for Fourier projections.

use std::slice;

use thiserror::Error;

use crate::math::elementary_simplification::reduce_trigonometric_products;
use crate::math::numeric_predicates::is_real_expression;
use crate::math::{
    DefiniteIntegralDivergence, DefiniteIntegralOutcome, DefiniteIntegralResourceLimit,
    DefiniteIntegralUnsupported, DifferentiationError, ElementarySimplifyError,
    PolynomialUtilityOutcome, PredicateDecision, coefficient_in_variable, definite_integral,
    differentiate, is_exact_negative, is_exact_positive, polynomial_in_variable,
};
use crate::{DomainCondition, Expr, ExprError, ExprExt, ExprView, Symbol, cos, pi, sin};

/// Largest degree for which the coefficient vector is addressable.
pub const MAX_FOURIER_DEGREE: u64 = (isize::MAX as usize / size_of::<Expr>() - 1) as u64;

#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum FourierError {
    /// Computation interrupted by the caller or a deadline.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error("Fourier endpoints must be independent of the variable and provably increasing")]
    InvalidInterval,
    #[error("Fourier integration requires real-valued branches with no variable-dependent guards")]
    InvalidBranch,
    #[error("piecewise Fourier integration requires exactly ordered affine factors")]
    UnsupportedCondition,
    #[error("no piecewise branch covers an open subinterval of the period")]
    UncoveredInterval,
    #[error("no supported exact Fourier integral for {0}")]
    UnsupportedIntegral(Expr),
    #[error("formal Fourier mode requires a fresh symbol and polynomial branches")]
    InvalidSymbolicMode,
    #[error("Fourier synthesis degree {0} exceeds {MAX_FOURIER_DEGREE}")]
    DegreeLimit(u64),
    #[error("convolution requires the same variable and period")]
    IncompatibleSeries,
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Simplification(#[from] ElementarySimplifyError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Divergent(#[from] DefiniteIntegralDivergence),
    #[error(transparent)]
    IntegrationLimit(#[from] DefiniteIntegralResourceLimit),
    #[error(transparent)]
    IntegrationUnsupported(#[from] DefiniteIntegralUnsupported),
}

#[derive(Debug)]
pub(super) struct Piece<'a> {
    value: &'a Expr,
    endpoints: [Expr; 2],
}

impl<'a> Piece<'a> {
    pub(super) fn new(
        value: &'a Expr,
        variable: &Symbol,
        endpoints: [Expr; 2],
    ) -> Result<Self, FourierError> {
        if !is_real_expression(value)
            || value.domain_conditions().iter().any(|condition| {
                let arguments = match condition {
                    DomainCondition::NonZero(e) => slice::from_ref(e),
                    DomainCondition::Predicate { args, .. } => args,
                };
                arguments.iter().any(|e| e.contains_symbol(variable))
            })
        {
            return Err(FourierError::InvalidBranch);
        }
        Ok(Self { value, endpoints })
    }

    pub(super) fn allows_symbolic_mode(&self, variable: &Symbol, mode: &Symbol) -> bool {
        !self.value.contains_symbol(mode)
            && !self.endpoints.iter().any(|e| e.contains_symbol(mode))
            && matches!(
                polynomial_in_variable(self.value, variable),
                PolynomialUtilityOutcome::Value(_)
            )
    }

    pub(super) fn integrate(
        &self,
        variable: &Symbol,
        integrand: &impl Fn(&Expr) -> Expr,
    ) -> Result<Expr, FourierError> {
        let expr = integrand(self.value).expand()?;
        let terms = reduce_trigonometric_products(&expr)?.expand()?;
        let integrals = addends(&terms)
            .iter()
            .map(|term| integrate_term(term, variable, &self.endpoints))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Expr::add(integrals).with_conditions(terms.domain_conditions().iter().cloned()))
    }
}

fn integrate_term(
    term: &Expr,
    variable: &Symbol,
    endpoints: &[Expr; 2],
) -> Result<Expr, FourierError> {
    let factors = match term.view() {
        ExprView::Mul(factors) => factors,
        _ => slice::from_ref(term),
    };
    for (i, factor) in factors.iter().enumerate() {
        crate::check_cancelled()?;
        if let ExprView::Function {
            function,
            args: [angle],
        } = factor.view()
            && matches!(function.name(), "sin" | "cos" | "Sin" | "Cos")
            && angle.contains_symbol(variable)
        {
            let amplitude = Expr::mul(factors[..i].iter().chain(&factors[i + 1..]).cloned())
                .with_conditions(term.domain_conditions().iter().cloned());
            let cosine = function.name().eq_ignore_ascii_case("cos");
            return harmonic_integral(amplitude, cosine, angle, variable, endpoints);
        }
    }
    let [lower, upper] = endpoints;
    let PolynomialUtilityOutcome::Value(degree) = polynomial_in_variable(term, variable) else {
        if let (Some(a), Some(b)) = (lower.as_rational(), upper.as_rational()) {
            return match definite_integral(term, variable, a.clone(), b.clone()) {
                DefiniteIntegralOutcome::Finite(value) => Ok(value.value().clone()),
                DefiniteIntegralOutcome::Divergent(reason) => Err(reason.into()),
                DefiniteIntegralOutcome::Unsupported(reason) => Err(reason.into()),
                DefiniteIntegralOutcome::ResourceLimit(reason) => Err(reason.into()),
            };
        }
        return Err(FourierError::UnsupportedIntegral(term.clone()));
    };
    let Some(degree) = degree else {
        return Ok(term.clone());
    };
    // The expanded addend is a single monomial in the integration variable.
    let coeff = coefficient(term, variable, degree)
        .ok_or_else(|| FourierError::UnsupportedIntegral(term.clone()))?;
    let power = u64::from(degree) + 1;
    let difference = Expr::pow(upper.clone(), power)? - Expr::pow(lower.clone(), power)?;
    Ok((coeff * difference).div(&Expr::integer(power))?)
}

fn harmonic_integral(
    mut amplitude: Expr,
    mut sine_primitive: bool,
    angle: &Expr,
    variable: &Symbol,
    endpoints: &[Expr; 2],
) -> Result<Expr, FourierError> {
    let PolynomialUtilityOutcome::Value(degree) = polynomial_in_variable(&amplitude, variable)
    else {
        return Err(FourierError::UnsupportedIntegral(amplitude));
    };
    let rate = affine_rate(angle, variable)
        .ok_or_else(|| FourierError::UnsupportedIntegral(angle.clone()))?;
    let inverse = reciprocal(&rate)?;
    let mut scale = if sine_primitive {
        inverse.clone()
    } else {
        -&inverse
    };
    let span = normalize(&(&endpoints[1] - &endpoints[0]))?;
    let turns = normalize(&(rate * span * reciprocal(&pi())? * half()))?;
    let eval = |index: usize| normalize(&angle.subs([(variable, &endpoints[index])])?);
    let lower = eval(0)?;
    let upper = if turns.as_rational().is_some_and(|r| r.is_integer()) {
        lower.clone()
    } else {
        eval(1)?
    };
    let phases = [lower, upper];
    let sines = [sin(&phases[0]).simplify()?, sin(&phases[1]).simplify()?];
    let cosines = [cos(&phases[0]).simplify()?, cos(&phases[1]).simplify()?];
    let mut values = Vec::new();
    // Repeated integration by parts terminates once all polynomial derivatives vanish.
    for k in 0..=degree.unwrap_or(0) {
        crate::check_cancelled()?;
        let trig = if sine_primitive { &sines } else { &cosines };
        let lo = amplitude.subs([(variable, &endpoints[0])])? * &trig[0];
        let hi = amplitude.subs([(variable, &endpoints[1])])? * &trig[1];
        values.push(&scale * (hi - lo));
        if Some(k) == degree {
            break;
        }
        amplitude = differentiate(&amplitude, variable)?;
        sine_primitive = !sine_primitive;
        scale = if sine_primitive {
            -scale * &inverse
        } else {
            scale * &inverse
        };
    }
    Ok(Expr::add(values))
}

pub(super) fn reciprocal(value: &Expr) -> Result<Expr, ExprError> {
    let inverse = match value.view() {
        ExprView::Mul(factors) => Expr::mul(
            factors
                .iter()
                .map(reciprocal)
                .collect::<Result<Vec<_>, _>>()?,
        ),
        ExprView::Pow { base, exponent } => Expr::pow(base.clone(), -exponent)?,
        _ => value.pow_i64(-1)?,
    };
    Ok(inverse.with_conditions(value.domain_conditions().iter().cloned()))
}

pub(super) fn affine_rate(expr: &Expr, variable: &Symbol) -> Option<Expr> {
    if !matches!(
        polynomial_in_variable(expr, variable),
        PolynomialUtilityOutcome::Value(None | Some(0 | 1))
    ) {
        return None;
    }
    coefficient(expr, variable, 1)
}

pub(super) fn coefficient(expr: &Expr, variable: &Symbol, degree: u32) -> Option<Expr> {
    match coefficient_in_variable(expr, variable, degree) {
        PolynomialUtilityOutcome::Value(value) => Some(value),
        _ => None,
    }
}

pub(super) fn integer_phases(expression: &Expr, mode: &Symbol) -> Result<Expr, FourierError> {
    let inverse_pi = reciprocal(&pi())?;
    let mut replacements = Vec::new();
    for node in expression.subexprs() {
        let ExprView::Function {
            function,
            args: [angle],
        } = node.view()
        else {
            continue;
        };
        if !matches!(function.name(), "sin" | "cos") || !angle.contains_symbol(mode) {
            continue;
        }
        let ratio = normalize(&(angle * &inverse_pi))?;
        let odd = |coefficient: Expr| {
            let value = coefficient.as_rational()?;
            value
                .is_integer()
                .then(|| value.to_integer() % 2_i64 != 0.into())
        };
        let (Some(slope), Some(intercept)) = (
            affine_rate(&ratio, mode).and_then(odd),
            coefficient(&ratio, mode, 0).and_then(odd),
        ) else {
            continue;
        };
        let value = if function.name() == "sin" {
            Expr::integer(0)
        } else {
            let parity = if slope {
                Expr::apply("pow", [(-1).into(), Expr::from(mode)])
            } else {
                1.into()
            };
            if intercept { -parity } else { parity }
        };
        replacements.push((node, value));
    }
    normalize(&expression.subs(replacements)?)
}

pub(super) fn normalize(expr: &Expr) -> Result<Expr, FourierError> {
    let expr = expr.expand()?.simplify()?;
    let guards = expr.domain_conditions().iter().filter(|guard| match guard {
        DomainCondition::NonZero(e) => {
            let e = e.without_conditions();
            is_exact_positive(&e) != PredicateDecision::True
                && is_exact_negative(&e) != PredicateDecision::True
        }
        DomainCondition::Predicate { .. } => true,
    });
    Ok(expr.without_conditions().with_conditions(guards.cloned()))
}

fn addends(expr: &Expr) -> &[Expr] {
    match expr.view() {
        ExprView::Add(terms) => terms,
        _ => slice::from_ref(expr),
    }
}

pub(super) fn half() -> Expr {
    Expr::rational(1, 2).expect("nonzero denominator")
}
