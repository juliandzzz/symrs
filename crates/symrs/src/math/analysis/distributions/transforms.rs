//! Exact Hilbert pairs and real-axis boundary values.

use std::slice;

use num_rational::BigRational;
use num_traits::{Signed, Zero};

use crate::math::numeric_predicates::is_real_expression;
use crate::math::special::integrals::erfi;
use crate::math::{PredicateDecision, is_exact_negative, is_exact_positive};
use crate::{ExactConstant, Expr, ExprView, Symbol, cos, pi, sin};

use super::{
    Affine, DistributionError, Region, addends, check_work, coefficients, delta, rational,
    rational_coefficients, shift, validate_domain, validate_smooth_value,
};

const PRINCIPAL_VALUE_RECIPROCAL: &str = "PrincipalValueReciprocal";

/// Imaginary direction of approach for the denominator `u ± iε`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BoundarySide {
    /// `u + iε`, with `ε` decreasing to zero through positive values.
    Upper,
    /// `u - iε`, with `ε` decreasing to zero through positive values.
    Lower,
}

/// Which component of an upper-half-plane boundary response is known.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KramersKronigInput {
    /// Recover the imaginary component as `H(real)`.
    Real,
    /// Recover the real component as `-H(imaginary)`.
    Imaginary,
}

/// Constructs the Cauchy principal value of `1/(a x+b)` as
/// `a⁻¹ PrincipalValueReciprocal(x+b/a)` rather than an ordinary inverse.
///
/// # Errors
/// Rejects guarded or non-rational-affine arguments and zero slope.
pub fn principal_value_reciprocal(
    argument: &Expr,
    variable: &Symbol,
) -> Result<Expr, DistributionError> {
    let affine = Affine::parse(argument, variable)?;
    Ok(rational(affine.slope.recip()) * pv(affine.shift(variable)))
}

/// Gives the Sokhotski–Plemelj boundary value
/// `1/(u ± i0) = pv(1/u) ∓ iπ δ(u)` for a rational affine real `u`.
/// The delta weight is unsigned even when the real affine slope is negative.
///
/// # Errors
/// Rejects guarded or non-rational-affine arguments and zero slope.
pub fn sokhotski_plemelj(
    argument: &Expr,
    variable: &Symbol,
    side: BoundarySide,
) -> Result<Expr, DistributionError> {
    let affine = Affine::parse(argument, variable)?;
    let signed_weight = match side {
        BoundarySide::Upper => -affine.slope.abs().recip(),
        BoundarySide::Lower => affine.slope.abs().recip(),
    };
    let argument = affine.shift(variable);
    Ok(rational(affine.slope.recip()) * pv(argument.clone())
        + rational(signed_weight)
            * Expr::exact_constant(ExactConstant::ImaginaryUnit)
            * pi()
            * delta(argument, 0))
}

/// Applies `Hf(x) = (1/π) pv ∫ f(t)/(x-t) dt` on the real line.
/// The table is linear and supports constants (symmetric truncation at infinity),
/// affine sine/cosine, quadratic Gaussians `exp(-a x^2 + b x + c)` with `a > 0`,
/// delta and principal-value reciprocal, and ratios of an affine numerator to a
/// rational quadratic with no real poles. This includes shifted Lorentzians and
/// their odd conjugates with any exact positive width whose square is rational.
/// Free parameters are real.
///
/// # Errors
/// Rejects inputs outside the exact table, including an ordinary reciprocal
/// with a real pole: construct its principal-value extension explicitly.
pub fn hilbert_transform(expression: &Expr, variable: &Symbol) -> Result<Expr, DistributionError> {
    check_work(expression)?;
    validate_domain(expression, variable, Region::WHOLE_LINE)?;
    let terms = addends(expression)
        .iter()
        .map(|term| hilbert_term(term, variable))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Expr::add(terms))
}

/// Recovers the other boundary component using the unsubtracted
/// Kramers–Kronig relations. The caller supplies real or imaginary boundary
/// data of a response analytic in the upper half-plane and satisfying the
/// decay needed for an unsubtracted dispersion relation; a single boundary
/// expression does not certify those analytic hypotheses.
///
/// # Errors
/// Rejects known nonreal components as well as inputs outside the Hilbert table.
pub fn kramers_kronig(
    known_component: &Expr,
    variable: &Symbol,
    input: KramersKronigInput,
) -> Result<Expr, DistributionError> {
    if !is_real_expression(known_component) {
        return Err(DistributionError::UnsupportedHilbertInput);
    }
    let transformed = hilbert_transform(known_component, variable)?;
    Ok(match input {
        KramersKronigInput::Real => transformed,
        KramersKronigInput::Imaginary => -transformed,
    })
}

fn hilbert_term(term: &Expr, variable: &Symbol) -> Result<Expr, DistributionError> {
    let factors = match term.view() {
        ExprView::Mul(factors) => factors,
        _ => slice::from_ref(term),
    };
    let (dependent, constant): (Vec<_>, Vec<_>) = factors
        .iter()
        .cloned()
        .partition(|factor| factor.contains_symbol(variable));
    let coefficient = Expr::mul(constant);
    validate_smooth_value(&coefficient)?;
    if dependent.is_empty() {
        return Ok(Expr::integer(0));
    }
    if let [head] = dependent.as_slice()
        && let ExprView::Function { function, args } = head.view()
    {
        let value = match (function.name(), args) {
            ("sin" | "Sin", [arg]) => hilbert_trig(arg, variable, true)?,
            ("cos" | "Cos", [arg]) => hilbert_trig(arg, variable, false)?,
            ("exp" | "Exp", [arg]) => hilbert_gaussian(arg, variable)?,
            (PRINCIPAL_VALUE_RECIPROCAL, [arg]) => {
                let affine = Affine::parse(arg, variable)?;
                -rational(affine.slope.recip()) * pi() * delta(affine.shift(variable), 0)
            }
            ("DiracDelta", [arg] | [arg, _]) if args.get(1).is_none_or(Expr::is_zero) => {
                let affine = Affine::parse(arg, variable)?;
                rational(affine.slope.abs().recip())
                    * pi().pow_i64(-1)?
                    * pv(affine.shift(variable))
            }
            _ => return Err(DistributionError::UnsupportedHilbertInput),
        };
        return Ok(coefficient * value);
    }
    Ok(coefficient * hilbert_ratio(&dependent, variable)?)
}

fn hilbert_gaussian(argument: &Expr, variable: &Symbol) -> Result<Expr, DistributionError> {
    validate_smooth_value(argument)?;
    let [constant, linear, quadratic] = rational_coefficients(argument, variable)
        .ok_or(DistributionError::UnsupportedHilbertInput)?;
    if !quadratic.is_negative() {
        return Err(DistributionError::UnsupportedHilbertInput);
    }
    let decay = -quadratic;
    let twice = &decay + &decay;
    let center = linear.clone() / twice;
    let offset = constant + (&linear * &linear) / (&decay * BigRational::from_integer(4.into()));
    let half = BigRational::new(1.into(), 2.into());
    let decay_expression = rational(decay);
    let root = Expr::pow_rational(decay_expression.clone(), half.clone())?;
    let shifted = shift(variable, &center);
    let exponent = Expr::add([
        rational(offset),
        Expr::mul([
            Expr::integer(-1),
            decay_expression,
            Expr::pow(shifted.clone(), 2)?,
        ]),
    ]);
    Ok(Expr::mul([
        erfi(Expr::mul([root, shifted])),
        Expr::apply("exp", [exponent]),
    ]))
}

fn hilbert_trig(argument: &Expr, variable: &Symbol, sine: bool) -> Result<Expr, DistributionError> {
    validate_smooth_value(argument)?;
    if !is_real_expression(argument) {
        return Err(DistributionError::UnsupportedHilbertInput);
    }
    let [_, slope] =
        coefficients(argument, variable).ok_or(DistributionError::UnsupportedHilbertInput)?;
    let sign = if is_exact_positive(&slope) == PredicateDecision::True {
        1
    } else if is_exact_negative(&slope) == PredicateDecision::True {
        -1
    } else if slope.is_zero() {
        return Ok(Expr::integer(0));
    } else {
        return Err(DistributionError::UnsupportedHilbertInput);
    };
    Ok(if sine {
        -sign * cos(argument)
    } else {
        sign * sin(argument)
    })
}

fn hilbert_ratio(factors: &[Expr], variable: &Symbol) -> Result<Expr, DistributionError> {
    let mut inverse_factors = factors.iter().filter_map(|factor| match factor.view() {
        ExprView::Pow { base, exponent } if exponent == &num_bigint::BigInt::from(-1) => {
            Some((factor, base))
        }
        _ => None,
    });
    let (inverse, denominator) = inverse_factors
        .next()
        .filter(|_| inverse_factors.next().is_none())
        .ok_or(DistributionError::UnsupportedHilbertInput)?;
    let [d0, d1, d2] = rational_coefficients(denominator, variable)
        .filter(|[_, _, d2]: &[BigRational; 3]| !d2.is_zero())
        .ok_or(DistributionError::UnsupportedHilbertInput)?;
    let center = -d1 / (&d2 + &d2);
    let width_squared = d0 / d2 - &center * &center;
    if !width_squared.is_positive() {
        return Err(DistributionError::UnsupportedHilbertInput);
    }
    let width_squared = rational(width_squared);
    let half = BigRational::new(1.into(), 2.into());
    let width = Expr::pow_rational(width_squared.clone(), half.clone())?;
    let inverse_width = Expr::pow_rational(width_squared, -half)?;
    let numerator = Expr::mul(factors.iter().filter(|factor| *factor != inverse).cloned());
    validate_smooth_value(&numerator)?;
    let [b0, b1] =
        coefficients(&numerator, variable).ok_or(DistributionError::UnsupportedHilbertInput)?;
    let at_center = b0 + &b1 * rational(center.clone());
    // For u = x-c the pair 1/(u²+w²), u/(u²+w²) transforms to
    // u/(w(u²+w²)), -w/(u²+w²). Retain the source denominator scale.
    Ok((at_center * inverse_width * shift(variable, &center) - b1 * width) * inverse)
}

fn pv(argument: Expr) -> Expr {
    Expr::apply(PRINCIPAL_VALUE_RECIPROCAL, [argument])
}
