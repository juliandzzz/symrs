//! Integration on a conic or an elliptic double cover of the x-line.
//! All substitutions are local; no principal root of a square is replaced
//! by its argument. Only the square-free model determines the genus.

mod carlson;
mod hermite;
pub mod hyperelliptic;

use crate::math::{PredicateDecision, is_exact_negative};
use num_rational::BigRational;
use symrs_algebra::{ParametricFactorizationOutcome, ParametricPolynomial as Poly};
use symrs_core::check_cancelled;

use crate::math::radical_roots;
use crate::{Expr, RationalFunction as Function, Symbol};

use super::super::rational::{IntegrationError, integrate_rational};
use super::polynomial::{as_function, split, square_free_cover};
use super::radical::{self, coordinates::Coordinates};
use super::{Result, RischLimits, RischOutcome, RischUnsupported};

pub(super) fn integrate(
    expression: &Expr,
    variable: &Symbol,
    limits: RischLimits,
) -> Result<Option<RischOutcome>> {
    check_cancelled()?;
    let Some(form) = Differential::lower(expression, variable, limits)? else {
        return Ok(None);
    };
    let Some(even) = rational_part(&form.even, variable)? else {
        return Ok(None);
    };
    let mut primitive = even;
    if form.curve.degree() == Some(0) {
        let Some(integral) = rational_part(&form.odd, variable)? else {
            return Ok(None);
        };
        primitive += integral * inverse(form.y)?;
    } else {
        let reduced = hermite::reduce(&form.odd, &form.curve, limits)?;
        primitive += reduced.exact.to_expr()? * &form.y;
        if !reduced.polynomial.is_zero() || !reduced.numerator.is_zero() {
            primitive += if form.curve.degree() >= Some(3) {
                carlson::integrate(&form.curve, &form.y, &reduced)?
            } else {
                euler(&form.curve, &form.y, &reduced)?
            };
        }
    }
    // Replay the rendered result too: catches chart, residue and sheet errors.
    let verified = radical::verifies(expression, &primitive, variable);
    symrs_core::check_cancelled_now()?;
    if !verified {
        return Ok(None);
    }
    // The odd projection of an even quartic can descend entirely to a conic.
    let special = primitive.subexprs().any(|e| {
        matches!(e.view(), crate::ExprView::Function { function, .. }
            if matches!(function.name(), "CarlsonRF" | "CarlsonRD" | "CarlsonRJ"))
    });
    Ok(Some(if special {
        RischOutcome::Special(primitive)
    } else {
        RischOutcome::Elementary(primitive)
    }))
}

/// (even + odd/y) dx, y²=curve.
struct Differential {
    curve: Poly,
    y: Expr,
    even: Function,
    odd: Function,
}

impl Differential {
    fn lower(input: &Expr, x: &Symbol, limits: RischLimits) -> Result<Option<Self>> {
        let Some(form) = Self::lower_any_genus(input, x, limits)? else {
            return Ok(None);
        };
        if form.curve.degree() > Some(4) {
            return Ok(None);
        }
        Ok(Some(form))
    }

    pub(super) fn lower_any_genus(
        input: &Expr,
        x: &Symbol,
        limits: RischLimits,
    ) -> Result<Option<Self>> {
        let mut coordinates = Coordinates::new(input, limits);
        let encoded = coordinates.encode(input)?;
        let Some(roots) = coordinates.quadratic_roots() else {
            return Ok(None);
        };
        let (radicand, sheet, even, coefficient) = match roots {
            [root] if root.expression.contains_symbol(x) => {
                let normal = coordinates.normal_form(encoded)?;
                let (n, d) = split(&normal, &root.symbol)?;
                (
                    root.radicand.clone(),
                    root.expression.clone(),
                    n.coefficient(0).div(&d.coefficient(0))?,
                    n.coefficient(1).div(&d.coefficient(0))?,
                )
            }
            [_, _, ..] => {
                // Products or ratios of several roots need only one sheet
                // if the square is in the base field. Do not combine sums
                // of independent square roots into a spurious double cover.
                let square = coordinates.reduce(encoded.pow(2)?)?;
                let base = square.to_expr()?;
                if !base.contains_symbol(x) || roots.iter().any(|r| base.contains_symbol(&r.symbol))
                {
                    return Ok(None);
                }
                (square, input.clone(), Function::zero(), Function::one())
            }
            _ => return Ok(None),
        };
        let (curve, scale) = square_free_cover(&radicand, x, limits)?;
        let y = sheet * scale.reciprocal()?.to_expr()?;
        let odd = coefficient.mul(&scale)?.mul(&as_function(&curve)?)?;
        Ok(Some(Self {
            curve,
            y,
            even,
            odd,
        }))
    }
}

fn rational_part(value: &Function, x: &Symbol) -> Result<Option<Expr>> {
    if value.is_zero() {
        return Ok(Some(Expr::integer(0)));
    }
    match integrate_rational(value, x) {
        Ok(integral) => Ok(Some(integral.to_expr()?)),
        Err(
            IntegrationError::UnsupportedDenominator | IntegrationError::VariableMismatch { .. },
        ) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

// Every simple pole becomes a polynomial differential under u=1/(x-p),
// z=y/(x-p): dx/((x-p)y)=-du/z and z²=P(p)u²+P'(p)u+lc(P).
fn euler(curve: &Poly, y: &Expr, reduced: &hermite::Reduced) -> Result<Expr> {
    let x = Expr::from(curve.variable());
    let mut terms = Vec::new();
    if !reduced.polynomial.is_zero() {
        let primitive = conic(
            x.clone(),
            y.clone(),
            curve.coefficient(2).to_expr()?,
            curve.coefficient(1).to_expr()?,
        )?;
        terms.push(reduced.polynomial.coefficient(0).to_expr()? * primitive);
    }
    for (pole, residue) in poles(reduced)? {
        let u = inverse(&x - &pole)?;
        let z = y * &u;
        let primitive = conic(
            u,
            z,
            evaluate(curve, &pole)?,
            evaluate(&curve.derivative()?, &pole)?,
        )?;
        terms.push(-residue * primitive);
    }
    Ok(Expr::add(terms))
}

// Euler coordinate 2√a z + 2au + b has log derivative √a/z.
// For negative a take its phase instead; this also works when z < 0.
pub(super) fn conic(u: Expr, z: Expr, a: Expr, b: Expr) -> Result<Expr> {
    if a.is_zero() {
        return if b.is_zero() {
            Ok(u * inverse(z)?)
        } else {
            Ok(Expr::integer(2) * z * inverse(b)?)
        };
    }
    let slope = Expr::integer(2) * &a * u + b;
    if is_exact_negative(&a) == PredicateDecision::True {
        let beta = sqrt(-a)?;
        let tangent = -slope * inverse(Expr::integer(2) * &beta * z)?;
        Ok(Expr::arctan(tangent) * inverse(beta)?)
    } else {
        let alpha = sqrt(a)?;
        Ok(Expr::log_abs(slope + Expr::integer(2) * &alpha * z) * inverse(alpha)?)
    }
}

fn poles(reduced: &hermite::Reduced) -> Result<Vec<(Expr, Expr)>> {
    if reduced.numerator.is_zero() {
        return Ok(Vec::new());
    }
    let derivative = reduced.denominator.derivative()?;
    roots(
        &reduced.denominator,
        reduced.denominator.degree().expect("nonzero denominator"),
    )?
    .into_iter()
    .map(|root| {
        check_cancelled()?;
        let residue =
            evaluate(&reduced.numerator, &root)? * inverse(evaluate(&derivative, &root)?)?;
        Ok((root, residue))
    })
    .collect()
}

fn roots(polynomial: &Poly, required: usize) -> Result<Vec<Expr>> {
    let degree = polynomial.degree().expect("nonzero polynomial");
    let factors = if degree <= 4 {
        vec![polynomial.clone()]
    } else if let ParametricFactorizationOutcome::Complete(result) = polynomial.factor()? {
        result
            .factors
            .into_iter()
            .map(|component| component.factor)
            .collect()
    } else {
        return Err(RischUnsupported::AlgebraicResidues.into());
    };
    let mut roots = Vec::new();
    for factor in factors {
        check_cancelled()?;
        let coefficients = factor
            .coefficients()
            .iter()
            .map(Function::to_expr)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let values = radical_roots(&coefficients).ok_or(RischUnsupported::AlgebraicResidues)?;
        // The signed real chart cannot use a complex branch point or pole.
        roots.extend(values.into_iter().map(|(root, _)| root).filter(|root| {
            !root
                .without_conditions()
                .subexprs()
                .any(|e| matches!(e.view(), crate::ExprView::Function { .. }))
        }));
    }
    if roots.len() < required {
        return Err(RischUnsupported::AlgebraicResidues.into());
    }
    roots.sort_by_key(|r| r.as_rational().is_none());
    Ok(roots)
}

fn evaluate(polynomial: &Poly, value: &Expr) -> Result<Expr> {
    let mut result = Expr::integer(0);
    for coefficient in polynomial.coefficients().iter().rev() {
        check_cancelled()?;
        result = result * value + coefficient.to_expr()?;
    }
    Ok(result)
}

fn sqrt(value: Expr) -> Result<Expr> {
    Ok(Expr::pow_rational(
        value,
        BigRational::new(1.into(), 2.into()),
    )?)
}

fn inverse(value: Expr) -> Result<Expr> {
    Ok(Expr::pow(value, -1)?)
}

#[cfg(test)]
mod tests;
