//! Constructive special-function extension of the elementary decision.
//!
//! Project onto logarithmic derivatives and hyperexponential pullbacks, then
//! reduce Laurent modes modulo exact derivatives (Knowles/Cherry/Raab). A
//! missing projection is not a negative decision. All returned combinations
//! are differentiated and checked in an independent rational atom alphabet.

mod exact;
mod exponential;

use std::collections::HashSet;

use num_traits::ToPrimitive;
use symrs_core::check_cancelled;

use crate::math::differentiate;
use crate::math::special::{
    integrals::{cos_integral, sin_integral},
    log_integral::log_integral,
    polylog::{PolylogError, polylog},
};
use crate::{Expr, ExprView, Symbol, cos, ln, sin};

use super::{Result, RischLimits, RischOutcome, RischUnsupported, local_or_tower};
use exact::{certify, moments, normal, proportional, ratio};

pub(super) fn integrate(
    expression: &Expr,
    variable: &Symbol,
    limits: RischLimits,
) -> Result<Option<Expr>> {
    symrs_core::check_cancelled_now()?;
    let source = expression.without_conditions();
    check_input(&source, variable, limits)?;
    let terms = match source.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(&source),
    };
    let mut parts = Vec::with_capacity(terms.len());
    let mut special = false;
    for term in terms {
        check_cancelled()?;
        if let Some(value) = integrate_term(term, variable, limits)? {
            special = true;
            parts.push(value);
            continue;
        }
        if terms.len() == 1 {
            return Ok(None);
        }
        match local_or_tower(term, variable, limits)? {
            RischOutcome::Elementary(value) => parts.push(value),
            RischOutcome::Unsupported(reason @ RischUnsupported::Limit(_)) => {
                return Err(reason.into());
            }
            _ => return Ok(None),
        }
    }
    if !special {
        return Ok(None);
    }
    certify(&source, Expr::add(parts), variable)
}

fn check_input(source: &Expr, x: &Symbol, limits: RischLimits) -> Result<()> {
    let mut extensions = HashSet::new();
    for node in source.subexprs() {
        check_cancelled()?;
        match node.view() {
            ExprView::Pow { exponent, .. }
                if exponent
                    .magnitude()
                    .to_u32()
                    .is_none_or(|d| d as usize > limits.max_degree) =>
            {
                return Err(RischUnsupported::Limit("input exponent").into());
            }
            ExprView::Function { .. } if node.contains_symbol(x) => {
                extensions.insert(node);
                if extensions.len() > limits.max_extensions {
                    return Err(RischUnsupported::Limit("extensions").into());
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn check_degree(degree: i64, limits: RischLimits) -> Result<()> {
    if degree.unsigned_abs() > limits.max_rde_degree as u64 {
        return Err(RischUnsupported::Limit("RDE degree").into());
    }
    Ok(())
}

fn integrate_term(source: &Expr, x: &Symbol, limits: RischLimits) -> Result<Option<Expr>> {
    for node in source.subexprs() {
        check_cancelled()?;
        let ExprView::Function {
            function,
            args: [u],
        } = node.view()
        else {
            continue;
        };
        if !u.contains_symbol(x) {
            continue;
        }
        let value = match function.name() {
            "exp" => exponential::integrate(source, u, x, limits)?,
            "log" => logarithmic(source, u, x, limits)?,
            "sin" | "cos" => oscillatory(source, u, function.name() == "sin", x, limits)?,
            _ => continue,
        };
        if value.is_some() {
            return Ok(value);
        }
    }
    Ok(None)
}

fn logarithmic(source: &Expr, u: &Expr, x: &Symbol, limits: RischLimits) -> Result<Option<Expr>> {
    let Ok(li) = log_integral(u.clone()) else {
        return Ok(None);
    };
    if let Some(value) = proportional(source, li.clone(), x)? {
        return Ok(Some(value));
    }
    let t = ln(u);
    if let Some(modes) = moments(source, u, &t, x)?
        && modes.keys().any(|k| *k < 0)
    {
        // d(u log(u)^k) = (log(u)^k + k log(u)^(k-1)) du.
        let mut terms = Vec::new();
        for (mut k, mut coefficient) in modes {
            check_degree(k, limits)?;
            while k != -1 {
                check_cancelled()?;
                if k < -1 {
                    k += 1;
                    coefficient = coefficient.div(&Expr::from(k))?;
                    terms.push(&coefficient * u * t.pow_i64(k)?);
                    coefficient = -coefficient;
                } else {
                    terms.push(&coefficient * u * t.pow_i64(k)?);
                    coefficient *= Expr::from(-k);
                    k -= 1;
                }
            }
            terms.push(coefficient * &li);
        }
        return Ok(Some(Expr::add(terms)));
    }
    // d li(u^(k+1)) = u^k du/log(u) on u>0. The guard is used again
    // during replay; log(u^m) cannot be split for an arbitrary real base.
    if let Some(modes) = moments(source, &t.pow_i64(-1)?, u, x)?
        && modes.keys().any(|&k| k != -1)
    {
        let mut terms = Vec::new();
        for (k, coefficient) in modes {
            check_cancelled()?;
            let integral = if k == -1 {
                Expr::apply("log_abs", [t.clone()])
            } else {
                let Ok(integral) = log_integral(u.pow_i64(k + 1)?) else {
                    return Ok(None);
                };
                integral
            };
            terms.push(coefficient * integral);
        }
        return Ok(Some(Expr::add(terms).with_domain_condition(positive(u))));
    }
    dilogarithmic(source, u, x)
}

fn positive(base: &Expr) -> crate::DomainCondition {
    crate::DomainCondition::predicate(
        crate::math::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE,
        [base.clone()],
    )
}

fn dilogarithmic(source: &Expr, u: &Expr, x: &Symbol) -> Result<Option<Expr>> {
    let Ok(du) = differentiate(u, x) else {
        return Ok(None);
    };
    let Some(denominator) = ratio(&(ln(u) * &du), source)? else {
        return Ok(None);
    };
    let Ok(derivative) = differentiate(&denominator, x) else {
        return Ok(None);
    };
    let Some(slope) = ratio(&derivative, &du)? else {
        return Ok(None);
    };
    if slope.is_zero() || slope.contains_symbol(x) {
        return Ok(None);
    }
    let intercept = normal(&(&denominator - &slope * u))?;
    if intercept.is_zero() || intercept.contains_symbol(x) {
        return Ok(None);
    }
    // ∫ log(u) du/(a u + b). At the pole u=1, use −Li₂(1-u)/a alone.
    let (argument, correction, scale) = if normal(&(&slope + &intercept))?.is_zero() {
        (normal(&(1 - u))?, Expr::from(0), -slope)
    } else {
        let z = normal(&(-&slope * u).div(&intercept)?)?;
        let correction = ln(u) * ln(1 - &z);
        (z, correction, slope)
    };
    match polylog(2, argument) {
        Ok(value) => Ok(ratio(&Expr::from(1), &scale)?.map(|weight| weight * (value + correction))),
        Err(PolylogError::Cancelled(e)) => Err(e.into()),
        Err(PolylogError::Expression(e)) => Err(e.into()),
        Err(_) => Ok(None),
    }
}

fn oscillatory(
    source: &Expr,
    u: &Expr,
    sine: bool,
    x: &Symbol,
    limits: RischLimits,
) -> Result<Option<Expr>> {
    let integral = |sine| {
        if sine {
            sin_integral(u.clone())
        } else {
            cos_integral(u.clone())
        }
    };
    let wave = |sine| if sine { sin(u) } else { cos(u) };
    if let Some(value) = proportional(source, integral(sine), x)? {
        return Ok(Some(value));
    }
    let Some(modes) = moments(source, &wave(sine), u, x)? else {
        return Ok(None);
    };
    if !modes.keys().any(|k| *k < 0) {
        return Ok(None);
    }
    // The pair of Laurent recurrences is triangular away from the simple pole.
    let mut terms = Vec::new();
    for (mut k, mut coefficient) in modes {
        let mut sine = sine;
        check_degree(k, limits)?;
        while k != -1 {
            check_cancelled()?;
            if k < -1 {
                k += 1;
                coefficient = coefficient.div(&Expr::from(k))?;
                terms.push(&coefficient * u.pow_i64(k)? * wave(sine));
                if sine {
                    coefficient = -coefficient;
                }
            } else {
                if sine {
                    coefficient = -coefficient;
                }
                terms.push(&coefficient * u.pow_i64(k)? * wave(!sine));
                coefficient *= Expr::from(-k);
                k -= 1;
            }
            sine = !sine;
        }
        if !coefficient.is_zero() {
            terms.push(coefficient * integral(sine));
        }
    }
    Ok(Some(Expr::add(terms)))
}

#[cfg(test)]
mod elementary_tests;
#[cfg(test)]
mod tests;
