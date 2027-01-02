//! Exact coefficient projection and derivative replay on the common local domain.

use std::collections::{BTreeMap, HashMap};

use symrs_algebra::parametric::sparse::split_variable;
use symrs_core::{check_cancelled, substitute};

use crate::math::differentiate;
use crate::math::simplify::field_bridge::{
    BridgeError, BridgeOptions, ExprFieldBridge, OpaquePolicy, normalize_opaque, together_expr,
};
use crate::{DomainCondition, Expr, ExprView, RationalFunction, Symbol, exp, ln};

use super::super::{Result, RischError, RischUnsupported};

/// Coefficients of f(x)/(kernel(x) D(u)) in the Laurent basis of u.
/// The formal indeterminate must not alias x, a parameter, or an opaque atom.
pub(super) fn moments(
    source: &Expr,
    kernel: &Expr,
    u: &Expr,
    x: &Symbol,
) -> Result<Option<BTreeMap<i64, Expr>>> {
    let Ok(du) = differentiate(u, x) else {
        return Ok(None);
    };
    if du.is_zero() {
        return Ok(None);
    }
    let t = (0usize..)
        .map(|index| Symbol::new(format!("risch::moment{index}")))
        .find(|name| !source.contains_symbol(name) && !u.contains_symbol(name))
        .expect("finite source alphabet");
    let ratio = source.div(&(kernel * &du))?.without_conditions();
    let replacement = HashMap::from([(u.without_conditions(), Expr::from(&t))]);
    let formal = substitute(&ratio, &replacement)?;
    if let Some(coefficients) = laurent(&formal, &t, x)? {
        return Ok(Some(coefficients));
    }
    // A translated polynomial may already have been expanded in x.
    let slope = normal(&du)?;
    if slope.contains_symbol(x) || slope.is_zero() {
        return Ok(None);
    }
    let intercept = normal(&(u - &slope * Expr::from(x)))?;
    if intercept.contains_symbol(x) {
        return Ok(None);
    }
    let inverse = (Expr::from(&t) - intercept).div(&slope)?;
    let formal = substitute(&ratio, &HashMap::from([(Expr::from(x), inverse)]))?;
    laurent(&formal, &t, x)
}

fn laurent(value: &Expr, t: &Symbol, x: &Symbol) -> Result<Option<BTreeMap<i64, Expr>>> {
    let mut bridge = ExprFieldBridge::default();
    let fraction = bridge
        .intern_expr(&value.without_conditions())
        .map_err(bridge_error)?;
    let mut denominator = split_variable::<i64>(fraction.denominator(), t)?;
    if denominator.len() != 1 {
        return Ok(None);
    }
    let (shift, unit) = denominator.pop_first().expect("one denominator monomial");
    let mut coefficients = BTreeMap::new();
    for (degree, polynomial) in split_variable::<i64>(fraction.numerator(), t)? {
        check_cancelled()?;
        let coefficient = RationalFunction::new(polynomial, unit.clone())?;
        let coefficient = bridge.restore(&coefficient).map_err(bridge_error)?;
        if coefficient.contains_symbol(x) || coefficient.contains_symbol(t) {
            return Ok(None);
        }
        coefficients.insert(degree - shift, coefficient);
    }
    Ok(Some(coefficients))
}

/// Form a ratio in the field, not by inserting temporary nonzero guards on
/// an entire derivative: only poles of the reduced coefficient are needed.
pub(super) fn ratio(source: &Expr, divisor: &Expr) -> Result<Option<Expr>> {
    let mut bridge = ExprFieldBridge::default();
    let entries = bridge
        .intern_many([&source.without_conditions(), &divisor.without_conditions()])
        .map_err(bridge_error)?;
    if entries[1].is_zero() {
        return Ok(None);
    }
    let value = entries[0].div(&entries[1])?;
    Ok(Some(bridge.restore(&value).map_err(bridge_error)?))
}

pub(super) fn normal(value: &Expr) -> Result<Expr> {
    together_expr(
        value,
        BridgeOptions {
            preserve_conditions: false,
            ..Default::default()
        },
    )
    .map_err(bridge_error)
}

/// A proportional candidate still goes through `certify` after assembly.
pub(super) fn proportional(source: &Expr, primitive: Expr, x: &Symbol) -> Result<Option<Expr>> {
    let Ok(derivative) = differentiate(&primitive, x) else {
        return Ok(None);
    };
    let Some(scale) = ratio(source, &derivative)? else {
        return Ok(None);
    };
    if scale.contains_symbol(x) {
        return Ok(None);
    }
    Ok(Some(scale * primitive))
}

pub(super) fn certify(source: &Expr, primitive: Expr, x: &Symbol) -> Result<Option<Expr>> {
    check_cancelled()?;
    let Ok(derivative) = differentiate(&primitive, x) else {
        return Ok(None);
    };
    let residual = (&derivative - source).without_conditions();
    if !residual.is_zero() && !zero(&residual, x, derivative.domain_conditions())? {
        return Ok(None);
    }
    Ok(Some(primitive.with_conditions(
        derivative.domain_conditions().iter().cloned(),
    )))
}

fn zero(residual: &Expr, x: &Symbol, guards: &[DomainCondition]) -> Result<bool> {
    let reduced = normal(residual)?;
    if reduced.is_zero() {
        return Ok(true);
    }
    // Completing a power translates the phase, and Li₂(1-u) introduces
    // log(1-(1-u)). Only split logarithms of integer powers of a base
    // with an explicit positive-domain guard.
    let mut replacements = HashMap::new();
    let mut phases = Phases::default();
    for node in reduced.subexprs() {
        check_cancelled()?;
        let ExprView::Function {
            function,
            args: [argument],
        } = node.view()
        else {
            continue;
        };
        let replacement = match function.name() {
            "log"
                if let ExprView::Pow { base, exponent } = argument.view()
                    && guards.contains(&super::positive(base)) =>
            {
                Expr::from(exponent.clone()) * ln(normal(base)?)
            }
            "log" => ln(normal(argument)?),
            "exp" => phases.exponential(argument, x)?,
            _ => continue,
        };
        replacements.insert(node.clone(), replacement);
    }
    let expanded = substitute(&reduced, &replacements)?;
    let split = normalize_opaque(&expanded, OpaquePolicy::SplitFractionalPowers, None)
        .map_err(bridge_error)?;
    if split.is_zero() {
        return Ok(true);
    }
    Ok(quadratic(&split)?.is_zero())
}

/// Exponential arguments with the same nonconstant part share one generator.
/// Keep the *difference* of their offsets: splitting both phases independently
/// would leave, e.g., exp(5) exp(-8) unrelated to exp(-3).
#[derive(Default)]
struct Phases(HashMap<Expr, Expr>);

impl Phases {
    fn exponential(&mut self, argument: &Expr, x: &Symbol) -> Result<Expr> {
        let phase = quadratic(argument)?;
        let terms = match phase.view() {
            ExprView::Add(terms) => terms,
            _ => std::slice::from_ref(&phase),
        };
        let dependent: Vec<_> = terms
            .iter()
            .filter(|term| term.contains_symbol(x))
            .cloned()
            .collect();
        let (generator, offset) = if dependent.is_empty() {
            (Expr::from(1), phase)
        } else {
            let anchor = self
                .0
                .entry(Expr::add(dependent))
                .or_insert_with(|| phase.clone());
            let difference = if *anchor == phase {
                Expr::from(0)
            } else {
                normal(&(phase - &*anchor))?
            };
            (exp(&*anchor), difference)
        };
        if offset.is_zero() {
            return Ok(generator);
        }
        let negative = normal(&(-&offset))?;
        if offset < negative {
            Ok(generator * exp(offset))
        } else {
            Ok(generator.div(&exp(negative))?)
        }
    }
}

fn quadratic(value: &Expr) -> Result<Expr> {
    together_expr(
        value,
        BridgeOptions {
            quadratic_radicals: true,
            preserve_conditions: false,
            ..Default::default()
        },
    )
    .map_err(bridge_error)
}

fn bridge_error(error: BridgeError) -> RischError {
    match error {
        BridgeError::Cancelled(e) => e.into(),
        BridgeError::Expression(e) => e.into(),
        BridgeError::Rational(e) => e.into(),
        BridgeError::Limit { resource, .. } => RischUnsupported::Limit(resource).into(),
        BridgeError::OpaqueAtom(_) => unreachable!("opaque atoms are enabled"),
    }
}
