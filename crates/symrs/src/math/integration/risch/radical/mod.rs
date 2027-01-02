//! Parallel Risch–Norman integration on y^n = q(x). Rational parts and real
//! logarithmic differentials are solved together. An incomplete residue span
//! can only cause a miss: every returned primitive is differentiated afresh.

pub(super) mod coordinates;
mod system;
mod trigonometric;
mod units;

use std::collections::HashMap;

use symrs_algebra::{Polynomial, UniPolynomial as Poly};
use symrs_core::{check_cancelled, traversal::substitute_symbols};

use crate::math::differentiate;
use crate::math::simplify::{BridgeError, BridgeOptions, ExprFieldBridge};
use crate::{Expr, ExprView, RationalFunction as Function, Symbol, free_symbols};

use super::super::rational::{IntegrationError, integrate_rational};
use super::super::structure::project_differential;
use super::polynomial::scalar;
use super::{Result, RischError, RischLimits, RischUnsupported};
use coordinates::Coordinates;

pub(super) fn integrate(
    expression: &Expr,
    variable: &Symbol,
    limits: RischLimits,
) -> Result<Option<Expr>> {
    check_cancelled()?;
    if free_symbols(expression).iter().any(|v| v != variable) {
        return Ok(None);
    }
    let candidate = match solve(expression, variable, limits) {
        Ok(None) | Err(RischError::Unsupported(RischUnsupported::Expression)) => {
            trigonometric::integrate(expression, variable, limits)?
        }
        result => result?,
    };
    let Some(primitive) = candidate else {
        return Ok(None);
    };
    let verified = verifies(expression, &primitive, variable);
    symrs_core::check_cancelled_now()?;
    Ok(verified.then_some(primitive))
}

pub(super) fn verifies(expression: &Expr, primitive: &Expr, variable: &Symbol) -> bool {
    let Ok(derivative) = differentiate(primitive, variable) else {
        return false;
    };
    let residual = derivative - expression;
    let circular = residual.subexprs().any(|node| match node.view() {
        ExprView::Function { function, .. } => {
            matches!(function.name(), "sin" | "cos" | "tan" | "sec")
        }
        _ => false,
    });
    if circular {
        return trigonometric::verify(&residual, variable).unwrap_or(false);
    }
    if !residual.subexprs().any(|node| {
        matches!(node.view(),
            ExprView::RationalPow { exponent, .. } if exponent.denom() != &2.into()
        )
    }) {
        let mut bridge = ExprFieldBridge::new(BridgeOptions {
            quadratic_radicals: true,
            preserve_conditions: false,
            ..BridgeOptions::default()
        });
        return bridge
            .intern_expr(&residual)
            .is_ok_and(|value| value.is_zero());
    }
    let mut field = Coordinates::new(&residual, RischLimits::unbounded());
    field
        .encode(&residual)
        .and_then(|value| field.reduce(value))
        .is_ok_and(|value| value.is_zero())
}

fn solve(expression: &Expr, x: &Symbol, limits: RischLimits) -> Result<Option<Expr>> {
    let mut field = Coordinates::new(expression, limits);
    let source = field.encode(expression)?;
    if let Some((transformed, symbol, atom)) = field.change_of_base(expression, x)?
        && let Some(primitive) = solve(&transformed, symbol, limits)?
    {
        return Ok(Some(substitute_symbols(
            &primitive,
            &HashMap::from([(symbol.clone(), atom.clone())]),
            |head, args| Ok(Expr::apply(head, args)),
        )?));
    }
    let Some(generators) = field.generators(x)? else {
        return Ok(None);
    };
    if field.simple_root()?.is_none() && generators.is_empty() {
        return Ok(None);
    }
    let q = if let Some(root) = field.simple_root()? {
        let Ok(q) = root.radicand.to_polynomial() else {
            return Ok(None);
        };
        let q = univariate(&q, x, limits)?;
        if q.degree().is_none_or(|d| d == 0) {
            return Ok(None);
        }
        if root.degree > 2 && q.degree() != Some(1) {
            return Ok(None);
        }
        if q.degree() == Some(1)
            && generators.is_empty()
            && source.denominator().variables().contains(&root.symbol)
        {
            return affine_substitution(&source, x, root, &q, limits);
        }
        q
    } else {
        Poly::one()
    };
    let tower = Tower {
        x,
        field,
        generators,
        q,
        limits,
    };
    let source = tower.field.normal_form(source)?;
    for value in std::iter::once(&source).chain(tower.generators.iter().map(|g| &g.growth)) {
        tower.validate(value)?;
    }
    system::Bounds::integrate(&tower, &source)
}

struct Tower<'a> {
    x: &'a Symbol,
    field: Coordinates,
    generators: Vec<Generator>,
    q: Poly,
    limits: RischLimits,
}

struct Generator {
    symbol: Symbol,
    atom: Expr,
    exponential: bool,
    /// D(t) for a primitive, D(t)/t for an exponential.
    growth: Function,
}

impl Tower<'_> {
    fn validate(&self, value: &Function) -> Result<()> {
        for polynomial in [value.numerator(), value.denominator()] {
            if polynomial
                .terms()
                .any(|(powers, _)| powers.iter().any(|&p| p as usize > self.limits.max_degree))
            {
                return Err(RischUnsupported::Limit("coordinate degree").into());
            }
        }
        univariate(value.denominator(), self.x, self.limits)?;
        Ok(())
    }

    fn degree(&self) -> u32 {
        self.field
            .simple_root()
            .expect("validated simple extension")
            .map_or(1, |r| r.degree)
    }
}

fn univariate(polynomial: &Polynomial, x: &Symbol, limits: RischLimits) -> Result<Poly> {
    Poly::sparse_degree(polynomial, x).map_err(|_| RischUnsupported::Expression)?;
    Poly::from_polynomial(polynomial, x, limits.max_degree)
        .map_err(|_| RischUnsupported::Limit("coordinate degree").into())
}

impl Coordinates {
    fn generators(&mut self, x: &Symbol) -> Result<Option<Vec<Generator>>> {
        let atom_count = self.atoms.len();
        let mut generators = Vec::new();
        for i in 0..atom_count {
            let (symbol, atom) = self.atoms[i].clone();
            let ExprView::Function {
                function,
                args: [argument],
            } = atom.view()
            else {
                return Ok(None);
            };
            let exponential = match function.name() {
                "exp" => true,
                "log" | "log_abs" | "ArcTan" | "ArcCot" | "ArcSin" | "ArcCos" | "ArcSinh"
                | "ArcCosh" | "ArcTanh" | "ArcCoth" => false,
                _ => return Ok(None),
            };
            let Ok(derivative) = differentiate(if exponential { argument } else { &atom }, x)
            else {
                return Ok(None);
            };
            let growth = self.encode(&derivative)?;
            if self.atoms.len() != atom_count {
                return Ok(None);
            }
            generators.push(Generator {
                symbol,
                atom,
                exponential,
                growth: self.normal_form(growth)?,
            });
        }
        Ok(Some(generators))
    }

    /// Change to d/dt only if the residual f/Dt no longer involves x.
    fn change_of_base(
        &self,
        expression: &Expr,
        x: &Symbol,
    ) -> Result<Option<(Expr, &Symbol, &Expr)>> {
        let Some(root) = self.simple_root()? else {
            return Ok(None);
        };
        for (symbol, atom) in &self.atoms {
            if !root.radicand.numerator().variables().contains(symbol) {
                continue;
            }
            let Ok(dt) = differentiate(atom, x) else {
                continue;
            };
            if dt.is_zero() {
                continue;
            }
            match project_differential(&expression.div(&dt)?, x, atom, symbol) {
                Ok(Some(transformed)) => return Ok(Some((transformed, symbol, atom))),
                Err(BridgeError::Cancelled(error)) => return Err(error.into()),
                Err(BridgeError::Expression(error)) => return Err(error.into()),
                _ => continue,
            }
        }
        Ok(None)
    }
}

fn affine_substitution(
    source: &Function,
    x: &Symbol,
    root: &coordinates::Root,
    q: &Poly,
    limits: RischLimits,
) -> Result<Option<Expr>> {
    let y = Function::variable(root.symbol.clone());
    let slope = Function::from_rational(q.coefficient(1));
    let inverse = y
        .pow(root.degree)?
        .sub(&Function::from_rational(q.coefficient(0)))?
        .div(&slope)?;
    let jacobian = y
        .pow(root.degree - 1)?
        .mul(&scalar(root.degree))?
        .div(&slope)?;
    let transformed = source
        .substitute(&HashMap::from([(x.clone(), inverse)]))?
        .mul(&jacobian)?;
    for p in [transformed.numerator(), transformed.denominator()] {
        univariate(p, &root.symbol, limits)?;
    }
    let primitive = match integrate_rational(&transformed, &root.symbol) {
        Ok(integral) => integral.to_expr()?,
        Err(IntegrationError::UnsupportedDenominator) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    Ok(Some(substitute_symbols(
        &primitive,
        &HashMap::from([(root.symbol.clone(), root.expression.clone())]),
        |head, args| Ok(Expr::apply(head, args)),
    )?))
}

#[cfg(test)]
mod tests;
