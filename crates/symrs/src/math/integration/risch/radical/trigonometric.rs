//! Changes of derivation on the unit circle. Only the square of the lower
//! differential is projected; the signed value is recovered from f/(Dt).

use std::collections::HashMap;

use num_rational::BigRational;
use symrs_core::{check_cancelled, traversal::substitute};

use crate::math::differentiate;
use crate::{Expr, ExprView, Symbol};

use super::super::polynomial::square_free_cover;
use super::{Coordinates, Result, RischLimits, solve};

pub(super) fn integrate(source: &Expr, x: &Symbol, limits: RischLimits) -> Result<Option<Expr>> {
    let argument = Expr::from(x);
    let source = source.without_conditions();
    let nodes = source
        .subexprs()
        .filter_map(|node| match node.view() {
            ExprView::Function {
                function,
                args: [a],
            } if a == &argument => Some(function.name()),
            _ => None,
        })
        .collect::<Vec<_>>();
    if !nodes
        .iter()
        .any(|head| matches!(*head, "cos" | "sin" | "tan" | "sec"))
    {
        return Ok(None);
    }
    let factors = match source.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(&source),
    };
    let (upper, lower): (Vec<_>,Vec<_>) = factors.iter().partition(|factor| matches!(factor.view(),
        ExprView::Function {function,..} if matches!(function.name(),"ArcTan" | "ArcSin" | "log" | "log_abs")
    ));
    let upper = Expr::mul(upper.into_iter().cloned());
    let lower = Expr::mul(lower.into_iter().cloned());
    for head in ["tan", "sec", "sin", "cos"] {
        check_cancelled()?;
        if matches!(head, "tan" | "sec") && !nodes.contains(&head) {
            continue;
        }
        let chart = Chart::new(head, &argument)?;
        let Some(primitive) = chart.project(&upper, &lower, x, limits)? else {
            continue;
        };
        return Ok(Some(primitive));
    }
    Ok(None)
}

struct Chart {
    coordinate: Expr,
    t: Symbol,
    circle: HashMap<Expr, Expr>,
}

impl Chart {
    fn new(head: &str, x: &Expr) -> Result<Self> {
        let t = Symbol::new(if x == &Expr::symbol("risch::angle") {
            "risch::angle1"
        } else {
            "risch::angle"
        });
        let u = Expr::from(&t);
        let square = u.pow_i64(2)?;
        let (sine, cosine) = match head {
            "sin" => (u.clone(), crate::sqrt(1 - square)),
            "cos" => (crate::sqrt(1 - square), u.clone()),
            "tan" => {
                let cos = crate::sqrt(1 + square).pow_i64(-1)?;
                (&u * &cos, cos)
            }
            "sec" => (crate::sqrt(square - 1).div(&u)?, u.pow_i64(-1)?),
            _ => unreachable!("unknown trigonometric chart"),
        };
        let angle = |head| Expr::apply(head, [x.clone()]);
        let circle = HashMap::from([
            (angle("tan"), sine.div(&cosine)?),
            (angle("sec"), cosine.pow_i64(-1)?),
            (angle("sin"), sine),
            (angle("cos"), cosine),
        ]);
        Ok(Self {
            coordinate: angle(head),
            t,
            circle,
        })
    }

    fn project(
        &self,
        upper: &Expr,
        lower: &Expr,
        x: &Symbol,
        limits: RischLimits,
    ) -> Result<Option<Expr>> {
        let t = Expr::from(&self.t);
        let upper = substitute(
            upper,
            &HashMap::from([(self.coordinate.clone(), t.clone())]),
        )?;
        if upper.contains_symbol(x) {
            return Ok(None);
        }
        let Ok(dt) = differentiate(&self.coordinate, x) else {
            return Ok(None);
        };
        let h = lower.div(&dt)?.without_conditions();
        let projected = substitute(&h, &self.circle)?.without_conditions();
        if projected.contains_symbol(x) {
            return Ok(None);
        }
        let mut field = Coordinates::new(&projected, limits);
        let value = field.encode(&projected)?;
        let square = field.reduce(value.pow(2)?)?;
        if square.is_zero()
            || [square.numerator(), square.denominator()]
                .iter()
                .any(|p| p.variables().iter().any(|v| *v != self.t))
        {
            return Ok(None);
        }
        let (curve, scale) = square_free_cover(&square, &self.t, limits)?;
        let mut restore = HashMap::from([(t, self.coordinate.clone())]);
        let signed = h * substitute(&scale.reciprocal()?.to_expr()?, &restore)?;
        let scale = scale.to_expr()?;
        if curve.degree() == Some(0) {
            let Some(answer) = solve(&(upper * scale), &self.t, limits)? else {
                return Ok(None);
            };
            return Ok(Some(signed * substitute(&answer, &restore)?));
        }
        let y = Expr::pow_rational(curve.to_expr()?, BigRational::new(1.into(), 2.into()))?;
        let Some(answer) = solve(&(upper * scale * &y), &self.t, limits)? else {
            return Ok(None);
        };
        // Restrictions may have been lifted from an occurrence onto its parent.
        restore.insert(y.without_conditions(), signed.clone());
        restore.insert(y, signed);
        Ok(Some(substitute(&answer, &restore)?))
    }
}

pub(super) fn verify(residual: &Expr, x: &Symbol) -> Result<bool> {
    let angle = Expr::from(x);
    let sine = crate::sin(&angle);
    let cosine = crate::cos(&angle);
    let replacements = HashMap::from([
        (crate::tan(&angle), sine.div(&cosine)?),
        (Expr::apply("sec", [angle]), cosine.pow_i64(-1)?),
    ]);
    let residual = substitute(&residual.without_conditions(), &replacements)?;
    let mut field = Coordinates::new(&residual, RischLimits::unbounded());
    Ok(field.reduce_on_circle(&residual, &sine, cosine)?.is_zero())
}
