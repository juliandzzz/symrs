//! Integration by parts with algebraic changes of the remaining differential.
//! The scale of each substituted square root is recovered from the original
//! differential, never inferred from a square or a product of principal roots.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use std::collections::HashMap;
use symrs_algebra::UniPolynomial;
use symrs_core::{check_cancelled, traversal::substitute};

use super::super::rational::{IntegrationError, integrate_rational};
use super::polynomial::{as_function, base_pair, scalar, split, square_free_cover};
use super::radical::{
    self,
    coordinates::{Coordinates, Root},
};
use super::{Result, RischLimits, RischOutcome, elliptic};
use crate::math::differentiate;
use crate::{Expr, ExprView, RationalFunction as Function, Symbol};

// If the actual coordinate v satisfies v⁴+4/v⁴=4 sec(x), then
// 4 Dv/(v sec(x)) is locally ±1. Keep that sign instead of choosing
// a square-root branch. In v the differential splits into two reciprocal
// quartics, since v⁸+4=(v⁴+2v²+2)(v⁴−2v²+2).
fn reciprocal_chart(v: &Expr, x: &Symbol, limits: RischLimits) -> Result<Option<Expr>> {
    if !matches!(
        v.view(),
        ExprView::RationalPow { .. }
            | ExprView::Function {
                function: _,
                args: [_]
            }
    ) {
        return Ok(None);
    }
    let t = Expr::from(x);
    let sec = Expr::apply("sec", [t.clone()]);
    if !v.subexprs().any(|e| e.without_conditions() == sec) {
        return Ok(None);
    }
    let mut field = Coordinates::new(v, limits);
    let value = field.encode(v)?;
    let z = field.encode(&sec)?;
    let fourth = value.pow(4)?;
    if !field
        .reduce(
            fourth
                .pow(2)?
                .add(&scalar(4))?
                .sub(&scalar(4).mul(&fourth)?.mul(&z)?)?,
        )?
        .is_zero()
    {
        return Ok(None);
    }
    let y = Function::variable(x.clone()).pow(2)?;
    let center = y.pow(2)?.add(&scalar(2))?;
    let shift = y.mul(&scalar(2))?;
    let Some(left) = rational_chart(&y.div(&center.sub(&shift)?)?, x)? else {
        return Ok(None);
    };
    let Some(right) = rational_chart(&y.div(&center.add(&shift)?)?, x)? else {
        return Ok(None);
    };
    let integral = substitute(&(left - right), &HashMap::from([(t.clone(), v.clone())]))?;
    let sign = (v.pow_i64(4)? - Expr::from(2) * sec).div(&(Expr::from(2) * crate::tan(t)))?;
    let primitive = Expr::from(4) * sign * integral;
    Ok(radical::verifies(v, &primitive, x).then_some(primitive))
}

pub(super) fn integrate(
    source: &Expr,
    x: &Symbol,
    limits: RischLimits,
) -> Result<Option<RischOutcome>> {
    if crate::free_symbols(source).iter().any(|v| v != x) {
        return Ok(None);
    }
    if let Some(value) = reciprocal_chart(source, x, limits)? {
        return Ok(Some(RischOutcome::Elementary(value)));
    }
    let factors = match source.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(source),
    };
    for (index, u) in factors.iter().enumerate() {
        check_cancelled()?;
        let ExprView::Function {
            function,
            args: [argument],
        } = u.view()
        else {
            continue;
        };
        if !matches!(
            function.name(),
            "ArcSin" | "ArcCos" | "ArcSec" | "ArcCsc" | "ArcTan" | "ArcCot" | "log" | "log_abs"
        ) {
            continue;
        }
        let dv = Expr::mul(
            factors
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != index)
                .map(|(_, v)| v.clone()),
        );
        let Some(v) = algebraic_integral(&dv, x, limits)? else {
            continue;
        };
        let Ok(du) = differentiate(u, x) else {
            continue;
        };
        let rest = (&v * du).without_conditions();
        let integral = if dv == Expr::from(1) && matches!(function.name(), "ArcSin" | "ArcTan") {
            inverse_chart(argument, function.name(), x, limits)?
        } else {
            None
        };
        let integral = if integral.is_none() && function.name() == "ArcTan" {
            circular_moment(argument, &v, x, limits)?
        } else {
            integral
        };
        let integral = match integral {
            Some(value) => Some(RischOutcome::Elementary(value)),
            None => square_chart(&rest, x, limits)?,
        };
        let (part, kind): (_, fn(Expr) -> RischOutcome) = match integral {
            Some(RischOutcome::Elementary(value)) => (value, RischOutcome::Elementary),
            Some(RischOutcome::Special(value)) => (value, RischOutcome::Special),
            _ => continue,
        };
        let primitive = u * v - part;
        if radical::verifies(source, &primitive, x) {
            return Ok(Some(kind(primitive)));
        }
    }
    Ok(None)
}

// Rotate the circle x²+y²=c into the argument u=a x+b y of atan.
// Its signed complement z=b x-a y satisfies u²+z²=(a²+b²)c, so the
// two linear moments of d atan(u) reduce to a logarithm and two phases.
fn circular_moment(u: &Expr, v: &Expr, x: &Symbol, limits: RischLimits) -> Result<Option<Expr>> {
    let mut field = Coordinates::new(u, limits);
    let argument = field.encode(u)?;
    let weight = field.encode(v)?;
    let Some([root]) = field.quadratic_roots() else {
        return Ok(None);
    };
    let t = Function::variable(x.clone());
    let Some(c) = root.radicand.add(&t.pow(2)?)?.as_rational() else {
        return Ok(None);
    };
    if !c.is_positive() {
        return Ok(None);
    }
    let linear = |value: &Function| -> Result<Option<(BigRational, BigRational)>> {
        let (p, q) = split(value, &root.symbol)?;
        if p.degree() > Some(1) || q.degree() != Some(0) {
            return Ok(None);
        }
        let a = p
            .coefficient(0)
            .div(&t)?
            .div(&q.coefficient(0))?
            .as_rational();
        let b = p.coefficient(1).div(&q.coefficient(0))?.as_rational();
        Ok(a.zip(b))
    };
    let (Some((a, b)), Some((p, q))) = (linear(&argument)?, linear(&weight)?) else {
        return Ok(None);
    };
    let norm = &a * &a + &b * &b;
    if norm.is_zero() {
        return Ok(None);
    }
    let along = Expr::from((&p * &a + &q * &b) / &norm);
    let across = Expr::from((&p * &b - &q * &a) / &norm);
    let radius = square_root(Expr::from(1) + Expr::from(norm * c))?;
    let z = Expr::from(b) * Expr::from(x) - Expr::from(a) * &root.expression;
    let tangent = u.div(&z)?;
    let phase = &radius * Expr::arctan(&radius * &tangent) - Expr::arctan(tangent);
    let log = Expr::log_abs(Expr::from(1) + u.pow_i64(2)?).div(&Expr::from(2))?;
    Ok(Some(along * log + across * phase))
}

fn algebraic_integral(source: &Expr, x: &Symbol, limits: RischLimits) -> Result<Option<Expr>> {
    if let Ok(value) = Function::from_expr_algebraic(source) {
        return match integrate_rational(&value, x) {
            Ok(integral) => Ok(Some(integral.to_expr()?)),
            Err(
                IntegrationError::UnsupportedDenominator | IntegrationError::ResourceLimit { .. },
            ) => Ok(None),
            Err(error) => Err(error.into()),
        };
    }
    radical::integrate(source, x, limits)
}

// t = ±√(a x + b) ± √(a x + c) gives a rational inverse without
// choosing signs: 4a x = t² + (b-c)²/t² - 2(b+c).
fn inverse_chart(
    argument: &Expr,
    head: &str,
    x: &Symbol,
    limits: RischLimits,
) -> Result<Option<Expr>> {
    let mut field = Coordinates::new(argument, limits);
    let value = field.encode(argument)?;
    let Some([p, q]) = field.quadratic_roots() else {
        return Ok(None);
    };
    let linear = |r: &Function| -> Result<Option<(Function, Function)>> {
        let (n, d) = split(r, x)?;
        if n.degree() != Some(1) || d.degree() != Some(0) {
            return Ok(None);
        }
        Ok(Some((
            n.coefficient(1).div(&d.coefficient(0))?,
            n.coefficient(0).div(&d.coefficient(0))?,
        )))
    };
    let (Some((a, b)), Some((slope, c))) = (linear(&p.radicand)?, linear(&q.radicand)?) else {
        return Ok(None);
    };
    if a != slope {
        return Ok(None);
    }
    let square = field.reduce(value.pow(2)?)?;
    let offset = square.sub(&p.radicand)?.sub(&q.radicand)?;
    if field.reduce(offset.pow(2)?)? != p.radicand.mul(&q.radicand)?.mul(&scalar(4))? {
        return Ok(None);
    }
    let t = Expr::from(x);
    let t2 = t.pow_i64(2)?;
    let inverse = (&t2 + b.sub(&c)?.pow(2)?.to_expr()?.div(&t2)?
        - b.add(&c)?.mul(&scalar(2))?.to_expr()?)
    .div(&a.mul(&scalar(4))?.to_expr()?)?;
    let jacobian = if head == "ArcSin" {
        Expr::pow_rational(Expr::from(1) - t2, BigRational::new((-1).into(), 2.into()))?
    } else {
        (Expr::from(1) + t2).pow_i64(-1)?
    };
    let Some(result) = algebraic_integral(&(inverse * jacobian), x, limits)? else {
        return Ok(None);
    };
    Ok(Some(substitute(
        &result,
        &HashMap::from([(t, argument.clone())]),
    )?))
}

// For h = v Du, reduce h² first. Products and quotients of several roots
// often generate just one double cover, or descend further under t=x².
fn square_chart(h: &Expr, x: &Symbol, limits: RischLimits) -> Result<Option<RischOutcome>> {
    let mut field = Coordinates::new(h, limits);
    let value = field.encode(h)?;
    let Some(roots) = field.quadratic_roots() else {
        return Ok(None);
    };
    if let [root] = roots
        && let Some(result) = symmetric_conic(&field, root, &value, x)?
    {
        return Ok(Some(RischOutcome::Elementary(result)));
    }
    let square = field.reduce(value.pow(2)?)?;
    if square.is_zero()
        || [square.numerator(), square.denominator()]
            .iter()
            .any(|p| p.variables().iter().any(|v| v != x))
    {
        return Ok(None);
    }
    let (n, d) = base_pair(&square, x)?;
    let t = Expr::from(x);
    if let (Some(a), Some(b)) = (even_part(&n), even_part(&d)) {
        let square = a
            .to_rational_function(&b, x)?
            .div(&scalar(4).mul(&Function::variable(x.clone()))?)?;
        let dt = Expr::from(2) * &t;
        if let Some(value) = restore(&square, &h.div(&dt)?, &t.pow_i64(2)?, x, limits)? {
            return Ok(Some(value));
        }
    }
    restore(&square, h, &t, x, limits)
}

fn even_part(p: &UniPolynomial) -> Option<UniPolynomial> {
    let coeffs = p.coefficients();
    coeffs
        .iter()
        .skip(1)
        .step_by(2)
        .all(Zero::is_zero)
        .then(|| UniPolynomial::from_coefficients(coeffs.iter().step_by(2).cloned()))
}

// Cancelling the scale before rendering avoids removable singularities at
// zeros of the original differential. The quotient fixes the sheet, including
// negative or disconnected real charts.
fn compact_sheet(value: Expr, x: &Symbol, limits: RischLimits) -> Result<Expr> {
    let mut field = Coordinates::new(&value, limits);
    let encoded = field.encode(&value)?;
    let Some(roots) = field.quadratic_roots() else {
        return Ok(value);
    };
    let mut quotient = encoded;
    for root in roots {
        quotient = quotient.div(&Function::variable(root.symbol.clone()))?;
    }
    let ratio = field.reduce(quotient)?;
    if [ratio.numerator(), ratio.denominator()]
        .iter()
        .any(|p| p.variables().iter().any(|s| s != x))
    {
        return Ok(value);
    }
    Ok(ratio.to_expr()? * Expr::mul(roots.iter().map(|r| r.expression.clone())))
}

fn restore(
    square: &Function,
    original: &Expr,
    chart: &Expr,
    x: &Symbol,
    limits: RischLimits,
) -> Result<Option<RischOutcome>> {
    let (curve, scale) = square_free_cover(square, x, limits)?;
    if curve.degree() > Some(4) {
        return Ok(None);
    }
    let reciprocal = scale.mul(&as_function(&curve)?)?;
    let scale = scale.to_expr()?;
    let t = Expr::from(x);
    let bindings = HashMap::from([(t.clone(), chart.clone())]);
    let signed_root = compact_sheet(original.div(&substitute(&scale, &bindings)?)?, x, limits)?;
    if curve.degree() == Some(2)
        && let Some(c) = reciprocal.as_rational()
    {
        let z = super::elliptic::conic(
            chart.clone(),
            signed_root,
            curve.coefficient(2).to_expr()?,
            curve.coefficient(1).to_expr()?,
        )?;
        return Ok(Some(RischOutcome::Elementary(Expr::from(c) * z)));
    }
    if curve.degree() == Some(0) {
        let Some(primitive) = algebraic_integral(&scale, x, limits)? else {
            return Ok(None);
        };
        return Ok(Some(RischOutcome::Elementary(
            signed_root * substitute(&primitive, &bindings)?,
        )));
    }
    let root = Expr::pow_rational(curve.to_expr()?, BigRational::new(1.into(), 2.into()))?;
    let integrand = scale * &root;
    let back = HashMap::from([(t, chart.clone()), (root, signed_root)]);
    if curve.degree() >= Some(3) {
        return match elliptic::integrate(&integrand, x, limits)? {
            Some(RischOutcome::Special(value)) => {
                Ok(Some(RischOutcome::Special(substitute(&value, &back)?)))
            }
            Some(RischOutcome::Elementary(value)) => {
                Ok(Some(RischOutcome::Elementary(substitute(&value, &back)?)))
            }
            _ => Ok(None),
        };
    }
    let Some(primitive) = algebraic_integral(&integrand, x, limits)? else {
        return Ok(None);
    };
    Ok(Some(RischOutcome::Elementary(substitute(
        &primitive, &back,
    )?)))
}

// On y² = a + b x², the odd sheet B(x)y dx becomes a rational differential
// in y whenever B(x)/x is even. Integrate the invariant part separately.
fn symmetric_conic(
    field: &Coordinates,
    root: &Root,
    value: &Function,
    x: &Symbol,
) -> Result<Option<Expr>> {
    let (a, d) = split(&root.radicand, x)?;
    if a.degree() != Some(2) || !a.coefficient(1).is_zero() || d.degree() != Some(0) {
        return Ok(None);
    }
    let constant = a.coefficient(0).div(&d.coefficient(0))?;
    let slope = a.coefficient(2).div(&d.coefficient(0))?;
    let reduced = field.normal_form(value.clone())?;
    let (n, d) = split(&reduced, &root.symbol)?;
    if d.degree() != Some(0) {
        return Ok(None);
    }
    let even = n.coefficient(0).div(&d.coefficient(0))?;
    let odd = n.coefficient(1).div(&d.coefficient(0))?;
    let t = Function::variable(x.clone());
    let dy = odd.mul(&root.radicand)?.div(&t.mul(&slope)?)?;
    let (n, d) = base_pair(&dy, x)?;
    let (Some(n), Some(d)) = (even_part(&n), even_part(&d)) else {
        return Ok(None);
    };
    let square = t.pow(2)?.sub(&constant)?.div(&slope)?;
    let y_integrand = n
        .to_rational_function(&d, x)?
        .substitute(&HashMap::from([(x.clone(), square)]))?;
    let Some(in_x) = rational_chart(&even, x)? else {
        return Ok(None);
    };
    let Some(in_y) = rational_chart(&y_integrand, x)? else {
        return Ok(None);
    };
    Ok(Some(
        in_x + substitute(
            &in_y,
            &HashMap::from([(Expr::from(x), root.expression.clone())]),
        )?,
    ))
}

fn rational_chart(value: &Function, x: &Symbol) -> Result<Option<Expr>> {
    match integrate_rational(value, x) {
        Ok(integral) => return Ok(Some(integral.to_expr()?)),
        Err(IntegrationError::UnsupportedDenominator) => {}
        Err(IntegrationError::ResourceLimit { .. }) => return Ok(None),
        Err(error) => return Err(error.into()),
    }
    let (n, d) = base_pair(value, x)?;
    let (Some(n), Some(d)) = (even_part(&n), even_part(&d)) else {
        return Ok(None);
    };
    if d.degree() != Some(2) {
        return Ok(None);
    }
    let (polynomial, proper) = n.div_rem(&d).expect("nonzero denominator");
    let t = Expr::from(x);
    let mut terms = Vec::new();
    for (i, c) in polynomial.coefficients().iter().enumerate() {
        let k = 2 * i as i64 + 1;
        terms.push(Expr::from(c.clone()) * t.pow_i64(k)?.div(&Expr::from(k))?);
    }
    let scale = d.coefficient(2);
    let p = d.coefficient(1) / &scale;
    let q = d.coefficient(0) / &scale;
    let delta = &p * &p - &q * num_bigint::BigInt::from(4);
    if delta.is_zero() || q.is_zero() {
        return Ok(None);
    }
    let a = Expr::from(proper.coefficient(1) / &scale);
    let b = Expr::from(proper.coefficient(0) / scale);
    if delta.is_positive() {
        // Partial fractions in t². Root signs follow from product and sum.
        let gap = square_root(Expr::from(delta))?;
        for sign in [1, -1] {
            let positive = if q.is_negative() {
                sign > 0
            } else {
                p.is_negative()
            };
            let width = Expr::from(sign) * &gap;
            let root = (&width - Expr::from(p.clone())).div(&Expr::from(2))?;
            let coefficient = (&a * &root + &b).div(&width)?;
            let primitive = if positive {
                let r = square_root(root)?;
                Expr::log_abs((&t - &r).div(&(&t + &r))?).div(&(Expr::from(2) * r))?
            } else {
                let r = square_root(-root)?;
                Expr::arctan(t.div(&r)?).div(&r)?
            };
            terms.push(coefficient * primitive);
        }
    } else {
        // The two combinations (t ± √q/t) reduce reciprocal quartics to
        // a real conjugate pair and a split quadratic respectively.
        let s = square_root(Expr::from(q))?;
        let d = square_root(Expr::from(2) * &s - Expr::from(p.clone()))?;
        let e = square_root(Expr::from(2) * &s + Expr::from(p))?;
        let z = t.pow_i64(2)? + &s;
        let b = b.div(&s)?;
        let angle = Expr::arctan((t.pow_i64(2)? - &s).div(&(&t * &e))?);
        let log = Expr::log_abs((&z - &t * &d).div(&(&z + &t * &d))?);
        terms.push((&a + &b) * angle.div(&(Expr::from(2) * e))?);
        terms.push((a - b) * log.div(&(Expr::from(4) * d))?);
    }
    Ok(Some(Expr::add(terms)))
}

fn square_root(value: Expr) -> Result<Expr> {
    Ok(Expr::pow_rational(
        value,
        BigRational::new(1.into(), 2.into()),
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_expr;

    #[test]
    fn reciprocal_quartic_preserves_both_sheet_orientations() {
        let x = Symbol::new("x");
        for sign in ["+", "-"] {
            let v = parse_expr(&format!("sqrt(sqrt(sec(x)+1){sign}sqrt(sec(x)-1))")).unwrap();
            let primitive = reciprocal_chart(&v, &x, RischLimits::unbounded())
                .unwrap()
                .expect("reciprocal sheet");
            assert!(radical::verifies(&v, &primitive, &x));
        }
    }

    #[test]
    fn rotated_conic_is_not_tied_to_unit_radius() {
        let x = Symbol::new("x");
        let input = parse_expr("arctan(2*x+3*sqrt(4-x^2))").unwrap();
        let Some(RischOutcome::Elementary(primitive)) =
            integrate(&input, &x, RischLimits::unbounded()).unwrap()
        else {
            panic!("missing rotated chart")
        };
        assert!(radical::verifies(&input, &primitive, &x));
    }
}
