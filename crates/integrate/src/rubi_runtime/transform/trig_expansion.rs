use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};
use symrs::math::elementary_simplification::reduce_trigonometric_products;
use symrs_core::{ExactConstant, Expr, ExprView, Symbol};

use super::super::{exact_i64, polynomial};
use super::{
    Trig, activate_trig, affine_coefficients, expand_bounded, rewrite_tree, trig_value,
    try_expand_bounded, zero,
};

pub(in crate::rubi_runtime) fn expand_trig_expand(
    factor: &Expr,
    function: &Expr,
    angle: &Expr,
    power: i64,
    multiple: i64,
) -> Option<Expr> {
    let head = Trig::from_active_name(function.as_symbol()?.name())?;
    if head.index > 1 || !(1..=1024).contains(&power) || multiple <= 1 {
        return None;
    }
    let sine = Trig { index: 0, ..head }.apply(angle.clone());
    let cosine = Trig { index: 1, ..head }.apply(angle.clone());
    let multiple_angle = trig_value(head, multiple, &sine, &cosine)?;
    let expanded = try_expand_bounded(&Expr::pow(multiple_angle, power).ok()?)?;
    let factor = reciprocal_trig_basis(factor, head, angle, &sine, &cosine)?;
    let multiply = |term: &Expr| Expr::mul([factor.clone(), term.clone()]);
    Some(match expanded.view() {
        ExprView::Add(terms) => Expr::add(terms.iter().map(multiply)),
        _ => multiply(&expanded),
    })
}

pub(in crate::rubi_runtime) fn expand_trig_to_exp(
    factor: &Expr,
    trig: &Expr,
    x: &Symbol,
) -> Option<Expr> {
    let (a, b) = exponential_coefficients(factor, x)?;
    let (hyperbolic, angle, [sines, cosines]) = trig_powers(trig)?;
    let (c, d) = affine_coefficients(angle, x)?;
    let degree = sines + cosines;
    // Expand (z - 1/z)^sines (z + 1/z)^cosines over integer harmonic indices.
    let mut coefficients = vec![0i64; degree + 1];
    coefficients[0] = 1;
    for n in 0..degree {
        let sign = if n < sines { -1 } else { 1 };
        for i in (0..=n).rev() {
            coefficients[i + 1] += sign * coefficients[i];
        }
    }
    let imaginary = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let unit = if hyperbolic {
        Expr::integer(1)
    } else {
        imaginary.clone()
    };
    let scale = if hyperbolic {
        Expr::integer(1)
    } else {
        match sines % 4 {
            0 => Expr::integer(1),
            1 => Expr::mul([Expr::integer(-1), imaginary.clone()]),
            2 => Expr::integer(-1),
            _ => imaginary,
        }
    };
    let variable = Expr::symbol(x.name());
    let terms = coefficients
        .into_iter()
        .enumerate()
        .filter(|(_, c)| *c != 0)
        .map(|(i, weight)| {
            let harmonic = Expr::mul([unit.clone(), Expr::integer(degree as i64 - 2 * i as i64)]);
            let intercept = Expr::add([a.clone(), Expr::mul([harmonic.clone(), c.clone()])]);
            let slope = Expr::add([b.clone(), Expr::mul([harmonic, d.clone()])]);
            let exponent = Expr::add([intercept, Expr::mul([slope, variable.clone()])]);
            let exponential = if zero(&exponent) {
                Expr::integer(1)
            } else {
                Expr::apply("exp", [exponent])
            };
            let weight = BigRational::new(weight.into(), (1_i64 << degree).into());
            Expr::mul([
                scale.clone(),
                Expr::from_normalized_rational(weight),
                exponential,
            ])
        });
    Some(
        Expr::add(terms).with_conditions(
            factor
                .domain_conditions()
                .iter()
                .chain(trig.domain_conditions())
                .cloned(),
        ),
    )
}

pub fn expand_trig_reduce(expr: &Expr, _x: &Symbol) -> Expr {
    let mut expr = activate_trig(&expand_bounded(expr));
    for _ in 0..8 {
        let split = rewrite_tree(&expr, &split_trig_power);
        let Ok(reduced) = reduce_trigonometric_products(&split) else {
            break;
        };
        let reduced = compact_harmonics(&expand_bounded(&reduced));
        if reduced == expr {
            break;
        }
        expr = reduced;
    }
    expr
}

fn reciprocal_trig_basis(
    factor: &Expr,
    head: Trig,
    angle: &Expr,
    sine: &Expr,
    cosine: &Expr,
) -> Option<Expr> {
    // The source supplies a secant/cosecant prefactor at this phase. Express it in
    // the same basis as TrigExpand so the canonical product cancels inverse powers.
    let secant = Trig { index: 4, ..head }.apply(angle.clone());
    let cosecant = Trig { index: 5, ..head }.apply(angle.clone());
    #[allow(clippy::mutable_key_type)] // Expr has an immutable value and a derived hash cache.
    let replacements = HashMap::from([
        (secant, Expr::pow(cosine.clone(), -1).ok()?),
        (cosecant, Expr::pow(sine.clone(), -1).ok()?),
    ]);
    symrs_core::substitute(factor, &replacements).ok()
}

fn exponential_coefficients(expr: &Expr, x: &Symbol) -> Option<(Expr, Expr)> {
    if super::one(expr) {
        return Some((Expr::integer(0), Expr::integer(0)));
    }
    if let ExprView::Function {
        function,
        args: [exponent],
    } = expr.view()
        && matches!(function.name(), "Exp" | "exp")
    {
        return affine_coefficients(exponent, x);
    }
    let (base, exponent) = polynomial::power_parts(expr)?;
    if *base == Expr::exact_constant(ExactConstant::EulerNumber) {
        return affine_coefficients(&exponent, x);
    }
    if !base.as_rational()?.is_positive() {
        return None;
    }
    let (intercept, slope) = affine_coefficients(&exponent, x)?;
    let log_base = Expr::apply("log", [base.clone()]);
    Some((
        Expr::mul([intercept, log_base.clone()]),
        Expr::mul([slope, log_base]),
    ))
}

fn trig_powers(expr: &Expr) -> Option<(bool, &Expr, [usize; 2])> {
    let mut phase = None;
    let mut powers = [0usize; 2];
    let factors = match expr.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(expr),
    };
    for factor in factors {
        let (base, power) = match polynomial::power_parts(factor) {
            Some((base, power)) => (base, usize::try_from(exact_i64(&power)?).ok()?),
            None => (factor, 1),
        };
        let (head, angle) = Trig::active_of(base)?;
        if head.index > 1 || !(1..=16).contains(&power) {
            return None;
        }
        let next_phase = (head.hyperbolic, angle);
        if phase.is_some_and(|phase| phase != next_phase) {
            return None;
        }
        phase = Some(next_phase);
        powers[head.index] += power;
        if powers[0] + powers[1] > 16 {
            return None;
        }
    }
    let (hyperbolic, angle) = phase.expect("an expression product has at least one factor");
    Some((hyperbolic, angle, powers))
}

fn split_trig_power(expr: &Expr) -> Option<Expr> {
    let ExprView::Pow { base, exponent } = expr.view() else {
        return None;
    };
    let (head, argument) = Trig::of(base)?;
    let power = exponent.to_u32()?;
    if power <= 2 || head.index > 1 {
        return None;
    }
    let square = Expr::pow(head.apply(argument.clone()), 2).ok()?;
    Some(Expr::mul([
        Expr::pow(base.clone(), power - 2).ok()?,
        reduce_trigonometric_products(&square).ok()?,
    ]))
}

fn compact_harmonics(expr: &Expr) -> Expr {
    rewrite_tree(expr, &|node| {
        let (head, angle) = Trig::of(node)?;
        if zero(angle) {
            return match head.index {
                0 | 2 => Some(Expr::integer(0)),
                1 | 4 => Some(Expr::integer(1)),
                _ => None,
            };
        }
        let first = match angle.view() {
            ExprView::Add(terms) => &terms[0],
            _ => angle,
        };
        let first = match first.view() {
            ExprView::Mul(factors) => &factors[0],
            _ => first,
        };
        if first.as_rational().is_some_and(BigRational::is_negative) {
            let sign = if matches!(head.index, 1 | 4) { 1 } else { -1 };
            let positive = expand_bounded(&Expr::mul([Expr::integer(-1), angle.clone()]));
            return Some(Expr::mul([Expr::integer(sign), head.apply(positive)]));
        }
        None
    })
}
