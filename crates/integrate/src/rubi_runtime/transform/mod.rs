use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs::math::{
    PolynomialUtilityOutcome, coefficient_in_variable, differentiate, polynomial_in_variable,
};
use symrs_core::{
    ExactConstant, Expr, ExprView, Symbol, SymbolRegistry, Transformer, free_symbols,
};

use crate::rule::algebraic;

use super::algebra::{expand_integrand, together};
use super::polynomial;
use super::predicates::{free_of_symbol, normalize};

mod expression;
mod trig_expansion;

pub(super) use expression::{atom, calculus_free_q};
use expression::{
    binding_capture, calculus_head, mapped_conditions, rebuild, rewrite_tree, unchecked,
};
pub use trig_expansion::expand_trig_reduce;
pub(super) use trig_expansion::{expand_trig_expand, expand_trig_to_exp};

pub fn subst(expr: &Expr, old: &Expr, new: &Expr) -> Expr {
    substitute_with_conditions(expr, old, new, false)
}

pub fn subst_for(expr: &Expr, old: &Expr, new: &Expr) -> Expr {
    let expr = activate_trig(expr);
    let old = activate_trig(&unchecked(old));
    let x = new.as_symbol().filter(|x| !free_of_symbol(&old, x));
    let (old, scale) = split_product(&old, |factor| {
        x.map_or_else(
            || factor.as_rational().is_some(),
            |x| free_of_symbol(factor, x),
        )
    });
    if !one(&scale)
        && let Some(scaled) = quotient(new, &scale)
    {
        return subst_for_inner(&expr, &old, &scaled);
    }
    subst_for_inner(&expr, &old, new)
}

pub fn derivative_divides(y: &Expr, u: &Expr, x: &Symbol) -> Option<Expr> {
    let derivative = diff_expr(y, x)?;
    let result = exact_quotient(&activate_trig(u), &derivative)?;
    free_of_symbol(&result, x).then_some(result)
}

pub fn diff_expr(expr: &Expr, x: &Symbol) -> Option<Expr> {
    let expr = activate_trig(&algebraic(expr).ok()?);
    algebraic(&differentiate_value(&expr, x)?).ok()
}

pub fn function_of_q(f: &Expr, expr: &Expr, x: &Symbol) -> bool {
    function_of_q_with_purity(f, expr, x, false)
}

pub fn function_of_q_with_purity(f: &Expr, expr: &Expr, x: &Symbol, pure: bool) -> bool {
    let expr = &unchecked(expr);
    let f = &unchecked(f);
    if free_of_symbol(expr, x) {
        return false;
    }
    if is_atom(f) {
        return true;
    }
    let (f, _) = split_product(f, |factor| free_of_symbol(factor, x));
    if let Some((head, angle)) = Trig::of(&f) {
        return if pure {
            pure_trig_dependency(expr, head, angle, x)
        } else {
            trig_parity(expr, head, angle, x) == Some(false)
        };
    }
    structural_dependency(expr, &f, x)
}

pub(super) fn function_of_trig_of_linear_q(expr: &Expr, x: &Symbol) -> bool {
    linear_times_trig(expr, x)
        || algebraic_trig_function(expr, x) && function_of_trig(expr, x).is_some()
}

pub(super) fn active_trig_q(expr: &Expr, hyperbolic: bool) -> bool {
    let name = match expr.view() {
        ExprView::Symbol(symbol) => symbol.name(),
        ExprView::Function { function, .. } => function.name(),
        _ => return false,
    };
    Trig::from_active_name(name).is_some_and(|head| head.hyperbolic == hyperbolic)
}

pub(super) fn inert_trig_q(args: &[Expr]) -> Option<bool> {
    let index = |expr: &Expr| inert_index(expr.as_symbol()?.name());
    let related = |a, b| match (index(a), index(b)) {
        // The circular heads are listed in reciprocal order: sin/csc, cos/sec, tan/cot.
        (Some(i), Some(j)) => i == j || i + j == INERT.len() - 1,
        _ => false,
    };
    match args {
        [a] => Some(index(a).is_some()),
        [a, b] => Some(related(a, b)),
        [a, b, c] => Some(related(a, b) && related(b, c)),
        _ => None,
    }
}

pub(super) fn function_of_linear_derivative(u: &Expr, x: &Symbol) -> Option<[Expr; 3]> {
    let ExprView::Function {
        function,
        args: [order, head, argument],
    } = u.view()
    else {
        return None;
    };
    if function.name() != "Derivative"
        || head.as_symbol().is_none()
        || order.contains_symbol(x)
        || head.contains_symbol(x)
    {
        return None;
    }
    let (offset, slope) = affine_coefficients(argument, x)?;
    // This subset requires an exact nonzero slope before the authored rule divides by it.
    let scale = slope.as_rational()?;
    if zero(&offset) && scale.is_one() {
        return None;
    }
    let normalized = Expr::apply(
        function.name(),
        [order.clone(), head.clone(), Expr::symbol(x.name())],
    );
    Some([normalized, offset, slope])
}

pub fn function_of_trig(expr: &Expr, x: &Symbol) -> Option<Expr> {
    let mut common = None;
    collect_trig_phase(expr, x, &mut common)?;
    common.map(|(intercept, slope)| {
        Expr::add([intercept, Expr::mul([slope, Expr::symbol(x.name())])])
    })
}

pub fn activate_trig(expr: &Expr) -> Expr {
    rewrite_tree(expr, &|node| {
        if let Some((head, argument)) = Trig::of(node) {
            return Some(head.apply(argument.clone()));
        }
        let name = node.as_symbol()?.name().strip_prefix("rubi::")?;
        let head = Trig::from_name(name)?;
        (!head.hyperbolic).then(|| Expr::symbol(head.name()))
    })
}

pub fn deactivate_trig(expr: &Expr, x: &Symbol) -> Expr {
    // shortcut: preserve affine phases rather than applying RUBI's full phase-unification rules.
    rewrite_tree(expr, &|node| {
        let (head, arg) = Trig::of(node)?;
        affine_coefficients(arg, x)?;
        let arg = expand_bounded(arg);
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let coefficient = match (head.hyperbolic, head.index) {
            (true, 0 | 2) => Expr::mul([Expr::integer(-1), i.clone()]),
            (true, 3 | 5) => i.clone(),
            _ => Expr::integer(1),
        };
        let arg = if head.hyperbolic {
            expand_bounded(&Expr::mul([i, arg]))
        } else {
            arg
        };
        Some(Expr::mul([
            coefficient,
            Expr::apply(INERT[head.index], [arg]),
        ]))
    })
}

pub fn expand_trig(expr: &Expr, x: &Symbol) -> Expr {
    // RUBI expands algebraically before activating; angle expansion is a separate helper.
    activate_trig(&expand_integrand(expr, x))
}

pub fn known_sine_integrand_q(expr: &Expr, x: &Symbol) -> bool {
    known_trig_shape(expr, x, |head| matches!(head.index, 0 | 1))
}

pub fn known_secant_integrand_q(expr: &Expr, x: &Symbol) -> bool {
    known_trig_shape(expr, x, |head| matches!(head.index, 4 | 5))
}

pub fn known_trig_integrand_q(heads: &[Expr], expr: &Expr, x: &Symbol) -> bool {
    known_trig_shape(expr, x, |head| {
        heads.iter().any(|name| {
            let name = match name.view() {
                ExprView::Symbol(name) => name.name(),
                ExprView::Function { function, args: [] } => function.name(),
                _ => return false,
            };
            Trig::from_name(name) == Some(head)
        })
    })
}

fn subst_for_inner(expr: &Expr, old: &Expr, new: &Expr) -> Expr {
    if let Some((head, angle)) = Trig::of(old) {
        let sources = free_symbols(angle);
        let variable = new
            .as_symbol()
            .filter(|x| sources.contains(*x))
            .or_else(|| {
                if sources.len() == 1 {
                    sources.first()
                } else {
                    None
                }
            });
        if !variable.is_some_and(|x| trig_parity(expr, head, angle, x) == Some(false)) {
            return substitute_with_conditions(expr, old, new, true);
        }
        let Some((sine, cosine)) = trig_substitution_pair(head, new) else {
            return substitute_with_conditions(expr, old, new, true);
        };
        let replaced = rewrite_tree(expr, &|node| {
            if node == old {
                return Some(new.clone());
            }
            let (target, arg) = Trig::of(node)?;
            if target.hyperbolic != head.hyperbolic {
                return None;
            }
            let ratio = exact_quotient(arg, angle)?;
            let ratio = ratio.as_rational()?.clone();
            let multiple = ratio.to_integer().to_i64()?;
            if !ratio.is_integer() {
                return None;
            }
            trig_value(target, multiple, &sine, &cosine)
        });
        return if replaced == *expr {
            replaced
        } else {
            normalize(&replaced)
        };
    }
    substitute_with_conditions(expr, old, new, true)
}

fn substitute_with_conditions(expr: &Expr, old: &Expr, new: &Expr, decompose: bool) -> Expr {
    let old = unchecked(old);
    let replace = |value: &Expr| substitute(&unchecked(value), &old, new, decompose);
    replace(expr).with_conditions(mapped_conditions(expr, replace))
}

fn substitute(expr: &Expr, old: &Expr, new: &Expr, decompose: bool) -> Expr {
    if expr == old {
        return new.clone();
    }
    let defer = || Expr::apply("Subst", [expr.clone(), old.clone(), new.clone()]);
    if binding_capture(expr, new, &|node| {
        node == old || substitution_power(node, old, decompose).is_some()
    }) {
        return defer();
    }
    if let Some(exponent) = substitution_power(expr, old, decompose)
        && let Ok(replaced) = Expr::pow_rational(new.clone(), exponent)
    {
        return replaced;
    }
    rebuild(expr, |child| substitute(child, old, new, decompose)).unwrap_or_else(|_| defer())
}

fn substitution_power(expr: &Expr, old: &Expr, decompose: bool) -> Option<BigRational> {
    let (base, unit) = power_parts(old)?;
    let exponent = if expr == base {
        BigRational::one()
    } else {
        let (candidate, exponent) = power_parts(expr)?;
        (candidate == base).then_some(exponent)?
    };
    let ratio = exponent / unit;
    (decompose || ratio.is_integer()).then_some(ratio)
}

fn differentiate_value(expr: &Expr, x: &Symbol) -> Option<Expr> {
    if free_of_symbol(expr, x) {
        return Some(Expr::integer(0));
    }
    match expr.view() {
        ExprView::Add(terms) => terms.iter().map(|term| differentiate_value(term, x)).sum(),
        ExprView::Mul(_) => {
            let (dependent, coefficient) = split_product(expr, |factor| free_of_symbol(factor, x));
            if !one(&coefficient) {
                return Some(Expr::mul([
                    coefficient,
                    differentiate_value(&dependent, x)?,
                ]));
            }
            differentiate(expr, x).ok()
        }
        _ => differentiate(expr, x).ok(),
    }
}

fn structural_dependency(expr: &Expr, f: &Expr, x: &Symbol) -> bool {
    if expr == f {
        return true;
    }
    if calculus_head(expr) {
        return false;
    }
    if free_of_symbol(expr, x) {
        return true;
    }
    if let (Some((base, exponent)), Some((candidate, unit))) = (power_parts(expr), power_parts(f))
        && base == candidate
    {
        return (unit.is_positive() || exponent.is_negative()) && (exponent / unit).is_integer();
    }
    if matches!(expr.view(), ExprView::Mul(_)) && matches!(f.view(), ExprView::Mul(_)) {
        let (expr, _) = split_product(expr, |factor| free_of_symbol(factor, x));
        if expr == *f {
            return true;
        }
        if let Some((base, exponent)) = power_parts(expr.children().first().unwrap_or(&expr)) {
            let first = f.children().first().unwrap_or(f);
            let divisor = power_parts(first)
                .filter(|(candidate, _)| *candidate == base)
                .map(|(_, p)| p)
                .or_else(|| (first == base).then(BigRational::one));
            if let Some(divisor) = divisor {
                let power = exponent / divisor;
                if power.is_integer()
                    && let Ok(denominator) = Expr::pow_rational(f.clone(), power)
                    && exact_quotient(&expr, &denominator)
                        .is_some_and(|value| free_of_symbol(&value, x))
                {
                    return true;
                }
            }
        }
        return expr
            .children()
            .iter()
            .all(|child| structural_dependency(child, f, x));
    }
    !expr.children().is_empty()
        && expr
            .children()
            .iter()
            .all(|child| structural_dependency(child, f, x))
}

fn linear_times_trig(expr: &Expr, x: &Symbol) -> bool {
    fn free_power_base<'a>(u: &'a Expr, x: &Symbol) -> Option<&'a Expr> {
        match polynomial::power_parts(u) {
            Some((base, power)) => free_of_symbol(&power, x).then_some(base),
            None => Some(u),
        }
    }

    let trig_factor = |factor| {
        let Some(base) = free_power_base(factor, x) else {
            return false;
        };
        let terms = match base.view() {
            ExprView::Add(terms) => terms,
            _ => std::slice::from_ref(base),
        };
        let mut dependent = terms.iter().filter(|term| !free_of_symbol(term, x));
        let Some(term) = dependent.next() else {
            return false;
        };
        dependent.next().is_none()
            && polynomial::dependent_factor(term, x)
                .and_then(Trig::active_of)
                .is_some_and(|(_, angle)| polynomial::affine_match(angle, x))
    };
    if trig_factor(expr) {
        return true;
    }
    let ExprView::Mul(factors) = expr.view() else {
        return false;
    };
    let mut trig_indices = factors
        .iter()
        .enumerate()
        .filter(|(_, factor)| trig_factor(factor));
    let Some((index, _)) = trig_indices.next() else {
        return false;
    };
    if trig_indices.next().is_some() {
        return false;
    }
    let rest = Expr::mul(
        factors
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != index)
            .map(|(_, factor)| factor.clone()),
    );
    free_power_base(&rest, x).is_some_and(|base| polynomial::affine_match(base, x))
}

fn algebraic_trig_function(expr: &Expr, x: &Symbol) -> bool {
    if atom(expr) {
        return true;
    }
    if Trig::active_of(expr).is_some_and(|(_, angle)| affine_coefficients(angle, x).is_some()) {
        return true;
    }
    if let Some((base, exponent)) = polynomial::power_parts(expr) {
        return free_of_symbol(&exponent, x) && algebraic_trig_function(base, x);
    }
    matches!(expr.view(), ExprView::Add(terms) | ExprView::Mul(terms)
        if terms.iter().all(|term| algebraic_trig_function(term, x)))
}

fn collect_trig_phase(expr: &Expr, x: &Symbol, common: &mut Option<(Expr, Expr)>) -> Option<()> {
    if calculus_head(expr) || expr.as_symbol() == Some(x) {
        return None;
    }
    if let Some((head, arg)) = Trig::of(expr)
        && let Some((mut intercept, mut slope)) = affine_coefficients(arg, x)
    {
        if head.hyperbolic {
            let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
            intercept = Expr::mul([i.clone(), intercept]);
            slope = Expr::mul([i, slope]);
        }
        if let Some((a, b)) = common {
            let ratio = exact_quotient(b, &slope)?;
            let ratio = ratio.as_rational()?;
            let difference = Expr::add([
                a.clone(),
                Expr::mul([Expr::from_normalized_rational(-ratio), intercept]),
            ]);
            if !zero(&together(&difference)) {
                return None;
            }
            let divisor = Expr::rational(1, ratio.numer().clone()).ok()?;
            *a = Expr::mul([divisor.clone(), a.clone()]);
            *b = Expr::mul([divisor, b.clone()]);
        } else {
            *common = Some((intercept, slope));
        }
        return Some(());
    }
    expr.children()
        .iter()
        .try_for_each(|child| collect_trig_phase(child, x, common))
}

const ACTIVE: [[&str; 6]; 2] = [
    ["sin", "cos", "tan", "cot", "sec", "csc"],
    ["sinh", "cosh", "tanh", "coth", "sech", "csch"],
];
const INERT: [&str; 6] = [
    "rubi::sin",
    "rubi::cos",
    "rubi::tan",
    "rubi::cot",
    "rubi::sec",
    "rubi::csc",
];

fn inert_index(name: &str) -> Option<usize> {
    INERT.iter().position(|&inert| inert == name)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Trig {
    index: usize,
    hyperbolic: bool,
}

impl Trig {
    fn of(expr: &Expr) -> Option<(Self, &Expr)> {
        let (name, angle) = Self::unary_call(expr)?;
        Some((Self::from_name(name)?, angle))
    }

    fn active_of(expr: &Expr) -> Option<(Self, &Expr)> {
        let (name, angle) = Self::unary_call(expr)?;
        Some((Self::from_active_name(name)?, angle))
    }

    fn unary_call(expr: &Expr) -> Option<(&str, &Expr)> {
        let ExprView::Function {
            function,
            args: [angle],
        } = expr.view()
        else {
            return None;
        };
        Some((function.name(), angle))
    }

    fn from_name(name: &str) -> Option<Self> {
        match inert_index(name) {
            Some(index) => Some(Self {
                index,
                hyperbolic: false,
            }),
            None => Self::from_active_name(name),
        }
    }

    fn from_active_name(name: &str) -> Option<Self> {
        let canonical = match name {
            "Sin" => "sin",
            "Cos" => "cos",
            "Tan" => "tan",
            "Cot" => "cot",
            "Sec" => "sec",
            "Csc" => "csc",
            "Sinh" => "sinh",
            "Cosh" => "cosh",
            "Tanh" => "tanh",
            "Coth" => "coth",
            "Sech" => "sech",
            "Csch" => "csch",
            _ => name,
        };
        ACTIVE.iter().enumerate().find_map(|(family, names)| {
            names
                .iter()
                .position(|name| *name == canonical)
                .map(|index| Self {
                    index,
                    hyperbolic: family == 1,
                })
        })
    }

    fn name(self) -> &'static str {
        ACTIVE[usize::from(self.hyperbolic)][self.index]
    }

    fn apply(self, angle: Expr) -> Expr {
        Expr::apply(self.name(), [angle])
    }
}

fn pure_trig_dependency(expr: &Expr, source: Trig, angle: &Expr, x: &Symbol) -> bool {
    if calculus_head(expr) || expr.as_symbol() == Some(x) {
        return false;
    }
    if let Some((head, arg)) = Trig::of(expr)
        && head.hyperbolic == source.hyperbolic
        && exact_quotient(arg, angle).is_some_and(|q| one(&q))
    {
        return match source.index {
            0 | 5 => matches!(head.index, 0 | 5),
            1 | 4 => matches!(head.index, 1 | 4),
            2 => matches!(head.index, 2 | 3),
            _ => head.index == 3,
        };
    }
    expr.children()
        .iter()
        .all(|child| pure_trig_dependency(child, source, angle, x))
}

// The parity tracks the sign under the involution fixing the substituted trig value.
fn trig_parity(expr: &Expr, source: Trig, angle: &Expr, x: &Symbol) -> Option<bool> {
    if calculus_head(expr) || expr.as_symbol() == Some(x) {
        return None;
    }
    if let Some((head, arg)) = Trig::of(expr)
        && head.hyperbolic == source.hyperbolic
    {
        let quotient = exact_quotient(arg, angle);
        if let Some(n) = quotient
            .as_ref()
            .and_then(Expr::as_rational)
            .filter(|n| n.is_integer())
        {
            let odd = n.numer() % 2 != 0.into();
            return Some(match source.index {
                0 | 5 => match head.index {
                    0 | 5 => !odd,
                    1 | 4 => odd,
                    _ => true,
                },
                1 | 4 => !matches!(head.index, 1 | 4),
                _ => odd && !matches!(head.index, 2 | 3),
            });
        }
    }
    match expr.view() {
        ExprView::Pow { base, exponent } => {
            Some(trig_parity(base, source, angle, x)? && exponent % 2 != 0.into())
        }
        ExprView::Mul(factors) => factors.iter().try_fold(false, |parity, f| {
            Some(parity ^ trig_parity(f, source, angle, x)?)
        }),
        ExprView::Add(terms) => {
            let first = trig_parity(&terms[0], source, angle, x)?;
            terms[1..]
                .iter()
                .all(|term| trig_parity(term, source, angle, x) == Some(first))
                .then_some(first)
        }
        _ => expr
            .children()
            .iter()
            .all(|child| trig_parity(child, source, angle, x) == Some(false))
            .then_some(false),
    }
}

fn trig_substitution_pair(head: Trig, new: &Expr) -> Option<(Expr, Expr)> {
    let one = Expr::integer(1);
    let root = |value: &Expr, constant: i64, square_sign: i64| {
        let radicand = Expr::add([
            Expr::integer(constant),
            Expr::mul([
                Expr::integer(square_sign),
                Expr::pow(value.clone(), 2).expect("square"),
            ]),
        ]);
        Expr::pow_rational(radicand.clone(), BigRational::new(1.into(), 2.into()))
            .unwrap_or_else(|_| Expr::apply("sqrt", [radicand]))
    };
    let sign = if head.hyperbolic { 1 } else { -1 };
    Some(match head.index {
        0 => (new.clone(), root(new, 1, sign)),
        1 => (root(new, -sign, sign), new.clone()),
        2 | 3 => {
            let constant = if head.index == 2 { 1 } else { -sign };
            let square_sign = if head.index == 2 { -sign } else { 1 };
            let reciprocal = quotient(&one, &root(new, constant, square_sign))?;
            let scaled = Expr::mul([new.clone(), reciprocal.clone()]);
            if head.index == 2 {
                (scaled, reciprocal)
            } else {
                (reciprocal, scaled)
            }
        }
        4 => {
            let reciprocal = quotient(&one, new)?;
            (root(&reciprocal, -sign, sign), reciprocal)
        }
        _ => {
            let reciprocal = quotient(&one, new)?;
            let complement = root(&reciprocal, 1, sign);
            (reciprocal, complement)
        }
    })
}

fn trig_value(head: Trig, multiple: i64, sine: &Expr, cosine: &Expr) -> Option<Expr> {
    let count = multiple.unsigned_abs();
    if count > 16 {
        return None;
    }
    let (mut s, mut c) = (Expr::integer(0), Expr::integer(1));
    let sign = Expr::integer(if head.hyperbolic { 1 } else { -1 });
    for _ in 0..count {
        (s, c) = (
            try_expand_bounded(&Expr::add([
                Expr::mul([s.clone(), cosine.clone()]),
                Expr::mul([c.clone(), sine.clone()]),
            ]))?,
            try_expand_bounded(&Expr::add([
                Expr::mul([c, cosine.clone()]),
                Expr::mul([sign.clone(), s, sine.clone()]),
            ]))?,
        );
    }
    if multiple < 0 {
        s = Expr::mul([Expr::integer(-1), s]);
    }
    match head.index {
        0 => Some(s),
        1 => Some(c),
        2 => quotient(&s, &c),
        3 => quotient(&c, &s),
        4 => Expr::pow(c, -1).ok(),
        _ => Expr::pow(s, -1).ok(),
    }
}

fn known_trig_shape(expr: &Expr, x: &Symbol, allowed: impl Fn(Trig) -> bool) -> bool {
    if one(expr) {
        return true;
    }
    let expr = activate_trig(&algebraic(expr).expect("zero-pass rewrite"));
    let mut accepted = false;
    expr.visit_unique(|node| {
        if !accepted && let Some((head, angle)) = Trig::of(node)
            && !head.hyperbolic && allowed(head) && affine_coefficients(angle, x).is_some()
        {
            accepted = degree_in_trig(&expr, node, x, 2).is_some() || affine_power(&expr, node, x)
                || matches!(expr.view(), ExprView::Mul(factors) if factors.iter().enumerate().any(|(i, f)| {
                    affine_power(f, node, x) && degree_in_trig(&Expr::mul(factors.iter().enumerate()
                        .filter(|(j, _)| *j != i).map(|(_, f)| f.clone())), node, x, 2).is_some()
                }));
        }
    });
    accepted
}

fn degree_in_trig(expr: &Expr, trig: &Expr, x: &Symbol, max: u32) -> Option<u32> {
    if expr == trig {
        return (max >= 1).then_some(1);
    }
    if free_of_symbol(expr, x) {
        return Some(0);
    }
    let degree = match expr.view() {
        ExprView::Add(terms) => terms.iter().try_fold(0, |degree, term| {
            Some(degree.max(degree_in_trig(term, trig, x, max)?))
        })?,
        ExprView::Mul(factors) => factors.iter().try_fold(0u32, |degree, f| {
            degree.checked_add(degree_in_trig(f, trig, x, max)?)
        })?,
        ExprView::Pow { base, exponent } => {
            degree_in_trig(base, trig, x, max)?.checked_mul(exponent.to_u32()?)?
        }
        _ => return None,
    };
    (degree <= max).then_some(degree)
}

fn affine_power(expr: &Expr, trig: &Expr, x: &Symbol) -> bool {
    let base = match expr.view() {
        ExprView::Function {
            function,
            args: [base, exponent],
        } if function.name() == "real_power" && free_of_symbol(exponent, x) => base,
        _ => power_parts(expr).map_or(expr, |(base, _)| base),
    };
    degree_in_trig(base, trig, x, 1) == Some(1)
}

fn affine_coefficients(expr: &Expr, x: &Symbol) -> Option<(Expr, Expr)> {
    let expr = algebraic(expr).ok()?;
    if polynomial_in_variable(&expr, x) != PolynomialUtilityOutcome::Value(Some(1)) {
        return None;
    }
    let PolynomialUtilityOutcome::Value(intercept) = coefficient_in_variable(&expr, x, 0) else {
        return None;
    };
    let PolynomialUtilityOutcome::Value(slope) = coefficient_in_variable(&expr, x, 1) else {
        return None;
    };
    (!zero(&slope)).then_some((intercept, slope))
}

fn quotient(a: &Expr, b: &Expr) -> Option<Expr> {
    Some(Expr::mul([a.clone(), Expr::pow(b.clone(), -1).ok()?]))
}

fn exact_quotient(a: &Expr, b: &Expr) -> Option<Expr> {
    algebraic(&together(&quotient(a, b)?)).ok()
}

fn split_product(expr: &Expr, free: impl Fn(&Expr) -> bool) -> (Expr, Expr) {
    if let ExprView::Mul(factors) = expr.view() {
        let (free, rest): (Vec<_>, Vec<_>) = factors.iter().cloned().partition(free);
        (Expr::mul(rest), Expr::mul(free))
    } else {
        (expr.clone(), Expr::integer(1))
    }
}

fn power_parts(expr: &Expr) -> Option<(&Expr, BigRational)> {
    match expr.view() {
        ExprView::Pow { base, exponent } => {
            Some((base, BigRational::from_integer(exponent.clone())))
        }
        ExprView::RationalPow { base, exponent } => Some((base, exponent.clone())),
        _ => None,
    }
}

fn zero(expr: &Expr) -> bool {
    expr.as_rational().is_some_and(Zero::is_zero)
}
fn one(expr: &Expr) -> bool {
    expr.as_rational().is_some_and(One::is_one)
}
fn is_atom(expr: &Expr) -> bool {
    matches!(expr.view(), ExprView::Symbol(_) | ExprView::Rational(_))
}

fn expand_bounded(expr: &Expr) -> Expr {
    try_expand_bounded(expr).unwrap_or_else(|| expr.clone())
}

pub(super) fn try_expand_bounded(expr: &Expr) -> Option<Expr> {
    if expansion_cost(expr, &mut 1_024) > 1_024 {
        return None;
    }
    Transformer::expand()
        .apply(expr, &SymbolRegistry::default())
        .ok()
}

fn expansion_cost(expr: &Expr, fuel: &mut usize) -> u32 {
    if *fuel == 0 {
        return u32::MAX;
    }
    *fuel -= 1;
    match expr.view() {
        ExprView::Add(terms) => terms
            .iter()
            .map(|child| expansion_cost(child, fuel))
            .fold(0, u32::saturating_add),
        ExprView::Mul(factors) => factors
            .iter()
            .map(|child| expansion_cost(child, fuel))
            .fold(1, u32::saturating_mul),
        ExprView::Pow { base, exponent } => {
            let cost = expansion_cost(base, fuel);
            exponent
                .to_u32()
                .map_or(cost, |power| cost.saturating_pow(power))
        }
        _ => expr
            .children()
            .iter()
            .map(|child| expansion_cost(child, fuel))
            .max()
            .unwrap_or(1),
    }
}

pub(super) fn function_of_log(expr: &Expr, x: &Symbol) -> Option<[Expr; 3]> {
    let source = unchecked(expr);
    let mut matched = None;
    collect_log(&source, x, &mut matched)?;
    let (argument, degree) = matched?;
    let variable = Expr::symbol(x.name());
    #[allow(clippy::mutable_key_type)] // Expr has an immutable value and a derived hash cache.
    let replacements = HashMap::from([
        (Expr::apply("log", [argument.clone()]), variable.clone()),
        (Expr::apply("Log", [argument.clone()]), variable),
    ]);
    let function = symrs_core::substitute(&source, &replacements).ok()?;
    // Original guards constrain the old variable, not the new logarithmic coordinate.
    let argument = argument.with_conditions(expr.domain_conditions().iter().cloned());
    Some([function, argument, degree])
}

fn collect_log<'a>(
    expr: &'a Expr,
    x: &Symbol,
    matched: &mut Option<(&'a Expr, Expr)>,
) -> Option<()> {
    if expr.as_symbol() == Some(x) || calculus_head(expr) {
        return None;
    }
    if let ExprView::Function {
        function,
        args: [argument],
    } = expr.view()
        && matches!(function.name(), "Log" | "log")
    {
        if matched
            .as_ref()
            .is_some_and(|(previous, _)| *previous == argument)
        {
            return Some(());
        }
        if let Some(degree) = polynomial::monomial_degree(argument, x) {
            if matched.is_some() {
                return None;
            }
            *matched = Some((argument, degree));
            return Some(());
        }
    }
    expr.children()
        .iter()
        .try_for_each(|child| collect_log(child, x, matched))
}
