use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};
use symrs::math::{real_power, rubi_function};
use symrs_core::{DomainCondition, Expr, ExprView, Symbol, substitute};

use super::super::ir::canonical_head;

const MAX_EXACT_BITS: u64 = 65_536;
const MAX_SUBST_DEPTH: u8 = 64;
const MAX_SUBST_NODES: usize = 4096;

pub(super) fn sum_bound(value: &Expr) -> Option<&BigRational> {
    let value = value.as_rational()?;
    (value.is_integer() && rational_bits(value) <= MAX_EXACT_BITS).then_some(value)
}

#[derive(Clone, Copy)]
pub(super) enum Arithmetic {
    Sum,
    Product,
}

impl Arithmetic {
    pub(super) fn combine(self, args: Vec<Expr>) -> Option<Expr> {
        let mut terms = args.iter().flat_map(|arg| match (self, arg.view()) {
            (Self::Sum, ExprView::Add(terms)) | (Self::Product, ExprView::Mul(terms)) => terms,
            _ => std::slice::from_ref(arg),
        });
        terms.try_fold(0u64, |bits, term| {
            let cost = match term.view() {
                ExprView::Rational(n) => rational_bits(n),
                ExprView::Mul(factors) if matches!(self, Self::Sum) => factors
                    .first()
                    .and_then(Expr::as_rational)
                    .map_or(0, rational_bits),
                ExprView::Pow { base, exponent } if matches!(self, Self::Product) => {
                    match base.as_rational() {
                        Some(n) => {
                            check_power_size(rational_bits(n), exponent.magnitude().to_u64()?)?
                        }
                        None => 0,
                    }
                }
                ExprView::RationalPow { base, exponent } if matches!(self, Self::Product) => {
                    match base.as_rational() {
                        Some(n) => check_power_size(
                            rational_bits(n),
                            exponent.numer().magnitude().to_u64()?,
                        )?,
                        None => 0,
                    }
                }
                _ => 0,
            };
            let bits = bits.checked_add(cost)?;
            (bits <= MAX_EXACT_BITS).then_some(bits)
        })?;
        Some(match self {
            Self::Sum => Expr::add(args),
            Self::Product => Expr::mul(args),
        })
    }
}

pub(super) fn call(name: &str, args: Vec<Expr>) -> Option<Expr> {
    let name = canonical_head(name);
    match name {
        "exp" | "log" | "sin" | "cos" | "tan" | "cot" | "sec" | "csc" | "sinh" | "cosh"
        | "tanh" | "coth" | "sech" | "csch" | "ArcSin" | "ArcCos" | "ArcTan" | "ArcCot"
        | "ArcSec" | "ArcCsc" | "ArcSinh" | "ArcCosh" | "ArcTanh" | "ArcCoth" | "ArcSech"
        | "ArcCsch" | "EllipticF" | "EllipticE" | "EllipticPi" | "Derivative" => {
            rubi_function(name, args).ok()
        }
        // The calculus constructor does not expose the remaining special heads.
        // Their applications already have CAS-compatible argument order.
        "Erf" => Some(Expr::apply("erf", args)),
        "Gamma" if args.len() == 1 => Some(Expr::apply("gamma", args)),
        "Integral" => None,
        _ => Some(Expr::apply(name, args)),
    }
}

pub(super) fn power(base: Expr, exponent: Expr) -> Option<Expr> {
    if let Some(n) = exponent.as_rational() {
        if let Some(value) = base.as_rational() {
            check_power_size(rational_bits(value), n.numer().magnitude().to_u64()?)?;
        }
        let result = Expr::pow_rational(base, n.clone()).ok()?;
        return Some(result.with_conditions(exponent.domain_conditions().iter().cloned()));
    }
    if base.as_rational().is_some_and(|value| !value.is_positive()) {
        return None;
    }
    Some(real_power(base, exponent))
}

pub(super) fn dist(args: &[Expr], current_var: &Symbol) -> Option<Expr> {
    let (coefficient, primitive, explicit_var) = match args {
        [coefficient, primitive] => (coefficient, primitive, None),
        [coefficient, primitive, variable] => (coefficient, primitive, Some(variable)),
        _ => return None,
    };
    let var = match explicit_var {
        Some(variable) => variable.as_symbol()?,
        None => current_var,
    };
    if coefficient.contains_symbol(var) {
        return None;
    }
    let scale = |term: &Expr| Arithmetic::Product.combine(vec![coefficient.clone(), term.clone()]);
    let product = match primitive.view() {
        ExprView::Add(terms) => Arithmetic::Sum
            .combine(terms.iter().map(scale).collect::<Option<Vec<_>>>()?)?
            .with_conditions(primitive.domain_conditions().iter().cloned()),
        _ => scale(primitive)?,
    };
    Some(match explicit_var {
        Some(variable) => product.with_conditions(variable.domain_conditions().iter().cloned()),
        None => product,
    })
}

#[allow(clippy::mutable_key_type)] // Expr's mutable hash cache does not affect key identity.
pub(super) fn subst(primitive: Expr, variable: &Expr, value: Expr) -> Option<Expr> {
    let variable_name = variable.as_symbol()?;
    let primitive = primitive.with_conditions(variable.domain_conditions().iter().cloned());
    let mut remaining = MAX_SUBST_NODES;
    let value_bits = subst_size(&value, None, MAX_SUBST_DEPTH, &mut remaining)?;
    subst_size(
        &primitive,
        Some((variable_name, value_bits)),
        MAX_SUBST_DEPTH,
        &mut remaining,
    )?;
    substitute(
        &primitive,
        &HashMap::from([(Expr::symbol(variable_name.name()), value)]),
    )
    .ok()
}

// Core substitution owns condition rewriting and canonicalization. Bound the depth, visits,
// and potential exact power growth before giving it the operands.
fn subst_size(
    expr: &Expr,
    replacement: Option<(&Symbol, u64)>,
    depth: u8,
    remaining: &mut usize,
) -> Option<u64> {
    *remaining = remaining.checked_sub(1)?;
    let depth = depth.checked_sub(1)?;
    let mut child_size = |child| subst_size(child, replacement, depth, remaining);
    let bits = match expr.view() {
        ExprView::Rational(n) => rational_bits(n),
        ExprView::Symbol(symbol) => replacement
            .filter(|(target, _)| *target == symbol)
            .map_or(1, |(_, bits)| bits),
        ExprView::Pow { base, exponent } => {
            check_power_size(child_size(base)?, exponent.magnitude().to_u64()?)?
        }
        ExprView::RationalPow { base, exponent } => {
            check_power_size(child_size(base)?, exponent.numer().magnitude().to_u64()?)?
        }
        ExprView::Function { function, .. }
            if replacement.is_some() && function.name() == "Integrate" =>
        {
            // Substitution into an unevaluated integral would also replace its binder.
            return None;
        }
        _ => expr.children().iter().try_fold(1, |bits, child| {
            check_power_size(bits + child_size(child)?, 1)
        })?,
    };
    for condition in expr.domain_conditions() {
        match condition {
            DomainCondition::NonZero(value) => {
                child_size(value)?;
            }
            DomainCondition::Predicate { args, .. } => {
                for arg in args {
                    child_size(arg)?;
                }
            }
        }
    }
    check_power_size(bits, 1)
}

fn rational_bits(value: &BigRational) -> u64 {
    value.numer().bits().max(value.denom().bits()).max(1)
}

fn check_power_size(base_bits: u64, exponent: u64) -> Option<u64> {
    let bits = base_bits.checked_mul(exponent.max(1))?;
    (bits <= MAX_EXACT_BITS).then_some(bits)
}
