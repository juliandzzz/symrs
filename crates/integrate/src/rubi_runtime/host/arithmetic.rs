use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs::{PredicateDecision, integer_gcd, integer_lcm, is_exact_negative, is_exact_positive};
use symrs_core::{Expr, ExprView};

use crate::rubi_runtime::{exact_i64, predicates};

const MAX_TERMS: u32 = 1024;
const MAX_EXACT_BITS: u64 = 65_536;

pub(super) fn eval(name: &str, args: &[Expr]) -> Option<Expr> {
    let unary = |f: fn(&BigRational) -> BigRational| match args {
        [u] => u.as_rational().map(f).map(Expr::from_normalized_rational),
        _ => None,
    };
    let result = match (name, args) {
        ("Abs", [u]) => {
            if let Some(value) = u.as_rational() {
                Expr::from_normalized_rational(value.abs())
            } else if is_exact_positive(u) == PredicateDecision::True {
                u.clone()
            } else if is_exact_negative(u) == PredicateDecision::True {
                Expr::mul([Expr::integer(-1), u.clone()])
            } else {
                Expr::apply("abs", [u.clone()])
            }
        }
        ("Sign", [u]) => {
            let sign = if u.as_rational().is_some_and(Zero::is_zero) {
                0
            } else if is_exact_positive(u) == PredicateDecision::True {
                1
            } else if is_exact_negative(u) == PredicateDecision::True {
                -1
            } else {
                return None;
            };
            Expr::integer(sign)
        }
        ("Floor", _) => unary(BigRational::floor)?,
        ("Ceiling", _) => unary(BigRational::ceil)?,
        ("IntegerPart", _) => unary(BigRational::trunc)?,
        ("FractionalPart", _) => unary(BigRational::fract)?,
        ("Mod" | "Quotient", [a, b]) => {
            let (a, b) = (a.as_rational()?, b.as_rational()?);
            if b.is_zero() {
                return None;
            }
            let quotient = (a / b).floor();
            Expr::from_normalized_rational(if name == "Mod" {
                a - b * quotient
            } else {
                quotient
            })
        }
        ("GCD", _) if !args.is_empty() => {
            let mut gcd = BigRational::zero();
            for arg in args {
                let value = arg.as_rational()?;
                gcd = bounded(BigRational::new(
                    integer_gcd(gcd.numer(), value.numer()),
                    integer_lcm(gcd.denom(), value.denom()),
                ))?;
            }
            Expr::from_normalized_rational(gcd)
        }
        ("Factorial", [u]) => {
            if let Some(n) = u.as_rational().filter(|n| n.is_integer()) {
                let n = bounded_count(n)?;
                let value = (2..=n).fold(BigRational::one(), |value, k| {
                    value * BigRational::from_integer(k.into())
                });
                Expr::from_normalized_rational(value)
            } else {
                Expr::apply("gamma", [Expr::add([u.clone(), Expr::integer(1)])])
            }
        }
        ("Binomial", [u, v]) => {
            Expr::from_normalized_rational(binomial(u.as_rational()?, v.as_rational()?)?)
        }
        ("Part", [u, indices @ ..]) if !indices.is_empty() => {
            let mut part = u.clone();
            for index in indices {
                part = expression_part(&part, exact_i64(index)?)?;
            }
            // Restrictions from unrelated parts of a list do not constrain the selected element.
            return Some(part);
        }
        ("LeafCount", [u]) => return Some(Expr::integer(predicates::leaf_count(u))),
        ("Identity", [u]) => return Some(u.clone()),
        _ => return None,
    };
    Some(
        result.with_conditions(
            args.iter()
                .flat_map(|u| u.domain_conditions().iter().cloned()),
        ),
    )
}

fn bounded(value: BigRational) -> Option<BigRational> {
    (value.numer().bits().max(value.denom().bits()) <= MAX_EXACT_BITS).then_some(value)
}

fn bounded_count(value: &BigRational) -> Option<u32> {
    let count = value.is_integer().then(|| value.numer().to_u32())??;
    (count <= MAX_TERMS).then_some(count)
}

fn binomial(n: &BigRational, k: &BigRational) -> Option<BigRational> {
    if k.is_integer() && k.is_negative() && n.is_integer() && !n.is_negative() {
        return Some(BigRational::zero());
    }
    let mut value = BigRational::one();
    for i in 0..bounded_count(k)? {
        value = bounded(
            value * (n - BigRational::from_integer(i.into()))
                / BigRational::from_integer((i + 1).into()),
        )?;
    }
    Some(value)
}

fn expression_part(expr: &Expr, index: i64) -> Option<Expr> {
    if index == 0 {
        return Some(Expr::symbol(match expr.view() {
            ExprView::Rational(r) if r.is_integer() => "Integer",
            ExprView::Rational(_) => "Rational",
            ExprView::Symbol(_) => "Symbol",
            ExprView::Add(_) => "Plus",
            ExprView::Mul(_) => "Times",
            ExprView::Pow { .. } | ExprView::RationalPow { .. } => "Power",
            ExprView::Function { function, args: [] }
                if symrs_core::ExactConstant::from_name(function.name()).is_some() =>
            {
                "Symbol"
            }
            ExprView::Function { function, .. } => function.name(),
        }));
    }
    let part_index = |len: usize| {
        usize::try_from(index)
            .ok()
            .and_then(|i| i.checked_sub(1))
            .or_else(|| len.checked_sub(usize::try_from(index.unsigned_abs()).ok()?))
    };
    match expr.view() {
        ExprView::Pow { base, exponent } => match part_index(2)? {
            0 => Some(base.clone()),
            1 => Some(Expr::integer(exponent.clone())),
            _ => None,
        },
        ExprView::RationalPow { base, exponent } => match part_index(2)? {
            0 => Some(base.clone()),
            1 => Some(Expr::from_normalized_rational(exponent.clone())),
            _ => None,
        },
        _ => {
            let children = expr.children();
            children.get(part_index(children.len())?).cloned()
        }
    }
}
