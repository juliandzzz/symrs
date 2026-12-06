//! Bounded trigonometric product-to-sum and angle-expansion rules.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive};

use crate::{ExactConstant, Expr, ExprView};

use super::{ElementarySimplifyError, has_name, size, unary};

/// Evaluates the rational and quadratic-radical values at standard circular angles.
pub(crate) fn exact_trig_value(head: &str, argument: &Expr) -> Option<Expr> {
    let tick = match head {
        "sin" | "Sin" | "cos" | "Cos" | "tan" | "Tan" => pi_twelfths(argument)?,
        _ => return None,
    };
    match head {
        "sin" | "Sin" => sine_at_tick(tick),
        "cos" | "Cos" => sine_at_tick((tick + 6) % 24),
        _ => tangent_at_tick(tick % 12),
    }
}

fn pi_twelfths(argument: &Expr) -> Option<i32> {
    let is_pi = |node: &Expr| {
        matches!(node.view(), ExprView::Function { function, args: [] }
            if function.name() == ExactConstant::Pi.name())
    };
    if argument.is_zero() {
        return Some(0);
    }
    if is_pi(argument) {
        return Some(12);
    }
    let ExprView::Mul([coefficient, constant]) = argument.view() else {
        return None;
    };
    if !is_pi(constant) {
        return None;
    }
    let ticks = coefficient.as_rational()? * BigInt::from(12);
    if !ticks.is_integer() {
        return None;
    }
    let reduced = ticks.to_integer() % BigInt::from(24);
    Some(
        reduced
            .to_i32()
            .expect("remainder is bounded by 24")
            .rem_euclid(24),
    )
}

fn sine_at_tick(tick: i32) -> Option<Expr> {
    let half_turn = tick % 12;
    let value = match half_turn.min(12 - half_turn) {
        0 => Expr::integer(0),
        2 => Expr::rational(1, 2).expect("denominator is nonzero"),
        3 => positive_square_root(1, 2),
        4 => positive_square_root(3, 4),
        6 => Expr::integer(1),
        _ => return None,
    };
    Some(if tick < 12 { value } else { -value })
}

fn tangent_at_tick(tick: i32) -> Option<Expr> {
    let value = match tick.min(12 - tick) {
        0 => Expr::integer(0),
        2 => positive_square_root(1, 3),
        3 => Expr::integer(1),
        4 => positive_square_root(3, 1),
        _ => return None,
    };
    Some(if tick < 6 { value } else { -value })
}

fn positive_square_root(numerator: i64, denominator: i64) -> Expr {
    let radicand = Expr::rational(numerator, denominator).expect("denominator is nonzero");
    Expr::pow_rational(radicand, BigRational::new(1.into(), 2.into()))
        .expect("positive rational square roots are defined")
}

/// Applies one bounded bottom-up product-to-sum pass without re-expanding its result.
pub fn reduce_trigonometric_products(expression: &Expr) -> Result<Expr, ElementarySimplifyError> {
    size(expression, 0)?;
    let rebuilt = match expression.view() {
        ExprView::Add(terms) => Expr::add(
            terms
                .iter()
                .map(reduce_trigonometric_products)
                .collect::<Result<Vec<_>, _>>()?,
        ),
        ExprView::Mul(factors) => Expr::mul(
            factors
                .iter()
                .map(reduce_trigonometric_products)
                .collect::<Result<Vec<_>, _>>()?,
        ),
        ExprView::Pow { base, exponent } => {
            Expr::pow(reduce_trigonometric_products(base)?, exponent.clone())
                .unwrap_or_else(|_| expression.clone())
        }
        ExprView::RationalPow { base, exponent } => {
            Expr::pow_rational(reduce_trigonometric_products(base)?, exponent.clone())
                .unwrap_or_else(|_| expression.clone())
        }
        ExprView::Function { function, args } => Expr::apply(
            function.name(),
            args.iter()
                .map(reduce_trigonometric_products)
                .collect::<Result<Vec<_>, _>>()?,
        ),
        _ => expression.clone(),
    }
    .with_conditions(expression.domain_conditions().iter().cloned());
    let reduced = match rebuilt.view() {
        ExprView::Mul(factors) => trig_product_to_sum(factors).unwrap_or(rebuilt.clone()),
        ExprView::Pow { base, exponent } => {
            square_to_sum(base, exponent).unwrap_or(rebuilt.clone())
        }
        _ => rebuilt.clone(),
    };
    size(&reduced, 0)?;
    Ok(reduced.with_conditions(expression.domain_conditions().iter().cloned()))
}

pub(crate) fn trig_product_to_sum(factors: &[Expr]) -> Option<Expr> {
    for i in 0..factors.len() {
        for j in (i + 1)..factors.len() {
            let a = &factors[i];
            let b = &factors[j];
            let trig = [
                ("sin", "sin"),
                ("cos", "cos"),
                ("sin", "cos"),
                ("cos", "sin"),
            ];
            for (left_head, right_head) in trig {
                if let (Some(x), Some(y)) = (
                    function_argument(a, left_head),
                    function_argument(b, right_head),
                ) {
                    let xp = sum(x.clone(), y.clone());
                    let xm = difference(x, y);
                    let replacement = match (left_head, right_head) {
                        ("sin", "sin") => scale_half(difference(
                            Expr::apply("cos", [xm]),
                            Expr::apply("cos", [xp]),
                        )),
                        ("cos", "cos") => {
                            scale_half(sum(Expr::apply("cos", [xm]), Expr::apply("cos", [xp])))
                        }
                        ("sin", "cos") => {
                            scale_half(sum(Expr::apply("sin", [xp]), Expr::apply("sin", [xm])))
                        }
                        _ => scale_half(sum(
                            Expr::apply("sin", [xp]),
                            negative(Expr::apply("sin", [xm])),
                        )),
                    };
                    let mut rest = factors.to_vec();
                    rest.remove(j);
                    rest.remove(i);
                    rest.push(replacement);
                    return Some(Expr::mul(rest));
                }
            }
            for (left_head, right_head) in [
                ("sinh", "sinh"),
                ("cosh", "cosh"),
                ("sinh", "cosh"),
                ("cosh", "sinh"),
            ] {
                if let (Some(x), Some(y)) = (
                    function_argument(a, left_head),
                    function_argument(b, right_head),
                ) {
                    let xp = sum(x.clone(), y.clone());
                    let xm = difference(x, y);
                    let replacement = match (left_head, right_head) {
                        ("sinh", "sinh") => scale_half(difference(
                            Expr::apply("cosh", [xp]),
                            Expr::apply("cosh", [xm]),
                        )),
                        ("cosh", "cosh") => {
                            scale_half(sum(Expr::apply("cosh", [xp]), Expr::apply("cosh", [xm])))
                        }
                        ("sinh", "cosh") => {
                            scale_half(sum(Expr::apply("sinh", [xp]), Expr::apply("sinh", [xm])))
                        }
                        _ => scale_half(difference(
                            Expr::apply("sinh", [xp]),
                            Expr::apply("sinh", [xm]),
                        )),
                    };
                    let mut rest = factors.to_vec();
                    rest.remove(j);
                    rest.remove(i);
                    rest.push(replacement);
                    return Some(Expr::mul(rest));
                }
            }
        }
    }
    None
}

pub(super) fn expand_angle(head: &str, argument: &Expr) -> Option<Expr> {
    let ExprView::Add(terms) = argument.view() else {
        return None;
    };
    if terms.len() < 2 {
        return None;
    }
    let a = terms[0].clone();
    let b = Expr::add(terms[1..].iter().cloned());
    let result = match head {
        "sin" => sum(
            Expr::mul([
                Expr::apply("sin", [a.clone()]),
                Expr::apply("cos", [b.clone()]),
            ]),
            Expr::mul([Expr::apply("cos", [a]), Expr::apply("sin", [b])]),
        ),
        "cos" => difference(
            Expr::mul([
                Expr::apply("cos", [a.clone()]),
                Expr::apply("cos", [b.clone()]),
            ]),
            Expr::mul([Expr::apply("sin", [a]), Expr::apply("sin", [b])]),
        ),
        "sinh" => sum(
            Expr::mul([
                Expr::apply("sinh", [a.clone()]),
                Expr::apply("cosh", [b.clone()]),
            ]),
            Expr::mul([Expr::apply("cosh", [a]), Expr::apply("sinh", [b])]),
        ),
        "cosh" => sum(
            Expr::mul([
                Expr::apply("cosh", [a.clone()]),
                Expr::apply("cosh", [b.clone()]),
            ]),
            Expr::mul([Expr::apply("sinh", [a]), Expr::apply("sinh", [b])]),
        ),
        "tan" => Expr::mul([
            sum(
                Expr::apply("tan", [a.clone()]),
                Expr::apply("tan", [b.clone()]),
            ),
            Expr::pow(
                difference(
                    Expr::integer(1),
                    Expr::mul([Expr::apply("tan", [a]), Expr::apply("tan", [b])]),
                ),
                -1,
            )
            .ok()?,
        ]),
        "tanh" => Expr::mul([
            sum(
                Expr::apply("tanh", [a.clone()]),
                Expr::apply("tanh", [b.clone()]),
            ),
            Expr::pow(
                sum(
                    Expr::integer(1),
                    Expr::mul([Expr::apply("tanh", [a]), Expr::apply("tanh", [b])]),
                ),
                -1,
            )
            .ok()?,
        ]),
        _ => return None,
    };
    Some(result)
}

pub(super) fn expand_double_angle(head: &str, argument: &Expr) -> Option<Expr> {
    let ExprView::Mul(factors) = argument.view() else {
        return None;
    };
    let (coefficient, rest) = match factors.first()?.as_rational() {
        Some(value) => (value.clone(), factors[1..].to_vec()),
        None => (BigRational::one(), factors.to_vec()),
    };
    if coefficient != BigRational::from_integer(2.into()) || rest.is_empty() {
        return None;
    }
    let x = Expr::mul(rest);
    Some(match head {
        "sin" => Expr::mul([
            Expr::integer(2),
            Expr::apply("sin", [x.clone()]),
            Expr::apply("cos", [x]),
        ]),
        "cos" => difference(
            Expr::pow(Expr::apply("cos", [x.clone()]), 2).ok()?,
            Expr::pow(Expr::apply("sin", [x]), 2).ok()?,
        ),
        "sinh" => Expr::mul([
            Expr::integer(2),
            Expr::apply("sinh", [x.clone()]),
            Expr::apply("cosh", [x]),
        ]),
        "cosh" => sum(
            Expr::pow(Expr::apply("cosh", [x.clone()]), 2).ok()?,
            Expr::pow(Expr::apply("sinh", [x]), 2).ok()?,
        ),
        "tan" => Expr::mul([
            Expr::integer(2),
            Expr::apply("tan", [x.clone()]),
            Expr::pow(
                difference(
                    Expr::integer(1),
                    Expr::pow(Expr::apply("tan", [x]), 2).ok()?,
                ),
                -1,
            )
            .ok()?,
        ]),
        "tanh" => Expr::mul([
            Expr::integer(2),
            Expr::apply("tanh", [x.clone()]),
            Expr::pow(
                sum(
                    Expr::integer(1),
                    Expr::pow(Expr::apply("tanh", [x]), 2).ok()?,
                ),
                -1,
            )
            .ok()?,
        ]),
        _ => return None,
    })
}

fn square_to_sum(base: &Expr, exponent: &BigInt) -> Option<Expr> {
    if exponent != &2.into() {
        return None;
    }
    let half = scale_half(Expr::integer(1));
    let argument = unary(base, "sin").or_else(|| unary(base, "cos"));
    if let Some(x) = argument {
        let doubled = Expr::mul([Expr::integer(2), x]);
        return if has_name(base, "sin") {
            Some(Expr::mul([
                half,
                difference(Expr::integer(1), Expr::apply("cos", [doubled])),
            ]))
        } else {
            Some(Expr::mul([
                half,
                sum(Expr::integer(1), Expr::apply("cos", [doubled])),
            ]))
        };
    }
    let argument = unary(base, "sinh").or_else(|| unary(base, "cosh"))?;
    let doubled = Expr::mul([Expr::integer(2), argument]);
    if has_name(base, "sinh") {
        Some(Expr::mul([
            half,
            difference(Expr::apply("cosh", [doubled]), Expr::integer(1)),
        ]))
    } else {
        Some(Expr::mul([
            half,
            sum(Expr::apply("cosh", [doubled]), Expr::integer(1)),
        ]))
    }
}

fn function_argument(e: &Expr, head: &str) -> Option<Expr> {
    unary(e, head)
}
fn half() -> Expr {
    Expr::from_rational(BigRational::new(1.into(), 2.into())).unwrap_or_else(|_| Expr::integer(0))
}
fn scale_half(e: Expr) -> Expr {
    Expr::mul([half(), e])
}
fn negative(e: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), e])
}
fn sum(a: Expr, b: Expr) -> Expr {
    Expr::add([a, b])
}
fn difference(a: Expr, b: Expr) -> Expr {
    Expr::add([a, negative(b)])
}
