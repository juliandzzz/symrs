//! Constructible angles, trigonometric products, and angle expansions.

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::{ExactConstant, Expr, ExprView};

use super::gauss_periods::{cosine, square_root};
use super::{ElementarySimplifyError, has_name, size, unary};

/// Exact real radicals for rational multiples of π with constructible denominator.
pub(crate) fn exact_trig_value(head: &str, argument: &Expr) -> Option<Expr> {
    let value = match head {
        "sin" | "Sin" => cosine(&(BigRational::new(1.into(), 2.into()) - pi_multiple(argument)?))?,
        "cos" | "Cos" => cosine(&pi_multiple(argument)?)?,
        "tan" | "Tan" => tangent(&pi_multiple(argument)?)?,
        _ => return None,
    };
    Some(value.with_conditions(argument.domain_conditions().iter().cloned()))
}

fn pi_multiple(argument: &Expr) -> Option<BigRational> {
    let is_pi = |node: &Expr| {
        matches!(node.view(), ExprView::Function { function, args: [] }
            if function.name() == ExactConstant::Pi.name())
    };
    if argument.is_zero() {
        return Some(BigRational::zero());
    }
    if is_pi(argument) {
        return Some(BigRational::one());
    }
    match argument.view() {
        ExprView::Mul([coefficient, constant]) if is_pi(constant) => {
            coefficient.as_rational().cloned()
        }
        _ => None,
    }
}

fn tangent(angle: &BigRational) -> Option<Expr> {
    let n = angle.denom();
    let twice = angle.numer().mod_floor(n) << 1_usize;
    if &twice == n {
        return None;
    }
    let c = cosine(&BigRational::new(twice.clone(), n.clone()))?;
    // For c = ±√r, rationalize tan² = (1−c)/(1+c) before taking its root.
    let (magnitude, negative) = match c.view() {
        ExprView::Mul([sign, root]) if sign == &Expr::integer(-1) => (root, true),
        _ => (&c, false),
    };
    let value = if let ExprView::RationalPow { base, exponent } = magnitude.view()
        && exponent == &BigRational::new(1.into(), 2.into())
        && let Some(r) = base.as_rational()
    {
        let reciprocal = (BigRational::one() - r).recip();
        let a = square_root(Expr::from_normalized_rational(reciprocal.clone()))?;
        let b = square_root(Expr::from_normalized_rational(reciprocal * r))?;
        if negative { a + b } else { a - b }
    } else {
        let inverse = Expr::pow(Expr::integer(1) + &c, -1).ok()?;
        // The only pole, 2k = n (mod 2n), was excluded exactly above.
        square_root(((Expr::integer(1) - c) * inverse).without_conditions())?
    };
    Some(if &twice > n { -value } else { value })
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

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use num_traits::ToPrimitive;
    use symrs_algebra::ball::{RealBall, enclose_expr};
    use symrs_algebra::high_precision::BinaryPrecision;

    use super::*;
    use crate::DomainCondition;
    use crate::math::elementary_simplification::simplify_elementary;

    fn angle(k: impl Into<BigInt>, n: i64) -> Expr {
        Expr::from_normalized_rational(BigRational::new(k.into(), n.into()))
            * Expr::exact_constant(ExactConstant::Pi)
    }

    fn evaluate(head: &str, k: i64, n: i64) -> Expr {
        let source = Expr::apply(head, [angle(k, n)]);
        let value = simplify_elementary(&source).unwrap();
        assert!(value.domain_conditions().is_empty());
        assert!(
            value.subexprs().all(|node| match node.view() {
                ExprView::Function { function, .. } => function.name() == "sqrt",
                ExprView::Symbol(_) => false,
                _ => true,
            }),
            "{head}({k}π/{n}) is not a radical"
        );
        value
    }

    fn check_branch(head: &str, k: i64, n: i64, value: &Expr) {
        let precision = BinaryPrecision::new(192).unwrap();
        let enclosure = enclose_expr(value, precision).unwrap();
        let target = enclose_expr(&Expr::apply(head, [angle(k, n)]), precision).unwrap();
        let tolerance = BigRational::new(1.into(), BigInt::one() << 150);
        assert!(
            enclosure.overlaps(&target)
                && enclosure.width() < tolerance
                && target.width() < tolerance,
            "{head}({k}π/{n}) failed its independent enclosure"
        );
    }

    #[test]
    fn constructible_angles_have_exact_chebyshev_and_branch_certificates() {
        for (head, k, n) in [
            ("sin", 1, 12),
            ("cos", 1, 12),
            ("cos", 1, 15),
            ("sin", 1, 15),
            ("cos", 1, 17),
            ("sin", 1, 17),
            ("cos", 3, 17),
            ("cos", 1, 24),
        ] {
            let value = evaluate(head, k, n);
            check_branch(head, k, n, &value);
            let mut phase = BigRational::new(k.into(), n.into());
            if head == "sin" {
                phase = BigRational::new(1.into(), 2.into()) - phase;
            }
            certify_chebyshev(
                &value,
                phase.denom().to_u32().unwrap(),
                phase.numer().is_odd(),
            );
        }
        let tangent = evaluate("tan", 1, 8);
        check_branch("tan", 1, 8, &tangent);
        // (tan(π/8) + 1)^2 = 2, its defining quadratic.
        let shifted = tangent + Expr::integer(1);
        assert_eq!(&shifted * &shifted, Expr::integer(2));
    }

    // (s,b) means 2^s x is an algebraic integer and all conjugates of x
    // have absolute value at most 2^b. All coefficients in this test are dyadic.
    fn bounds(value: &Expr) -> (u32, u32) {
        match value.view() {
            ExprView::Rational(q) => {
                let s = q.denom().trailing_zeros().unwrap();
                assert_eq!(q.denom(), &(BigInt::one() << s));
                (
                    u32::try_from(s).unwrap(),
                    u32::try_from(q.numer().bits().saturating_sub(s)).unwrap(),
                )
            }
            ExprView::Add(terms) => {
                let (s, b) = terms
                    .iter()
                    .map(bounds)
                    .fold((0, 0), |(s, b), (d, h)| (s.max(d), b.max(h)));
                (s, b + terms.len().next_power_of_two().ilog2())
            }
            ExprView::Mul(factors) => factors
                .iter()
                .map(bounds)
                .fold((0, 0), |(s, b), (d, h)| (s + d, b + h)),
            ExprView::Pow { base, exponent } => {
                let power = exponent.to_u32().unwrap();
                let (s, b) = bounds(base);
                (s * power, b * power)
            }
            ExprView::RationalPow { base, exponent } => {
                assert_eq!(exponent, &BigRational::new(1.into(), 2.into()));
                let (s, b) = bounds(base);
                (s.div_ceil(2), b.div_ceil(2))
            }
            ExprView::Function {
                function,
                args: [base],
            } if function.name() == "sqrt" => {
                let (s, b) = bounds(base);
                (s.div_ceil(2), b.div_ceil(2))
            }
            _ => panic!("expected a square-root tower"),
        }
    }

    fn certify_chebyshev(x: &Expr, n: u32, negative: bool) {
        let roots: HashSet<_> = x
            .subexprs()
            .filter(|e| {
                matches!(
                    e.view(),
                    ExprView::RationalPow { .. } | ExprView::Function { .. }
                )
            })
            .collect();
        let degree = 1_u32 << roots.len();
        let (scale, height) = bounds(x);
        // For R = T_n(x) ± 1, the norm of 2^(sn) R is an integer.
        // Every |σ(R)| ≤ (2·2^b + 1)^n + 1 ≤ 2^((b+2)n+1).
        // Thus a nonzero R has magnitude at least 2^(-separation).
        let separation = scale * n * degree + ((height + 2) * n + 1) * (degree - 1);
        let precision = BinaryPrecision::new(separation + 192).unwrap();
        let x = enclose_expr(x, precision).unwrap();
        let mut a = RealBall::one(precision);
        let mut b = x.clone();
        let twice_x = x.mul_int(2);
        for _ in 1..n {
            (a, b) = (b.clone(), twice_x.mul(&b).sub(&a));
        }
        let residual = b.sub(&RealBall::from_integer(
            if negative { -1 } else { 1 },
            precision,
        ));
        assert!(residual.contains_zero());
        assert!(residual.width() < BigRational::new(1.into(), BigInt::one() << separation));
    }

    #[test]
    fn large_turns_quadrants_poles_and_guards() {
        let period = BigInt::from(34) << 300;
        let value = evaluate("cos", 3, 17);
        assert_eq!(
            exact_trig_value("Cos", &angle(&period - 3, 17)),
            Some(value)
        );
        for (head, k, n) in [
            ("cos", -7, 8),
            ("sin", 11, 6),
            ("tan", -3, 8),
            ("tan", 8, 15),
            ("cos", 7, 16),
            ("sin", 7, 20),
            ("cos", 13, 30),
            ("sin", 13, 34),
            ("cos", 4, 51),
        ] {
            check_branch(head, k, n, &evaluate(head, k, n));
        }
        assert_eq!(exact_trig_value("Tan", &angle(-9, 2)), None);
        for n in [7, 9, 11, 25, 49] {
            assert_eq!(exact_trig_value("cos", &angle(1, n)), None);
        }
        let guard = DomainCondition::NonZero(Expr::symbol("u"));
        let source = Expr::apply("cos", [angle(1, 17)]).with_domain_condition(guard.clone());
        assert_eq!(
            simplify_elementary(&source).unwrap().domain_conditions(),
            &[guard]
        );
    }

    #[test]
    fn large_fermat_angles_share_their_quadratic_subexpressions() {
        for n in [257, 65537] {
            let value = evaluate("cos", 1, n);
            assert!(value.node_count() < 4 * usize::try_from(n).unwrap());
        }
    }
}
