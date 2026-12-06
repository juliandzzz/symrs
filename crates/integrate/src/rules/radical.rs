use std::cmp::Ordering;
use std::collections::HashMap;

use num_rational::BigRational;
use symrs_core::{Expr, ExprView, Symbol, pattern::Pattern, traversal::substitute};

use super::scalar::{exact_power, exact_sign, expression_is_zero, monomial_exponent};
use super::shape::{add, capture, literal, mul, neg, pow, power, ratio, root, unary, variable};
use crate::{CompiledRule, RuleInput, RulePlan, integ_rule};

pub(super) const RULES: &[CompiledRule] = &[
    integ_rule!(
        "quadratic-radical-moment",
        590,
        radical_pattern,
        radical_moment
    ),
    integ_rule!(
        "quadratic-radical-inverse-log",
        589,
        radical_pattern,
        radical_inverse_log
    ),
    integ_rule!(
        "quadratic-radical-inverse-moment",
        588,
        radical_pattern,
        radical_inverse_moment
    ),
    integ_rule!(
        "quadratic-radical-quotient-moment",
        587,
        radical_pattern,
        radical_quotient_moment
    ),
    integ_rule!(
        "quadratic-inverse-radical-log",
        586,
        radical_pattern,
        inverse_radical_log
    ),
    integ_rule!(
        "quadratic-inverse-radical-arcsin",
        585,
        radical_pattern,
        inverse_radical_arcsin
    ),
];

const MAX_RADICAL_MOMENT: i64 = 8;

struct Radical {
    k: i64,
    p: BigRational,
    a: Expr,
    b: Expr,
    c: Expr,
    quadratic: Expr,
    x: Expr,
    sqrt: Expr,
}

fn radical_pattern(symbol: &Symbol) -> Pattern {
    let quadratic = Pattern::Capture {
        name: "quadratic".into(),
        pattern: Box::new(add([
            mul([
                power(variable(symbol), literal(2)),
                Pattern::opt_mul_factor("leading"),
            ]),
            Pattern::opt_add_term("lower"),
        ])),
    };
    mul([
        power(quadratic, capture("p")),
        Pattern::opt_mul_factor("monomial"),
    ])
}

fn radical_parts(input: &RuleInput<'_>) -> Option<Radical> {
    let [a, b, c] = coefficients::<3>(input, input.binding("quadratic"))?;
    if expression_is_zero(&c) {
        return None;
    }
    let k = monomial_exponent(input.binding("monomial"), input.variable())?;
    let p = input.binding("p").as_rational()?.clone();
    let sqrt = exact_power(input.binding("quadratic"), &rational(1, 2))?;
    Some(Radical {
        k,
        p,
        a,
        b,
        c,
        quadratic: input.binding("quadratic").clone(),
        x: input.x(),
        sqrt,
    })
}

fn radical_moment(input: &RuleInput<'_>) -> Option<RulePlan> {
    let form = radical_parts(input)?;
    if form.p != rational(1, 2) || !(2..=MAX_RADICAL_MOMENT).contains(&form.k) {
        return None;
    }
    let m = form.k;
    let size = usize::try_from(m).ok()?.checked_add(1)?;
    let mut value = vec![Expr::integer(0); size];
    let mut alpha = vec![Expr::integer(0); size];
    let mut beta = vec![Expr::integer(0); size];
    alpha[0] = Expr::integer(1);
    beta[1] = Expr::integer(1);
    for j in 2..=m {
        let index = usize::try_from(j).ok()?;
        let previous = index.checked_sub(1)?;
        let earlier = index.checked_sub(2)?;
        let denominator = Expr::mul([form.c.clone(), Expr::integer(j + 2)]);
        let middle = Expr::mul([
            form.b.clone(),
            Expr::from_normalized_rational(rational(2 * j + 1, 2)),
        ]);
        let forcing = Expr::mul([pow(form.x.clone(), j - 1), form.quadratic.clone()]);
        value[index] = ratio(
            Expr::add([
                forcing,
                neg(Expr::mul([middle.clone(), value[previous].clone()])),
                neg(Expr::mul([
                    form.a.clone(),
                    Expr::integer(j - 1),
                    value[earlier].clone(),
                ])),
            ]),
            denominator.clone(),
        )?;
        alpha[index] = ratio(
            neg(Expr::add([
                Expr::mul([middle.clone(), alpha[previous].clone()]),
                Expr::mul([form.a.clone(), Expr::integer(j - 1), alpha[earlier].clone()]),
            ])),
            denominator.clone(),
        )?;
        beta[index] = ratio(
            neg(Expr::add([
                Expr::mul([middle, beta[previous].clone()]),
                Expr::mul([form.a.clone(), Expr::integer(j - 1), beta[earlier].clone()]),
            ])),
            denominator,
        )?;
    }
    let index = usize::try_from(m).ok()?;
    Some(
        RulePlan::new(Expr::mul([value[index].clone(), form.sqrt.clone()]))
            .with_integral(alpha[index].clone(), form.sqrt.clone())
            .with_integral(
                beta[index].clone(),
                Expr::mul([form.x.clone(), form.sqrt.clone()]),
            ),
    )
}

fn radical_inverse_log(input: &RuleInput<'_>) -> Option<RulePlan> {
    let form = radical_parts(input)?;
    if form.p != rational(1, 2) || form.k != -1 {
        return None;
    }
    let inverse_root = exact_power(&radical_quadratic(&form), &rational(-1, 2))?;
    Some(
        RulePlan::new(Expr::integer(0))
            .with_integral(
                form.a.clone(),
                Expr::mul([pow(form.x.clone(), -1), inverse_root.clone()]),
            )
            .with_integral(form.b.clone(), inverse_root.clone())
            .with_integral(form.c.clone(), Expr::mul([form.x.clone(), inverse_root])),
    )
}

fn radical_inverse_moment(input: &RuleInput<'_>) -> Option<RulePlan> {
    let form = radical_parts(input)?;
    if form.p != rational(1, 2) || form.k > -2 || form.k < -MAX_RADICAL_MOMENT {
        return None;
    }
    let inverse_root = exact_power(&radical_quadratic(&form), &rational(-1, 2))?;
    Some(
        RulePlan::new(Expr::integer(0))
            .with_integral(
                form.a.clone(),
                quotient_integrand(&form, form.k, &inverse_root),
            )
            .with_integral(
                form.b.clone(),
                quotient_integrand(&form, form.k + 1, &inverse_root),
            )
            .with_integral(
                form.c.clone(),
                quotient_integrand(&form, form.k + 2, &inverse_root),
            ),
    )
}

fn radical_quadratic(form: &Radical) -> Expr {
    Expr::add([
        form.a.clone(),
        Expr::mul([form.b.clone(), form.x.clone()]),
        Expr::mul([form.c.clone(), pow(form.x.clone(), 2)]),
    ])
}

fn quotient_integrand(form: &Radical, exponent: i64, inverse_root: &Expr) -> Expr {
    if exponent == 0 {
        inverse_root.clone()
    } else {
        Expr::mul([pow(form.x.clone(), exponent), inverse_root.clone()])
    }
}

fn radical_quotient_moment(input: &RuleInput<'_>) -> Option<RulePlan> {
    let form = radical_parts(input)?;
    if form.p != rational(-1, 2) || form.k > -2 || form.k < -MAX_RADICAL_MOMENT {
        return None;
    }
    let order = form.k.checked_neg()?.checked_sub(1)?;
    let y = Expr::symbol(RADICAL_Y);
    let transformed = positive_quotient_moment(&form.c, &form.b, &form.a, &y, order)?;
    Some(RulePlan::new(inverse_transformed(&transformed, &form.x)?))
}

fn inverse_radical_log(input: &RuleInput<'_>) -> Option<RulePlan> {
    let form = radical_parts(input)?;
    if form.p != rational(-1, 2) || form.k != -1 || exact_sign(&form.a)? != Ordering::Greater {
        return None;
    }
    Some(RulePlan::new(j_quotient(
        &form.a, &form.b, &form.c, &form.x,
    )?))
}

fn inverse_radical_arcsin(input: &RuleInput<'_>) -> Option<RulePlan> {
    let form = radical_parts(input)?;
    if form.p != rational(-1, 2) || form.k != -1 || exact_sign(&form.a)? != Ordering::Less {
        return None;
    }
    Some(RulePlan::new(j_quotient(
        &form.a, &form.b, &form.c, &form.x,
    )?))
}

const RADICAL_Y: &str = "__cas_radical_y";

fn quadratic_value(a: &Expr, b: &Expr, c: &Expr, y: &Expr) -> Expr {
    Expr::add([
        Expr::mul([c.clone(), pow(y.clone(), 2)]),
        Expr::mul([b.clone(), y.clone()]),
        a.clone(),
    ])
}

fn inverse_transformed(expression: &Expr, x: &Expr) -> Option<Expr> {
    let substituted = substitute(
        expression,
        &HashMap::from([(Expr::symbol(RADICAL_Y), pow(x.clone(), -1))]),
    )
    .ok()?;
    let sign = ratio(root(pow(x.clone(), 2)), x.clone())?;
    Some(Expr::mul([neg(sign), substituted]))
}

fn positive_quotient_moment(a: &Expr, b: &Expr, c: &Expr, y: &Expr, order: i64) -> Option<Expr> {
    let quadratic = quadratic_value(a, b, c, y);
    let sqrt = exact_power(&quadratic, &rational(1, 2))?;
    let base = i0_quotient(a, b, c, y)?;
    if order == 0 {
        return Some(base);
    }
    if order < 0 {
        return None;
    }
    let mut value = vec![Expr::integer(0); usize::try_from(order).ok()?.checked_add(1)?];
    let mut coefficient = vec![Expr::integer(0); value.len()];
    value[1] = ratio(Expr::integer(1), c.clone())?;
    coefficient[1] = neg(ratio(b.clone(), Expr::mul([Expr::integer(2), c.clone()]))?);
    if order == 1 {
        return Some(Expr::add([
            Expr::mul([value[1].clone(), sqrt]),
            Expr::mul([coefficient[1].clone(), base]),
        ]));
    }
    coefficient[0] = Expr::integer(1);
    for j in 2..=order {
        let index = usize::try_from(j).ok()?;
        let previous = index.checked_sub(1)?;
        let earlier = index.checked_sub(2)?;
        let denominator = Expr::mul([c.clone(), Expr::integer(j)]);
        let middle = Expr::mul([
            b.clone(),
            Expr::from_normalized_rational(rational(2 * j - 1, 2)),
        ]);
        value[index] = ratio(
            Expr::add([
                pow(y.clone(), j - 1),
                neg(Expr::mul([middle.clone(), value[previous].clone()])),
                neg(Expr::mul([
                    a.clone(),
                    Expr::integer(j - 1),
                    value[earlier].clone(),
                ])),
            ]),
            denominator.clone(),
        )?;
        coefficient[index] = ratio(
            neg(Expr::add([
                Expr::mul([middle, coefficient[previous].clone()]),
                Expr::mul([
                    a.clone(),
                    Expr::integer(j - 1),
                    coefficient[earlier].clone(),
                ]),
            ])),
            denominator,
        )?;
    }
    let index = usize::try_from(order).ok()?;
    Some(Expr::add([
        Expr::mul([value[index].clone(), sqrt]),
        Expr::mul([coefficient[index].clone(), base]),
    ]))
}

fn i0_quotient(a: &Expr, b: &Expr, c: &Expr, y: &Expr) -> Option<Expr> {
    let quadratic = quadratic_value(a, b, c, y);
    let sqrt = exact_power(&quadratic, &rational(1, 2))?;
    let discriminant = Expr::add([
        pow(b.clone(), 2),
        neg(Expr::mul([Expr::integer(4), a.clone(), c.clone()])),
    ]);
    match exact_sign(c)? {
        Ordering::Greater => {
            if exact_sign(&discriminant) == Some(Ordering::Greater) {
                Some(ratio(
                    Expr::log_abs(Expr::add([
                        Expr::mul([Expr::integer(2), root(c.clone()), sqrt]),
                        Expr::mul([Expr::integer(2), c.clone(), y.clone()]),
                        b.clone(),
                    ])),
                    root(c.clone()),
                )?)
            } else {
                Some(ratio(
                    unary(
                        "ArcSinh",
                        ratio(
                            Expr::add([
                                Expr::mul([Expr::integer(2), c.clone(), y.clone()]),
                                b.clone(),
                            ]),
                            root(neg(discriminant)),
                        )?,
                    ),
                    root(c.clone()),
                )?)
            }
        }
        Ordering::Less => {
            if exact_sign(&discriminant)? != Ordering::Greater {
                return None;
            }
            Some(ratio(
                unary(
                    "ArcSin",
                    ratio(
                        neg(Expr::add([
                            Expr::mul([Expr::integer(2), c.clone(), y.clone()]),
                            b.clone(),
                        ])),
                        root(discriminant),
                    )?,
                ),
                root(neg(c.clone())),
            )?)
        }
        Ordering::Equal => None,
    }
}

fn j_quotient(a: &Expr, b: &Expr, c: &Expr, y: &Expr) -> Option<Expr> {
    let reciprocal = pow(y.clone(), -1);
    let inner = i0_quotient(c, b, a, &reciprocal)?;
    let sign = ratio(root(pow(y.clone(), 2)), y.clone())?;
    Some(Expr::mul([neg(sign), inner]))
}

fn coefficients<const N: usize>(input: &RuleInput<'_>, expression: &Expr) -> Option<[Expr; N]> {
    let terms = match expression.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(expression),
    };
    let mut result = std::array::from_fn(|_| Expr::integer(0));
    for term in terms {
        let factors = match term.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(term),
        };
        let mut degree = 0usize;
        let mut coefficient = Vec::new();
        for factor in factors {
            if input.is_constant(factor) {
                coefficient.push(factor.clone());
            } else {
                let power = usize::try_from(monomial_exponent(factor, input.variable())?).ok()?;
                degree = degree.checked_add(power)?;
                if degree >= N {
                    return None;
                }
            }
        }
        result[degree] += Expr::mul(coefficient);
    }
    Some(result)
}

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
