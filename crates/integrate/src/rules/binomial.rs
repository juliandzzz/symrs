use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};
use symrs::math::{RationalFunction, integrate_rational};
use symrs_core::{Expr, Symbol, pattern::Pattern, traversal::substitute};

use super::scalar::{
    binomial_coefficient, exact_power, exact_sign, expression_is_zero, monomial_exponent,
    power_primitive,
};
use super::shape::{add, literal, mul, neg, pow, power, q, ratio, root, variable};
use crate::{CompiledRule, RuleInput, RulePlan, integ_rule};

pub(super) const RULES: &[CompiledRule] = &[
    integ_rule!(
        "binomial-linear-positive-monomial",
        585,
        binomial_pattern,
        linear_positive_monomial
    ),
    integ_rule!(
        "binomial-linear-inverse-fractional",
        584,
        binomial_pattern,
        linear_inverse_fractional
    ),
    integ_rule!(
        "binomial-linear-negative-monomial",
        583,
        binomial_pattern,
        linear_negative_monomial
    ),
    integ_rule!(
        "binomial-square-root-substitution",
        568,
        binomial_pattern,
        square_root_substitution
    ),
    integ_rule!(
        "binomial-cubic-reciprocal",
        568,
        binomial_pattern,
        cubic_reciprocal
    ),
    integ_rule!(
        "binomial-chebyshev-single-negative-sum",
        564,
        binomial_pattern,
        chebyshev_single_negative_sum
    ),
    integ_rule!(
        "binomial-monomial-substitution",
        565,
        binomial_pattern,
        monomial_substitution
    ),
    integ_rule!(
        "binomial-chebyshev-negative-sum-expansion",
        563,
        binomial_pattern,
        chebyshev_negative_sum_expansion
    ),
    integ_rule!(
        "binomial-chebyshev-zero-sum",
        562,
        binomial_pattern,
        |input| chebyshev_sum_rational(input, 0)
    ),
    integ_rule!(
        "binomial-chebyshev-positive-sum",
        562,
        binomial_pattern,
        |input| chebyshev_sum_rational(input, 1)
    ),
    integ_rule!(
        "binomial-negative-integer-poles",
        561,
        binomial_pattern,
        negative_integer_poles
    ),
    integ_rule!(
        "binomial-negative-rational-monomial",
        560,
        binomial_pattern,
        negative_rational_monomial
    ),
    integ_rule!(
        "binomial-positive-integer-expansion",
        559,
        binomial_pattern,
        positive_integer_expansion
    ),
    integ_rule!(
        "binomial-chebyshev-zero-order",
        563,
        binomial_pattern,
        chebyshev_zero_order
    ),
    integ_rule!(
        "binomial-reciprocal-chebyshev-zero-order",
        563,
        reciprocal_binomial_product_pattern,
        reciprocal_chebyshev_zero_order
    ),
];

const MAX_EXPANSION_ORDER: i64 = 16;
const MAX_FRACTIONAL_DENOMINATOR: i64 = 6;
const MAX_FRACTIONAL_NUMERATOR: i64 = 8;
const MAX_CHEBYSHEV_SUM: i64 = 8;

struct Binomial<'a> {
    m: i64,
    n: i64,
    p: BigRational,
    a: &'a Expr,
    b: &'a Expr,
    x: Expr,
    t: Expr,
    u: Expr,
}

fn binomial_base_pattern(symbol: &Symbol) -> Pattern {
    add([
        mul([
            power(variable(symbol), Pattern::opt_pow_exp("n")),
            Pattern::opt_mul_factor("b"),
        ]),
        Pattern::opt_add_term("a"),
    ])
}

fn binomial_pattern(symbol: &Symbol) -> Pattern {
    mul([
        power(binomial_base_pattern(symbol), Pattern::opt_pow_exp("p")),
        Pattern::opt_mul_factor("monomial"),
    ])
}

fn reciprocal_binomial_product_pattern(symbol: &Symbol) -> Pattern {
    mul([
        power(variable(symbol), literal(-1)),
        power(
            power(
                binomial_base_pattern(symbol),
                Pattern::opt_pow_exp("inner_p"),
            ),
            literal(-1),
        ),
    ])
}

fn binomial_parts<'a>(input: &'a RuleInput<'_>) -> Option<Binomial<'a>> {
    let m = monomial_exponent(input.binding("monomial"), input.variable())?;
    let n = integer_exponent(input.binding("n"))?;
    let p = input.binding("p").as_rational()?.clone();
    let a = input.binding("a");
    let b = input.binding("b");
    if n <= 0
        || !input.is_constant(a)
        || !input.is_constant(b)
        || expression_is_zero(a)
        || expression_is_zero(b)
        || (m == 0 && p.is_one())
    {
        return None;
    }
    let x = input.x();
    let t = pow(x.clone(), n);
    let u = Expr::add([a.clone(), Expr::mul([b.clone(), t.clone()])]);
    Some(Binomial {
        m,
        n,
        p,
        a,
        b,
        x,
        t,
        u,
    })
}

fn linear_positive_monomial(input: &RuleInput<'_>) -> Option<RulePlan> {
    let form = binomial_parts(input)?;
    if form.n != 1 || form.m < 0 {
        return None;
    }
    let order = form.m.checked_add(1)?;
    if !(1..=MAX_EXPANSION_ORDER).contains(&order) {
        return None;
    }
    expanded_monomial(&form, order)
}

fn linear_inverse_fractional(input: &RuleInput<'_>) -> Option<RulePlan> {
    let form = binomial_parts(input)?;
    if form.n != 1 || form.m != -1 || !fractional(&form.p) {
        return None;
    }
    negative_rational_monomial_form(&form)
}

fn linear_negative_monomial(input: &RuleInput<'_>) -> Option<RulePlan> {
    let form = binomial_parts(input)?;
    if form.n != 1 || form.m > -2 || !fractional(&form.p) {
        return None;
    }
    negative_rational_monomial_form(&form)
}

fn positive_integer_expansion(input: &RuleInput<'_>) -> Option<RulePlan> {
    let form = binomial_parts(input)?;
    let order = integer_exponent_of(&form.p)?;
    if !(1..=MAX_EXPANSION_ORDER).contains(&order) {
        return None;
    }
    let m = form.m;
    let n = form.n;
    let value = binomial_primitives(&form.x, form.a, form.b, order, |j| {
        Some(BigRational::from_integer(
            m.checked_add(n.checked_mul(j)?)?.into(),
        ))
    })?;
    Some(RulePlan::new(value))
}

fn monomial_substitution(input: &RuleInput<'_>) -> Option<RulePlan> {
    let form = binomial_parts(input)?;
    let r = ratio_exponent(form.m, form.n)?;
    let order = integer_exponent_of(&r)?;
    if !(1..=MAX_EXPANSION_ORDER).contains(&order) {
        return None;
    }
    expanded_monomial(&form, order)
}

fn expanded_monomial(form: &Binomial<'_>, order: i64) -> Option<RulePlan> {
    let terms = binomial_primitives(
        &form.u,
        &neg(form.a.clone()),
        &Expr::integer(1),
        order - 1,
        |j| Some(form.p.clone() + BigRational::from_integer(j.into())),
    )?;
    let denominator = Expr::mul([Expr::integer(form.n), integer_power(form.b, order)]);
    Some(RulePlan::new(ratio(terms, denominator)?))
}

fn negative_integer_poles(input: &RuleInput<'_>) -> Option<RulePlan> {
    let form = binomial_parts(input)?;
    let pole = integer_exponent_of(&form.p)?.checked_neg()?;
    if !(1..=MAX_EXPANSION_ORDER).contains(&pole) {
        return None;
    }
    let r = ratio_exponent(form.m, form.n)?;
    let order = integer_exponent_of(&r)?;
    if !((1 - MAX_EXPANSION_ORDER)..=0).contains(&order) {
        return None;
    }
    let terms = binomial_poles(&form.t, &form.u, form.a, form.b, 1 - order, pole)?;
    Some(RulePlan::new(ratio(terms, Expr::integer(form.n))?))
}

fn square_root_substitution(input: &RuleInput<'_>) -> Option<RulePlan> {
    let form = binomial_parts(input)?;
    if form.n != 2 || form.m != -1 || form.p.denom() != &2.into() || !form.p.numer().abs().is_one()
    {
        return None;
    }
    // Set v = sqrt(u): dx/x = 2v dv / (n(v^2 - a)).
    let v = root(form.u.clone());
    let twice_v = Expr::mul([Expr::integer(2), v.clone()]);
    let delta = Expr::mul([Expr::integer(-4), form.a.clone()]);
    let reciprocal = reciprocal_quadratic(twice_v, delta)?;
    let value = if form.p.is_negative() {
        reciprocal
    } else {
        Expr::add([v, Expr::mul([form.a.clone(), reciprocal])])
    };
    Some(RulePlan::new(Expr::mul([q(2, form.n), value])))
}

fn cubic_reciprocal(input: &RuleInput<'_>) -> Option<RulePlan> {
    let form = binomial_parts(input)?;
    if form.n != 3 || !matches!(form.m, 0 | 1) || form.p != -BigRational::one() {
        return None;
    }
    Some(RulePlan::new(cubic_binomial_reciprocal(
        &form.x, form.a, form.b, form.m,
    )?))
}

fn chebyshev_power(form: &Binomial<'_>, exponent: &BigRational) -> Option<Expr> {
    let scaled = exponent.clone() * BigRational::from_integer(form.n.into());
    let power = integer_exponent_of(&scaled)?;
    Some(Expr::mul([
        exact_power(&form.u, exponent)?,
        integer_power(&form.x, power.checked_neg()?),
    ]))
}
fn chebyshev_single_negative_sum(input: &RuleInput<'_>) -> Option<RulePlan> {
    let form = binomial_parts(input)?;
    let r = ratio_exponent(form.m, form.n)?;
    if !fractional(&form.p) || !fractional(&r) || form.p.clone() + r != -BigRational::one() {
        return None;
    }
    let next = form.p.clone() + BigRational::one();
    let coefficient = ratio(
        neg(integer_power(form.a, -1)),
        Expr::mul([
            Expr::integer(form.n),
            Expr::from_normalized_rational(next.clone()),
        ]),
    )?;
    let raised = chebyshev_power(&form, &next)?;
    Some(RulePlan::new(Expr::mul([coefficient, raised])))
}

fn chebyshev_negative_sum_expansion(input: &RuleInput<'_>) -> Option<RulePlan> {
    let form = binomial_parts(input)?;
    let r = ratio_exponent(form.m, form.n)?;
    if !fractional(&form.p) || !fractional(&r) {
        return None;
    }
    let sum = form.p.clone() + r;
    let sum = integer_exponent_of(&sum)?;
    if !((1 - MAX_EXPANSION_ORDER)..=-2).contains(&sum) {
        return None;
    }
    let count = -sum;
    let mut terms = Vec::with_capacity(usize::try_from(count).ok()?);
    for j in 0..count {
        let exponent = form.p.clone() + BigRational::from_integer((j + 1).into());
        let coefficient = ratio(
            neg(Expr::mul([
                Expr::integer(binomial_coefficient(count - 1, j)),
                integer_power(form.a, sum),
                integer_power(&neg(form.b.clone()), count - 1 - j),
            ])),
            Expr::mul([
                Expr::integer(form.n),
                Expr::from_normalized_rational(exponent.clone()),
            ]),
        )?;
        terms.push(Expr::mul([coefficient, chebyshev_power(&form, &exponent)?]));
    }
    Some(RulePlan::new(Expr::add(terms)))
}

fn chebyshev_zero_order(input: &RuleInput<'_>) -> Option<RulePlan> {
    let form = binomial_parts(input)?;
    if form.m != -1 {
        return None;
    }
    let value = chebyshev_zero_primitive(form.n, &form.p, form.a, &form.u)?;
    Some(RulePlan::new(value))
}

fn reciprocal_chebyshev_zero_order(input: &RuleInput<'_>) -> Option<RulePlan> {
    let n = integer_exponent(input.binding("n"))?;
    let a = input.binding("a");
    let b = input.binding("b");
    if !input.is_constant(a) || !input.is_constant(b) {
        return None;
    }
    let p = -input.binding("inner_p").as_rational()?.clone();
    let u = Expr::add([a.clone(), Expr::mul([b.clone(), pow(input.x(), n)])]);
    Some(RulePlan::new(chebyshev_zero_primitive(n, &p, a, &u)?))
}

fn chebyshev_zero_primitive(n: i64, p: &BigRational, a: &Expr, u: &Expr) -> Option<Expr> {
    // With (m + 1)/n = 0 the substitution t = (a + b x^n)^(1/n) turns
    // x^(-1) (a + b x^n)^p dx into t^(np + n - 1)/(t^n - a) dt.
    if n < 1 || n % 2 == 0 {
        return None;
    }
    let scaled = p.clone() * BigRational::from_integer(n.into());
    let order = integer_exponent_of(&scaled)?;
    if !(-MAX_EXPANSION_ORDER..=MAX_EXPANSION_ORDER).contains(&order) {
        return None;
    }
    let exponent = order.checked_add(n - 1)?;
    let t_name = "__cas_binomial_t";
    let t = Expr::symbol(t_name);
    let primitive = if n == 3 && exponent == 1 {
        cubic_reciprocal_primitive(&t, a)?
    } else {
        let denominator = Expr::add([integer_power(&t, n), neg(a.clone())]);
        let integrand = Expr::mul([integer_power(&t, exponent), integer_power(&denominator, -1)]);
        integrate_rational_expression(&integrand, t_name)?
    };
    let replacement = exact_power(u, &BigRational::new(1.into(), n.into()))?;
    substitute(
        &primitive,
        &HashMap::from([(Expr::symbol(t_name), replacement)]),
    )
    .ok()
}

fn cubic_reciprocal_primitive(t: &Expr, a: &Expr) -> Option<Expr> {
    let r = exact_power(a, &BigRational::new(1.into(), 3.into()))?;
    let three_r = Expr::mul([Expr::integer(3), r.clone()]);
    let quadratic = Expr::add([
        pow(t.clone(), 2),
        Expr::mul([r.clone(), t.clone()]),
        pow(r.clone(), 2),
    ]);
    let logarithm = ratio(
        Expr::log_abs(Expr::add([t.clone(), neg(r.clone())])),
        three_r,
    )?;
    let quadratic_logarithm = ratio(
        neg(Expr::log_abs(quadratic)),
        Expr::mul([Expr::integer(6), r.clone()]),
    )?;
    let sqrt_three = root(Expr::integer(3));
    let angle = ratio(
        Expr::add([Expr::mul([Expr::integer(2), t.clone()]), r.clone()]),
        Expr::mul([sqrt_three.clone(), r.clone()]),
    )?;
    let arctangent = ratio(Expr::arctan(angle), Expr::mul([sqrt_three, r]))?;
    Some(Expr::add([logarithm, quadratic_logarithm, arctangent]))
}

fn chebyshev_sum_rational(input: &RuleInput<'_>, kind: i64) -> Option<RulePlan> {
    let form = binomial_parts(input)?;
    if form.n == 2 && form.p.denom() == &2.into() {
        return None;
    }
    let r = ratio_exponent(form.m, form.n)?;
    if !fractional(&form.p) || !fractional(&r) {
        return None;
    }
    let sum = form.p.clone() + r;
    let sum = integer_exponent_of(&sum)?;
    let in_range = match kind {
        0 => sum == 0,
        _ => (1..=MAX_CHEBYSHEV_SUM).contains(&sum),
    };
    if !in_range {
        return None;
    }
    let denominator = usize::try_from(form.p.denom().to_i64()?).ok()?;
    if !(2..=usize::try_from(MAX_FRACTIONAL_DENOMINATOR).ok()?).contains(&denominator) {
        return None;
    }
    let numerator = form.p.numer().to_i64()?;
    if numerator.abs() > MAX_FRACTIONAL_NUMERATOR {
        return None;
    }
    let denominator_i64 = i64::try_from(denominator).ok()?;
    if form.n % denominator_i64 != 0 {
        return None;
    }
    let z_name = "__cas_chebyshev_z";
    let z = Expr::symbol(z_name);
    let denominator_power = integer_power(
        &Expr::add([integer_power(&z, denominator_i64), neg(form.b.clone())]),
        -(sum + 1),
    );
    let numerator_power = integer_power(&z, numerator + denominator_i64 - 1);
    let scale = ratio(
        neg(Expr::mul([
            integer_power(form.a, sum),
            Expr::integer(denominator_i64),
        ])),
        Expr::integer(form.n),
    )?;
    let integrand = Expr::mul([scale, numerator_power, denominator_power]);
    let primitive = integrate_rational_expression(&integrand, z_name)?;
    let quotient = form.n / denominator_i64;
    let replacement = Expr::mul([
        exact_power(&form.u, &BigRational::new(1.into(), denominator_i64.into()))?,
        integer_power(&form.x, -quotient),
    ]);
    let value = substitute(
        &primitive,
        &HashMap::from([(Expr::symbol(z_name), replacement)]),
    )
    .ok()?;
    Some(RulePlan::new(value))
}

fn negative_rational_monomial(input: &RuleInput<'_>) -> Option<RulePlan> {
    let form = binomial_parts(input)?;
    if !fractional(&form.p) {
        return None;
    }
    negative_rational_monomial_form(&form)
}

fn negative_rational_monomial_form(form: &Binomial<'_>) -> Option<RulePlan> {
    let r = ratio_exponent(form.m, form.n)?;
    let order = integer_exponent_of(&r)?;
    if order > 0 {
        return None;
    }
    let denominator = usize::try_from(form.p.denom().to_i64()?).ok()?;
    if !(2..=usize::try_from(MAX_FRACTIONAL_DENOMINATOR).ok()?).contains(&denominator) {
        return None;
    }
    let numerator = form.p.numer().to_i64()?;
    if numerator.abs() > MAX_FRACTIONAL_NUMERATOR {
        return None;
    }
    let denominator_i64 = i64::try_from(denominator).ok()?;
    let v_name = "__cas_binomial_v";
    let v = Expr::symbol(v_name);
    let scale = ratio(
        Expr::integer(denominator_i64),
        Expr::mul([Expr::integer(form.n), integer_power(form.b, order)]),
    )?;
    let power = integer_power(&v, numerator + denominator_i64 - 1);
    let shifted = Expr::add([integer_power(&v, denominator_i64), neg(form.a.clone())]);
    let factor = integer_power(&shifted, order - 1);
    let integrand = Expr::mul([scale, power, factor]);
    let primitive = integrate_rational_expression(&integrand, v_name)?;
    let replacement = exact_power(&form.u, &BigRational::new(1.into(), denominator_i64.into()))?;
    let value = substitute(
        &primitive,
        &HashMap::from([(Expr::symbol(v_name), replacement)]),
    )
    .ok()?;
    Some(RulePlan::new(value))
}

fn integrate_rational_expression(expression: &Expr, variable: &str) -> Option<Expr> {
    let symbol = Symbol::new(variable);
    let function = RationalFunction::from_expr_algebraic(expression).ok()?;
    integrate_rational(&function, &symbol).ok()?.to_expr().ok()
}

fn cubic_binomial_reciprocal(x: &Expr, a: &Expr, b: &Expr, m: i64) -> Option<Expr> {
    // Scale to 1 + v^3 = (v + 1)(v^2 - v + 1), including negative real scales.
    let r = exact_power(&ratio(a.clone(), b.clone())?, q(1, 3).as_rational()?)?;
    let v = ratio(x.clone(), r.clone())?;
    let one = Expr::integer(1);
    let factor = Expr::add([one.clone(), neg(v.clone()), pow(v.clone(), 2)]);
    let log = Expr::add([
        Expr::log_abs(Expr::add([one.clone(), v.clone()])),
        Expr::mul([q(-1, 2), Expr::log_abs(factor)]),
    ]);
    let logarithm = if m == 0 { log } else { neg(log) };
    let sqrt_three = root(Expr::integer(3));
    let angle = ratio(
        Expr::add([Expr::mul([Expr::integer(2), v]), neg(one)]),
        sqrt_three.clone(),
    )?;
    let primitive = Expr::add([logarithm, Expr::mul([sqrt_three, Expr::arctan(angle)])]);
    ratio(
        Expr::mul([pow(r, m + 1), primitive]),
        Expr::mul([Expr::integer(3), a.clone()]),
    )
}

fn reciprocal_quadratic(u: Expr, delta: Expr) -> Option<Expr> {
    match exact_sign(&delta)? {
        std::cmp::Ordering::Greater => {
            let r = root(delta);
            ratio(
                Expr::mul([Expr::integer(2), Expr::arctan(ratio(u, r.clone())?)]),
                r,
            )
        }
        std::cmp::Ordering::Less => {
            let r = root(neg(delta));
            let argument = ratio(
                Expr::add([u.clone(), neg(r.clone())]),
                Expr::add([u, r.clone()]),
            )?;
            ratio(Expr::log_abs(argument), r)
        }
        std::cmp::Ordering::Equal => ratio(Expr::integer(-2), u),
    }
}

fn binomial_primitives(
    variable: &Expr,
    a: &Expr,
    b: &Expr,
    order: i64,
    exponent: impl Fn(i64) -> Option<BigRational>,
) -> Option<Expr> {
    let terms = (0..=order).map(|j| {
        Some(Expr::mul([
            Expr::integer(binomial_coefficient(order, j)),
            integer_power(a, order - j),
            integer_power(b, j),
            power_primitive(variable, &exponent(j)?)?,
        ]))
    });
    terms.sum()
}

fn binomial_poles(t: &Expr, u: &Expr, a: &Expr, b: &Expr, j: i64, k: i64) -> Option<Expr> {
    // Principal parts at t = 0 and u = a + b t = 0; both are finite binomial series.
    let a_inverse = pow(a.clone(), -1);
    let minus_b_over_a = Expr::mul([neg(b.clone()), a_inverse.clone()]);
    let mut terms = Vec::new();
    for i in 0..j {
        terms.push(Expr::mul([
            Expr::integer(binomial_coefficient(k + i - 1, i)),
            pow(a.clone(), -k),
            integer_power(&minus_b_over_a, i),
            power_primitive(t, &BigRational::from_integer((i - j).into()))?,
        ]));
    }
    for i in 0..k {
        terms.push(Expr::mul([
            Expr::integer(binomial_coefficient(j + i - 1, i)),
            pow(minus_b_over_a.clone(), j),
            integer_power(&a_inverse, i),
            power_primitive(u, &BigRational::from_integer((i - k).into()))?,
            pow(b.clone(), -1),
        ]));
    }
    Some(Expr::add(terms))
}

fn integer_power(base: &Expr, exponent: i64) -> Expr {
    if exponent == 0 {
        Expr::integer(1)
    } else {
        pow(base.clone(), exponent)
    }
}

fn integer_exponent(expression: &Expr) -> Option<i64> {
    integer_exponent_of(expression.as_rational()?)
}

fn integer_exponent_of(value: &BigRational) -> Option<i64> {
    value.is_integer().then(|| value.numer().to_i64()).flatten()
}

fn ratio_exponent(m: i64, n: i64) -> Option<BigRational> {
    Some(BigRational::new(m.checked_add(1)?.into(), n.into()))
}

fn fractional(value: &BigRational) -> bool {
    !value.is_integer()
}
