use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs::math::{
    Assumptions, Predicate, PredicateDecision, RationalFunction, RationalIntegrationLimits,
    integrate_rational,
};
use symrs_core::{Expr, ExprView, Symbol, pattern::Pattern};

use super::scalar::{
    exact_power, exact_sign, expression_is_zero, monomial_exponent, power_primitive,
};
use super::shape::{add, capture, literal, mul, neg, pow, power, ratio, root, unary, variable};
use crate::{CompiledRule, RuleInput, RulePlan, integ_rule};

pub(super) const RULES: &[CompiledRule] = &[
    integ_rule!("quadratic-power", 570, quadratic_pattern, quadratic_power),
    integ_rule!(
        "quadratic-cubic-numerator-division",
        583,
        quadratic_pattern,
        |input| { quadratic_numerator_division(input, 3) }
    ),
    integ_rule!(
        "quadratic-quartic-numerator-division",
        582,
        quadratic_pattern,
        |input| { quadratic_numerator_division(input, 4) }
    ),
    integ_rule!(
        "quadratic-high-monomial-division",
        581,
        quadratic_pattern,
        quadratic_high_monomial
    ),
    integ_rule!(
        "rational-delegation",
        0,
        |_| capture("rational"),
        rational_delegation
    ),
];

const MAX_QUADRATIC_POWER: i64 = 16;

fn quadratic_pattern(symbol: &Symbol) -> Pattern {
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
        Pattern::opt_mul_factor("numerator"),
    ])
}

fn quadratic_power(input: &RuleInput<'_>) -> Option<RulePlan> {
    let p = input.binding("p").as_rational()?;
    let magnitude = p.numer().abs().to_i64()?;
    if !((p.denom().is_one() && p.is_negative() && magnitude <= MAX_QUADRATIC_POWER)
        || (p.denom() == &2.into() && magnitude <= 2 * MAX_QUADRATIC_POWER + 1))
    {
        return None;
    }

    let c = input.binding("leading");
    if expression_is_zero(c) || !input.is_constant(c) {
        return None;
    }
    let [a, b] = coefficients(input, input.binding("lower"))?;
    let [n0, n1, n2] = coefficients(input, input.binding("numerator"))?;
    let quadratic = input.binding("quadratic");
    let twice_c = Expr::mul([Expr::integer(2), c.clone()]);
    let next = p + BigRational::one();

    if !expression_is_zero(&n1) || !expression_is_zero(&n2) {
        // Split N = alpha Q + beta Q' + gamma before reducing powers of Q.
        let alpha = ratio(n2, c.clone())?;
        let beta = ratio(
            Expr::add([n1, neg(Expr::mul([alpha.clone(), b.clone()]))]),
            twice_c,
        )?;
        let gamma = Expr::add([
            n0,
            neg(Expr::mul([alpha.clone(), a])),
            neg(Expr::mul([beta.clone(), b])),
        ]);
        return Some(
            RulePlan::new(Expr::mul([beta, power_primitive(quadratic, p)?]))
                .with_integral(alpha, exact_power(quadratic, &next)?)
                .with_integral(gamma, exact_power(quadratic, p)?),
        );
    }
    if !n0.as_rational().is_some_and(One::is_one) {
        return Some(RulePlan::new(Expr::integer(0)).with_integral(n0, exact_power(quadratic, p)?));
    }

    let t = Expr::add([input.x(), ratio(b.clone(), twice_c)?]);
    let d = Expr::add([
        a.clone(),
        neg(ratio(
            pow(b.clone(), 2),
            Expr::mul([Expr::integer(4), c.clone()]),
        )?),
    ]);
    let d_sign = exact_sign(&d);
    let inverse_root = p.numer() == &(-1).into() && p.denom() == &2.into();
    if d_sign == Some(Ordering::Equal) {
        if !p.denom().is_one() && exact_sign(c) == Some(Ordering::Less) {
            return None;
        }
        let value = if inverse_root {
            Expr::mul([t.clone(), exact_power(quadratic, p)?, Expr::log_abs(t)])
        } else {
            ratio(
                Expr::mul([t, exact_power(quadratic, p)?]),
                scaled_exponent(p, 2, 1),
            )?
        };
        return Some(RulePlan::new(value));
    }
    if next.is_zero() {
        let delta = Expr::add([
            Expr::mul([Expr::integer(4), a, c.clone()]),
            neg(pow(b.clone(), 2)),
        ]);
        let u = Expr::add([Expr::mul([Expr::integer(2), c.clone(), input.x()]), b]);
        return Some(RulePlan::new(reciprocal_quadratic(u, delta)?));
    }
    if inverse_root {
        return Some(RulePlan::new(inverse_quadratic_root(
            quadratic, t, c, d, d_sign,
        )?));
    }
    if p.is_positive() {
        // (t Q^p)' = (2p + 1) Q^p - 2p d Q^(p-1).
        let divisor = scaled_exponent(p, 2, 1);
        let value = ratio(Expr::mul([t, exact_power(quadratic, p)?]), divisor.clone())?;
        let weight = ratio(Expr::mul([scaled_exponent(p, 2, 0), d]), divisor)?;
        return Some(
            RulePlan::new(value)
                .with_integral(weight, exact_power(quadratic, &(p - BigRational::one()))?),
        );
    }

    d_sign?;
    let divisor = Expr::mul([scaled_exponent(&next, 2, 0), d]);
    let raised = exact_power(quadratic, &next)?;
    let value = ratio(neg(Expr::mul([t, raised.clone()])), divisor.clone())?;
    let weight = ratio(scaled_exponent(&next, 2, 1), divisor)?;
    Some(RulePlan::new(value).with_integral(weight, raised))
}

fn reciprocal_quadratic(u: Expr, delta: Expr) -> Option<Expr> {
    match exact_sign(&delta)? {
        Ordering::Greater => {
            let r = root(delta);
            ratio(
                Expr::mul([Expr::integer(2), Expr::arctan(ratio(u, r.clone())?)]),
                r,
            )
        }
        Ordering::Less => {
            let r = root(neg(delta));
            let argument = ratio(
                Expr::add([u.clone(), neg(r.clone())]),
                Expr::add([u, r.clone()]),
            )?;
            ratio(Expr::log_abs(argument), r)
        }
        Ordering::Equal => ratio(Expr::integer(-2), u),
    }
}

fn inverse_quadratic_root(
    quadratic: &Expr,
    t: Expr,
    c: &Expr,
    d: Expr,
    d_sign: Option<Ordering>,
) -> Option<Expr> {
    let c_sign = exact_sign(c).or_else(|| generic_square_sign(c))?;
    let d_sign = d_sign.or_else(|| generic_square_sign(&d)).or_else(|| {
        // An open interior interval forces d > 0 if the vertex is nonnegative.
        (c_sign == Ordering::Less
            && Assumptions::new().decide(&Predicate::nonnegative(d.clone()))
                == PredicateDecision::True)
            .then_some(Ordering::Greater)
    })?;
    match (c_sign, d_sign) {
        (Ordering::Less, Ordering::Greater) => {
            let scale = root(neg(c.clone()));
            let argument = ratio(Expr::mul([scale.clone(), t]), root(d))?;
            ratio(unary("ArcSin", argument), scale)
        }
        (Ordering::Greater, Ordering::Greater) => {
            let scale = root(c.clone());
            let argument = ratio(Expr::mul([scale.clone(), t]), root(d))?;
            ratio(unary("ArcSinh", argument), scale)
        }
        (Ordering::Greater, Ordering::Less) => {
            // The log form handles both exterior components, unlike ArcCosh(t/r).
            let scale = root(c.clone());
            let argument = Expr::add([Expr::mul([scale.clone(), t]), root(quadratic.clone())]);
            ratio(Expr::log_abs(argument), scale)
        }
        _ => None,
    }
}

fn generic_square_sign(expression: &Expr) -> Option<Ordering> {
    // Symbolic squared scales are nonzero generically; an explicit zero scale
    // has already been dispatched to the repeated-root case.
    fn is_even_power(value: &Expr) -> bool {
        match value.view() {
            ExprView::Pow { base, exponent } => {
                (!exponent.is_zero() && (exponent % 2u8).is_zero()) || is_even_power(base)
            }
            _ => false,
        }
    }
    if is_even_power(expression) {
        Some(Ordering::Greater)
    } else if let ExprView::Mul([coefficient, squared]) = expression.view()
        && is_even_power(squared)
    {
        coefficient
            .as_rational()
            .map(|value| value.cmp(&BigRational::zero()))
    } else {
        None
    }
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

fn quadratic_numerator_division(input: &RuleInput<'_>, degree: usize) -> Option<RulePlan> {
    let p = input.binding("p").as_rational()?.clone();
    if !admissible_quadratic_division(&p) {
        return None;
    }
    let [a, b, c] = coefficients::<3>(input, input.binding("quadratic"))?;
    if expression_is_zero(&c) || !input.is_constant(&a) || !input.is_constant(&b) {
        return None;
    }
    let numerator = coefficients::<7>(input, input.binding("numerator"))?;
    let actual = (0..7)
        .rev()
        .find(|&index| !expression_is_zero(&numerator[index]))?;
    if actual != degree {
        return None;
    }
    quadratic_division_plan(input, &p, &a, &b, &c, numerator, degree)
}

fn quadratic_high_monomial(input: &RuleInput<'_>) -> Option<RulePlan> {
    let degree = monomial_exponent(input.binding("numerator"), input.variable())?;
    if !(3..=6).contains(&degree) {
        return None;
    }
    let p = input.binding("p").as_rational()?.clone();
    if !admissible_quadratic_division(&p) {
        return None;
    }
    let [a, b, c] = coefficients::<3>(input, input.binding("quadratic"))?;
    if expression_is_zero(&c) || !input.is_constant(&a) || !input.is_constant(&b) {
        return None;
    }
    let mut numerator = std::array::from_fn(|_| Expr::integer(0));
    numerator[usize::try_from(degree).ok()?] = Expr::integer(1);
    quadratic_division_plan(
        input,
        &p,
        &a,
        &b,
        &c,
        numerator,
        usize::try_from(degree).ok()?,
    )
}

fn quadratic_division_plan(
    input: &RuleInput<'_>,
    p: &BigRational,
    a: &Expr,
    b: &Expr,
    c: &Expr,
    mut remaining: [Expr; 7],
    degree: usize,
) -> Option<RulePlan> {
    let mut quotient = vec![Expr::integer(0); degree.checked_sub(1)?];
    for index in (2..=degree).rev() {
        let coefficient = ratio(remaining[index].clone(), c.clone())?;
        quotient[index - 2] = coefficient.clone();
        remaining[index] = Expr::integer(0);
        remaining[index - 1] -= Expr::mul([coefficient.clone(), b.clone()]);
        remaining[index - 2] -= Expr::mul([coefficient, a.clone()]);
    }
    let x = input.x();
    let mut quotient_terms = Vec::new();
    for (index, coefficient) in quotient.iter().enumerate() {
        if expression_is_zero(coefficient) {
            continue;
        }
        quotient_terms.push(Expr::mul([
            coefficient.clone(),
            integer_power(&x, i64::try_from(index).ok()?),
        ]));
    }
    let quotient_expression = Expr::add(quotient_terms);
    let remainder_expression =
        Expr::add([remaining[0].clone(), Expr::mul([remaining[1].clone(), x])]);
    let quadratic = input.binding("quadratic");
    let raised = exact_power(quadratic, &(p + BigRational::one()))?;
    let direct = exact_power(quadratic, p)?;
    Some(
        RulePlan::new(Expr::integer(0))
            .with_integral(Expr::integer(1), Expr::mul([quotient_expression, raised]))
            .with_integral(Expr::integer(1), Expr::mul([remainder_expression, direct])),
    )
}

fn admissible_quadratic_division(value: &BigRational) -> bool {
    admissible_quadratic_power(value)
        && ((value + BigRational::one()).is_zero()
            || admissible_quadratic_power(&(value + BigRational::one())))
        && (value + BigRational::one()).is_zero()
        || admissible_quadratic_power(&(value + BigRational::one()))
}

fn admissible_quadratic_power(value: &BigRational) -> bool {
    if value.is_zero() {
        return false;
    }
    let Some(magnitude) = value.numer().abs().to_i64() else {
        return false;
    };
    (value.denom().is_one() && value.is_negative() && magnitude <= MAX_QUADRATIC_POWER)
        || (value.denom() == &2.into() && magnitude <= 2 * MAX_QUADRATIC_POWER + 1)
}

fn scaled_exponent(exponent: &BigRational, scale: i64, offset: i64) -> Expr {
    Expr::from_normalized_rational(
        exponent * BigRational::from_integer(scale.into())
            + BigRational::from_integer(offset.into()),
    )
}

fn integer_power(base: &Expr, exponent: i64) -> Expr {
    if exponent == 0 {
        Expr::integer(1)
    } else {
        pow(base.clone(), exponent)
    }
}

fn rational_delegation(input: &RuleInput<'_>) -> Option<RulePlan> {
    let limits = RationalIntegrationLimits::default();
    let mut remaining = 4096;
    rational_bounds(
        input.expression(),
        input.variable(),
        limits,
        &mut remaining,
        0,
    )?;
    let function = RationalFunction::from_expr_algebraic(input.expression()).ok()?;
    let integral = integrate_rational(&function, input.variable()).ok()?;
    Some(RulePlan::new(integral.to_expr().ok()?))
}

struct RationalBounds {
    numerator: usize,
    denominator: usize,
    bits: u64,
}

fn rational_bounds(
    expression: &Expr,
    variable: &Symbol,
    limits: RationalIntegrationLimits,
    remaining: &mut usize,
    depth: usize,
) -> Option<RationalBounds> {
    // Bound conversion before it expands symbolic powers; the backend checks only converted inputs.
    if depth > 64 {
        return None;
    }
    *remaining = remaining.checked_sub(1)?;
    let result = match expression.view() {
        ExprView::Rational(r) => RationalBounds {
            numerator: 0,
            denominator: 0,
            bits: r.numer().bits().max(r.denom().bits()),
        },
        ExprView::Symbol(symbol) if symbol == variable => RationalBounds {
            numerator: 1,
            denominator: 0,
            bits: 1,
        },
        ExprView::Add(terms) | ExprView::Mul(terms) => {
            let addition = matches!(expression.view(), ExprView::Add(_));
            let mut bounds = RationalBounds {
                numerator: 0,
                denominator: 0,
                bits: 0,
            };
            for term in terms {
                let next = rational_bounds(term, variable, limits, remaining, depth + 1)?;
                bounds.numerator = if addition {
                    (bounds.numerator + next.denominator).max(next.numerator + bounds.denominator)
                } else {
                    bounds.numerator + next.numerator
                };
                bounds.denominator += next.denominator;
                bounds.bits += next.bits + u64::from(addition);
            }
            bounds
        }
        ExprView::Pow { base, exponent } => {
            let power = exponent.abs().to_usize()?;
            let mut bounds = rational_bounds(base, variable, limits, remaining, depth + 1)?;
            bounds.numerator = bounds.numerator.checked_mul(power)?;
            bounds.denominator = bounds.denominator.checked_mul(power)?;
            bounds.bits = bounds.bits.checked_mul(u64::try_from(power).ok()?)?;
            if exponent.is_negative() {
                std::mem::swap(&mut bounds.numerator, &mut bounds.denominator);
            }
            bounds
        }
        _ => return None,
    };
    (result.numerator.max(result.denominator) <= limits.max_degree
        && result.bits <= limits.max_coefficient_bits)
        .then_some(result)
}

#[cfg(test)]
mod tests {
    use super::super::shape::q;
    use super::*;
    use crate::{IntegrateOptions, IntegrateOutcome, IntegrateResult, VerificationMode, integrate};

    fn verified(integrand: &Expr, rule: &str) -> IntegrateResult {
        let options = IntegrateOptions::default()
            .with_trace(true)
            .with_verification(VerificationMode::Both);
        let result = integrate(integrand, &Symbol::new("x"), &options).unwrap();
        assert!(
            matches!(result.outcome(), IntegrateOutcome::Solved(_)),
            "{integrand}: {result:?}"
        );
        assert!(
            result.verification().unwrap().is_verified(),
            "{integrand}: {result:?}"
        );
        assert_eq!(
            result.trace().unwrap().steps().next().unwrap().rule_id(),
            rule
        );
        result
    }

    #[test]
    fn quadratic_power_reduction_splits_numerator_and_recurs_on_denominator() {
        let x = Expr::symbol("x");
        let x2 = pow(x.clone(), 2);
        let quadratic = Expr::add([Expr::integer(3), x.clone(), x2.clone()]);
        let numerator = Expr::add([Expr::symbol("a"), x, x2]);
        let integrand = Expr::mul([numerator, pow(quadratic, -3)]);
        let result = verified(&integrand, "quadratic-power");
        assert!(
            result
                .trace()
                .unwrap()
                .steps()
                .any(|step| step.depth() >= 2)
        );
    }

    #[test]
    fn radical_branches_use_exact_signs_and_cover_both_exterior_components() {
        let a2 = pow(Expr::symbol("a"), 2);
        let x2 = pow(Expr::symbol("x"), 2);
        let inverse_half = q(-1, 2);
        let p = inverse_half.as_rational().unwrap();
        for quadratic in [
            Expr::add([a2.clone(), neg(x2.clone())]),
            Expr::add([a2.clone(), x2.clone()]),
            Expr::add([x2.clone(), neg(a2.clone())]),
            Expr::add([Expr::integer(1), a2.clone(), x2.clone()]),
            Expr::add([Expr::integer(-2), x2.clone()]),
            Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(-2), Expr::symbol("x")]),
                x2.clone(),
            ]),
        ] {
            verified(&exact_power(&quadratic, p).unwrap(), "quadratic-power");
            verified(&exact_power(&quadratic, &-p).unwrap(), "quadratic-power");
        }
        verified(&exact_power(&x2, p).unwrap(), "quadratic-power");
        let ambiguous = exact_power(&Expr::add([Expr::symbol("a"), x2]), p).unwrap();
        let result =
            integrate(&ambiguous, &Symbol::new("x"), &IntegrateOptions::default()).unwrap();
        assert_eq!(result.outcome(), &IntegrateOutcome::Unsolved);
    }

    #[test]
    fn binomial_poles_handle_symbolic_coefficients_and_negative_cubic_scale() {
        let x = Expr::symbol("x");
        let affine = Expr::add([Expr::symbol("a"), Expr::mul([Expr::symbol("b"), x.clone()])]);
        verified(
            &Expr::mul([pow(x.clone(), -2), pow(affine, -3)]),
            "binomial-negative-integer-poles",
        );
        let cubic = Expr::add([Expr::integer(-2), pow(x.clone(), 3)]);
        verified(&pow(cubic.clone(), -1), "binomial-cubic-reciprocal");
        verified(&Expr::mul([x, pow(cubic, -1)]), "binomial-cubic-reciprocal");
    }

    #[test]
    fn radical_over_inverse_monomial_uses_sign_specific_descriptors() {
        let x = Expr::symbol("x");
        for offset in [-1, 1] {
            let u = Expr::add([Expr::integer(offset), pow(x.clone(), 2)]);
            for numerator in [-1, 1] {
                let p = q(numerator, 2);
                let integrand = Expr::mul([
                    pow(x.clone(), -1),
                    exact_power(&u, p.as_rational().unwrap()).unwrap(),
                ]);
                let rule = match (offset, numerator) {
                    (1, 1) => "quadratic-radical-inverse-log",
                    (1, -1) => "quadratic-inverse-radical-log",
                    (-1, 1) => "quadratic-radical-inverse-log",
                    (-1, -1) => "quadratic-inverse-radical-arcsin",
                    _ => unreachable!("fixed loop"),
                };
                verified(&integrand, rule);
            }
        }
    }

    #[test]
    fn rational_conversion_checks_expansion_before_using_native_backend() {
        let x = Expr::symbol("x");
        let cubic = Expr::add([pow(x.clone(), 3), neg(x.clone())]);
        verified(&pow(cubic, -1), "rational-delegation");
        let huge = pow(
            Expr::add([Expr::integer(1), x.clone(), pow(x, 2)]),
            1_000_000_000,
        );
        assert!(
            rational_bounds(
                &huge,
                &Symbol::new("x"),
                RationalIntegrationLimits::default(),
                &mut 4096,
                0
            )
            .is_none()
        );
    }
}
