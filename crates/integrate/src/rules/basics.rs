use num_traits::{One, Zero};
use symrs_core::{
    Expr, ExprView,
    pattern::{ExprHead, Pattern},
};

use super::shape::{capture, power, typed, unary, variable};
use crate::{CompiledRule, RuleInput, RulePlan, integ_rule};

pub(super) const RULES: &[CompiledRule] = &[
    integ_rule!("linearity", 950, |_| typed("sum", ExprHead::Add), linearity),
    integ_rule!("constant", 180, |_| capture("constant"), constant),
    integ_rule!(
        "power",
        200,
        |x| power(variable(x), Pattern::opt_pow_exp("n")),
        monomial
    ),
    integ_rule!(
        "constant-factor",
        100,
        |_| typed("product", ExprHead::Mul),
        pull_constant
    ),
];

fn linearity(input: &RuleInput<'_>) -> Option<RulePlan> {
    let ExprView::Add(terms) = input.expression().view() else {
        unreachable!("sum pattern")
    };
    Some(
        terms
            .iter()
            .fold(RulePlan::new(Expr::integer(0)), |p, term| {
                p.with_integral(Expr::integer(1), term.clone())
            }),
    )
}

fn constant(input: &RuleInput<'_>) -> Option<RulePlan> {
    let value = input.binding("constant");
    input
        .is_constant(value)
        .then(|| RulePlan::new(Expr::mul([value.clone(), input.x()])))
}

fn monomial(input: &RuleInput<'_>) -> Option<RulePlan> {
    let next = input.binding("n").as_rational()? + num_rational::BigRational::one();
    let x = input.x();
    if next.is_zero() {
        Some(RulePlan::new(unary("log_abs", x)))
    } else {
        let raised = Expr::pow_rational(x, next.clone()).ok()?;
        Some(RulePlan::new(Expr::mul([
            Expr::from_normalized_rational(next.recip()),
            raised,
        ])))
    }
}

fn pull_constant(input: &RuleInput<'_>) -> Option<RulePlan> {
    let ExprView::Mul(factors) = input.expression().view() else {
        unreachable!("product pattern")
    };
    let (constant, dependent): (Vec<_>, Vec<_>) = factors
        .iter()
        .cloned()
        .partition(|factor| input.is_constant(factor));
    if constant.is_empty() || dependent.is_empty() {
        return None;
    }
    Some(RulePlan::new(Expr::integer(0)).with_integral(Expr::mul(constant), Expr::mul(dependent)))
}
