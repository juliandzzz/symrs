use crate::RuleInput;
use symrs_core::{
    Expr, Symbol,
    pattern::{ExprHead, Pattern},
};

pub(super) fn capture(name: &str) -> Pattern {
    Pattern::Capture {
        name: name.into(),
        pattern: Box::new(Pattern::Blank { head: None }),
    }
}

pub(super) fn typed(name: &str, head: ExprHead) -> Pattern {
    Pattern::Capture {
        name: name.into(),
        pattern: Box::new(Pattern::Blank { head: Some(head) }),
    }
}

pub(super) fn variable(symbol: &Symbol) -> Pattern {
    Pattern::Literal(Expr::symbol(symbol.name()))
}
pub(super) fn literal(value: i64) -> Pattern {
    Pattern::Literal(Expr::integer(value))
}
pub(super) fn add(args: impl IntoIterator<Item = Pattern>) -> Pattern {
    Pattern::Node {
        head: ExprHead::Add,
        args: args.into_iter().collect(),
    }
}
pub(super) fn mul(args: impl IntoIterator<Item = Pattern>) -> Pattern {
    Pattern::Node {
        head: ExprHead::Mul,
        args: args.into_iter().collect(),
    }
}
pub(super) fn power(base: Pattern, exp: Pattern) -> Pattern {
    Pattern::Node {
        head: ExprHead::Power,
        args: vec![base, exp],
    }
}
pub(super) fn call(name: &str, arg: Pattern) -> Pattern {
    Pattern::Node {
        head: ExprHead::Function(name.into()),
        args: vec![arg],
    }
}

pub(super) fn affine(symbol: &Symbol) -> Pattern {
    affine_named(symbol, "a", "b")
}

pub(super) fn affine_named(symbol: &Symbol, offset: &str, slope: &str) -> Pattern {
    add([
        mul([variable(symbol), Pattern::opt_mul_factor(slope)]),
        Pattern::opt_add_term(offset),
    ])
}

pub(super) fn linear_parts<'a>(input: &'a RuleInput<'_>) -> Option<(&'a Expr, &'a Expr)> {
    linear_parts_named(input, "a", "b")
}

pub(super) fn linear_parts_named<'a>(
    input: &'a RuleInput<'_>,
    offset: &str,
    slope: &str,
) -> Option<(&'a Expr, &'a Expr)> {
    let a = input.binding(offset);
    let b = input.binding(slope);
    (b != &Expr::integer(0) && input.is_constant(a) && input.is_constant(b)).then_some((a, b))
}

pub(super) fn ratio(numerator: Expr, denominator: Expr) -> Option<Expr> {
    let numerator = numerator.without_conditions();
    if numerator.is_zero() {
        return Some(Expr::integer(0));
    }
    Some(Expr::mul([numerator, Expr::pow(denominator, -1).ok()?]).without_conditions())
}

pub(super) fn pow(base: Expr, n: i64) -> Expr {
    Expr::pow(base, n).expect("valid power")
}
pub(super) fn root(base: Expr) -> Expr {
    Expr::pow_rational(base, num_rational::BigRational::new(1.into(), 2.into())).expect("real root")
}
pub(super) fn q(n: i64, d: i64) -> Expr {
    Expr::rational(n, d).expect("nonzero constant denominator")
}
pub(super) fn neg(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}
pub(super) fn unary(name: &str, argument: Expr) -> Expr {
    Expr::apply(name, [argument])
}
