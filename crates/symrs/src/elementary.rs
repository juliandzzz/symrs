use std::borrow::Borrow;

use symrs_core::{ExactConstant, Expr};

/// Constructs an unevaluated sine.
pub fn sin(argument: impl Borrow<Expr>) -> Expr {
    Expr::apply("sin", [argument.borrow().clone()])
}

/// Constructs an unevaluated cosine.
pub fn cos(argument: impl Borrow<Expr>) -> Expr {
    Expr::apply("cos", [argument.borrow().clone()])
}

/// Constructs an unevaluated tangent.
pub fn tan(argument: impl Borrow<Expr>) -> Expr {
    Expr::apply("tan", [argument.borrow().clone()])
}

/// Constructs an unevaluated exponential.
pub fn exp(argument: impl Borrow<Expr>) -> Expr {
    Expr::apply("exp", [argument.borrow().clone()])
}

/// Constructs an unevaluated natural logarithm (the `log` head).
pub fn ln(argument: impl Borrow<Expr>) -> Expr {
    Expr::apply("log", [argument.borrow().clone()])
}

/// Constructs an unevaluated square root.
///
/// Use [`Expr::pow_rational`] with exponent `1/2` for a checked real
/// rational power that folds exact roots at construction time.
pub fn sqrt(argument: impl Borrow<Expr>) -> Expr {
    Expr::apply("sqrt", [argument.borrow().clone()])
}

/// Constructs an unevaluated absolute value.
pub fn abs(argument: impl Borrow<Expr>) -> Expr {
    Expr::apply("abs", [argument.borrow().clone()])
}

/// Returns the exact circle constant π, not a symbol named `pi`.
#[must_use]
pub fn pi() -> Expr {
    Expr::exact_constant(ExactConstant::Pi)
}
