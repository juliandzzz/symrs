//! Branch-sensitive bottom-up simplification. Rebuilding retains all source guards.

use num_traits::One;

use super::{Assumptions, Predicate};
use crate::math::PredicateDecision;
use crate::rewrite::rewrite_bottom_up;
use crate::{Expr, ExprView, RewriteRule};

/// Refine on the principal branch. A failed rebuild leaves the input intact.
#[must_use]
pub fn refine(expression: &Expr, assumptions: &Assumptions) -> Expr {
    rewrite_bottom_up(expression, assumptions).unwrap_or_else(|_| expression.clone())
}

impl Assumptions {
    /// Apply only identities justified by this scope.
    #[must_use]
    pub fn refine(&self, expression: &Expr) -> Expr {
        refine(expression, self)
    }
}

impl RewriteRule for Assumptions {
    fn apply(&self, expr: &Expr) -> Option<Expr> {
        symrs_core::check_cancelled().ok()?;
        match expr.view() {
            ExprView::RationalPow { base, exponent }
                if exponent.numer().is_one() && exponent.denom() == &2.into() =>
            {
                self.sqrt_square(base)
            }
            ExprView::Function { function, args } => {
                match (function.name(), args) {
                    ("sqrt" | "Sqrt", [x]) => self.sqrt_square(x),
                    ("abs" | "Abs", [x]) => self.absolute(x),
                    ("log" | "Log" | "ln", [argument]) => {
                        let ExprView::Function {
                            function,
                            args: [x],
                        } = argument.view()
                        else {
                            return None;
                        };
                        (matches!(function.name(), "exp" | "Exp")
                            && self.proved(Predicate::Real(x.clone())))
                        .then(|| x.clone())
                    }
                    ("sin" | "Sin" | "cos" | "Cos", [x]) => {
                        let k = pi_coefficient(x)?;
                        if !self.proved(Predicate::Integer(k.clone())) {
                            return None;
                        }
                        if matches!(function.name(), "sin" | "Sin") {
                            return Some(Expr::integer(0));
                        }
                        Some(self.parity_sign(&k).unwrap_or_else(|| {
                            Expr::apply("principal_power", [Expr::integer(-1), k])
                        }))
                    }
                    ("principal_power" | "real_power" | "Power" | "pow", [base, exponent])
                        if base == &Expr::integer(-1) =>
                    {
                        self.parity_sign(exponent)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

impl Assumptions {
    fn proved(&self, query: Predicate) -> bool {
        self.decide(&query) == PredicateDecision::True
    }

    fn sqrt_square(&self, radicand: &Expr) -> Option<Expr> {
        let ExprView::Pow { base, exponent } = radicand.view() else {
            return None;
        };
        if exponent != &2.into() || !self.proved(Predicate::Real(base.clone())) {
            return None;
        }
        Some(self.absolute(base).unwrap_or_else(|| crate::abs(base)))
    }

    fn absolute(&self, x: &Expr) -> Option<Expr> {
        if !self.proved(Predicate::Real(x.clone())) {
            return None;
        }
        if self.proved(Predicate::NonNegative(x.clone())) {
            return Some(x.clone());
        }
        self.proved(Predicate::NonPositive(x.clone())).then(|| -x)
    }

    fn parity_sign(&self, k: &Expr) -> Option<Expr> {
        if self.proved(Predicate::Even(k.clone())) {
            return Some(Expr::integer(1));
        }
        self.proved(Predicate::Odd(k.clone()))
            .then(|| Expr::integer(-1))
    }
}

fn pi_coefficient(argument: &Expr) -> Option<Expr> {
    let pi = crate::pi();
    if argument == &pi {
        return Some(Expr::integer(1));
    }
    let ExprView::Mul(factors) = argument.view() else {
        return None;
    };
    let index = factors.iter().position(|f| f == &pi)?;
    Some(Expr::mul(
        factors[..index]
            .iter()
            .chain(&factors[index + 1..])
            .cloned(),
    ))
}
