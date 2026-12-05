use std::collections::HashMap;

use crate::{Expr, ExprView};

pub mod bounded_rewrite;
pub mod branch_aware_simplify;
pub mod complex_simplification;
pub mod full_simplification;
pub mod goal_simplification;
pub mod guarded_cancellation;
pub mod inverse_hyperbolic;
pub mod log_simplification;
mod power_normalization;
pub mod radical_simplification;
pub mod sympy_simplify;
pub mod trig_identity;

fn rewrite_bottom_up(expression: &Expr, mut rewrite: impl FnMut(&Expr) -> Option<Expr>) -> Expr {
    let mut rewritten = HashMap::<&Expr, Expr>::new();
    let mut pending = vec![(expression, false)];
    while let Some((source, children_ready)) = pending.pop() {
        if rewritten.contains_key(source) {
            continue;
        }
        if !children_ready {
            pending.push((source, true));
            pending.extend(source.children().iter().map(|child| (child, false)));
            continue;
        }

        let child = |original: &Expr| rewritten[original].clone();
        let rebuilt = if source
            .children()
            .iter()
            .any(|original| original != &rewritten[original])
        {
            match source.view() {
                ExprView::Add(terms) => Expr::add(terms.iter().map(child)),
                ExprView::Mul(factors) => Expr::mul(factors.iter().map(child)),
                ExprView::Pow { base, exponent } => {
                    let Ok(power) = Expr::pow(child(base), exponent.clone()) else {
                        // A semantically zero denominator can become literal zero during rewriting.
                        rewritten.insert(source, source.clone());
                        continue;
                    };
                    power
                }
                ExprView::RationalPow { base, exponent } => {
                    let Ok(power) = Expr::pow_rational(child(base), exponent.clone()) else {
                        // A previously symbolic real power can become explicitly undefined.
                        rewritten.insert(source, source.clone());
                        continue;
                    };
                    power
                }
                ExprView::Function { function, args } => {
                    Expr::apply(function.name(), args.iter().map(child))
                }
                ExprView::Rational(_) | ExprView::Symbol(_) => {
                    unreachable!("leaf has no changed children")
                }
            }
            .with_conditions(source.domain_conditions().iter().cloned())
        } else {
            source.clone()
        };
        let replacement = rewrite(&rebuilt)
            .map(|value| value.with_conditions(rebuilt.domain_conditions().iter().cloned()))
            .unwrap_or(rebuilt);
        rewritten.insert(source, replacement);
    }
    rewritten.remove(expression).expect("source was traversed")
}
