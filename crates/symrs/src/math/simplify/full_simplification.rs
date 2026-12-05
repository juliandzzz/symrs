use std::collections::HashSet;

use num_traits::Signed;

use super::branch_aware_simplify::simplify_real_branches;
use super::complex_simplification::{complex_conjugate, complex_expand, complex_im, complex_re};
use super::log_simplification::logcombine;
use super::radical_simplification::{combine_fractional_powers, radsimp, sqrtdenest, square_root};
use super::rewrite_bottom_up;
use super::trig_identity::trigsimp;
use crate::math::remove_redundant_conditions;
use crate::transform::{TransformLimits, rational_cancellation_with_limits};
use crate::{Assumptions, Expr, ExprView};

const MAX_PASSES: usize = 3;
const MAX_NODES: usize = 2_048;
const MAX_CANCELLATIONS_PER_PASS: usize = 32;

/// Runs bounded, cost-guided rational, real, and complex simplification.
///
/// Source domain conditions are preserved. Logarithms are combined only where
/// their real-domain premises hold; this facade does not use formal log identities.
#[must_use]
pub fn simplify_full(expr: &Expr, assumptions: Option<&Assumptions>) -> Expr {
    if expr.node_count() > MAX_NODES {
        return expr.clone();
    }
    let empty = Assumptions::new();
    let assumptions = assumptions.unwrap_or(&empty);
    let mut best = expr.clone();
    let mut score = cost(expr);
    for _ in 0..MAX_PASSES {
        let previous = score;
        accept(&mut best, &mut score, |value| {
            combine_fractional_powers(value, Some(assumptions))
        });
        accept(&mut best, &mut score, cancel_rational_subexpressions);
        accept(&mut best, &mut score, |value| {
            simplify_real_branches(value, assumptions)
        });
        accept(&mut best, &mut score, trigsimp);
        accept(&mut best, &mut score, sqrtdenest);
        accept(&mut best, &mut score, radsimp);
        accept(&mut best, &mut score, |value| {
            logcombine(value, Some(assumptions))
        });
        accept(&mut best, &mut score, |value| {
            simplify_complex_subexpressions(value, assumptions)
        });
        if score == previous {
            break;
        }
    }
    let conditions = remove_redundant_conditions(best.domain_conditions());
    if conditions == best.domain_conditions() {
        best
    } else {
        best.without_conditions().with_conditions(conditions)
    }
}

fn accept(best: &mut Expr, score: &mut usize, stage: impl FnOnce(&Expr) -> Expr) {
    let candidate = stage(best).with_conditions(best.domain_conditions().iter().cloned());
    if candidate != *best && candidate.node_count() <= MAX_NODES {
        let next = cost(&candidate);
        if next < *score {
            *best = candidate;
            *score = next;
        }
    }
}

fn cancel_rational_subexpressions(expr: &Expr) -> Expr {
    let mut remaining = MAX_CANCELLATIONS_PER_PASS;
    rewrite_bottom_up(expr, |node| {
        if remaining == 0
            || !matches!(
                node.view(),
                ExprView::Add(_) | ExprView::Mul(_) | ExprView::Pow { .. }
            )
            || !value_nodes(node).any(|node| matches!(node.view(), ExprView::Pow { exponent, .. } if exponent.is_negative()))
        {
            return None;
        }
        remaining -= 1;
        let candidate = rational_cancellation_with_limits(node, TransformLimits::default()).ok()?;
        (cost(candidate.target()) < cost(node)).then(|| candidate.target().clone())
    })
}

fn simplify_complex_subexpressions(expr: &Expr, facts: &Assumptions) -> Expr {
    rewrite_bottom_up(expr, |node| {
        let candidate = match node.view() {
            ExprView::Function {
                function,
                args: [argument],
            } => match function.name() {
                "Re" | "re" => complex_re(argument, Some(facts)),
                "Im" | "im" => complex_im(argument, Some(facts)),
                "Conjugate" | "conjugate" => complex_conjugate(argument, Some(facts)),
                "Exp" | "exp" if value_nodes(argument).any(imaginary_unit) => {
                    complex_expand(node, Some(facts))
                }
                _ => return None,
            },
            ExprView::Pow { base, .. } if value_nodes(base).any(imaginary_unit) => {
                complex_expand(node, Some(facts))
            }
            _ => return None,
        };
        (candidate.node_count() <= MAX_NODES && cost(&candidate) < cost(node)).then_some(candidate)
    })
}

fn cost(expression: &Expr) -> usize {
    value_nodes(expression)
        .map(|node| {
            let head_cost = match node.view() {
                ExprView::Function {
                    function,
                    args: [arg],
                } => match function.name() {
                    "Sin" | "sin" | "Cos" | "cos" | "Tan" | "tan" | "Log" | "log" => 4,
                    "Abs" | "abs" | "Re" | "re" | "Im" | "im" | "Conjugate" | "conjugate" => 4,
                    "Exp" | "exp" if value_nodes(arg).any(imaginary_unit) => 16,
                    _ => 0,
                },
                ExprView::Pow { base, exponent }
                    if exponent.is_negative()
                        && value_nodes(base).any(|node| square_root(node).is_some()) =>
                {
                    12
                }
                ExprView::Pow { base, .. } if value_nodes(base).any(imaginary_unit) => 8,
                _ => 0,
            };
            let radical_cost = square_root(node).map_or(0, |(_, radicand)| {
                2 + 8 * usize::from(value_nodes(radicand).any(|node| square_root(node).is_some()))
            });
            1 + head_cost + radical_cost
        })
        .sum()
}

fn imaginary_unit(expr: &Expr) -> bool {
    matches!(expr.view(), ExprView::Function { function, args: [] } if function.name() == "I")
}

fn value_nodes(expression: &Expr) -> impl Iterator<Item = &Expr> {
    let mut visited = HashSet::new();
    let mut pending = vec![expression];
    std::iter::from_fn(move || {
        while let Some(node) = pending.pop() {
            if visited.insert(node) {
                pending.extend(node.children());
                return Some(node);
            }
        }
        None
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DomainCondition, ExactConstant, Predicate};

    #[test]
    fn rational_cancellation_and_complex_projection_compose_with_source_guards() {
        let x = Expr::symbol("x");
        let denominator = Expr::add([x.clone(), Expr::integer(-1)]);
        let numerator = Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(-1)]);
        let quotient = Expr::mul([numerator, Expr::pow(denominator, -1).unwrap()]);
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let z = Expr::add([quotient.clone(), Expr::mul([i, x.clone()])]);
        let source = Expr::apply("Re", [z]);
        let mut assumptions = Assumptions::new();
        assumptions
            .assume(
                Predicate::equal(x.clone(), Expr::apply("Re", [x.clone()])),
                true,
            )
            .unwrap();
        let result = simplify_full(&source, Some(&assumptions));
        let expected = Expr::add([x, Expr::integer(1)])
            .with_conditions(quotient.domain_conditions().iter().cloned());
        assert_eq!(result, expected);
    }

    #[test]
    fn euler_and_radical_forms_win_without_formal_domain_changes() {
        let x = Expr::symbol("x");
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let source = Expr::apply("exp", [Expr::mul([i, x.clone()])]);
        let mut assumptions = Assumptions::new();
        assumptions
            .assume(
                Predicate::equal(x.clone(), Expr::apply("Re", [x.clone()])),
                true,
            )
            .unwrap();
        assert_eq!(
            simplify_full(&source, Some(&assumptions)),
            complex_expand(&source, Some(&assumptions))
        );
        assert_ne!(simplify_full(&source, Some(&assumptions)), source);
        let root = |n| Expr::apply("sqrt", [Expr::integer(n)]);
        let reciprocal = Expr::pow(Expr::add([root(2), root(3)]), -1).unwrap();
        let guard = DomainCondition::predicate("example::restriction", [x]);
        let value = reciprocal.with_domain_condition(guard.clone());
        let simplified = simplify_full(&value, None);
        assert_eq!(
            simplified.without_conditions(),
            radsimp(&value).without_conditions()
        );
        assert_ne!(simplified, value);
        assert_eq!(simplified.domain_conditions(), &[guard]);
    }

    #[test]
    fn oversized_inputs_are_returned_without_expansion() {
        let expr = Expr::apply("Re", (0..MAX_NODES).map(Expr::integer));
        assert_eq!(simplify_full(&expr, None), expr);
    }
}
