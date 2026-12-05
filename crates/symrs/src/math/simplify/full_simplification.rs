use std::collections::HashSet;

use num_traits::Signed;

use super::branch_aware_simplify::simplify_real_branches;
use super::complex_simplification::{complex_conjugate, complex_expand, complex_im, complex_re};
use super::log_simplification::{logcombine, simplify_reciprocal_logs};
use super::power_normalization::normalize_radicands;
use super::radical_simplification::{combine_fractional_powers, radsimp, sqrtdenest, square_root};
use super::trig_identity::trigsimp;
use super::{rational_combine_atoms, rewrite_bottom_up};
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
    let _span =
        tracing::debug_span!(target: "symrs::simplify", "simplify_full", nodes = expr.node_count())
            .entered();
    if expr.node_count() > MAX_NODES {
        tracing::debug!(target: "symrs::simplify", skipped = "max_nodes", nodes = expr.node_count());
        return expr.clone();
    }
    let empty = Assumptions::new();
    let assumptions = assumptions.unwrap_or(&empty);
    let mut best = expr.clone();
    let mut score = cost(expr);
    for pass in 0..MAX_PASSES {
        let previous = score;
        accept(
            "combine_fractional_powers",
            &mut best,
            &mut score,
            |value| combine_fractional_powers(value, Some(assumptions)),
        );
        accept("normalize_radicands", &mut best, &mut score, |value| {
            let normalized = normalize_radicands(value, assumptions);
            if normalized == *value {
                return normalized;
            }
            let combined = combine_fractional_powers(&normalized, Some(assumptions));
            cancel_rational_subexpressions(&combined)
        });
        accept(
            "cancel_rational",
            &mut best,
            &mut score,
            cancel_rational_subexpressions,
        );
        accept("simplify_real_branches", &mut best, &mut score, |value| {
            simplify_real_branches(value, assumptions)
        });
        accept("trigsimp", &mut best, &mut score, trigsimp);
        accept("sqrtdenest", &mut best, &mut score, sqrtdenest);
        accept("radsimp", &mut best, &mut score, radsimp);
        accept("simplify_reciprocal_logs", &mut best, &mut score, |value| {
            simplify_reciprocal_logs(value, assumptions)
        });
        accept("logcombine", &mut best, &mut score, |value| {
            logcombine(value, Some(assumptions))
        });
        accept("simplify_complex", &mut best, &mut score, |value| {
            simplify_complex_subexpressions(value, assumptions)
        });
        if score == previous {
            tracing::debug!(target: "symrs::simplify", pass, final_cost = score, final_nodes = best.node_count(), "converged");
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

fn accept(stage_name: &str, best: &mut Expr, score: &mut usize, stage: impl FnOnce(&Expr) -> Expr) {
    let candidate = stage(best).with_conditions(best.domain_conditions().iter().cloned());
    if candidate != *best && candidate.node_count() <= MAX_NODES {
        let next = cost(&candidate);
        let accepted = next < *score;
        tracing::debug!(
            target: "symrs::simplify",
            stage = stage_name,
            accepted,
            before_cost = *score,
            after_cost = next,
            after_nodes = candidate.node_count()
        );
        if accepted {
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
        if let Ok(candidate) = rational_cancellation_with_limits(node, TransformLimits::default())
            && cost(candidate.target()) < cost(node)
        {
            return Some(candidate.target().clone());
        }
        let combined = rational_combine_atoms(node)?;
        (cost(&combined) < cost(node)).then_some(combined)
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
                    "Sin" | "sin" | "Cos" | "cos" | "Tan" | "tan" => 4,
                    "Log" | "log" => {
                        let reciprocal_penalty = matches!(
                            arg.view(),
                            ExprView::Pow { exponent, .. } if exponent.is_negative()
                        ) || matches!(
                            arg.view(),
                            ExprView::RationalPow { exponent, .. } if exponent.is_negative()
                        );
                        4 + 4 * usize::from(reciprocal_penalty)
                    }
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

    #[test]
    fn simplifies_radical_differences_and_positive_factors_to_zero() {
        let d = Expr::symbol("D");
        let k = Expr::symbol("K");
        let lam = Expr::symbol("lam");
        let alpha = Expr::symbol("alpha");
        let s = Expr::symbol("s");
        let y = Expr::symbol("y");
        let mut facts = Assumptions::new();
        for sym in [&d, &k, &lam, &alpha, &s, &y] {
            facts
                .assume(Predicate::positive(sym.clone()), true)
                .unwrap();
        }
        let half = num_rational::BigRational::new(1.into(), 2.into());
        let sqrt_of = |e: Expr| Expr::pow_rational(e, half.clone()).unwrap();

        // sqrt(D / (6*K)) - sqrt((1/6)*D/K) == 0
        let lhs1 = sqrt_of(Expr::mul([
            d.clone(),
            Expr::pow(Expr::mul([Expr::integer(6), k.clone()]), -1).unwrap(),
        ]));
        let rhs1 = sqrt_of(Expr::mul([
            Expr::rational(1, 6).unwrap(),
            d.clone(),
            Expr::pow(k.clone(), -1).unwrap(),
        ]));
        let diff1 = Expr::add([lhs1, Expr::mul([Expr::integer(-1), rhs1])]);
        assert_eq!(
            simplify_full(&diff1, Some(&facts)).without_conditions(),
            Expr::integer(0)
        );

        // sqrt(D^2*lam^2 + alpha^2*s^2) - D*lam*sqrt(1 + alpha^2*s^2/(D^2*lam^2)) == 0
        let d2 = Expr::pow(d.clone(), 2).unwrap();
        let lam2 = Expr::pow(lam.clone(), 2).unwrap();
        let a2 = Expr::pow(alpha.clone(), 2).unwrap();
        let s2 = Expr::pow(s.clone(), 2).unwrap();
        let lhs2 = sqrt_of(Expr::add([
            Expr::mul([d2.clone(), lam2.clone()]),
            Expr::mul([a2.clone(), s2.clone()]),
        ]));
        let rhs2 = Expr::mul([
            d.clone(),
            lam.clone(),
            sqrt_of(Expr::add([
                Expr::integer(1),
                Expr::mul([
                    a2,
                    s2,
                    Expr::pow(Expr::mul([d2.clone(), lam2]), -1).unwrap(),
                ]),
            ])),
        ]);
        let diff2 = Expr::add([lhs2, Expr::mul([Expr::integer(-1), rhs2])]);
        assert_eq!(
            simplify_full(&diff2, Some(&facts)).without_conditions(),
            Expr::integer(0)
        );

        // sqrt(1 - y^2 / (D^2 * (1 + y^2/D^2))) - 1 / sqrt(1 + y^2/D^2) == 0
        let y2 = Expr::pow(y, 2).unwrap();
        let one_plus = Expr::add([
            Expr::integer(1),
            Expr::mul([y2.clone(), Expr::pow(d2.clone(), -1).unwrap()]),
        ]);
        let lhs3 = sqrt_of(Expr::add([
            Expr::integer(1),
            Expr::mul([
                Expr::integer(-1),
                y2,
                Expr::pow(Expr::mul([d2, one_plus.clone()]), -1).unwrap(),
            ]),
        ]));
        let rhs3 = Expr::pow(sqrt_of(one_plus), -1).unwrap();
        let diff3 = Expr::add([lhs3, Expr::mul([Expr::integer(-1), rhs3])]);
        assert_eq!(
            simplify_full(&diff3, Some(&facts)).without_conditions(),
            Expr::integer(0)
        );
    }

    #[test]
    fn merges_rational_coefficients_of_same_base_real_power() {
        let u = Expr::symbol("u");
        let a = Expr::symbol("a");
        let mut facts = Assumptions::new();
        facts.assume(Predicate::positive(u.clone()), true).unwrap();
        facts.assume(Predicate::positive(a.clone()), true).unwrap();
        let u_a = Expr::apply("real_power", [u, a.clone()]);
        let a_minus_1 = Expr::add([a.clone(), Expr::integer(-1)]);
        let one_minus_a = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), a.clone()])]);
        // -a/(a-1)*u^a + u^a - u^a/(1-a) == 0
        let expr = Expr::add([
            Expr::mul([
                Expr::integer(-1),
                a,
                Expr::pow(a_minus_1, -1).unwrap(),
                u_a.clone(),
            ]),
            u_a.clone(),
            Expr::mul([Expr::integer(-1), Expr::pow(one_minus_a, -1).unwrap(), u_a]),
        ]);
        assert_eq!(
            simplify_full(&expr, Some(&facts)).without_conditions(),
            Expr::integer(0)
        );
    }
}
