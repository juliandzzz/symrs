pub mod declarations;

use std::collections::{HashMap, HashSet};

use num_traits::{Signed, Zero};

use super::branch_aware_simplify::simplify_real_branches;
use super::complex_simplification::{complex_conjugate, complex_expand, complex_im, complex_re};
use super::inverse_hyperbolic::expand_real_inverse_hyperbolic;
use super::log_simplification::{
    cancel_logarithmic_sums, logcombine, simplify_exp_log, simplify_reciprocal_logs,
};
use super::radical_simplification::power_normalization::normalize_radicands;
use super::radical_simplification::{combine_fractional_powers, radsimp, sqrtdenest, square_root};
use super::targeted::powdenest;
use super::trig_identity::trigsimp;
use super::{rational_combine_atoms, rewrite_bottom_up};
use crate::math::erf;
use crate::math::remove_redundant_conditions;
use crate::transform::{TransformLimits, rational_cancellation_with_limits};
use crate::{Assumptions, Expr, ExprView, Predicate};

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
    accept("asserted_equalities", &mut best, &mut score, |value| {
        simplify_asserted_equalities(value, assumptions)
    });
    for pass in 0..MAX_PASSES {
        let previous = score;
        accept(
            "combine_fractional_powers",
            &mut best,
            &mut score,
            |value| combine_fractional_powers(value, Some(assumptions)),
        );
        accept(
            "expand_and_combine_powers",
            &mut best,
            &mut score,
            |value| expand_and_combine_powers(value, assumptions),
        );
        accept("powdenest", &mut best, &mut score, |value| {
            powdenest(value, assumptions, false)
        });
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
        accept("cancel_logarithmic_sums", &mut best, &mut score, |value| {
            simplify_logarithmic_differences(value, assumptions)
        });
        accept("simplify_reciprocal_logs", &mut best, &mut score, |value| {
            simplify_reciprocal_logs(value, assumptions)
        });
        accept("logcombine", &mut best, &mut score, |value| {
            let combined = logcombine(value, Some(assumptions));
            simplify_exp_log(&combined, assumptions)
        });
        accept(
            "combine_exponentials",
            &mut best,
            &mut score,
            combine_exponential_products,
        );
        accept("simplify_complex", &mut best, &mut score, |value| {
            simplify_complex_subexpressions(value, assumptions)
        });
        accept(
            "simplify_special_functions",
            &mut best,
            &mut score,
            simplify_special_subexpressions,
        );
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

fn simplify_logarithmic_differences(expr: &Expr, assumptions: &Assumptions) -> Expr {
    if !value_nodes(expr).any(|node| matches!(node.view(), ExprView::Function { function, .. } if matches!(function.name(), "ArcTanh" | "atanh" | "arctanh" | "log" | "Log"))) {
        return expr.clone();
    }
    let logarithmic = rewrite_bottom_up(expr, |node| {
        let ExprView::Function {
            function,
            args: [argument],
        } = node.view()
        else {
            return None;
        };
        match function.name() {
            "ArcTanh" => expand_real_inverse_hyperbolic(node, assumptions).ok(),
            "atanh" | "arctanh" => {
                expand_real_inverse_hyperbolic(&Expr::arctanh(argument.clone()), assumptions).ok()
            }
            _ => None,
        }
    });
    let Ok(expanded) = crate::expand(&logarithmic) else {
        return expr.clone();
    };
    if expanded.node_count() > MAX_NODES {
        return expr.clone();
    }
    let reduced = cancel_logarithmic_sums(&expanded, assumptions);
    combine_fractional_powers(&reduced, Some(assumptions))
}

#[allow(clippy::mutable_key_type)] // Expr keys carry only a derived hash cache.
fn simplify_asserted_equalities(expr: &Expr, assumptions: &Assumptions) -> Expr {
    let mut representatives = HashMap::new();
    for (predicate, holds) in assumptions.facts() {
        let seed = match (predicate, holds) {
            (Predicate::Equal { left, .. }, true) | (Predicate::NotEqual { left, .. }, false) => {
                left
            }
            _ => continue,
        };
        if representatives.contains_key(seed) {
            continue;
        }
        let class = assumptions.equality_class(seed);
        if class
            .iter()
            .any(|member| !member.domain_conditions().is_empty())
        {
            continue;
        }
        let representative = class
            .iter()
            .min_by(|a, b| a.node_count().cmp(&b.node_count()).then_with(|| a.cmp(b)))
            .expect("equality class contains its seed")
            .clone();
        representatives.extend(
            class
                .into_iter()
                .map(|member| (member, representative.clone())),
        );
    }
    if representatives.is_empty() {
        return expr.clone();
    }
    rewrite_bottom_up(expr, |node| {
        representatives.get(&node.without_conditions()).cloned()
    })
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

fn expand_and_combine_powers(expr: &Expr, assumptions: &Assumptions) -> Expr {
    if expr.node_count() > 256 {
        return expr.clone();
    }
    let has_noninteger_power = value_nodes(expr).any(|node| match node.view() {
        ExprView::RationalPow { .. } => true,
        ExprView::Function { function, .. } => {
            matches!(
                function.name(),
                "sqrt" | "Sqrt" | "real_power" | "principal_power"
            )
        }
        _ => false,
    });
    let has_mul_of_add = value_nodes(expr).any(|node| {
        matches!(node.view(), ExprView::Mul(factors) if factors.iter().any(|f| matches!(f.view(), ExprView::Add(_))))
    });
    if !has_noninteger_power || !has_mul_of_add {
        return expr.clone();
    }
    let normalized = combine_fractional_powers(expr, Some(assumptions));
    let expanded = crate::expand(&normalized).unwrap_or(normalized);
    if expanded.node_count() > MAX_NODES {
        return expr.clone();
    }
    combine_fractional_powers(&expanded, Some(assumptions))
}

fn combine_exponential_products(expr: &Expr) -> Expr {
    if expr.node_count() > MAX_NODES {
        return expr.clone();
    }
    let rewritten = rewrite_bottom_up(expr, combine_exponential_node);
    rewritten.with_conditions(expr.domain_conditions().iter().cloned())
}

pub(super) fn combine_exponential_node(node: &Expr) -> Option<Expr> {
    match node.view() {
        ExprView::Function {
            function,
            args: [arg],
        } if matches!(function.name(), "exp" | "Exp")
            && arg.as_rational().is_some_and(Zero::is_zero) =>
        {
            Some(Expr::integer(1).with_conditions(node.domain_conditions().iter().cloned()))
        }
        ExprView::Pow { base, exponent } => {
            let ExprView::Function {
                function,
                args: [arg],
            } = base.view()
            else {
                return None;
            };
            if !matches!(function.name(), "exp" | "Exp") {
                return None;
            }
            let scaled = Expr::mul([Expr::integer(exponent.clone()), arg.clone()]);
            let value = if scaled.as_rational().is_some_and(Zero::is_zero) {
                Expr::integer(1)
            } else {
                Expr::apply(function.name(), [scaled])
            };
            Some(
                value.with_conditions(
                    node.domain_conditions()
                        .iter()
                        .chain(base.domain_conditions())
                        .cloned(),
                ),
            )
        }
        ExprView::Mul(factors) => {
            let mut exp_args = Vec::new();
            let mut others = Vec::new();
            let mut conditions = node.domain_conditions().to_vec();
            let mut head: Option<&str> = None;
            let mut has_zero_exp = false;
            for factor in factors {
                match factor.view() {
                    ExprView::Function {
                        function,
                        args: [arg],
                    } if matches!(function.name(), "exp" | "Exp") => {
                        head.get_or_insert(function.name());
                        conditions.extend(factor.domain_conditions().iter().cloned());
                        has_zero_exp |= arg.as_rational().is_some_and(Zero::is_zero);
                        exp_args.push(arg.clone());
                    }
                    ExprView::Pow { base, exponent } => {
                        if let ExprView::Function {
                            function,
                            args: [arg],
                        } = base.view()
                            && matches!(function.name(), "exp" | "Exp")
                        {
                            head.get_or_insert(function.name());
                            conditions.extend(factor.domain_conditions().iter().cloned());
                            conditions.extend(base.domain_conditions().iter().cloned());
                            let scaled = Expr::mul([Expr::integer(exponent.clone()), arg.clone()]);
                            has_zero_exp |= scaled.as_rational().is_some_and(Zero::is_zero);
                            exp_args.push(scaled);
                        } else {
                            others.push(factor.clone());
                        }
                    }
                    _ => others.push(factor.clone()),
                }
            }
            if exp_args.len() < 2 && !has_zero_exp {
                return None;
            }
            let total = Expr::add(exp_args);
            if !total.as_rational().is_some_and(Zero::is_zero) {
                others.push(Expr::apply(head.unwrap_or("exp"), [total]));
            }
            let product = if others.is_empty() {
                Expr::integer(1)
            } else {
                Expr::mul(others)
            };
            Some(product.with_conditions(conditions))
        }
        _ => None,
    }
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

fn rewrite_erfc_as_complement(node: &Expr) -> Option<Expr> {
    let ExprView::Function {
        function,
        args: [argument],
    } = node.view()
    else {
        return None;
    };
    matches!(function.name(), "erfc" | "Erfc")
        .then(|| Expr::add([Expr::integer(1), -erf(argument.clone())]))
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
                ExprView::Function {
                    function,
                    args: [_, _, _, _],
                } if function.name() == "Hypergeometric2F1" => 24,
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

fn simplify_special_subexpressions(expr: &Expr) -> Expr {
    rewrite_bottom_up(expr, |node| {
        simplify_hypergeometric_2f1(node).or_else(|| rewrite_erfc_as_complement(node))
    })
}

fn simplify_hypergeometric_2f1(node: &Expr) -> Option<Expr> {
    let ExprView::Function {
        function,
        args: [a, b, c, z],
    } = node.view()
    else {
        return None;
    };
    if function.name() != "Hypergeometric2F1" {
        return None;
    }
    if z.is_zero() || a.is_zero() || b.is_zero() {
        return Some(Expr::integer(1));
    }
    let one_minus_z = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), z.clone()])]);
    if b == c
        && let Some(alpha) = a.as_rational()
    {
        return Expr::pow_rational(one_minus_z, -alpha).ok();
    }
    if a == c
        && let Some(beta) = b.as_rational()
    {
        return Expr::pow_rational(one_minus_z, -beta).ok();
    }
    if let Some(c_val) = c.as_rational()
        && *c_val == num_rational::BigRational::from_integer(2.into())
    {
        let one = num_rational::BigRational::from_integer(1.into());
        let other = if a.as_rational() == Some(&one) {
            b.as_rational()
        } else if b.as_rational() == Some(&one) {
            a.as_rational()
        } else {
            None
        };
        if let Some(alpha) = other {
            if *alpha == one {
                let inv_z = Expr::pow(z.clone(), -1).ok()?;
                return Some(Expr::mul([
                    Expr::integer(-1),
                    Expr::apply("log", [one_minus_z]),
                    inv_z,
                ]));
            }
            let exp = one - alpha;
            let power = Expr::pow_rational(one_minus_z, exp.clone()).ok()?;
            let inv_z = Expr::pow(z.clone(), -1).ok()?;
            let numer = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), power])]);
            return Some(Expr::mul([
                Expr::from_normalized_rational(exp.recip()),
                numer,
                inv_z,
            ]));
        }
    }
    None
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
    fn asserted_equalities_reduce_residuals_without_mutating_the_assumptions() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let z = Expr::symbol("z");
        let source = Expr::add([
            Expr::apply("f", [x.clone()]),
            -Expr::apply("f", [y.clone()]),
        ]);
        assert_eq!(simplify_full(&source, None), source);
        let mut facts = Assumptions::new();
        facts
            .assume(Predicate::equal(x.clone(), z.clone()), true)
            .unwrap();
        facts.assume(Predicate::not_equal(y, z), false).unwrap();
        let guard = DomainCondition::NonZero(x);
        assert_eq!(
            simplify_full(&source.with_domain_condition(guard.clone()), Some(&facts)),
            Expr::integer(0).with_domain_condition(guard)
        );
        assert_eq!(facts.len(), 2);

        let y = Expr::symbol("y");
        let x = Expr::symbol("x");
        let conditional = y.with_domain_condition(DomainCondition::NonZero(Expr::symbol("u")));
        let mut guarded_facts = Assumptions::new();
        guarded_facts
            .assume(Predicate::equal(x, conditional), true)
            .unwrap();
        assert_eq!(simplify_full(&source, Some(&guarded_facts)), source);
    }

    #[test]
    fn removes_square_factors_from_exact_radical_differences() {
        let half = num_rational::BigRational::new(1.into(), 2.into());
        let sqrt = |value| Expr::pow_rational(value, half.clone()).unwrap();
        let x = Expr::symbol("x");
        let guard = DomainCondition::NonZero(x);
        for (outer, inner, factor) in [(8, 2, 2), (45, 5, 3), (98, 2, 7)] {
            let difference = Expr::add([
                sqrt(Expr::integer(outer)),
                Expr::mul([Expr::integer(-factor), sqrt(Expr::integer(inner))]),
            ])
            .with_domain_condition(guard.clone());
            assert_eq!(
                simplify_full(&difference, None),
                Expr::integer(0).with_domain_condition(guard.clone())
            );
        }
    }

    #[test]
    fn cancels_exponential_of_combined_logs_only_with_positivity() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let log = |arg| Expr::apply("log", [arg]);
        let value = Expr::apply(
            "exp",
            [Expr::add([
                log(x.clone()),
                Expr::mul([Expr::integer(2), log(y.clone())]),
            ])],
        );
        let mut facts = Assumptions::new();
        facts.assume(Predicate::positive(x.clone()), true).unwrap();
        assert_eq!(
            simplify_full(&Expr::apply("exp", [log(y.clone())]), Some(&facts)),
            Expr::apply("exp", [log(y.clone())])
        );
        facts.assume(Predicate::positive(y.clone()), true).unwrap();
        assert_eq!(
            simplify_full(&value, Some(&facts)),
            Expr::mul([x, Expr::pow(y, 2).unwrap()])
        );
    }

    #[test]
    fn combines_matching_symbolic_real_powers_on_their_source_domain() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let a = Expr::symbol("a");
        let power = |base| crate::math::real_power(base, a.clone());
        let source = Expr::add([
            power(Expr::mul([x.clone(), y.clone()])),
            -Expr::mul([power(x), power(y)]),
        ]);
        let result = simplify_full(&source, None);
        assert_eq!(result.without_conditions(), Expr::integer(0));
        assert_eq!(result.domain_conditions(), source.domain_conditions());
    }

    #[test]
    fn removes_even_absolute_powers_only_for_real_arguments() {
        let x = Expr::symbol("x");
        let source = Expr::add([
            Expr::pow(Expr::apply("Abs", [x.clone()]), 2).unwrap(),
            -Expr::pow(x.clone(), 2).unwrap(),
        ]);
        assert_eq!(simplify_full(&source, None), source);
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let nonreal = Expr::add([
            Expr::pow(Expr::apply("Abs", [i.clone()]), 2).unwrap(),
            -Expr::pow(i, 2).unwrap(),
        ]);
        assert_ne!(
            simplify_full(&nonreal, None).without_conditions(),
            Expr::integer(0)
        );
        let mut facts = Assumptions::new();
        facts
            .assume(
                Predicate::equal(x.clone(), Expr::apply("Re", [x.clone()])),
                true,
            )
            .unwrap();
        let guard = DomainCondition::predicate("example::real_restriction", [x]);
        assert_eq!(
            simplify_full(&source.with_domain_condition(guard.clone()), Some(&facts)),
            Expr::integer(0).with_domain_condition(guard)
        );
    }

    #[test]
    fn adds_error_function_complements_with_matching_arguments() {
        let x = Expr::symbol("x");
        let erfc = crate::math::erfc(x.clone());
        let source = Expr::add([erf(x), erfc.clone()]);
        assert_eq!(
            simplify_full(&source, None),
            Expr::integer(1).with_conditions(source.domain_conditions().iter().cloned())
        );
        let mismatch = Expr::add([erf(Expr::symbol("y")), erfc]);
        assert_eq!(simplify_full(&mismatch, None), mismatch);
    }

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

    #[test]
    fn symbolic_real_power_combinations_cancel_to_zero() {
        let s = Expr::symbol("s");
        let c = Expr::symbol("c");
        let p = Expr::symbol("p");
        let mut assumptions = Assumptions::new();
        for sym in [&s, &c, &p] {
            assumptions
                .assume(Predicate::positive(sym.clone()), true)
                .unwrap();
        }
        let u = crate::math::real_power(Expr::mul([s, Expr::pow(c, -1).unwrap()]), p.clone());
        let base = Expr::add([Expr::integer(1), u.clone()]);
        let inv_p = Expr::pow(p.clone(), -1).unwrap();
        let neg_inv_p = Expr::mul([Expr::integer(-1), inv_p.clone()]);
        let exp_lo = Expr::add([Expr::integer(-1), neg_inv_p.clone()]);
        let term1 = Expr::mul([
            Expr::integer(-1),
            crate::math::real_power(base.clone(), exp_lo.clone()),
        ]);
        let term2 = Expr::mul([
            Expr::integer(-1),
            crate::math::real_power(base.clone(), exp_lo),
            u,
        ]);
        let term3 = crate::math::real_power(base, neg_inv_p);
        let expr1 = Expr::add([term1, term2, term3]);
        assert_eq!(
            simplify_full(&expr1, Some(&assumptions)).without_conditions(),
            Expr::integer(0)
        );

        let one_plus_inv_p = Expr::add([Expr::integer(1), inv_p.clone()]);
        let two_plus_two_inv_p = Expr::add([
            Expr::integer(2),
            Expr::mul([Expr::integer(2), inv_p.clone()]),
        ]);
        let p_pow = crate::math::real_power(p.clone(), inv_p.clone());
        let exp_mid = Expr::mul([Expr::add([Expr::integer(2), p]), inv_p]);
        let lhs = Expr::mul([
            Expr::integer(-1),
            two_plus_two_inv_p.clone(),
            p_pow.clone(),
            crate::math::real_power(one_plus_inv_p.clone(), exp_mid),
        ]);
        let rhs = Expr::mul([
            Expr::integer(2),
            p_pow,
            crate::math::real_power(one_plus_inv_p, two_plus_two_inv_p),
        ]);
        let expr2 = Expr::add([lhs, rhs]);
        assert_eq!(
            simplify_full(&expr2, Some(&assumptions)).without_conditions(),
            Expr::integer(0)
        );
    }

    #[test]
    fn hypergeometric_2f1_half_one_two_reduces_to_elementary() {
        let z = Expr::symbol("z");
        let h = Expr::apply(
            "Hypergeometric2F1",
            [
                Expr::rational(1, 2).unwrap(),
                Expr::integer(1),
                Expr::integer(2),
                z.clone(),
            ],
        );
        let reduced = simplify_full(&h, None);
        assert!(!reduced.to_string().contains("Hypergeometric2F1"));
    }

    #[test]
    fn combines_entire_exponential_products_preserving_source_guards() {
        let z = Expr::symbol("z");
        let z_sq = Expr::pow(z.clone(), 2).unwrap();
        let neg_z_sq = Expr::mul([Expr::integer(-1), z_sq.clone()]);
        let guard = DomainCondition::predicate("example::source_guard", [z]);
        let prod = Expr::add([
            Expr::integer(2),
            Expr::mul([
                Expr::integer(-2),
                Expr::apply("exp", [neg_z_sq]),
                Expr::apply("exp", [z_sq]),
            ]),
        ])
        .with_domain_condition(guard.clone());
        let simplified = simplify_full(&prod, None);
        assert_eq!(simplified.without_conditions(), Expr::integer(0));
        assert_eq!(simplified.domain_conditions(), &[guard]);
    }

    fn spike_radicals(x: &Expr) -> (Expr, Expr, Expr) {
        let base = Expr::integer(1) + Expr::pow(x.clone(), 2).unwrap();
        let half = num_rational::BigRational::new(1.into(), 2.into());
        let root = Expr::pow_rational(base.clone(), half.clone()).unwrap();
        let reciprocal = Expr::pow_rational(base.clone(), -half).unwrap();
        (base, root, reciprocal)
    }

    #[test]
    fn spike_integral_inverse_hyperbolic_logarithms() {
        let x = Expr::symbol("x");
        let mut facts = Assumptions::new();
        facts.assume(Predicate::positive(x.clone()), true).unwrap();
        let (base, s, z) = spike_radicals(&x);
        let correction = -&z - Expr::rational(1, 3).unwrap() * Expr::pow(z.clone(), 3).unwrap();
        let atanh = Expr::integer(3) * (Expr::arctanh(z) + &correction);
        let log = Expr::integer(3)
            * (Expr::apply(
                "log",
                [(Expr::integer(1) + &s) * Expr::pow(x.clone(), -1).unwrap()],
            ) + correction);
        // The definite RUBI integral of 3/(t*(1+t^2)^(5/2)) over t in [x, +∞).
        let log_plus = Expr::apply("log", [Expr::integer(1) + &s]);
        let log_minus = Expr::apply("log", [&s - Expr::integer(1)]);
        let tail = (Expr::rational(4, 3).unwrap() + Expr::pow(x, 2).unwrap())
            * Expr::pow_rational(base, num_rational::BigRational::new((-3).into(), 2.into()))
                .unwrap();
        let integral =
            Expr::integer(-3) * (Expr::rational(1, 2).unwrap() * (log_minus - log_plus) + tail);
        let result = simplify_full(&(&atanh - &log), Some(&facts));
        assert!(result.is_zero(), "{result}");
        for other in [&atanh, &log] {
            let result = simplify_full(&(&integral - other), Some(&facts));
            assert!(result.is_zero(), "{result}");
        }
    }

    #[test]
    fn logarithmic_cancellation_requires_real_branch_proofs() {
        let x = Expr::symbol("x");
        let (_, root, argument) = spike_radicals(&x);
        let logarithm = Expr::apply(
            "log",
            [(Expr::integer(1) + root) * Expr::pow(x.clone(), -1).unwrap()],
        );
        let source = Expr::arctanh(argument) - logarithm;
        assert!(!simplify_full(&source, None).is_zero());
        let mut facts = Assumptions::new();
        facts.assume(Predicate::negative(x), true).unwrap();
        assert!(!simplify_full(&source, Some(&facts)).is_zero());

        let outside = Expr::arctanh(Expr::integer(2));
        let formal = Expr::rational(1, 2).unwrap() * Expr::apply("log", [Expr::integer(-3)]);
        assert!(!simplify_full(&(outside - formal), None).is_zero());
    }

    #[test]
    fn simplify_full_reduces_high_degree_pythagorean_and_weyl_trig_forms() {
        let theta = Expr::symbol("theta");
        let sin_t = Expr::apply("sin", [theta.clone()]);
        let cos_t = Expr::apply("cos", [theta]);
        let c2 = Expr::pow(cos_t.clone(), 2).unwrap();
        let c4 = Expr::pow(cos_t.clone(), 4).unwrap();
        let c6 = Expr::pow(cos_t, 6).unwrap();
        let s2 = Expr::pow(sin_t.clone(), 2).unwrap();
        let s6 = Expr::pow(sin_t, 6).unwrap();

        let residual = Expr::add([
            Expr::integer(64),
            Expr::mul([Expr::integer(-192), c2.clone()]),
            Expr::mul([Expr::integer(192), c4]),
            Expr::mul([Expr::integer(-64), c6]),
            Expr::mul([Expr::integer(-64), s6]),
        ]);
        assert_eq!(simplify_full(&residual, None), Expr::integer(0));

        let m = Expr::symbol("M");
        let r = Expr::symbol("r");
        let weyl = Expr::add([
            Expr::mul([Expr::integer(-2), m.clone(), r.clone(), c2]),
            Expr::mul([Expr::integer(2), m.clone(), r.clone()]),
        ]);
        assert_eq!(
            simplify_full(&weyl, None),
            Expr::mul([Expr::integer(2), m, r, s2])
        );
    }
}
