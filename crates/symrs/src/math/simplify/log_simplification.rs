use num_rational::BigRational;
use num_traits::One;

use super::rewrite_bottom_up;
use crate::{Assumptions, Expr, ExprView, Predicate, PredicateDecision};

/// Combines real logarithms of positive arguments using exact rational weights.
///
/// With `Some(assumptions)`, each argument must be proved positive. `None`
/// explicitly requests formal algebraic combination without sign checks; it
/// can change the real domain or the complex branch. Stored source conditions
/// are retained in either mode.
#[must_use]
pub fn logcombine(expr: &Expr, assumptions: Option<&Assumptions>) -> Expr {
    let sums = rewrite_bottom_up(expr, |node| {
        let ExprView::Add(terms) = node.view() else {
            return None;
        };
        let mut factors = Vec::new();
        let mut rest = Vec::new();
        for term in terms {
            if let Some((head, argument, weight)) = weighted_log(term)
                && let Some(factor) = combine_argument(argument, &weight, assumptions)
            {
                factors.push((head, factor, weight.is_one()));
            } else {
                rest.push(term.clone());
            }
        }
        match factors.as_slice() {
            [] | [(_, _, true)] => return None,
            _ => {}
        }
        let head = if factors.iter().all(|(head, ..)| *head == "Log") {
            "Log"
        } else {
            "log"
        };
        let argument = Expr::mul(factors.into_iter().map(|(_, factor, _)| factor));
        let logarithm = log_value(head, argument);
        if rest.is_empty() {
            return Some(logarithm);
        }
        rest.push(logarithm);
        Some(Expr::add(rest))
    });

    // Fold isolated weights after additive groups have consumed their original arguments.
    rewrite_bottom_up(&sums, |node| {
        let (head, argument, weight) = weighted_log(node)?;
        let powered = if weight.is_one() {
            if !argument.as_rational().is_some_and(One::is_one) {
                return None;
            }
            argument.clone()
        } else {
            combine_argument(argument, &weight, assumptions)?
        };
        Some(log_value(head, powered))
    })
}

fn log_value(head: &str, argument: Expr) -> Expr {
    if argument.as_rational().is_some_and(One::is_one) {
        Expr::integer(0).with_conditions(argument.domain_conditions().iter().cloned())
    } else {
        Expr::apply(head, [argument])
    }
}

fn weighted_log(term: &Expr) -> Option<(&str, &Expr, BigRational)> {
    let (value, weight) = match term.view() {
        ExprView::Mul([coefficient, value]) => (value, coefficient.as_rational()?.clone()),
        _ => (term, BigRational::one()),
    };
    match value.view() {
        ExprView::Function {
            function,
            args: [argument],
        } if matches!(function.name(), "log" | "Log") => Some((function.name(), argument, weight)),
        _ => None,
    }
}

fn combine_argument(
    argument: &Expr,
    weight: &BigRational,
    assumptions: Option<&Assumptions>,
) -> Option<Expr> {
    let power = || Expr::pow_rational(argument.clone(), weight.clone());
    match assumptions {
        Some(facts)
            if facts.decide(&Predicate::positive(argument.without_conditions()))
                == PredicateDecision::True =>
        {
            Some(power().expect("a positive base admits every rational exponent"))
        }
        Some(_) => None,
        // Forced mode may encounter an exact base for which this real power is undefined.
        None => power().ok(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DomainCondition;

    fn log(argument: Expr) -> Expr {
        Expr::apply("log", [argument])
    }

    #[test]
    fn combines_products_quotients_and_rational_weights() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let half = BigRational::new(1.into(), 2.into());
        let expression = Expr::add([
            Expr::mul([Expr::from_normalized_rational(half.clone()), log(x.clone())]),
            Expr::mul([Expr::integer(-1), log(y.clone())]),
        ]);
        let mut facts = Assumptions::new();
        for value in [&x, &y] {
            facts
                .assume(Predicate::positive(value.clone()), true)
                .unwrap();
        }
        let expected = log(Expr::mul([
            Expr::pow_rational(x, half).unwrap(),
            Expr::pow(y, -1).unwrap(),
        ]));
        assert_eq!(logcombine(&expression, Some(&facts)), expected);
        assert_eq!(logcombine(&expression, None), expected);
    }

    #[test]
    fn unknown_arguments_stay_separate_and_source_requirements_survive() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let original_guard = DomainCondition::predicate("example::restriction", [y.clone()]);
        let source = Expr::add([
            log(x.clone()),
            log(y.clone()),
            log(Expr::integer(2)),
            Expr::integer(3),
        ])
        .with_domain_condition(original_guard.clone());
        let mut facts = Assumptions::new();
        facts.assume(Predicate::positive(x.clone()), true).unwrap();
        let expected = Expr::add([
            log(Expr::mul([Expr::integer(2), x])),
            log(y),
            Expr::integer(3),
        ])
        .with_domain_condition(original_guard);
        assert_eq!(logcombine(&source, Some(&facts)), expected);
        assert_eq!(logcombine(&source, Some(&Assumptions::new())), source);
    }

    #[test]
    fn standalone_weight_is_folded_only_with_permission() {
        let x = Expr::symbol("x");
        let source = Expr::mul([Expr::integer(2), log(x.clone())]);
        assert_eq!(logcombine(&source, Some(&Assumptions::new())), source);
        assert_eq!(logcombine(&source, None), log(Expr::pow(x, 2).unwrap()));
    }

    #[test]
    fn combines_reciprocal_arguments_to_zero_without_dropping_source_guards() {
        let u = Expr::symbol("u");
        let mut facts = Assumptions::new();
        facts.assume(Predicate::positive(u.clone()), true).unwrap();
        let reciprocal = Expr::pow(u.clone(), -1).unwrap();
        let source = Expr::add([log(reciprocal), log(u)]);
        let zero = Expr::integer(0).with_conditions(source.domain_conditions().iter().cloned());
        assert_eq!(logcombine(&source, Some(&facts)), zero);
        assert_eq!(logcombine(&source, None), zero);
        assert_eq!(
            logcombine(&log(Expr::integer(1)), Some(&facts)),
            Expr::integer(0)
        );
    }
}
