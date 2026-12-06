use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};

use super::{
    radical_simplification::combine_fractional_powers, rational_combine_atoms, rewrite_bottom_up,
};
use crate::{Assumptions, Expr, ExprView, Predicate, PredicateDecision};

/// Combines real logarithms of positive arguments using exact rational weights,
/// grouping terms that share a common symbolic multiplier.
///
/// With `Some(assumptions)`, each argument must be proved positive. `None`
/// explicitly requests formal algebraic combination without sign checks; it
/// can change the real domain or the complex branch. Stored source conditions
/// are retained in either mode.
#[must_use]
pub fn logcombine(expr: &Expr, assumptions: Option<&Assumptions>) -> Expr {
    let sums = rewrite_bottom_up(expr, |node| combine_log_sum(node, assumptions));

    // Fold isolated weights after additive groups have consumed their original arguments.
    rewrite_bottom_up(&sums, |node| {
        let (head, argument, weight, coeff) = weighted_log_with_coeff(node)?;
        if coeff.is_some() {
            return None;
        }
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

/// Expands logarithms of positive products and exact rational powers.
///
/// With `Some(assumptions)`, every split factor or power base must be proved positive.
/// With `None`, expands formally without sign checks.
#[must_use]
pub fn expand_log(expr: &Expr, assumptions: Option<&Assumptions>) -> Expr {
    rewrite_bottom_up(expr, |node| {
        let ExprView::Function {
            function,
            args: [argument],
        } = node.view()
        else {
            return None;
        };
        let head = function.name();
        if !matches!(head, "log" | "Log") {
            return None;
        }
        if argument.as_rational().is_some_and(One::is_one) {
            return Some(Expr::integer(0));
        }
        match argument.view() {
            ExprView::Pow { base, exponent } => {
                if !is_allowed_positive(base, assumptions) {
                    return None;
                }
                Some(Expr::mul([
                    Expr::integer(exponent.clone()),
                    Expr::apply(head, [base.clone()]),
                ]))
            }
            ExprView::RationalPow { base, exponent } => {
                if !is_allowed_positive(base, assumptions) {
                    return None;
                }
                Some(Expr::mul([
                    Expr::from_normalized_rational(exponent.clone()),
                    Expr::apply(head, [base.clone()]),
                ]))
            }
            ExprView::Mul(factors) => {
                if !factors.iter().all(|f| is_allowed_positive(f, assumptions)) {
                    return None;
                }
                let terms: Vec<Expr> = factors
                    .iter()
                    .map(|f| {
                        let single = Expr::apply(head, [f.clone()]);
                        expand_log(&single, assumptions)
                    })
                    .collect();
                Some(Expr::add(terms))
            }
            _ => None,
        }
    })
}

pub(super) fn simplify_exp_log(expr: &Expr, assumptions: &Assumptions) -> Expr {
    rewrite_bottom_up(expr, |node| {
        let ExprView::Function {
            function,
            args: [logarithm],
        } = node.view()
        else {
            return None;
        };
        if !matches!(function.name(), "exp" | "Exp") {
            return None;
        }
        let (_, argument) = bare_log(logarithm)?;
        is_allowed_positive(argument, Some(assumptions)).then(|| argument.clone())
    })
}

/// Rewrites `log(b^(-k))` to `-k * log(b)` when `b` is proved positive under `assumptions`.
pub fn simplify_reciprocal_logs(expr: &Expr, assumptions: &Assumptions) -> Expr {
    rewrite_bottom_up(expr, |node| {
        let ExprView::Function {
            function,
            args: [argument],
        } = node.view()
        else {
            return None;
        };
        let head = function.name();
        if !matches!(head, "log" | "Log") {
            return None;
        }
        match argument.view() {
            ExprView::Pow { base, exponent } if exponent.is_negative() => {
                if !is_allowed_positive(base, Some(assumptions)) {
                    return None;
                }
                Some(Expr::mul([
                    Expr::integer(exponent.clone()),
                    Expr::apply(head, [base.clone()]),
                ]))
            }
            ExprView::RationalPow { base, exponent } if exponent.is_negative() => {
                if !is_allowed_positive(base, Some(assumptions)) {
                    return None;
                }
                Some(Expr::mul([
                    Expr::from_normalized_rational(exponent.clone()),
                    Expr::apply(head, [base.clone()]),
                ]))
            }
            _ => None,
        }
    })
}

/// Cancels weighted real logs by proving equality of their positive products.
pub(super) fn cancel_logarithmic_sums(expr: &Expr, assumptions: &Assumptions) -> Expr {
    rewrite_bottom_up(expr, |node| {
        let ExprView::Add(terms) = node.view() else {
            return None;
        };
        let (logs, rest): (Vec<_>, Vec<_>) = terms.iter().partition(|term| {
            weighted_log_with_coeff(term).is_some_and(|(_, arg, _, coeff)| {
                coeff.is_none() && is_allowed_positive(arg, Some(assumptions))
            })
        });
        if logs.len() < 2 {
            return None;
        }
        logarithmic_products_agree(&logs, assumptions).then(|| Expr::add(rest.into_iter().cloned()))
    })
}

fn logarithmic_products_agree(logs: &[&Expr], assumptions: &Assumptions) -> bool {
    const MAX_WEIGHT: u32 = 32;
    let Some(value) = (|| {
        let logs: Vec<_> = logs
            .iter()
            .map(|term| {
                let (_, arg, weight, _) = weighted_log_with_coeff(term).expect("weighted log");
                (arg, weight)
            })
            .collect();
        let scale = (1..=MAX_WEIGHT).find(|scale| {
            logs.iter()
                .all(|(_, weight)| weight.denom().to_u32().is_some_and(|d| scale % d == 0))
        })?;
        let scale = num_bigint::BigInt::from(scale);
        let mut numerator = Vec::new();
        let mut denominator = Vec::new();
        for (arg, weight) in logs {
            let exponent = weight.numer() * (&scale / weight.denom());
            let magnitude = exponent.abs().to_u32().filter(|n| *n <= MAX_WEIGHT)?;
            let factors = if exponent.is_positive() {
                &mut numerator
            } else {
                &mut denominator
            };
            factors.push(Expr::pow(arg.clone(), magnitude).ok()?);
        }
        let difference = Expr::add([Expr::mul(numerator), -Expr::mul(denominator)]);
        let rationalized = rational_combine_atoms(&difference)?;
        let reduced = combine_fractional_powers(&rationalized, Some(assumptions));
        let expanded = crate::expand(&reduced).ok()?;
        Some(combine_fractional_powers(&expanded, Some(assumptions)))
    })() else {
        return false;
    };
    value.is_zero()
}

type LogTermGroup<'a> = Vec<(&'a str, Expr, bool, &'a Expr)>;

#[allow(clippy::mutable_key_type)]
fn combine_log_sum(node: &Expr, assumptions: Option<&Assumptions>) -> Option<Expr> {
    let ExprView::Add(terms) = node.view() else {
        return None;
    };
    let mut groups: BTreeMap<Option<Expr>, LogTermGroup<'_>> = BTreeMap::new();
    let mut rest = Vec::new();
    for term in terms {
        if let Some((head, argument, weight, coeff)) = weighted_log_with_coeff(term)
            && let Some(factor) = combine_argument(argument, &weight, assumptions)
        {
            let key = coeff.map(|c| c.without_conditions());
            groups
                .entry(key)
                .or_default()
                .push((head, factor, weight.is_one(), term));
        } else {
            rest.push(term.clone());
        }
    }
    let mut changed = false;
    for (coeff_key, entries) in groups {
        let can_combine = match entries.as_slice() {
            [] => false,
            [(_, _, true, _)] => false,
            [(_, _, false, _)] => coeff_key.is_none(),
            _ => true,
        };
        if !can_combine {
            rest.extend(entries.into_iter().map(|(_, _, _, orig)| orig.clone()));
            continue;
        }
        changed = true;
        let head = if entries.iter().all(|(head, ..)| *head == "Log") {
            "Log"
        } else {
            "log"
        };
        let argument = Expr::mul(entries.into_iter().map(|(_, factor, _, _)| factor));
        let logarithm = log_value(head, argument);
        let combined = match coeff_key {
            Some(coeff) => Expr::mul([coeff, logarithm]),
            None => logarithm,
        };
        rest.push(combined);
    }
    if !changed {
        return None;
    }
    if rest.len() == 1 {
        Some(rest.pop().unwrap())
    } else {
        Some(Expr::add(rest))
    }
}

fn log_value(head: &str, argument: Expr) -> Expr {
    if argument.as_rational().is_some_and(One::is_one) {
        Expr::integer(0).with_conditions(argument.domain_conditions().iter().cloned())
    } else {
        Expr::apply(head, [argument])
    }
}

fn weighted_log_with_coeff(term: &Expr) -> Option<(&str, &Expr, BigRational, Option<Expr>)> {
    if let Some((head, arg)) = bare_log(term) {
        return Some((head, arg, BigRational::one(), None));
    }
    let ExprView::Mul(factors) = term.view() else {
        return None;
    };
    let mut log_part: Option<(&str, &Expr)> = None;
    let mut weight = BigRational::one();
    let mut symbolic = Vec::new();
    for factor in factors {
        if log_part.is_none()
            && let Some((head, arg)) = bare_log(factor)
        {
            log_part = Some((head, arg));
        } else if let Some(rat) = factor.as_rational() {
            weight *= rat;
        } else {
            symbolic.push(factor.clone());
        }
    }
    let (head, arg) = log_part?;
    let coeff = if symbolic.is_empty() {
        None
    } else {
        Some(Expr::mul(symbolic))
    };
    Some((head, arg, weight, coeff))
}

fn bare_log(value: &Expr) -> Option<(&str, &Expr)> {
    match value.view() {
        ExprView::Function {
            function,
            args: [argument],
        } if matches!(function.name(), "log" | "Log") => Some((function.name(), argument)),
        _ => None,
    }
}

fn is_allowed_positive(argument: &Expr, assumptions: Option<&Assumptions>) -> bool {
    match assumptions {
        Some(facts) => {
            facts.decide(&Predicate::positive(argument.without_conditions()))
                == PredicateDecision::True
        }
        None => true,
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

    #[test]
    fn expands_reciprocal_log_and_combines_symbolic_coefficients() {
        let u = Expr::symbol("u");
        let v = Expr::symbol("v");
        let mut facts = Assumptions::new();
        facts.assume(Predicate::positive(u.clone()), true).unwrap();
        facts.assume(Predicate::positive(v.clone()), true).unwrap();
        let inv_u = Expr::pow(u.clone(), -1).unwrap();
        let expanded = expand_log(&log(inv_u.clone()), Some(&facts));
        assert_eq!(
            expanded.without_conditions(),
            Expr::mul([Expr::integer(-1), log(u.clone())])
        );
        let weighted = Expr::add([
            Expr::mul([u.clone(), log(inv_u)]),
            Expr::mul([u.clone(), log(u.clone())]),
        ]);
        assert_eq!(
            logcombine(&weighted, Some(&facts)).without_conditions(),
            Expr::integer(0)
        );
        let prod_expanded = expand_log(&log(Expr::mul([u.clone(), v.clone()])), Some(&facts));
        assert_eq!(
            prod_expanded.without_conditions(),
            Expr::add([log(u), log(v)])
        );
    }
}
