//! Bounded exact elementary simplification and equivalence decisions.
//!
//! Rewrites are intentionally local and retain all source domain conditions.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::math::{
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    REAL_RATIONAL_POWER_DOMAIN_PREDICATE, RationalFunction,
};
use crate::{DomainCondition, Expr, ExprView};

use trigonometry::{expand_angle, expand_double_angle};

mod gauss_periods;
mod trigonometry;

const MAX_NODES: usize = 4096;
const MAX_REWRITES: usize = 128;
const MAX_RATIONAL_GROWTH: usize = 8192;

/// Failure to complete elementary simplification within its supported bounds.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ElementarySimplifyError {
    /// The bounded traversal or fixed-point rewrite limit was exceeded.
    #[error("elementary simplification resource limit reached: {resource} (limit {limit})")]
    ResourceLimit {
        resource: &'static str,
        limit: usize,
    },
    /// The requested exact operation is unsupported for this expression.
    #[error("unsupported elementary simplification: {0}")]
    Unsupported(String),
}

/// Three-valued exact equivalence result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EquivalenceOutcome {
    Equivalent,
    NotEquivalent,
    Unknown,
}

/// Applies bounded exact rewrite rules to a fixed point.
pub fn simplify_elementary(expr: &Expr) -> Result<Expr, ElementarySimplifyError> {
    size(expr, 0)?;
    // Exact angle evaluation already yields a closed radical DAG. Traversing
    // every occurrence again expands its shared period subexpressions.
    if let ExprView::Function {
        function,
        args: [argument],
    } = expr.view()
        && let Some(value) = exact_trig_value(function.name(), argument)
    {
        return Ok(value.with_conditions(expr.domain_conditions().iter().cloned()));
    }
    let mut current = expr.clone();
    let mut fuel = MAX_REWRITES;
    for _ in 0..MAX_REWRITES {
        let next = rewrite(&current, &mut fuel)?;
        if next == current {
            return Ok(next);
        }
        current = next;
    }
    Err(ElementarySimplifyError::ResourceLimit {
        resource: "rewrites",
        limit: MAX_REWRITES,
    })
}

/// Applies exact rational normalization followed by the bounded elementary
/// rewriter, refusing a result that adds or drops source domain conditions.
pub(crate) fn simplify_rational_then_elementary(
    expr: &Expr,
) -> Result<Expr, ElementarySimplifyError> {
    let rational =
        RationalFunction::simplify_expr_preserving_domain(expr).unwrap_or_else(|_| expr.clone());
    let simplified =
        simplify_elementary(&rational)?.with_conditions(expr.domain_conditions().iter().cloned());
    let source_conditions = expr.domain_conditions();
    let result_conditions = simplified.domain_conditions();
    if source_conditions
        .iter()
        .any(|condition| !result_conditions.contains(condition))
        || result_conditions.iter().any(|condition| {
            !source_conditions
                .iter()
                .any(|source| equivalent_domain_condition(source, condition))
        })
    {
        return Err(ElementarySimplifyError::Unsupported(
            "normalization would change source domain conditions".to_owned(),
        ));
    }
    Ok(simplified)
}

/// Returns whether exact zero has been proved by supported simplification.
pub fn is_zero_expression(expr: &Expr) -> bool {
    simplify_elementary(expr).is_ok_and(|e| e.as_rational().is_some_and(Zero::is_zero))
}

/// Decides equivalence only when supported exact normalization proves it.
pub fn decide_equivalence(left: &Expr, right: &Expr) -> EquivalenceOutcome {
    if left == right {
        return EquivalenceOutcome::Equivalent;
    }
    let Ok(l) = simplify_elementary(left) else {
        return EquivalenceOutcome::Unknown;
    };
    let Ok(r) = simplify_elementary(right) else {
        return EquivalenceOutcome::Unknown;
    };
    if l == r {
        return EquivalenceOutcome::Equivalent;
    }
    if let (Some(a), Some(b)) = (l.as_rational(), r.as_rational()) {
        return if a != b {
            EquivalenceOutcome::NotEquivalent
        } else {
            EquivalenceOutcome::Equivalent
        };
    }
    if let (Ok(a), Ok(b)) = (
        RationalFunction::from_expr_algebraic(&l),
        RationalFunction::from_expr_algebraic(&r),
    ) {
        if a == b {
            return EquivalenceOutcome::Equivalent;
        }
        return EquivalenceOutcome::NotEquivalent;
    }
    let diff = Expr::add([l.clone(), Expr::mul([Expr::integer(-1), r.clone()])]);
    if is_zero_expression(&diff) {
        return EquivalenceOutcome::Equivalent;
    }
    if let Ok(existing) = crate::simplify(&diff, &[], 128)
        && existing.expression.as_rational().is_some_and(Zero::is_zero)
    {
        return EquivalenceOutcome::Equivalent;
    }
    if (matches!(l.view(),ExprView::Function{function,..} if ["sin","cos","tan","exp","log"].contains(&function.name()))
        || matches!(r.view(),ExprView::Function{function,..} if ["sin","cos","tan","exp","log"].contains(&function.name())))
    {
        return EquivalenceOutcome::Unknown;
    }
    EquivalenceOutcome::Unknown
}

pub use trigonometry::reduce_trigonometric_products;
pub(crate) use trigonometry::{exact_trig_value, trig_product_to_sum};

fn size(e: &Expr, depth: usize) -> Result<usize, ElementarySimplifyError> {
    if depth > 256 {
        return Err(ElementarySimplifyError::ResourceLimit {
            resource: "depth",
            limit: 256,
        });
    }
    let n = match e.view() {
        ExprView::Add(xs) | ExprView::Mul(xs) => 1usize.saturating_add(
            xs.iter()
                .map(|x| size(x, depth + 1))
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .sum::<usize>(),
        ),
        ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => {
            1 + size(base, depth + 1)?
        }
        ExprView::Function { args, .. } => {
            1 + args
                .iter()
                .map(|x| size(x, depth + 1))
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .sum::<usize>()
        }
        _ => 1,
    };
    if n > MAX_NODES {
        return Err(ElementarySimplifyError::ResourceLimit {
            resource: "nodes",
            limit: MAX_NODES,
        });
    }
    Ok(n)
}

fn unary(e: &Expr, name: &str) -> Option<Expr> {
    if let ExprView::Function { function, args } = e.view()
        && function.name() == name
        && args.len() == 1
    {
        return Some(args[0].clone());
    }
    None
}

fn negated(x: &Expr) -> Option<&Expr> {
    match x.view() {
        ExprView::Mul([coefficient, value])
            if coefficient.as_rational() == Some(&-BigRational::one()) =>
        {
            Some(value)
        }
        _ => None,
    }
}

fn has_name(e: &Expr, n: &str) -> bool {
    unary(e, n).is_some()
}

fn positive(e: &Expr) -> bool {
    e.as_rational().is_some_and(|value| value > &BigRational::zero())
        || e.domain_conditions().iter().any(|condition| matches!(condition,
            DomainCondition::Predicate { name, args }
                if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE && args.len() == 1 && args[0] == *e))
}

fn positivity_guard(e: &Expr) -> Option<DomainCondition> {
    (!positive(e)).then(|| DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [e.clone()]))
}

fn reciprocal_base(factor: &Expr) -> Option<&Expr> {
    match factor.view() {
        ExprView::Pow { base, exponent } if exponent == &(-1).into() => Some(base),
        _ => None,
    }
}

fn expand_log_product(argument: &Expr) -> Option<Expr> {
    let factors = match argument.view() {
        ExprView::Mul(factors) => factors,
        _ if reciprocal_base(argument).is_some() => std::slice::from_ref(argument),
        _ => return None,
    };
    let guarded_log =
        |x: &Expr| Expr::apply("log", [x.clone()]).with_conditions(positivity_guard(x));
    let mut terms = Vec::with_capacity(factors.len());
    for factor in factors {
        if let Some(base) = reciprocal_base(factor) {
            // Rational normalization can group several reciprocals as (x*y)^-1.
            let denominators = match base.view() {
                ExprView::Mul(product) => product,
                _ => std::slice::from_ref(base),
            };
            terms.extend(
                denominators
                    .iter()
                    .map(|d| Expr::mul([Expr::integer(-1), guarded_log(d)])),
            );
        } else {
            terms.push(guarded_log(factor));
        }
    }
    Some(Expr::add(terms))
}

fn signed_square(e: &Expr) -> Option<(&str, &Expr, i8)> {
    let (sign, value) = negated(e).map_or((1, e), |value| (-1, value));
    let ExprView::Pow { base, exponent } = value.view() else {
        return None;
    };
    match base.view() {
        ExprView::Function {
            function,
            args: [argument],
        } if exponent == &2.into() => Some((function.name(), argument, sign)),
        _ => None,
    }
}

fn reduce_square_pairs(terms: &[Expr]) -> Option<Expr> {
    // A normalized sum has at most one term for each signed square.
    let squares: HashMap<_, _> = terms
        .iter()
        .enumerate()
        .filter_map(|(i, term)| Some((signed_square(term)?, i)))
        .collect();
    let mut reduced = None;
    for (&(name, argument, sign), &i) in &squares {
        let (partner, partner_sign, denominator) = match (name, sign) {
            ("sin", 1) => ("cos", 1, None),
            ("cosh", 1) => ("sinh", -1, None),
            ("tan", 1) => ("sec", -1, Some("cos")),
            ("cot", 1) => ("csc", -1, Some("sin")),
            _ => continue,
        };
        if let Some(&j) = squares.get(&(partner, argument, partner_sign)) {
            let replacement = if let Some(head) = denominator {
                if exact_trig_value(head, argument).is_some_and(|value| value.is_zero()) {
                    continue;
                }
                Expr::integer(-1).with_domain_condition(DomainCondition::NonZero(Expr::apply(
                    head,
                    [argument.clone()],
                )))
            } else {
                Expr::integer(1)
            };
            let result = reduced.get_or_insert_with(|| terms.to_vec());
            result[i] = replacement;
            result[j] = Expr::integer(0);
        }
    }
    reduced.map(Expr::add)
}

fn square_root_square_candidate(
    base_expression: &Expr,
    exponent: &BigInt,
    source_conditions: &[DomainCondition],
) -> Option<Expr> {
    let ExprView::RationalPow {
        base,
        exponent: radical_exponent,
    } = base_expression.view()
    else {
        return None;
    };
    if exponent != &BigInt::from(2) || radical_exponent != &BigRational::new(1.into(), 2.into()) {
        return None;
    }

    let required_conditions = [
        DomainCondition::predicate(RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [base.clone()]),
        DomainCondition::predicate(
            REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
            [
                base.clone(),
                Expr::from_normalized_rational(radical_exponent.clone()),
            ],
        ),
    ];
    required_conditions
        .iter()
        .all(|condition| source_conditions.contains(condition))
        .then(|| base.clone())
}

/// Proves that two recorded nonzero guards have the same value on the same
/// nested domain. Predicates remain syntactic: only exact equality or a
/// bounded exact rational-function identity can justify a changed guard.
fn equivalent_domain_condition(left: &DomainCondition, right: &DomainCondition) -> bool {
    if left == right {
        return true;
    }

    let (DomainCondition::NonZero(left), DomainCondition::NonZero(right)) = (left, right) else {
        return false;
    };
    const MAX_GUARD_NODES: usize = 256;
    if left.node_count() > MAX_GUARD_NODES
        || right.node_count() > MAX_GUARD_NODES
        || left.domain_conditions() != right.domain_conditions()
    {
        return false;
    }

    match (
        RationalFunction::from_expr_algebraic(left),
        RationalFunction::from_expr_algebraic(right),
    ) {
        (Ok(left), Ok(right)) => left == right,
        _ => false,
    }
}

fn rewrite(e: &Expr, fuel: &mut usize) -> Result<Expr, ElementarySimplifyError> {
    let recur = |x: &Expr, fuel: &mut usize| rewrite(x, fuel);
    let mut out = match e.view() {
        ExprView::Add(xs) => Expr::add(
            xs.iter()
                .map(|x| recur(x, fuel))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        ExprView::Mul(xs) => Expr::mul(
            xs.iter()
                .map(|x| recur(x, fuel))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        ExprView::Pow { base, exponent } => {
            Expr::pow(recur(base, fuel)?, exponent.clone()).unwrap_or_else(|_| e.clone())
        }
        ExprView::RationalPow { base, exponent } => {
            Expr::pow_rational(recur(base, fuel)?, exponent.clone()).unwrap_or_else(|_| e.clone())
        }
        ExprView::Function { function, args } => Expr::apply(
            function.name(),
            args.iter()
                .map(|x| recur(x, fuel))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        _ => e.clone(),
    };
    let mut changed = true;
    while changed {
        changed = false;
        let v = out.view();
        let candidate = match v {
            ExprView::Function {
                function,
                args: [argument],
            } if let Some(value) = exact_trig_value(function.name(), argument) => Some(value),
            ExprView::Function { function, args } if args.len() == 1 => {
                let x = &args[0];
                match function.name() {
                    "exp" if x.as_rational().is_some_and(Zero::is_zero) => Some(Expr::integer(1)),
                    "log" if x.as_rational().is_some_and(One::is_one) => Some(Expr::integer(0)),
                    "exp" => unary(x, "log").map(|u| {
                        u.with_domain_condition(DomainCondition::predicate(
                            REAL_POSITIVE_DOMAIN_PREDICATE,
                            [u.clone()],
                        ))
                    }),
                    "log" => unary(x, "exp").or_else(|| {
                        if let ExprView::RationalPow { base, exponent } = x.view() {
                            if base
                                .as_rational()
                                .is_some_and(|value| value < &BigRational::zero())
                            {
                                return None;
                            }
                            let guard = DomainCondition::predicate(
                                REAL_POSITIVE_DOMAIN_PREDICATE,
                                [base.clone()],
                            );
                            Some(
                                Expr::mul([
                                    Expr::from_rational(exponent.clone()).ok()?,
                                    Expr::apply("log", [base.clone()]),
                                ])
                                .with_domain_condition(guard),
                            )
                        } else {
                            expand_log_product(x)
                        }
                    }),
                    "sin" => negated(x)
                        .map(|u| Expr::mul([Expr::integer(-1), Expr::apply("sin", [u.clone()])]))
                        .or_else(|| expand_angle("sin", x))
                        .or_else(|| expand_double_angle("sin", x)),
                    "cos" => negated(x)
                        .map(|u| Expr::apply("cos", [u.clone()]))
                        .or_else(|| expand_angle("cos", x))
                        .or_else(|| expand_double_angle("cos", x)),
                    "sinh" | "tanh" => negated(x)
                        .map(|u| {
                            Expr::mul([
                                Expr::integer(-1),
                                Expr::apply(function.name(), [u.clone()]),
                            ])
                        })
                        .or_else(|| expand_angle(function.name(), x))
                        .or_else(|| expand_double_angle(function.name(), x)),
                    "cosh" => negated(x)
                        .map(|u| Expr::apply("cosh", [u.clone()]))
                        .or_else(|| expand_angle("cosh", x))
                        .or_else(|| expand_double_angle("cosh", x)),
                    "tan" => expand_angle("tan", x).or_else(|| expand_double_angle("tan", x)),
                    _ => None,
                }
            }
            ExprView::Mul(xs) => {
                let mut exponents = Vec::new();
                let mut others = Vec::new();
                for factor in xs {
                    if let Some(argument) = unary(factor, "exp") {
                        exponents.push(argument);
                    } else if let Some(argument) =
                        reciprocal_base(factor).and_then(|base| unary(base, "exp"))
                    {
                        exponents.push(Expr::mul([Expr::integer(-1), argument]));
                    } else {
                        others.push(factor.clone());
                    }
                }
                if exponents.len() >= 2 {
                    others.push(Expr::apply("exp", [Expr::add(exponents)]));
                    Some(Expr::mul(others))
                } else {
                    None
                }
            }
            ExprView::RationalPow { .. } => None,
            ExprView::Pow { base, exponent } => {
                square_root_square_candidate(base, exponent, e.domain_conditions()).or_else(|| {
                    match base.view() {
                        ExprView::Pow {
                            base: inner,
                            exponent: inner_exponent,
                        } => Expr::pow(inner.clone(), inner_exponent * exponent).ok(),
                        _ => None,
                    }
                })
            }
            ExprView::Add(xs) => reduce_square_pairs(xs),
            _ => None,
        };
        if let Some(next) = candidate
            && next != out
        {
            // Every produced tree is checked before it becomes the next
            // rewrite source, bounding cumulative expansion as well as input.
            size(&next, 0)?;
            if *fuel == 0 {
                return Err(ElementarySimplifyError::ResourceLimit {
                    resource: "rewrites",
                    limit: MAX_REWRITES,
                });
            }
            *fuel -= 1;
            out = next;
            changed = true;
        }
    }
    // RF conversion is value-only: retain every outer/inherited condition on `e`
    // after normalization, and do not expose an unguarded cancellation result.
    let rewrite_conditions = out.domain_conditions().to_vec();
    if let Ok(rf) = RationalFunction::from_expr_algebraic(&out)
        && let Ok(reduced) = rf.to_expr()
        && size(&reduced, 0).unwrap_or(MAX_RATIONAL_GROWTH + 1) <= MAX_RATIONAL_GROWTH
        && size(&reduced, 0).unwrap_or(MAX_RATIONAL_GROWTH + 1) <= size(&out, 0)?
    {
        out = reduced.with_conditions(rewrite_conditions);
    }
    Ok(out.with_conditions(e.domain_conditions().iter().cloned()))
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;

    use crate::math::{
        RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
        REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
    };
    use crate::{DomainCondition, Expr, ExprView};

    use super::*;

    fn sqrt(x: Expr) -> Expr {
        Expr::pow_rational(x, BigRational::new(1.into(), 2.into())).expect("valid symbolic root")
    }
    fn guarded(e: &Expr, name: &str, arg: &Expr) -> bool {
        e.domain_conditions().iter().any(|condition| {
            matches!(condition,
            DomainCondition::Predicate { name: predicate, args }
                if predicate.as_ref() == name && args.len() == 1 && args[0] == *arg)
        })
    }

    #[test]
    fn elementary_constant_and_parity_rules_fire() {
        let x = Expr::symbol("x");
        assert_eq!(
            simplify_elementary(&Expr::apply("exp", [Expr::integer(0)])).unwrap(),
            Expr::integer(1)
        );
        assert_eq!(
            simplify_elementary(&Expr::apply("log", [Expr::integer(1)])).unwrap(),
            Expr::integer(0)
        );
        for name in ["sin", "tan"] {
            assert_eq!(
                simplify_elementary(&Expr::apply(name, [Expr::integer(0)])).unwrap(),
                Expr::integer(0)
            );
        }
        assert_eq!(
            simplify_elementary(&Expr::apply("cos", [Expr::integer(0)])).unwrap(),
            Expr::integer(1)
        );
        assert_eq!(
            simplify_elementary(&Expr::apply(
                "sin",
                [Expr::mul([Expr::integer(-1), x.clone()])]
            ))
            .unwrap(),
            Expr::mul([Expr::integer(-1), Expr::apply("sin", [x.clone()])])
        );
        assert_eq!(
            simplify_elementary(&Expr::apply(
                "cos",
                [Expr::mul([Expr::integer(-1), x.clone()])]
            ))
            .unwrap(),
            Expr::apply("cos", [x])
        );
    }

    #[test]
    fn exp_log_and_power_rules_retain_guards() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let exp_log =
            simplify_elementary(&Expr::apply("exp", [Expr::apply("log", [x.clone()])])).unwrap();
        assert_eq!(exp_log.as_symbol().map(|s| s.name()), Some("x"));
        assert!(guarded(&exp_log, REAL_POSITIVE_DOMAIN_PREDICATE, &x));
        assert_eq!(
            simplify_elementary(&Expr::apply("log", [Expr::apply("exp", [y.clone()])])).unwrap(),
            y
        );
        let power = Expr::pow_rational(x.clone(), BigRational::new(3.into(), 2.into())).unwrap();
        let logged = simplify_elementary(&Expr::apply("log", [power])).unwrap();
        assert!(guarded(&logged, REAL_POSITIVE_DOMAIN_PREDICATE, &x));
        let mixed = Expr::mul([
            y.clone(),
            Expr::apply("exp", [x.clone()]),
            Expr::apply("exp", [y.clone()]),
        ]);
        let combined = simplify_elementary(&mixed).unwrap();
        assert!(
            matches!(combined.view(),ExprView::Mul(factors) if factors.iter().any(|e|e==&y) && factors.iter().any(|e|unary(e,"exp").is_some()))
        );
        let ratio = Expr::mul([
            Expr::apply("exp", [x.clone()]),
            Expr::pow(Expr::apply("exp", [y.clone()]), -1).unwrap(),
        ]);
        assert_eq!(
            simplify_elementary(&ratio).unwrap(),
            Expr::apply(
                "exp",
                [Expr::add([
                    x.clone(),
                    Expr::mul([Expr::integer(-1), y.clone()])
                ])]
            )
            .with_domain_condition(DomainCondition::NonZero(Expr::apply("exp", [y.clone()])))
        );
        let product = Expr::apply("log", [Expr::mul([x.clone(), y.clone()])]);
        let product_result = simplify_elementary(&product).unwrap();
        assert!(
            matches!(product_result.view(), ExprView::Add(terms) if terms.iter().any(|t|unary(t,"log")==Some(x.clone())) && terms.iter().any(|t|unary(t,"log")==Some(y.clone())))
        );
        assert!(guarded(&product_result, REAL_POSITIVE_DOMAIN_PREDICATE, &x));
        assert!(guarded(&product_result, REAL_POSITIVE_DOMAIN_PREDICATE, &y));
        let positive_x = x.clone().with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [x.clone()],
        ));
        let positive_y = y.clone().with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [y.clone()],
        ));
        let proven =
            simplify_elementary(&Expr::apply("log", [Expr::mul([positive_x, positive_y])]))
                .unwrap();
        assert!(matches!(proven.view(), ExprView::Add(_)));
        let symbolic = Expr::mul([
            Expr::apply("Power", [x.clone(), y.clone()]),
            Expr::apply("Power", [x.clone(), Expr::symbol("z")]),
        ]);
        assert_eq!(simplify_elementary(&symbolic).unwrap(), symbolic);
        assert_eq!(
            simplify_elementary(&Expr::pow(Expr::pow(x.clone(), 2).unwrap(), 3).unwrap()).unwrap(),
            Expr::pow(x, 6).unwrap()
        );
    }

    #[test]
    fn log_of_a_quotient_retains_every_denominator_and_guard() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let t = Expr::symbol("t");
        let inverse = |base: &Expr| Expr::pow(base.clone(), -1).unwrap();
        let negative_log =
            |base: &Expr| Expr::mul([Expr::integer(-1), Expr::apply("log", [base.clone()])]);
        let reciprocals = Expr::mul([inverse(&x), inverse(&y)]);
        let expected = Expr::add([negative_log(&x), negative_log(&y)]);
        for (argument, value) in [
            (
                Expr::mul([Expr::apply("exp", [t.clone()]), reciprocals.clone()]),
                Expr::add([t, expected.clone()]),
            ),
            (reciprocals, expected.clone()),
            (inverse(&Expr::mul([x.clone(), y.clone()])), expected),
        ] {
            let source = Expr::apply("log", [argument]);
            let result = simplify_elementary(&source).unwrap();
            assert_eq!(result.without_conditions(), value);
            for base in [&x, &y] {
                assert!(guarded(&result, REAL_POSITIVE_DOMAIN_PREDICATE, base));
            }
            for condition in source.domain_conditions() {
                assert!(result.domain_conditions().contains(condition));
            }
        }
        let single = simplify_elementary(&Expr::apply("log", [inverse(&x)])).unwrap();
        assert_eq!(single.without_conditions(), negative_log(&x));
        assert!(guarded(&single, REAL_POSITIVE_DOMAIN_PREDICATE, &x));
    }

    #[test]
    fn square_identities_replace_only_complete_same_argument_pairs() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let square =
            |name: &str, arg: &Expr| Expr::pow(Expr::apply(name, [arg.clone()]), 2).unwrap();
        let negative = |name: &str, arg: &Expr| Expr::mul([Expr::integer(-1), square(name, arg)]);
        let tangent = Expr::add([square("tan", &x), negative("sec", &x)]);
        let cotangent = Expr::add([square("cot", &x), negative("csc", &x)]);
        let both = Expr::add([Expr::integer(1), tangent.clone(), cotangent.clone()]);
        let guard =
            |head: &str, arg: &Expr| DomainCondition::NonZero(Expr::apply(head, [arg.clone()]));
        assert_eq!(
            simplify_elementary(&both).unwrap(),
            Expr::integer(-1).with_conditions([guard("cos", &x), guard("sin", &x)])
        );
        for (pair, denominator, unmatched) in [
            (
                tangent,
                "cos",
                Expr::add([square("cot", &x), negative("csc", &y)]),
            ),
            (
                cotangent,
                "sin",
                Expr::add([square("tan", &x), negative("sec", &y)]),
            ),
        ] {
            let condition = guard(denominator, &x);
            assert_eq!(
                simplify_elementary(&pair).unwrap(),
                Expr::integer(-1).with_domain_condition(condition.clone())
            );
            let source = Expr::add([Expr::integer(1), pair, unmatched.clone()]);
            assert_eq!(
                simplify_elementary(&source).unwrap(),
                unmatched.with_domain_condition(condition)
            );
        }
        let leftovers = Expr::add([square("sin", &x), negative("sinh", &x), square("tan", &x)]);
        let mixed = Expr::add([
            leftovers.clone(),
            square("sin", &y),
            square("cos", &y),
            square("cosh", &y),
            negative("sinh", &y),
            square("tan", &y),
            negative("sec", &y),
        ]);
        assert_eq!(
            simplify_elementary(&mixed).unwrap(),
            Expr::add([leftovers, Expr::integer(1)]).with_domain_condition(guard("cos", &y))
        );
    }

    #[test]
    fn reciprocal_square_identities_do_not_fold_at_poles() {
        let half_pi = Expr::mul([
            Expr::rational(1, 2).unwrap(),
            Expr::exact_constant(crate::ExactConstant::Pi),
        ]);
        for (name, partner, pole) in [("cot", "csc", Expr::integer(0)), ("tan", "sec", half_pi)] {
            let square = |head: &str| Expr::pow(Expr::apply(head, [pole.clone()]), 2).unwrap();
            let source = Expr::add([
                square(name),
                Expr::mul([Expr::integer(-1), square(partner)]),
            ]);
            assert_eq!(simplify_elementary(&source).unwrap(), source);
        }
    }

    #[test]
    fn hyperbolic_parity_and_pythagorean_rules_fire() {
        let x = Expr::symbol("x");
        let negative = Expr::mul([Expr::integer(-1), x.clone()]);
        assert_eq!(
            simplify_elementary(&Expr::apply("sinh", [negative.clone()])).unwrap(),
            Expr::mul([Expr::integer(-1), Expr::apply("sinh", [x.clone()])])
        );
        assert_eq!(
            simplify_elementary(&Expr::apply("tanh", [negative.clone()])).unwrap(),
            Expr::mul([Expr::integer(-1), Expr::apply("tanh", [x.clone()])])
        );
        assert_eq!(
            simplify_elementary(&Expr::apply("cosh", [negative])).unwrap(),
            Expr::apply("cosh", [x.clone()])
        );
        let identity = Expr::add([
            Expr::pow(Expr::apply("cosh", [x.clone()]), 2).unwrap(),
            Expr::mul([
                Expr::integer(-1),
                Expr::pow(Expr::apply("sinh", [x.clone()]), 2).unwrap(),
            ]),
            Expr::integer(-1),
        ]);
        assert_eq!(simplify_elementary(&identity).unwrap(), Expr::integer(0));
    }

    #[test]
    fn trigonometric_secant_identities_reduce_exactly() {
        let x = Expr::symbol("x");
        for (numerator, denominator, guard) in [("tan", "sec", "cos"), ("cot", "csc", "sin")] {
            let identity = Expr::add([
                Expr::integer(1),
                Expr::pow(Expr::apply(numerator, [x.clone()]), 2).unwrap(),
                Expr::mul([
                    Expr::integer(-1),
                    Expr::pow(Expr::apply(denominator, [x.clone()]), 2).unwrap(),
                ]),
            ]);
            assert_eq!(
                simplify_elementary(&identity).unwrap(),
                Expr::integer(0).with_domain_condition(DomainCondition::NonZero(Expr::apply(
                    guard,
                    [x.clone()],
                )))
            );
        }
    }

    #[test]
    fn angle_and_double_angle_expansions_are_exact() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let angle = Expr::apply("sin", [Expr::add([x.clone(), y.clone()])]);
        let expected = Expr::add([
            Expr::mul([
                Expr::apply("sin", [x.clone()]),
                Expr::apply("cos", [y.clone()]),
            ]),
            Expr::mul([
                Expr::apply("cos", [x.clone()]),
                Expr::apply("sin", [y.clone()]),
            ]),
        ]);
        assert_eq!(simplify_elementary(&angle).unwrap(), expected);
        let double = Expr::apply("cos", [Expr::mul([Expr::integer(2), x.clone()])]);
        assert_eq!(
            simplify_elementary(&double).unwrap(),
            Expr::add([
                Expr::pow(Expr::apply("cos", [x.clone()]), 2).unwrap(),
                Expr::mul([
                    Expr::integer(-1),
                    Expr::pow(Expr::apply("sin", [x.clone()]), 2).unwrap()
                ]),
            ])
        );
        let tangent =
            simplify_elementary(&Expr::apply("tan", [Expr::add([x.clone(), y.clone()])])).unwrap();
        assert!(
            tangent
                .domain_conditions()
                .iter()
                .any(|condition| matches!(condition, DomainCondition::NonZero(_)))
        );
        let hyperbolic_tangent =
            simplify_elementary(&Expr::apply("tanh", [Expr::add([x.clone(), y.clone()])])).unwrap();
        assert!(matches!(hyperbolic_tangent.view(), ExprView::Mul(_)));
    }

    #[test]
    fn product_to_sum_is_one_exact_guard_preserving_pass() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let guarded_x = Expr::apply("sin", [x.clone()])
            .with_domain_condition(DomainCondition::NonZero(x.clone()));
        let product = Expr::mul([guarded_x, Expr::apply("cos", [y.clone()])]);
        let reduced = reduce_trigonometric_products(&product).unwrap();
        assert!(
            reduced
                .domain_conditions()
                .contains(&DomainCondition::NonZero(x.clone()))
        );
        assert!(matches!(
            reduced.view(),
            ExprView::Mul(factors)
                if factors.iter().any(|factor| matches!(factor.view(), ExprView::Add(_)))
        ));
        let half = Expr::from_rational(BigRational::new(1.into(), 2.into())).unwrap();
        assert_eq!(
            reduced,
            Expr::mul([
                half.clone(),
                Expr::add([
                    Expr::apply("sin", [Expr::add([x.clone(), y.clone()])]),
                    Expr::mul([
                        Expr::integer(-1),
                        Expr::apply(
                            "sin",
                            [Expr::add([
                                y.clone(),
                                Expr::mul([Expr::integer(-1), x.clone()])
                            ])],
                        ),
                    ]),
                ]),
            ])
            .with_domain_condition(DomainCondition::NonZero(x.clone()))
        );
        let sin_square = Expr::mul([
            Expr::apply("sin", [y.clone()]),
            Expr::apply("sin", [y.clone()]),
        ]);
        assert_eq!(
            reduce_trigonometric_products(&sin_square).unwrap(),
            Expr::mul([
                half,
                Expr::add([
                    Expr::integer(1),
                    Expr::mul([
                        Expr::integer(-1),
                        Expr::apply("cos", [Expr::mul([Expr::integer(2), y.clone()])]),
                    ]),
                ]),
            ])
        );
    }

    #[test]
    fn pythagorean_pair_only_reduces_its_terms() {
        let x = Expr::symbol("x");
        let s = Expr::apply("sin", [x.clone()]);
        let c = Expr::apply("cos", [x]);
        let pair = Expr::add([
            Expr::pow(s.clone(), 2).unwrap(),
            Expr::pow(c.clone(), 2).unwrap(),
        ]);
        assert_eq!(simplify_elementary(&pair).unwrap(), Expr::integer(1));
        let with_five = Expr::add([
            Expr::pow(s, 2).unwrap(),
            Expr::pow(c, 2).unwrap(),
            Expr::integer(5),
        ]);
        assert_eq!(simplify_elementary(&with_five).unwrap(), Expr::integer(6));
    }

    #[test]
    fn radical_square_requires_and_retains_constructor_domain_conditions() {
        let x = Expr::symbol("x");
        let squared = Expr::pow(sqrt(x.clone()), 2).unwrap();
        let simplified = simplify_elementary(&squared).unwrap();
        assert!(guarded(
            &simplified,
            RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
            &x
        ));
        assert!(
            simplified
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
                    [
                        x.clone(),
                        Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()))
                    ]
                ))
        );
        assert_eq!(
            simplified.domain_conditions(),
            squared.domain_conditions(),
            "the square-root rewrite must retain the complete source domain"
        );
        assert!(
            !matches!(simplified.view(),ExprView::Function{function,..} if function.name()=="abs")
        );
        let root_square = Expr::pow_rational(
            Expr::pow(x.clone(), 2).unwrap(),
            BigRational::new(1.into(), 2.into()),
        )
        .unwrap();
        assert!(
            !matches!(simplify_elementary(&root_square).unwrap().view(),ExprView::Function{function,..} if function.name()=="abs")
        );
    }

    #[test]
    fn radical_square_is_refused_if_either_constructor_condition_is_missing() {
        let x = Expr::symbol("x");
        let root = sqrt(x.clone());
        let squared = Expr::pow(root.clone(), 2).unwrap();
        let ExprView::Pow { base, exponent } = squared.view() else {
            panic!("square-root power has a power head");
        };
        let required = [
            DomainCondition::predicate(RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [x.clone()]),
            DomainCondition::predicate(
                REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
                [
                    x.clone(),
                    Expr::from_normalized_rational(BigRational::new(1.into(), 2.into())),
                ],
            ),
        ];

        assert_eq!(
            square_root_square_candidate(base, exponent, squared.domain_conditions()),
            Some(x)
        );
        for missing in &required {
            let conditions = squared
                .domain_conditions()
                .iter()
                .filter(|condition| *condition != missing)
                .cloned()
                .collect::<Vec<_>>();
            assert_eq!(
                square_root_square_candidate(base, exponent, &conditions),
                None
            );
        }
    }

    #[test]
    fn equivalence_decisions_are_exact_and_deterministic() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let p = Expr::add([
            Expr::pow(Expr::apply("sin", [x.clone()]), 2).unwrap(),
            Expr::pow(Expr::apply("cos", [x.clone()]), 2).unwrap(),
            Expr::integer(-1),
        ]);
        assert_eq!(
            decide_equivalence(&p, &Expr::integer(0)),
            EquivalenceOutcome::Equivalent
        );
        let ex = Expr::mul([
            Expr::apply("exp", [x.clone()]),
            Expr::apply("exp", [y.clone()]),
        ]);
        let ey = Expr::apply("exp", [Expr::add([x.clone(), y.clone()])]);
        assert_eq!(decide_equivalence(&ex, &ey), EquivalenceOutcome::Equivalent);
        let numerator = Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(-1)]);
        let denominator = Expr::add([x.clone(), Expr::integer(-1)]);
        let quotient = Expr::mul([numerator, Expr::pow(denominator, -1).unwrap()]);
        assert_eq!(
            decide_equivalence(&quotient, &Expr::add([x.clone(), Expr::integer(1)])),
            EquivalenceOutcome::Equivalent
        );
        assert_eq!(
            decide_equivalence(&x, &Expr::add([x.clone(), Expr::integer(1)])),
            EquivalenceOutcome::NotEquivalent
        );
        assert_eq!(
            decide_equivalence(
                &Expr::apply("sin", [x.clone()]),
                &Expr::apply("cos", [x.clone()])
            ),
            EquivalenceOutcome::Unknown
        );
        assert_eq!(
            decide_equivalence(
                &Expr::apply("sin", [x.clone()]),
                &Expr::apply("cos", [x.clone()])
            ),
            decide_equivalence(&Expr::apply("sin", [x.clone()]), &Expr::apply("cos", [x]))
        );
        assert!(is_zero_expression(&Expr::add([
            y.clone(),
            Expr::mul([Expr::integer(-1), y])
        ])));
    }

    #[test]
    fn resource_limit_is_typed_and_unsupported_is_unknown() {
        let mut deep = Expr::symbol("x");
        for _ in 0..300 {
            deep = Expr::apply("f", [deep]);
        }
        assert!(matches!(
            simplify_elementary(&deep),
            Err(ElementarySimplifyError::ResourceLimit { .. })
        ));
        assert_eq!(
            decide_equivalence(
                &Expr::apply("opaque", [Expr::symbol("x")]),
                &Expr::symbol("x")
            ),
            EquivalenceOutcome::Unknown
        );
        assert_eq!(
            decide_equivalence(&Expr::integer(1), &Expr::integer(2)),
            EquivalenceOutcome::NotEquivalent
        );
    }

    #[test]
    fn rational_normalization_does_not_admit_a_new_tangent_pole() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let source = Expr::apply("tan", [Expr::add([x, y])]);

        assert!(simplify_rational_then_elementary(&source).is_err());
    }
}
