//! Sound, bounded implications over the existing scalar domain conditions.
//!
//! This module proves only exact local consequences; every unsupported or
//! over-budget query is declined rather than guessed.

use crate::math::PredicateDecision;
use crate::{Assumptions, DomainCondition};
use crate::{Expr, ExprView, RewriteRule};
use std::collections::BTreeSet;
use symrs_core::rewrite::AlgebraicRewrite;

mod reasoner;
mod trig;

use reasoner::{elimination_priority, implies_condition_with_budget};

/// Maximum number of assumptions accepted by one implication query.
pub const MAX_DOMAIN_REASONING_CONDITIONS: usize = 64;

/// Maximum charged inference and expression visits in one query or reduction.
pub const MAX_DOMAIN_REASONING_STEPS: usize = 512;

const MAX_DOMAIN_REASONING_DEPTH: usize = 64;

/// Result of the bounded domain-condition implication procedure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DomainImplication {
    /// The conclusion follows from the assumptions under the documented rules.
    Implied,
    /// The conclusion was not proved; this includes unsupported and over-budget cases.
    Unknown,
}

/// Tests whether assumptions prove a domain-condition conclusion.
///
/// Supported implications include exact rational facts, exact reuse of a
/// predicate, rational-power domain consequences for the same base,
/// RealPositive(x) implying NonZero(x), nonzero products and nonzero integer
/// powers, the four exact signed cos/sin quarter-shift forms, and exact rational
/// amplitude/phase identities for RealNonnegative and real rational-power
/// base requirements. Phase data must be exact rational and nonnegative transfer
/// requires a positive scalar multiple; all other cases are Unknown.
pub fn implies_condition(
    assumptions: &[DomainCondition],
    conclusion: &DomainCondition,
) -> DomainImplication {
    implies_condition_with_budget(
        assumptions,
        conclusion,
        &mut symrs_core::WorkGuard::with_limit(Some(MAX_DOMAIN_REASONING_STEPS)),
    )
}

/// Canonicalizes equivalent conditions and removes those proved true or redundant.
///
/// The output is structurally sorted and duplicate-free. If more than
/// MAX_DOMAIN_REASONING_CONDITIONS conditions are supplied, they are returned
/// unchanged; if the shared step budget is exhausted, remaining conditions
/// are retained. Thus resource limits can only reduce simplification.
pub fn remove_redundant_conditions(conditions: &[DomainCondition]) -> Vec<DomainCondition> {
    if conditions.len() > MAX_DOMAIN_REASONING_CONDITIONS {
        return conditions.to_vec();
    }

    let exact = Assumptions::new();
    let mut retained = BTreeSet::new();
    for condition in conditions {
        let constant = match condition {
            DomainCondition::NonZero(argument) => argument.free_symbols_iter().next().is_none(),
            DomainCondition::Predicate { args, .. } => args
                .iter()
                .all(|argument| argument.free_symbols_iter().next().is_none()),
        };
        if !constant || exact.decide_domain_condition(condition) != PredicateDecision::True {
            insert_canonical_condition(&mut retained, condition);
        }
    }
    let mut candidates = retained.iter().cloned().collect::<Vec<_>>();
    candidates.sort_by_key(elimination_priority);
    let mut budget = symrs_core::WorkGuard::with_limit(Some(MAX_DOMAIN_REASONING_STEPS));

    for candidate in candidates {
        if budget.remaining() == Some(0) {
            break;
        }
        if !retained.contains(&candidate) {
            continue;
        }
        let assumptions = retained
            .iter()
            .filter(|condition| *condition != &candidate)
            .cloned()
            .collect::<Vec<_>>();
        if implies_condition_with_budget(&assumptions, &candidate, &mut budget)
            == DomainImplication::Implied
        {
            retained.remove(&candidate);
        }
    }

    retained.into_iter().collect()
}

fn insert_canonical_condition(
    retained: &mut BTreeSet<DomainCondition>,
    condition: &DomainCondition,
) {
    if let DomainCondition::NonZero(argument) = condition
        && argument.node_count() <= MAX_DOMAIN_REASONING_DEPTH
        && let Ok(normalized) = AlgebraicRewrite.rewrite(argument, &FlattenIntegerPowers)
        && normalized != *argument
    {
        retained.extend(argument.domain_conditions().iter().cloned());
        retained.insert(DomainCondition::NonZero(normalized));
    } else {
        retained.insert(condition.clone());
    }
}

struct FlattenIntegerPowers;

impl RewriteRule for FlattenIntegerPowers {
    fn apply(&self, expression: &Expr) -> Option<Expr> {
        let ExprView::Pow {
            base,
            exponent: outer,
        } = expression.view()
        else {
            return None;
        };
        let ExprView::Pow {
            base,
            exponent: inner,
        } = base.view()
        else {
            return None;
        };
        Expr::pow(base.clone(), inner * outer).ok()
    }
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;

    use super::{
        DomainImplication, MAX_DOMAIN_REASONING_CONDITIONS, MAX_DOMAIN_REASONING_STEPS,
        implies_condition, remove_redundant_conditions,
    };
    use crate::math::{
        RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_ARCCOSH_DOMAIN_PREDICATE,
        REAL_POSITIVE_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
    };
    use crate::{DomainCondition, Expr};

    fn nonzero(expression: Expr) -> DomainCondition {
        DomainCondition::NonZero(expression)
    }

    fn positive(expression: Expr) -> DomainCondition {
        DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [expression])
    }

    fn nonnegative(expression: Expr) -> DomainCondition {
        DomainCondition::predicate(RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [expression])
    }

    fn signed_trig_sum(argument: Expr, cosine_sign: i64, sine_sign: i64) -> Expr {
        let cosine = Expr::apply("cos", [argument.clone()]);
        let sine = Expr::apply("sin", [argument]);
        Expr::add([
            Expr::mul([Expr::integer(cosine_sign), cosine]),
            Expr::mul([Expr::integer(sine_sign), sine]),
        ])
    }

    fn shifted_cosine(argument: Expr, pi_quarters: i64) -> Expr {
        let offset = Expr::mul([
            Expr::rational(pi_quarters, 4).expect("quarter-pi coefficient"),
            Expr::exact_constant(crate::ExactConstant::Pi),
        ]);
        Expr::apply("cos", [Expr::add([argument, offset])])
    }

    fn rational_power_domain(base: Expr, numerator: i64, denominator: i64) -> DomainCondition {
        DomainCondition::predicate(
            REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
            [
                base,
                Expr::rational(numerator, denominator).expect("rational exponent"),
            ],
        )
    }

    #[test]
    fn proves_exact_constants_positive_and_nonzero_implications() {
        let x = Expr::symbol("x");
        let x_squared = Expr::pow(x.clone(), BigInt::from(2)).expect("square");

        assert_eq!(
            implies_condition(&[], &nonzero(Expr::integer(7))),
            DomainImplication::Implied
        );
        assert_eq!(
            implies_condition(&[], &positive(Expr::integer(7))),
            DomainImplication::Implied
        );
        assert_eq!(
            implies_condition(&[positive(x.clone())], &nonzero(x.clone())),
            DomainImplication::Implied
        );
        assert_eq!(
            implies_condition(&[nonzero(x)], &nonzero(x_squared)),
            DomainImplication::Implied
        );
    }

    #[test]
    fn proves_nonzero_products_in_both_sound_directions() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let product = Expr::mul([x.clone(), y.clone()]);

        assert_eq!(
            implies_condition(
                &[nonzero(x.clone()), nonzero(y.clone())],
                &nonzero(product.clone())
            ),
            DomainImplication::Implied
        );
        assert_eq!(
            implies_condition(&[nonzero(product)], &nonzero(x)),
            DomainImplication::Implied
        );
    }

    #[test]
    fn proves_real_nonnegative_for_all_four_signed_quarter_shift_identities() {
        let x = Expr::symbol("x");
        for (cosine_sign, sine_sign, pi_quarters) in
            [(1, 1, -1), (1, -1, 1), (-1, 1, -3), (-1, -1, 3)]
        {
            let sum = signed_trig_sum(x.clone(), cosine_sign, sine_sign);
            let shifted = shifted_cosine(x.clone(), pi_quarters);
            assert_eq!(
                implies_condition(&[nonnegative(sum.clone())], &nonnegative(shifted.clone())),
                DomainImplication::Implied,
                "sum-to-shifted-cosine signs ({cosine_sign}, {sine_sign})"
            );
            assert_eq!(
                implies_condition(
                    &[nonnegative(sum.clone())],
                    &rational_power_domain(shifted.clone(), 1, 2)
                ),
                DomainImplication::Implied,
                "sum-to-shifted-cosine rational-power domain signs ({cosine_sign}, {sine_sign})"
            );
            assert_eq!(
                implies_condition(
                    &[nonnegative(shifted.clone())],
                    &rational_power_domain(sum.clone(), 1, 2)
                ),
                DomainImplication::Implied,
                "shifted-cosine-to-sum rational-power domain signs ({cosine_sign}, {sine_sign})"
            );
            assert_eq!(
                implies_condition(&[nonnegative(shifted)], &nonnegative(sum)),
                DomainImplication::Implied,
                "shifted-cosine-to-sum signs ({cosine_sign}, {sine_sign})"
            );
        }
    }

    #[test]
    fn proves_domain_facts_across_exact_rational_amplitude_phase_forms() {
        let x = Expr::symbol("x");
        let cosine = Expr::apply("cos", [x.clone()]);
        let sine = Expr::apply("sin", [x.clone()]);
        let source = Expr::add([
            Expr::integer(2),
            Expr::mul([Expr::integer(3), cosine]),
            Expr::mul([Expr::integer(4), sine]),
        ]);
        let binary_phase = Expr::apply("ArcTan", [Expr::integer(3), Expr::integer(4)]);
        let shifted = Expr::apply(
            "cos",
            [Expr::add([
                x.clone(),
                Expr::mul([Expr::integer(-1), binary_phase]),
            ])],
        );
        let target = Expr::add([Expr::integer(2), Expr::mul([Expr::integer(5), shifted])]);

        assert_eq!(
            implies_condition(&[nonnegative(source.clone())], &nonnegative(target.clone())),
            DomainImplication::Implied,
            "5*cos(x-ArcTan(3,4)) is exactly 3*cos(x)+4*sin(x)"
        );
        assert_eq!(
            implies_condition(
                &[nonnegative(source.clone())],
                &rational_power_domain(target.clone(), 1, 2),
            ),
            DomainImplication::Implied,
            "a real square-root domain is preserved by the exact identity"
        );

        let unary_phase = Expr::apply(
            "ArcTan",
            [Expr::rational(4, 3).expect("exact rational phase")],
        );
        let unary_target = Expr::add([
            Expr::integer(2),
            Expr::mul([
                Expr::integer(5),
                Expr::apply(
                    "cos",
                    [Expr::add([
                        x.clone(),
                        Expr::mul([Expr::integer(-1), unary_phase]),
                    ])],
                ),
            ]),
        ]);
        assert_eq!(
            implies_condition(&[nonnegative(source.clone())], &nonnegative(unary_target)),
            DomainImplication::Implied,
            "the unary ArcTan ratio has cos(phi)=3/5 and sin(phi)=4/5"
        );

        let half = num_rational::BigRational::new(BigInt::from(1), BigInt::from(2));
        let source_root = Expr::pow_rational(source.clone(), half.clone()).expect("source root");
        let target_root = Expr::pow_rational(target.clone(), half).expect("target root");
        assert_eq!(
            implies_condition(
                &[nonnegative(source.clone()), nonzero(source_root)],
                &nonzero(target_root),
            ),
            DomainImplication::Implied,
            "a defined square root is nonzero exactly when its base is nonzero"
        );

        let negative_scaled = Expr::add([
            Expr::integer(-1),
            Expr::mul([
                Expr::rational(-3, 2).expect("exact negative coefficient"),
                Expr::apply("cos", [x.clone()]),
            ]),
            Expr::mul([Expr::integer(-2), Expr::apply("sin", [x])]),
        ]);
        assert_eq!(
            implies_condition(
                &[nonnegative(source.clone())],
                &nonnegative(negative_scaled.clone())
            ),
            DomainImplication::Unknown,
            "negative scaling does not preserve nonnegativity"
        );
        assert_eq!(
            implies_condition(&[nonzero(source)], &nonzero(negative_scaled)),
            DomainImplication::Implied,
            "nonzero is preserved by the exact nonzero factor -1/2"
        );
    }

    #[test]
    fn arccosh_domain_implies_nonzero_product_factors() {
        let a = Expr::symbol("a");
        let x = Expr::symbol("x");
        let argument = Expr::mul([a.clone(), x.clone()]);
        let source = DomainCondition::predicate(REAL_ARCCOSH_DOMAIN_PREDICATE, [argument]);

        assert_eq!(
            implies_condition(std::slice::from_ref(&source), &nonzero(a)),
            DomainImplication::Implied,
            "real_arccosh_domain(a*x) means a*x >= 1, so a is nonzero"
        );
        assert_eq!(
            implies_condition(std::slice::from_ref(&source), &nonzero(x)),
            DomainImplication::Implied,
            "the same domain proves the other exact product factor nonzero"
        );
        assert_eq!(
            implies_condition(&[source], &nonzero(Expr::integer(0))),
            DomainImplication::Unknown,
            "the implication must not collapse to an arbitrary nonzero value"
        );
    }

    #[test]
    fn proves_nonzero_equivalence_for_exact_rational_scalar_forms() {
        let x = Expr::symbol("x");
        let source = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-2), x.clone()])]);
        let proportional = Expr::add([
            Expr::rational(-1, 2).expect("exact rational coefficient"),
            x,
        ]);

        assert_eq!(
            implies_condition(&[nonzero(source.clone())], &nonzero(proportional.clone())),
            DomainImplication::Implied,
            "NonZero(1-2*x) implies NonZero(x-1/2) by an exact factor -1/2"
        );
        assert_eq!(
            implies_condition(&[nonzero(proportional.clone())], &nonzero(source.clone())),
            DomainImplication::Implied,
            "the nonzero relation is symmetric for a nonzero rational factor"
        );

        let scaled = Expr::mul([
            Expr::rational(-1, 2).expect("exact rational coefficient"),
            source.clone(),
        ]);
        assert_eq!(
            implies_condition(&[nonzero(source.clone())], &nonzero(scaled)),
            DomainImplication::Implied,
            "an explicit exact rational scalar preserves nonzeroness"
        );

        let zero_scaled = Expr::mul([Expr::integer(0), source.clone()]);
        assert_eq!(
            implies_condition(&[nonzero(source.clone())], &nonzero(zero_scaled)),
            DomainImplication::Unknown,
            "zero scaling can erase all nonzero values"
        );
        let symbolic_scaled = Expr::mul([Expr::symbol("c"), source.clone()]);
        assert_eq!(
            implies_condition(&[nonzero(source)], &nonzero(symbolic_scaled)),
            DomainImplication::Unknown,
            "an unknown scalar may vanish"
        );
    }

    #[test]
    fn proves_irrational_exact_radius_and_declines_symbolic_phase() {
        let x = Expr::symbol("x");
        let source = signed_trig_sum(x.clone(), 1, 1);
        let phase = Expr::apply("ArcTan", [Expr::integer(1), Expr::integer(1)]);
        let shifted = Expr::apply(
            "cos",
            [Expr::add([
                x.clone(),
                Expr::mul([Expr::integer(-1), phase]),
            ])],
        );
        let sqrt_two = Expr::pow_rational(
            Expr::integer(2),
            num_rational::BigRational::new(BigInt::from(1), BigInt::from(2)),
        )
        .expect("exact irrational amplitude");
        let target = Expr::mul([sqrt_two, shifted]);
        assert_eq!(
            implies_condition(&[nonnegative(source.clone())], &nonnegative(target)),
            DomainImplication::Implied,
            "sqrt(2)*cos(x-ArcTan(1,1)) equals cos(x)+sin(x)"
        );

        let symbolic_phase = Expr::apply(
            "cos",
            [Expr::add([
                x.clone(),
                Expr::mul([
                    Expr::integer(-1),
                    Expr::apply("ArcTan", [Expr::symbol("a"), Expr::symbol("b")]),
                ]),
            ])],
        );
        assert_eq!(
            implies_condition(&[nonnegative(source.clone())], &nonnegative(symbolic_phase),),
            DomainImplication::Unknown,
            "symbolic ArcTan inputs are not exact rational phase data"
        );

        let symbolic_amplitude = Expr::mul([
            Expr::symbol("r"),
            Expr::apply(
                "cos",
                [Expr::add([
                    x,
                    Expr::mul([
                        Expr::integer(-1),
                        Expr::apply("ArcTan", [Expr::integer(1), Expr::integer(1)]),
                    ]),
                ])],
            ),
        ]);
        assert_eq!(
            implies_condition(&[nonnegative(source)], &nonnegative(symbolic_amplitude)),
            DomainImplication::Unknown,
            "symbolic amplitudes are not coerced to exact real scales"
        );
    }

    #[test]
    fn proves_the_parsed_rational_power_source_implies_shifted_cosine_domain() {
        let integrand = crate::parse_expr("rational_power(cos(x)+sin(x),1/2)")
            .expect("parsed real rational-power integrand");
        let shifted_cosine = shifted_cosine(Expr::symbol("x"), -1);
        assert_eq!(
            implies_condition(
                integrand.domain_conditions(),
                &nonnegative(shifted_cosine.clone())
            ),
            DomainImplication::Implied,
            "the parsed rational-power source must imply its shifted cosine domain"
        );
    }

    #[test]
    fn declines_real_nonnegative_trig_implications_when_identity_mismatches() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let plus_sum = signed_trig_sum(x.clone(), 1, 1);
        let minus_sum = signed_trig_sum(x.clone(), 1, -1);
        let wrong_shift = shifted_cosine(x.clone(), 1);
        let wrong_argument = shifted_cosine(y, -1);
        let scaled_sum = Expr::mul([Expr::integer(2), plus_sum.clone()]);
        let symbolic_pi_shift = Expr::apply(
            "cos",
            [Expr::add([
                x.clone(),
                Expr::mul([
                    Expr::rational(-1, 4).expect("quarter-pi coefficient"),
                    Expr::symbol("Pi"),
                ]),
            ])],
        );

        for (assumption, conclusion) in [
            (plus_sum.clone(), wrong_shift),
            (minus_sum, shifted_cosine(x.clone(), -1)),
            (scaled_sum, shifted_cosine(x.clone(), -1)),
            (plus_sum, wrong_argument),
            (signed_trig_sum(x.clone(), 1, 1), symbolic_pi_shift),
        ] {
            assert_eq!(
                implies_condition(&[nonnegative(assumption)], &nonnegative(conclusion)),
                DomainImplication::Unknown
            );
        }
        assert_eq!(
            implies_condition(
                &[nonnegative(signed_trig_sum(x.clone(), 1, 1))],
                &rational_power_domain(shifted_cosine(x, 1), 1, 2)
            ),
            DomainImplication::Unknown
        );
    }

    #[test]
    fn relates_same_base_rational_power_domains_without_widening_at_zero() {
        let x = Expr::symbol("x");

        assert_eq!(
            implies_condition(
                &[rational_power_domain(x.clone(), 5, 2)],
                &rational_power_domain(x.clone(), 7, 2),
            ),
            DomainImplication::Implied,
            "positive even-denominator powers share the nonnegative-base domain"
        );
        assert_eq!(
            implies_condition(
                &[rational_power_domain(x.clone(), -5, 2)],
                &rational_power_domain(x.clone(), -3, 2),
            ),
            DomainImplication::Implied,
            "negative even-denominator powers share the positive-base domain"
        );
        assert_eq!(
            implies_condition(
                &[rational_power_domain(x.clone(), -1, 3)],
                &nonzero(x.clone()),
            ),
            DomainImplication::Implied,
            "negative odd-denominator powers exclude zero"
        );
        assert_eq!(
            implies_condition(
                &[rational_power_domain(x.clone(), -1, 3)],
                &rational_power_domain(x.clone(), 1, 3),
            ),
            DomainImplication::Implied,
            "a defined negative odd power establishes a real base for positive odd powers"
        );
        assert_eq!(
            implies_condition(
                &[rational_power_domain(x.clone(), 5, 3)],
                &rational_power_domain(x.clone(), 8, 3),
            ),
            DomainImplication::Implied,
            "positive odd-denominator powers are defined for every real base"
        );
        assert_eq!(
            implies_condition(
                &[rational_power_domain(x.clone(), 5, 2)],
                &rational_power_domain(x.clone(), -5, 2),
            ),
            DomainImplication::Unknown,
            "nonnegative base does not establish the nonzero requirement at zero"
        );
        assert_eq!(
            implies_condition(
                &[rational_power_domain(x.clone(), 1, 3)],
                &rational_power_domain(x.clone(), -1, 3),
            ),
            DomainImplication::Unknown,
            "a positive odd power allows zero but its negative power does not"
        );
        assert_eq!(
            implies_condition(
                &[rational_power_domain(x.clone(), 1, 3)],
                &rational_power_domain(x.clone(), 1, 2),
            ),
            DomainImplication::Unknown,
            "a real base is not necessarily nonnegative"
        );
        assert_eq!(
            implies_condition(
                &[rational_power_domain(x.clone(), 5, 2)],
                &nonzero(x.clone()),
            ),
            DomainImplication::Unknown,
            "a nonnegative-base domain still includes zero"
        );
        assert_eq!(
            implies_condition(
                &[nonzero(x.clone())],
                &rational_power_domain(x.clone(), 1, 3),
            ),
            DomainImplication::Unknown,
            "NonZero alone does not establish that an expression is real"
        );
        assert_eq!(
            implies_condition(
                &[rational_power_domain(x.clone(), 5, 2)],
                &rational_power_domain(Expr::symbol("y"), 7, 2),
            ),
            DomainImplication::Unknown,
            "domain facts do not transfer between different bases"
        );
        assert_eq!(
            implies_condition(
                &[rational_power_domain(x.clone(), 1, 2), nonzero(x.clone())],
                &rational_power_domain(x.clone(), -1, 2),
            ),
            DomainImplication::Implied,
            "nonnegative plus nonzero establishes the strict positive-base domain"
        );
    }

    #[test]
    fn reduces_redundant_guards_but_retains_unknown_predicates() {
        let x = Expr::symbol("x");
        let x_squared = Expr::pow(x.clone(), BigInt::from(2)).expect("square");
        let opaque = DomainCondition::predicate("user::condition", [x.clone()]);
        let conditions = [
            nonzero(x),
            nonzero(x_squared),
            positive(Expr::symbol("x")),
            opaque.clone(),
        ];

        let reduced = remove_redundant_conditions(&conditions);

        assert!(reduced.contains(&positive(Expr::symbol("x"))));
        assert!(reduced.contains(&opaque));
        assert_eq!(reduced.len(), 2);
    }

    #[test]
    fn reduction_discharges_constant_domains_but_keeps_invalid_guards() {
        let invalid = rational_power_domain(Expr::integer(-2), 3, 2);
        let conditions = [
            nonzero(Expr::integer(4)),
            positive(Expr::integer(1)),
            nonnegative(Expr::integer(2)),
            DomainCondition::predicate("real.positive", [Expr::integer(2)]),
            rational_power_domain(Expr::integer(2), 3, 2),
            invalid.clone(),
        ];
        assert_eq!(remove_redundant_conditions(&conditions), vec![invalid]);
    }

    #[test]
    fn reduction_keeps_only_one_canonical_guard_and_the_strongest_sign() {
        let d = Expr::symbol("D");
        let x = Expr::symbol("x");
        let u = Expr::symbol("u");
        let radicand = |reciprocal| {
            Expr::add([
                Expr::integer(1),
                -Expr::mul([reciprocal, Expr::pow(x.clone(), 2).unwrap()]),
            ])
        };
        let flat = Expr::pow(d.clone(), -2).unwrap();
        let nested = Expr::pow(Expr::pow(d, 2).unwrap(), -1).unwrap();
        let guards = [
            nonzero(radicand(flat.clone())),
            nonzero(radicand(nested)),
            nonzero(u.clone()),
            nonnegative(u.clone()),
            positive(u.clone()),
            DomainCondition::predicate("real.positive", [u]),
        ];
        let reduced = remove_redundant_conditions(&guards);
        assert_eq!(
            reduced
                .iter()
                .filter(|guard| matches!(guard, DomainCondition::NonZero(argument)
        if argument.without_conditions() == radicand(flat.clone()).without_conditions()))
                .count(),
            1
        );
        assert_eq!(
            reduced
                .iter()
                .filter(|guard| matches!(guard, DomainCondition::Predicate { .. }))
                .count(),
            1
        );
        assert!(!reduced.contains(&nonzero(Expr::symbol("u"))));
    }

    #[test]
    fn declines_unknown_relations_and_conditions_over_the_count_limit() {
        let x = Expr::symbol("x");
        let shifted = Expr::add([x.clone(), Expr::integer(1)]);
        let unrelated_positive = DomainCondition::predicate("user::positive", [x.clone()]);
        assert_eq!(
            implies_condition(&[nonzero(x.clone())], &nonzero(shifted)),
            DomainImplication::Unknown
        );
        assert_eq!(
            implies_condition(&[unrelated_positive], &positive(x.clone())),
            DomainImplication::Unknown
        );
        let guarded_one = Expr::mul([
            x.clone(),
            Expr::pow(x.clone(), BigInt::from(-1)).expect("symbolic inverse"),
        ]);
        assert_eq!(
            implies_condition(&[], &nonzero(guarded_one.clone())),
            DomainImplication::Unknown
        );
        assert_eq!(
            implies_condition(&[nonzero(x.clone())], &nonzero(guarded_one)),
            DomainImplication::Implied
        );

        let many = (0..=MAX_DOMAIN_REASONING_CONDITIONS)
            .map(|index| nonzero(Expr::symbol(format!("x{index}"))))
            .collect::<Vec<_>>();
        assert_eq!(
            implies_condition(&many, &nonzero(x)),
            DomainImplication::Unknown
        );
        assert_eq!(remove_redundant_conditions(&many), many);
    }

    #[test]
    fn declines_when_the_shared_reasoning_step_budget_is_exhausted() {
        let factors = (0..MAX_DOMAIN_REASONING_STEPS)
            .map(|index| Expr::symbol(format!("factor{index}")))
            .collect::<Vec<_>>();
        let product = Expr::mul(factors.clone());

        assert_eq!(
            implies_condition(&[nonzero(product)], &nonzero(factors[0].clone())),
            DomainImplication::Unknown
        );
    }
}
