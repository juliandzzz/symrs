//! Untyped lambda calculus and its SKI translation.
//!
//! Terms may contain free variables. Reduction and search are exact; a
//! bounded search can return a common reduct but cannot decide nonjoinability.

mod binding;
mod church;
mod join;
mod reduction;
mod ski;
mod syntax;

pub use binding::{alpha_equivalent, substitute};
pub use church::{as_church_bool, as_church_numeral, church_bool, church_numeral};
pub use join::{Joinability, joinability};
pub use reduction::{
    LambdaBranch, LambdaRule, LambdaRules, LambdaStep, LambdaStrategy, normalize, reduce_once,
    reduce_trace,
};
pub use ski::{bracket_abstract, from_ski, normalize_ski, reduce_ski_once, to_ski};
pub use syntax::{LambdaTerm, LambdaView, SkiTerm, SkiView};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LogicError, LogicLimits};

    #[test]
    fn alpha_equivalence_resolves_nearest_binder_and_preserves_free_names() {
        let source = abs("x", abs("x", app(var("x"), var("free"))));
        let renamed = abs("a", abs("b", app(var("b"), var("free"))));
        let different_binder = abs("a", abs("b", app(var("a"), var("free"))));
        let different_free = abs("a", abs("b", app(var("b"), var("other"))));
        assert!(alpha(&source, &renamed));
        assert!(!alpha(&source, &different_binder));
        assert!(!alpha(&source, &different_free));
        assert!(!alpha(&abs("x", var("x")), &abs("y", var("x"))));
    }

    #[test]
    fn substitution_renames_only_conflicting_binders_without_capturing_existing_names() {
        let source = abs(
            "y",
            app(app(var("x"), var("y")), app(var("v0"), abs("x", var("x")))),
        );
        let result = substitute(&source, "x", &var("y"), &limits()).unwrap();
        let expected = abs(
            "z",
            app(app(var("y"), var("z")), app(var("v0"), abs("x", var("x")))),
        );
        assert!(alpha(&expected, &result));

        let unchanged = abs("y", abs("x", var("x")));
        assert_eq!(
            substitute(&unchanged, "x", &var("y"), &limits()).unwrap(),
            unchanged
        );
    }

    #[test]
    fn beta_inside_an_abstraction_keeps_the_argument_bound_to_its_original_binder() {
        let body = app(abs("x", abs("y", app(var("x"), var("y")))), var("y"));
        let source = abs("y", body);
        let steps = reduce_trace(
            &source,
            LambdaStrategy::NormalOrder,
            LambdaRules::Beta,
            &limits(),
        )
        .unwrap();
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].position, [LambdaBranch::Body]);
        assert_eq!(steps[0].rule, LambdaRule::Beta);
        assert!(alpha(
            &steps[0].result,
            &abs("outer", abs("inner", app(var("outer"), var("inner"))))
        ));
        assert!(
            reduce_trace(
                &source,
                LambdaStrategy::CallByValue,
                LambdaRules::Beta,
                &limits()
            )
            .unwrap()
            .is_empty()
        );
    }

    #[test]
    fn normal_order_discards_a_divergent_argument_while_call_by_value_does_not() {
        let source = app(abs("x", var("discarded")), omega());
        let steps = reduce_trace(
            &source,
            LambdaStrategy::NormalOrder,
            LambdaRules::Beta,
            &limits(),
        )
        .unwrap();
        assert_eq!(
            steps,
            [LambdaStep {
                rule: LambdaRule::Beta,
                position: vec![],
                result: var("discarded")
            }]
        );
        let step = reduce_once(
            &source,
            LambdaStrategy::CallByValue,
            LambdaRules::Beta,
            &limits(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(step.position, [LambdaBranch::Argument]);
        assert_eq!(step.result, source);
        let small = LogicLimits {
            max_steps: 128,
            ..limits()
        };
        assert_eq!(
            normalize(
                &source,
                LambdaStrategy::CallByValue,
                LambdaRules::Beta,
                &small
            ),
            Err(LogicError::LimitExceeded("work steps"))
        );
    }

    #[test]
    fn call_by_value_visits_function_before_argument_and_stops_at_stuck_functions() {
        let identity = abs("x", var("x"));
        let source = app(
            app(identity.clone(), identity.clone()),
            app(identity.clone(), var("free")),
        );
        let steps = reduce_trace(
            &source,
            LambdaStrategy::CallByValue,
            LambdaRules::Beta,
            &limits(),
        )
        .unwrap();
        let positions: Vec<_> = steps.iter().map(|step| step.position.as_slice()).collect();
        assert_eq!(
            positions,
            [
                &[LambdaBranch::Function][..],
                &[LambdaBranch::Argument][..],
                &[][..]
            ]
        );
        assert_eq!(steps.last().unwrap().result, var("free"));

        let source = app(app(var("f"), var("x")), app(identity, var("y")));
        assert!(
            reduce_once(
                &source,
                LambdaStrategy::CallByValue,
                LambdaRules::Beta,
                &limits()
            )
            .unwrap()
            .is_none()
        );
    }

    #[test]
    fn eta_checks_scope_and_call_by_value_does_not_turn_a_value_into_divergence() {
        let allowed = abs("x", app(abs("x", var("x")), var("x")));
        for strategy in [LambdaStrategy::NormalOrder, LambdaStrategy::CallByValue] {
            let first = reduce_once(&allowed, strategy, LambdaRules::BetaEta, &limits())
                .unwrap()
                .unwrap();
            assert_eq!(first.rule, LambdaRule::Eta);
            assert_eq!(first.result, abs("x", var("x")));
            let shadowed = abs("x", app(var("x"), var("x")));
            assert!(
                reduce_once(&shadowed, strategy, LambdaRules::BetaEta, &limits())
                    .unwrap()
                    .is_none()
            );
        }
        let delayed = abs("x", app(omega(), var("x")));
        assert!(
            reduce_once(
                &delayed,
                LambdaStrategy::CallByValue,
                LambdaRules::BetaEta,
                &limits()
            )
            .unwrap()
            .is_none()
        );
        assert_eq!(
            reduce_once(
                &delayed,
                LambdaStrategy::NormalOrder,
                LambdaRules::BetaEta,
                &limits()
            )
            .unwrap()
            .unwrap()
            .result,
            omega()
        );
    }

    #[test]
    fn joinability_explores_non_strategy_steps_and_returns_actual_paths() {
        let function = abs("unused", var("kept"));
        let right = app(function.clone(), var("a"));
        let left = app(function, app(abs("x", var("x")), var("a")));
        assert_eq!(
            joinability(&left, &right, LambdaRules::Beta, 0, &limits()).unwrap(),
            Joinability::NotFoundWithinBound
        );
        let Joinability::Joined {
            common_reduct,
            left,
            right: right_steps,
        } = joinability(&left, &right, LambdaRules::Beta, 1, &limits()).unwrap()
        else {
            panic!("expected a witness");
        };
        assert_eq!(common_reduct, right);
        assert!(right_steps.is_empty());
        assert_eq!(
            left,
            [LambdaStep {
                rule: LambdaRule::Beta,
                position: vec![LambdaBranch::Argument],
                result: right
            }]
        );
    }

    #[test]
    fn joinability_deduplicates_cycles_and_distinguishes_bound_from_resource_exhaustion() {
        assert_eq!(
            joinability(
                &omega(),
                &var("a"),
                LambdaRules::Beta,
                usize::MAX,
                &limits()
            )
            .unwrap(),
            Joinability::NotFoundWithinBound
        );
        let l = abs("x", var("x"));
        let r = abs("y", var("y"));
        assert_eq!(
            joinability(&l, &r, LambdaRules::BetaEta, 0, &limits()).unwrap(),
            Joinability::Joined {
                common_reduct: l.clone(),
                left: vec![],
                right: vec![]
            }
        );
        let low = LogicLimits {
            max_steps: 0,
            ..limits()
        };
        assert_eq!(
            joinability(&l, &r, LambdaRules::Beta, 1, &low),
            Err(LogicError::LimitExceeded("work steps"))
        );
    }

    #[test]
    fn joinability_finds_both_paths_to_an_alpha_equivalent_endpoint() {
        let l_end = abs("x", var("x"));
        let r_end = abs("y", var("y"));
        let l = app(abs("a", l_end.clone()), var("free-l"));
        let r = app(abs("b", r_end.clone()), var("free-r"));
        let Joinability::Joined {
            common_reduct,
            left,
            right,
        } = joinability(&l, &r, LambdaRules::Beta, 1, &limits()).unwrap()
        else {
            panic!("expected a witness");
        };
        assert_eq!(left[0].result, l_end);
        assert_eq!(right[0].result, r_end);
        assert!(alpha(&left[0].result, &common_reduct));
        assert!(alpha(&right[0].result, &common_reduct));
    }

    #[test]
    fn church_encodings_compute_and_recognize_alpha_variants() {
        for value in [false, true] {
            let boolean = church_bool(value, &limits()).unwrap();
            assert_eq!(as_church_bool(&boolean, &limits()).unwrap(), Some(value));
            let conditional = app(app(boolean, var("yes")), var("no"));
            assert_eq!(
                beta_normal(&conditional),
                var(if value { "yes" } else { "no" })
            );
        }
        for n in 0..8 {
            let numeral = church_numeral(n, &limits()).unwrap();
            assert_eq!(as_church_numeral(&numeral, &limits()).unwrap(), Some(n));
            let applied = app(app(numeral, var("f")), var("z"));
            let expected = (0..n).fold(var("z"), |body, _| app(var("f"), body));
            assert_eq!(beta_normal(&applied), expected);
        }
        let zero = abs("x", abs("x", var("x")));
        let invalid = abs("x", abs("x", app(var("x"), var("x"))));
        assert_eq!(as_church_bool(&zero, &limits()).unwrap(), Some(false));
        assert_eq!(as_church_numeral(&zero, &limits()).unwrap(), Some(0));
        assert_eq!(as_church_numeral(&invalid, &limits()).unwrap(), None);
        assert_eq!(
            as_church_bool(&abs("x", abs("y", var("free"))), &limits()).unwrap(),
            None
        );
    }

    #[test]
    fn ski_reduction_contracts_all_three_rules_and_preserves_extra_arguments() {
        let a = SkiTerm::var("a");
        let b = SkiTerm::var("b");
        let c = SkiTerm::var("c");
        let i = sapp(SkiTerm::i(), a.clone());
        assert_eq!(reduce_ski_once(&i, &limits()).unwrap(), Some(a.clone()));
        let k = sapp(sapp(sapp(SkiTerm::k(), a.clone()), b.clone()), c.clone());
        assert_eq!(
            reduce_ski_once(&k, &limits()).unwrap(),
            Some(sapp(a.clone(), c.clone()))
        );
        let s = sapp(sapp(sapp(SkiTerm::s(), a.clone()), b.clone()), c.clone());
        assert_eq!(
            reduce_ski_once(&s, &limits()).unwrap(),
            Some(sapp(sapp(a, c.clone()), sapp(b, c)))
        );
    }

    #[test]
    fn bracket_abstraction_handles_general_open_combinator_terms() {
        let x = SkiTerm::var("x");
        let y = SkiTerm::var("y");
        let a = SkiTerm::var("a");
        let source = sapp(sapp(x.clone(), y.clone()), sapp(SkiTerm::i(), x));
        let abstracted = bracket_abstract("x", &source, &limits()).unwrap();
        let result = normalize_ski(&sapp(abstracted, a.clone()), &limits()).unwrap();
        assert_eq!(result, sapp(sapp(a.clone(), y), a));
    }

    #[test]
    fn ski_translation_roundtrips_open_terms_and_shadowing_up_to_beta_alpha() {
        let fixtures = [
            abs("x", abs("x", var("x"))),
            abs("y", app(var("free"), var("y"))),
            abs("x", abs("y", app(app(var("x"), var("free")), var("y")))),
            app(abs("x", abs("y", var("x"))), var("y")),
            church_numeral(3, &limits()).unwrap(),
        ];
        for original in fixtures {
            let combinators = to_ski(&original, &limits()).unwrap();
            let expanded = from_ski(&combinators, &limits()).unwrap();
            assert!(
                alpha(&beta_normal(&original), &beta_normal(&expanded)),
                "failed λ → SKI → λ for {original:?}"
            );
        }
    }

    #[test]
    fn budgets_bound_unfolded_sharing_output_growth_and_constructor_overflow() {
        let duplicator = abs("x", app(var("x"), var("x")));
        let argument = app(app(var("f"), var("a")), var("b"));
        let source = app(duplicator, argument);
        let small = LogicLimits {
            max_nodes: 10,
            ..limits()
        };
        assert_eq!(
            reduce_once(
                &source,
                LambdaStrategy::NormalOrder,
                LambdaRules::Beta,
                &small
            ),
            Err(LogicError::LimitExceeded("structure size"))
        );

        let large = LogicLimits {
            max_nodes: usize::MAX,
            ..limits()
        };
        let mut shared = var("x");
        for _ in 1..usize::BITS {
            shared = LambdaTerm::app(shared.clone(), shared, &large).unwrap();
        }
        assert_eq!(
            LambdaTerm::app(shared.clone(), shared.clone(), &large),
            Err(LogicError::LimitExceeded("structure size"))
        );
        let small_work = LogicLimits {
            max_steps: 100,
            ..large
        };
        assert_eq!(
            alpha_equivalent(&shared, &shared, &small_work),
            Err(LogicError::LimitExceeded("work steps"))
        );
        assert_eq!(
            church_numeral(usize::MAX, &large),
            Err(LogicError::LimitExceeded("structure size"))
        );
        let shallow = LogicLimits {
            max_depth: 2,
            ..limits()
        };
        assert_eq!(
            church_numeral(0, &shallow),
            Err(LogicError::LimitExceeded("depth"))
        );
    }

    fn limits() -> LogicLimits {
        LogicLimits::default()
    }
    fn var(name: &str) -> LambdaTerm {
        LambdaTerm::var(name)
    }
    fn abs(param: &str, body: LambdaTerm) -> LambdaTerm {
        LambdaTerm::abs(param, body, &limits()).unwrap()
    }
    fn app(function: LambdaTerm, argument: LambdaTerm) -> LambdaTerm {
        LambdaTerm::app(function, argument, &limits()).unwrap()
    }
    fn sapp(function: SkiTerm, argument: SkiTerm) -> SkiTerm {
        SkiTerm::app(function, argument, &limits()).unwrap()
    }
    fn beta_normal(term: &LambdaTerm) -> LambdaTerm {
        normalize(
            term,
            LambdaStrategy::NormalOrder,
            LambdaRules::Beta,
            &limits(),
        )
        .unwrap()
    }
    fn alpha(left: &LambdaTerm, right: &LambdaTerm) -> bool {
        alpha_equivalent(left, right, &limits()).unwrap()
    }
    fn omega() -> LambdaTerm {
        let duplicate = abs("x", app(var("x"), var("x")));
        app(duplicate.clone(), duplicate)
    }
}
