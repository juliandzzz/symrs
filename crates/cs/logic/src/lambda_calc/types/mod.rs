//! Hindley–Milner inference and independent checking of simply typed proofs.

mod hm;
mod stlc;

pub use hm::{
    ConstraintReason, HmEnvironment, HmExpr, HmInference, HmSubstitution, HmType, Scheme,
    TypeConstraint, TypeVariable, infer_hm,
};
pub use stlc::{StlcContext, StlcTerm, StlcType, check_stlc, stlc_type};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LogicError, LogicLimits};

    #[test]
    fn w_generalizes_after_solving_and_instantiates_at_each_occurrence() {
        let term = let_in(
            "id",
            apply(lambda("f", var("f")), lambda("x", var("x"))),
            conditional(
                apply(var("id"), HmExpr::Bool(true)),
                apply(var("id"), HmExpr::Int(1)),
                apply(var("id"), HmExpr::Int(2)),
            ),
        );
        let limits = LogicLimits::default();
        let inferred = infer_hm(&term, &HmEnvironment::new(), &limits).unwrap();
        assert_eq!(inferred.scheme(), &Scheme::monomorphic(HmType::Int));
        assert_eq!(
            inferred
                .constraints()
                .iter()
                .map(TypeConstraint::reason)
                .collect::<Vec<_>>(),
            [
                ConstraintReason::Application,
                ConstraintReason::Application,
                ConstraintReason::IfCondition,
                ConstraintReason::Application,
                ConstraintReason::Application,
                ConstraintReason::IfBranches,
            ],
        );
        for constraint in inferred.constraints() {
            let (left, right) = constraint.sides();
            assert_eq!(
                inferred.substitution().apply(left, &limits).unwrap(),
                inferred.substitution().apply(right, &limits).unwrap(),
            );
        }
        for ty in inferred.substitution().bindings().values() {
            assert_eq!(&inferred.substitution().apply(ty, &limits).unwrap(), ty);
        }
    }

    #[test]
    fn w_generalizes_only_the_free_variables_not_in_the_solved_environment() {
        let env = HmEnvironment::from([(
            "outer".into(),
            Scheme::monomorphic(HmType::Var(TypeVariable(0))),
        )]);
        let term = let_in("get", lambda("unused", var("outer")), var("get"));
        let inferred = infer_hm(&term, &env, &LogicLimits::default()).unwrap();
        let SchemeType { domain, range } = function_parts(inferred.scheme().ty());
        let HmType::Var(quantified) = domain else {
            panic!("expected a type variable");
        };
        assert_eq!(
            inferred
                .scheme()
                .quantified()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            [*quantified]
        );
        assert_eq!(range, &HmType::Var(TypeVariable(0)));

        let captured = lambda(
            "x",
            let_in(
                "f",
                lambda("unused", var("x")),
                conditional(
                    apply(var("f"), HmExpr::Int(0)),
                    HmExpr::Bool(true),
                    apply(var("f"), HmExpr::Bool(false)),
                ),
            ),
        );
        let inferred = infer_hm(&captured, &HmEnvironment::new(), &LogicLimits::default()).unwrap();
        assert_eq!(
            inferred.scheme(),
            &Scheme::monomorphic(hm_arrow(HmType::Bool, HmType::Bool))
        );
    }

    #[test]
    fn w_renames_quantified_environment_variables_without_touching_shared_free_variables() {
        let name = TypeVariable(u64::MAX);
        let unknown = HmType::Var(name);
        let env = HmEnvironment::from([
            (
                "id".into(),
                Scheme::new([name].into(), hm_arrow(unknown.clone(), unknown.clone())),
            ),
            ("mono".into(), Scheme::monomorphic(unknown.clone())),
            ("other".into(), Scheme::monomorphic(unknown)),
        ]);
        let term = conditional(
            apply(var("id"), HmExpr::Bool(true)),
            apply(var("id"), var("mono")),
            HmExpr::Int(42),
        );
        let inferred = infer_hm(&term, &env, &LogicLimits::default()).unwrap();
        assert_eq!(inferred.scheme(), &Scheme::monomorphic(HmType::Int));
        assert_eq!(
            inferred.substitution().bindings().get(&name),
            Some(&HmType::Int)
        );

        let mismatch = conditional(var("other"), var("mono"), HmExpr::Int(0));
        assert_invalid(
            infer_hm(&mismatch, &env, &LogicLimits::default()),
            "incompatible types",
        );
    }

    #[test]
    fn w_preserves_lexical_shadowing_and_does_not_generalize_lambda_parameters() {
        let shadowed = lambda("x", let_in("x", HmExpr::Int(7), var("x")));
        let inferred = infer_hm(&shadowed, &HmEnvironment::new(), &LogicLimits::default()).unwrap();
        let SchemeType { domain, range } = function_parts(inferred.scheme().ty());
        let HmType::Var(quantified) = domain else {
            panic!("expected a quantified domain");
        };
        assert_eq!(inferred.scheme().quantified(), &[*quantified].into());
        assert_eq!(range, &HmType::Int);

        let monomorphic = lambda(
            "f",
            conditional(
                apply(var("f"), HmExpr::Bool(true)),
                apply(var("f"), HmExpr::Int(1)),
                HmExpr::Int(0),
            ),
        );
        assert_invalid(
            infer_hm(&monomorphic, &HmEnvironment::new(), &LogicLimits::default()),
            "incompatible types",
        );
    }

    #[test]
    fn w_rejects_bad_conditionals_recursive_lets_and_indirect_infinite_types() {
        let env = HmEnvironment::new();
        let limits = LogicLimits::default();
        let direct = lambda("x", apply(var("x"), var("x")));
        let indirect = lambda(
            "f",
            lambda(
                "x",
                conditional(apply(var("f"), var("x")), var("x"), var("f")),
            ),
        );
        for term in [direct, indirect] {
            assert_invalid(infer_hm(&term, &env, &limits), "occurs check");
        }
        assert_invalid(
            infer_hm(&let_in("x", var("x"), var("x")), &env, &limits),
            "unbound",
        );
        for term in [
            conditional(HmExpr::Int(0), HmExpr::Int(1), HmExpr::Int(2)),
            conditional(HmExpr::Bool(true), HmExpr::Bool(false), HmExpr::Int(0)),
        ] {
            assert_invalid(infer_hm(&term, &env, &limits), "incompatible types");
        }
    }

    #[test]
    fn w_bounds_type_expansion_and_substitution_output() {
        let mut term = var("g10");
        for i in (1..=10).rev() {
            let prev = format!("g{}", i - 1);
            let value = lambda("f", apply(apply(var("f"), var(&prev)), var(&prev)));
            term = let_in(&format!("g{i}"), value, term);
        }
        term = let_in("g0", lambda("x", var("x")), term);
        let limits = LogicLimits {
            max_nodes: 1_000,
            ..LogicLimits::default()
        };
        assert!(matches!(
            infer_hm(&term, &HmEnvironment::new(), &limits),
            Err(LogicError::LimitExceeded(_))
        ));

        let outer = TypeVariable(0);
        let env = HmEnvironment::from([("f".into(), Scheme::monomorphic(HmType::Var(outer)))]);
        let inferred = infer_hm(
            &apply(var("f"), HmExpr::Bool(true)),
            &env,
            &LogicLimits::default(),
        )
        .unwrap();
        let limits = LogicLimits {
            max_nodes: 2,
            ..LogicLimits::default()
        };
        assert!(matches!(
            inferred.substitution().apply(&HmType::Var(outer), &limits),
            Err(LogicError::LimitExceeded(_))
        ));
    }

    #[test]
    fn stlc_checks_implication_and_product_rules() {
        let p = atom("P");
        let q = atom("Q");
        let pq = product(p.clone(), q.clone());
        let qp = product(q.clone(), p.clone());
        let swap = proof_lambda(
            "pair",
            pq.clone(),
            StlcTerm::Pair(
                Box::new(StlcTerm::Second(Box::new(proof_var("pair")))),
                Box::new(StlcTerm::First(Box::new(proof_var("pair")))),
            ),
        );
        let env = StlcContext::from([("input".into(), pq.clone())]);
        let limits = LogicLimits::default();
        check_stlc(
            &swap,
            &StlcContext::new(),
            &arrow(pq.clone(), qp.clone()),
            &limits,
        )
        .unwrap();
        let app = StlcTerm::Apply(Box::new(swap.clone()), Box::new(proof_var("input")));
        assert_eq!(stlc_type(&app, &env, &limits).unwrap(), qp);
        assert_invalid(check_stlc(&app, &env, &pq, &limits), "requested type");
        let wrong = StlcTerm::Apply(Box::new(swap), Box::new(proof_var("input")));
        assert_invalid(
            stlc_type(&wrong, &StlcContext::from([("input".into(), p)]), &limits),
            "domain",
        );
    }

    #[test]
    fn stlc_checks_sum_commutativity_using_separate_case_scopes() {
        let p = atom("P");
        let q = atom("Q");
        let pq = sum(p.clone(), q.clone());
        let qp = sum(q.clone(), p.clone());
        let proof = proof_lambda(
            "x",
            pq.clone(),
            StlcTerm::Case {
                scrutinee: Box::new(proof_var("x")),
                left_name: "x".into(),
                left_branch: Box::new(StlcTerm::InRight {
                    left_type: q,
                    value: Box::new(proof_var("x")),
                }),
                right_name: "x".into(),
                right_branch: Box::new(StlcTerm::InLeft {
                    value: Box::new(proof_var("x")),
                    right_type: p,
                }),
            },
        );
        check_stlc(
            &proof,
            &StlcContext::new(),
            &arrow(pq, qp),
            &LogicLimits::default(),
        )
        .unwrap();
    }

    #[test]
    fn stlc_rejects_forged_rules_and_wrong_sum_annotations() {
        let p = atom("P");
        let q = atom("Q");
        let env = StlcContext::from([
            ("either".into(), sum(p.clone(), q.clone())),
            ("p".into(), p.clone()),
        ]);
        let limits = LogicLimits::default();
        let case = |right_branch| StlcTerm::Case {
            scrutinee: Box::new(proof_var("either")),
            left_name: "l".into(),
            left_branch: Box::new(proof_var("l")),
            right_name: "r".into(),
            right_branch: Box::new(right_branch),
        };
        assert_invalid(stlc_type(&case(proof_var("l")), &env, &limits), "unbound");
        assert_invalid(
            stlc_type(&case(proof_var("r")), &env, &limits),
            "different types",
        );
        assert_invalid(
            stlc_type(&StlcTerm::First(Box::new(proof_var("p"))), &env, &limits),
            "product",
        );
        assert_invalid(
            stlc_type(
                &StlcTerm::Apply(Box::new(proof_var("p")), Box::new(proof_var("p"))),
                &env,
                &limits,
            ),
            "implication",
        );
        let wrong = StlcTerm::InLeft {
            value: Box::new(proof_var("p")),
            right_type: p.clone(),
        };
        assert_invalid(
            check_stlc(&wrong, &env, &sum(p, q), &limits),
            "requested type",
        );
    }

    #[test]
    fn stlc_checks_resource_limits_on_annotations_and_constructed_types() {
        let p = atom("P");
        let q = atom("Q");
        let env = StlcContext::from([("input".into(), product(p.clone(), q))]);
        let input = proof_var("input");
        let shallow = LogicLimits {
            max_depth: 1,
            ..LogicLimits::default()
        };
        assert!(matches!(
            stlc_type(&input, &env, &shallow),
            Err(LogicError::LimitExceeded("depth"))
        ));
        let small = LogicLimits {
            max_nodes: 4,
            ..LogicLimits::default()
        };
        let proof = StlcTerm::InLeft {
            value: Box::new(input),
            right_type: p,
        };
        assert!(matches!(
            stlc_type(&proof, &env, &small),
            Err(LogicError::LimitExceeded("structure size"))
        ));
        let no_steps = LogicLimits {
            max_steps: 0,
            ..LogicLimits::default()
        };
        assert!(matches!(
            stlc_type(&proof, &env, &no_steps),
            Err(LogicError::LimitExceeded("work steps"))
        ));
    }

    fn assert_invalid<T: std::fmt::Debug>(result: Result<T, LogicError>, reason: &str) {
        assert!(
            matches!(&result, Err(LogicError::InvalidInput(message)) if message.contains(reason)),
            "{result:?}"
        );
    }

    fn var(name: &str) -> HmExpr {
        HmExpr::Var(name.into())
    }
    fn lambda(parameter: &str, body: HmExpr) -> HmExpr {
        HmExpr::Lambda {
            parameter: parameter.into(),
            body: Box::new(body),
        }
    }
    fn apply(function: HmExpr, argument: HmExpr) -> HmExpr {
        HmExpr::Apply(Box::new(function), Box::new(argument))
    }
    fn let_in(name: &str, value: HmExpr, body: HmExpr) -> HmExpr {
        HmExpr::Let {
            name: name.into(),
            value: Box::new(value),
            body: Box::new(body),
        }
    }
    fn conditional(condition: HmExpr, then_branch: HmExpr, else_branch: HmExpr) -> HmExpr {
        HmExpr::If {
            condition: Box::new(condition),
            then_branch: Box::new(then_branch),
            else_branch: Box::new(else_branch),
        }
    }
    fn hm_arrow(domain: HmType, range: HmType) -> HmType {
        HmType::Arrow(Box::new(domain), Box::new(range))
    }
    struct SchemeType<'a> {
        domain: &'a HmType,
        range: &'a HmType,
    }
    fn function_parts(ty: &HmType) -> SchemeType<'_> {
        let HmType::Arrow(domain, range) = ty else {
            panic!("expected a function type, got {ty:?}");
        };
        SchemeType { domain, range }
    }
    fn atom(name: &str) -> StlcType {
        StlcType::Atom(name.into())
    }
    fn arrow(domain: StlcType, range: StlcType) -> StlcType {
        StlcType::Arrow(Box::new(domain), Box::new(range))
    }
    fn product(first: StlcType, second: StlcType) -> StlcType {
        StlcType::Product(Box::new(first), Box::new(second))
    }
    fn sum(first: StlcType, second: StlcType) -> StlcType {
        StlcType::Sum(Box::new(first), Box::new(second))
    }
    fn proof_var(name: &str) -> StlcTerm {
        StlcTerm::Var(name.into())
    }
    fn proof_lambda(parameter: &str, parameter_type: StlcType, body: StlcTerm) -> StlcTerm {
        StlcTerm::Lambda {
            parameter: parameter.into(),
            parameter_type,
            body: Box::new(body),
        }
    }
}
